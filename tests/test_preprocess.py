"""Border trimming on synthetic scans: frames with numbers and sprocket strips go, content stays."""
import numpy as np
from PIL import Image

from pstyle.data.preprocess import trim_borders


def scan(h=400, w=500, frame=30, seed=0):
    rng = np.random.default_rng(seed)
    a = np.full((h, w), 255, np.uint8)                        # white scan margin
    a[10:h - 10, 10:w - 10] = 0                               # black film frame
    content = rng.integers(70, 190, size=(h - 2 * frame, w - 2 * frame))
    a[frame:h - frame, frame:w - frame] = content             # mid-grey picture
    a[h - 25:h - 15, 100:220] = 255                           # white "negative number" in the frame
    for x in range(20, w - 20, 25):                           # sprocket holes on the left edge
        a[x % (h - 40) + 15: x % (h - 40) + 23, 14:24] = 255
    return Image.fromarray(a).convert("RGB")


def test_frame_number_and_sprockets_removed():
    img = scan()
    out = np.asarray(trim_borders(img).convert("L"))
    assert out.shape[0] <= 400 - 2 * 30 + 4 and out.shape[1] <= 500 - 2 * 30 + 4
    extreme = ((out <= 50) | (out >= 215)).mean()
    assert extreme < 0.01                                     # no frame/number pixels left


def test_plain_picture_untouched():
    rng = np.random.default_rng(1)
    img = Image.fromarray(rng.integers(70, 190, size=(300, 400)).astype(np.uint8)).convert("RGB")
    assert trim_borders(img).size == (400, 300)


def test_dark_picture_cut_at_most_max_frac():
    img = Image.new("RGB", (400, 300), (10, 10, 10))          # a night scene, all near-black
    assert trim_borders(img).size == (400 - 2 * 48, 300 - 2 * 36)   # 12% per side, no more
