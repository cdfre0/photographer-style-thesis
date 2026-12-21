"""Subject profiles: shares per photographer and the entropy of their subject distribution."""
import numpy as np
import pandas as pd
import pytest

from pstyle.features.topics import subject_shares


def test_subject_shares_and_entropy():
    subjects = ["flower", "church", "portrait", "insect"]
    labels = pd.Series(["a"] * 4 + ["b"] * 4)
    best = np.array([0, 0, 0, 0, 0, 1, 2, 3])          # a: only flowers; b: one of each
    s = subject_shares(labels, best, subjects)
    assert s.loc["a", "flower"] == 1.0 and s.loc["a", "entropy"] == pytest.approx(0.0)
    assert (s.loc["b", subjects] == 0.25).all() and s.loc["b", "entropy"] == pytest.approx(1.0)
    assert list(s.n) == [4, 4]
    assert list(s.columns) == ["n", "entropy", *subjects]   # unused subjects still get a column
