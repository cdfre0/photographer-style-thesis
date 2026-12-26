"""Prompts and JSON schemas for the four LLM conditions and the memorization check.

A prompt is a list of parts: {"type": "text", "text": ...}, {"type": "image", "path": ...}
or {"type": "cache"} (marks the end of the reusable prefix, e.g. the reference gallery).
Providers turn parts into their own message format.
"""
from __future__ import annotations

SYSTEM = (
    "You are an expert in photography, photo history and visual style. You analyse photographs "
    "the way a curator does: light, tonality, composition, framing, distance to the subject, "
    "timing, subject matter and mood. Answer only with the requested JSON."
)


def choice_schema(options: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "reasons": {"type": "string"},
            "choice": {"type": "string", "enum": options},
            "confidence": {"type": "number"},
        },
        "required": ["reasons", "choice", "confidence"],
        "additionalProperties": False,
    }


OPEN_SCHEMA = {
    "type": "object",
    "properties": {
        "reasons": {"type": "string"},
        "photographer": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["reasons", "photographer", "confidence"],
    "additionalProperties": False,
}

MEMO_SCHEMA = {
    "type": "object",
    "properties": {
        "recognized": {"type": "boolean"},
        "title": {"type": "string"},
        "photographer": {"type": "string"},
        "location": {"type": "string"},
        "year": {"type": "string"},
    },
    "required": ["recognized", "title", "photographer", "location", "year"],
    "additionalProperties": False,
}


def describe_schema(letters: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "descriptions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string", "enum": letters},
                        "description": {"type": "string"},
                    },
                    "required": ["label", "description"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["descriptions"],
        "additionalProperties": False,
    }


CONFIDENCE = "Give `confidence` as a probability between 0 and 1 that your choice is correct."


def gallery(refs: dict[str, list]) -> list[dict]:
    """Reference images grouped under anonymous labels: {"A": [path, ...], ...}."""
    parts = [{"type": "text", "text": (
        f"Below are example photographs by {len(refs)} different photographers, labelled "
        f"{', '.join(refs)}. Each photographer has a distinct personal style.")}]
    for letter, paths in refs.items():
        parts.append({"type": "text", "text": f"Photographer {letter}:"})
        parts += [{"type": "image", "path": p} for p in paths]
    parts.append({"type": "cache"})
    return parts


def few_shot(refs: dict[str, list], test_path) -> list[dict]:
    return gallery(refs) + [
        {"type": "text", "text": "Test photograph:"},
        {"type": "image", "path": test_path},
        {"type": "text", "text": (
            "Which photographer took the test photograph? Judge by style, not by whether you "
            "recognise the picture. First write brief `reasons`, then `choice` (one label). "
            + CONFIDENCE)},
    ]


def describe(refs: dict[str, list]) -> list[dict]:
    return gallery(refs) + [{"type": "text", "text": (
        "For each photographer, write a style description of 80-150 words that would let "
        "someone recognise a new photograph by them: light and tonality, composition and "
        "framing, distance and relation to the subject, typical subjects, mood. Describe "
        "what distinguishes each photographer from the others shown. Refer to each "
        "photographer only by their letter: do not name or guess who they are, because the "
        "descriptions must work from visual style alone.")}]


def from_descriptions(descriptions: dict[str, str], test_path) -> list[dict]:
    text = "\n\n".join(f"Photographer {k}: {v}" for k, v in descriptions.items())
    return [
        {"type": "text", "text": f"Style descriptions of {len(descriptions)} photographers:\n\n{text}"},
        {"type": "cache"},
        {"type": "text", "text": "Test photograph:"},
        {"type": "image", "path": test_path},
        {"type": "text", "text": (
            "Using only the descriptions, which photographer most likely took the test "
            "photograph? First write brief `reasons`, then `choice` (one label). " + CONFIDENCE)},
    ]


def closed_zero(names: list[str], test_path) -> list[dict]:
    return [
        {"type": "image", "path": test_path},
        {"type": "text", "text": (
            "Which of these photographers took this photograph?\n- " + "\n- ".join(names)
            + "\nFirst write brief `reasons`, then `choice` (one name, exactly as listed). "
            + CONFIDENCE)},
    ]


def open_zero(test_path) -> list[dict]:
    return [
        {"type": "image", "path": test_path},
        {"type": "text", "text": (
            "Who took this photograph? Give your best guess of the photographer's full name "
            "even if unsure. First write brief `reasons`, then `photographer`. " + CONFIDENCE)},
    ]


def memorization(test_path) -> list[dict]:
    return [
        {"type": "image", "path": test_path},
        {"type": "text", "text": (
            "Do you recognise this specific photograph (not just its style or era)? Set "
            "`recognized` true only if you know this exact picture; then give its title, "
            "photographer, location and year. Otherwise set it false and leave the other fields "
            "empty.")},
    ]
