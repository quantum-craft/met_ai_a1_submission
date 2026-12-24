"""Search display names or exact local IDs, never use a row number as identity."""
from dataclasses import dataclass

from fabclash.fab import CLASS_NAMES

RESULTS_PER_PAGE = 20
OBJECTS_PER_PAGE = 5


@dataclass(frozen=True)
class Page:
    items: tuple
    number: int
    pages: int
    count: int


def page(items, number, size=RESULTS_PER_PAGE):
    count = len(items)
    pages = max(1, (count + size - 1) // size)
    number = min(pages, max(1, number))
    start = (number - 1) * size
    return Page(tuple(items[start:start + size]), number, pages, count)


def matching(model, text):
    """Plain text is a substring of the source ID or role. #42 always means local ID 42."""
    key = text.strip().casefold()
    if key.startswith("#") and key[1:].isascii() and key[1:].isdigit():
        return [int(key[1:])] if len(key) < 15 and int(key[1:]) < len(model) else []
    if not key:
        return range(len(model))
    return [i for i, name in enumerate(model.tag)
            if key in name.casefold() or key in CLASS_NAMES[model.cls[i]]]


def matching_rows(rows, indices, model, text):
    if not text.strip():
        return indices
    ids = set(matching(model, text))
    return [k for k in indices if rows[k]["a"] in ids or rows[k]["b"] in ids]
