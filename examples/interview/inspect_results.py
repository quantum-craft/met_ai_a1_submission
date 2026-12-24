"""Ordering and policy labels for Inspect. No Kit or mutable scene state."""
import catalog
import presentation as p

SCOPE_NAMES = {"all": "Whole plant", "equipment_structure": "Equipment x building"}
SORTS = ("Filter order", "Largest overlap", "Largest shortfall", "Object IDs")


def status(report):
    if report["pending_count"] or not report["complete"]:
        return "REVIEW"
    return "BLOCKED" if report["rows"] else "CLEAR"


def volume_bound(row):
    return row.get("volume_upper_m3") is not None


class Results:
    """The applied search, not the draft in a text field, governs every page."""

    def __init__(self, rows, model, category="All", query="", order=0):
        self.category, self.query, self.order = category, query, order
        candidates = ([i for i, r in enumerate(rows) if volume_bound(r)] if category == "Bounds"
                      else p.visible_rows(rows, category))
        chosen = catalog.matching_rows(rows, candidates, model, query)
        if order in (1, 2):
            key = "overlap_m3" if order == 1 else "shortfall_m"
            # Missing measurements always sort after known ones. In particular
            # a volume bound never competes with measured volumes.
            chosen = sorted(chosen, key=lambda i: (rows[i].get(key) is None, -(rows[i].get(key) or 0)))
        elif order == 3:
            chosen = sorted(chosen, key=lambda i: (rows[i]["a"], rows[i]["b"]))
        self.indices = tuple(chosen)
        self.positions = {p.row_key(rows[k]): pos for pos, k in enumerate(chosen)}

    def position(self, row):
        return self.positions.get(p.row_key(row)) if row else None

    def at(self, pos):
        if pos is None or not 0 <= pos < len(self.indices):
            return None
        return self.indices[pos], 1 + pos // catalog.RESULTS_PER_PAGE

    def page(self, number):
        return catalog.page(self.indices, number)
