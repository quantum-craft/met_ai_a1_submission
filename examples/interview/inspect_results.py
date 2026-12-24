"""Ordering and policy labels for Inspect. No Kit or mutable scene state."""
from fabclash.fab import STRUCT

import catalog
import presentation as p

SCOPE_NAMES = {"all": "Whole plant", "equipment_structure": "Equipment x building"}
NO_CANDIDATES_LABEL = "No candidates"
SORTS = ("Filter order", "Largest overlap", "Largest shortfall", "Object IDs")


def confirmed_count(report):
    return sum(r.get("policy_verdict") == "BLOCKED" for r in report["rows"])


def status(report):
    # The policy decision and the completeness of the measurement are separate.
    # A known violation remains blocking even if its exact dimensions need review.
    if confirmed_count(report):
        return "BLOCKED"
    if report["pending_count"] or not report["complete"]:
        return "REVIEW"
    if report["rows"]:
        return "BLOCKED"
    # The broad phase may discard every pair of a valid, well-separated scope.
    return "NO_CANDIDATES" if report.get("possible_pairs") == 0 else "CLEAR"


def empty_reason(report):
    """Explain the missing input from the same scope and roles as the scan."""
    if report["scope"] == "all":
        return "A whole-plant check requires at least two objects."
    if not report["objects"]:
        return "No equipment or building components in this plant."
    if not report["class_counts"].get(STRUCT):
        return "No building components in this plant. Check object roles."
    return "No equipment in this plant. Check object roles."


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
