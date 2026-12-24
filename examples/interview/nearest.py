"""Incremental, per-object nearest clearance queries on an immutable snapshot.

Advance the iterator until the current frame's budget runs out. Discard the job
on a scene change and check snapshot.is_current(editor) before opening a row.
Only whole A groups are published. Rows can be handed to inspection.selected.
"""
from bisect import bisect_left
from heapq import heappush, heapreplace
import math
from operator import index

import numpy as np

from fabclash import measure_interference
from fabclash.measure import _id, _number


_BLOCK = 512


def _scale(scene, i):
    # Large local coordinates can cancel the translation in a world box.
    return scene.mesh(scene.mesh_of(i)).max_abs + np.abs(scene.transform(i)[:3, 3]).max()


def _bounds(row, margin):
    """Score interval. Interpenetration has no signed clearance or defined margin."""
    if row["geometry"] in ("contained", "overlap"):
        # Keep positive intersections first even if another pair is far below
        # its own clearance requirement. Never invent a penetration depth.
        row["distance_m"] = 0.
        return (-math.inf, -math.inf) if margin else (0., 0.)
    row["distance_m"] = row["surface_gap_m"]
    lo, hi = row["lower_m"], row["upper_m"]
    if margin:
        req = row["required_m"]
        return math.nextafter(lo - req, -math.inf), math.nextafter(hi - req, math.inf)
    return lo, hi


class Nearest:
    """Find the first k neighbours of each A, including ties, optionally in a radius.

    The closed radius is always geometric, in metres. With k=None return all
    neighbours in that radius. For order='margin' exempt pairs are shown as
    separate distance-only results with no rank. They never consume a margin slot.
    'complete' means a completed search with ranked candidates and no unresolved
    competitors. 'unranked' maps each A without a rank to the reason. It
    includes unresolved and rule-exempt sources even if their pairs are listed.
    It does not say whether the returned verdicts are CLEAR. An optional max_rows
    budget aborts the query with an explicit error instead of truncating ties.
    """
    def __init__(self, snapshot, a_ids, b_ids, *, k=1, radius_m=None, order="distance",
                 tol_m=1e-9, max_rows=None):
        if order not in ("distance", "margin"):
            raise ValueError("order must be distance or margin")
        if k is None:
            if radius_m is None:
                raise ValueError("returning all pairs requires a search radius")
        elif isinstance(k, (bool, np.bool_)) or index(k) < 1:
            raise ValueError("k must be a positive integer")
        if max_rows is not None and (isinstance(max_rows, (bool, np.bool_)) or index(max_rows) < 1):
            raise ValueError("max_rows must be a positive integer")
        self.max_rows = None if max_rows is None else index(max_rows)
        self.k = None if k is None else index(k)
        self.order = order
        self.radius_m = None if radius_m is None else _number(radius_m, "radius_m")
        self.tol_m = _number(tol_m, "tol_m", positive=True)
        self.snapshot = snapshot
        self._scene = snapshot._scene
        self.a_ids = tuple(sorted({_id(self._scene, i) for i in a_ids}))
        self.b_ids = tuple(sorted({_id(self._scene, i) for i in b_ids}))
        self.total = len(self.a_ids)
        self.done = self.queries = self.pending = 0
        self.unranked = {}
        self.rows = []
        self.status = "RUNNING" if self.total and self.b_ids else "EMPTY"
        self._steps = self._run()

    @property
    def missing(self):
        return len(self.unranked)

    @property
    def finished(self):
        return self.status != "RUNNING"

    @property
    def complete(self):
        return self.status == "COMPLETE"

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._steps)

    def _check_size(self, count):
        if self.max_rows is not None and len(self.rows) + count > self.max_rows:
            self.rows.clear()
            self.unranked.clear()
            self.done = self.pending = 0
            self.status = "LIMIT"
            raise ValueError(f"More than {self.max_rows:,} results. Narrow A/B, K or the radius.")

    def _run(self):
        if self.finished:
            return
        s = self._scene
        ids = np.asarray(self.b_ids, dtype=np.int64)
        lo, hi = np.empty((2, len(ids), 3))
        scale = np.empty(len(ids))
        for start in range(0, len(ids), _BLOCK):
            for j, i in enumerate(self.b_ids[start:start + _BLOCK], start):
                lo[j], hi[j] = s.world_box(i)
                scale[j] = _scale(s, i)
            yield

        # Only one row of the A x B product is resident, plus reported results.
        for a in self.a_ids:
            al, ah = s.world_box(a)
            gap = np.maximum(0., np.maximum(al - hi, lo - ah))
            guard = np.maximum(1e-9, 128 * np.finfo(float).eps * np.maximum(scale, _scale(s, a)))
            lower = np.maximum(0., np.linalg.norm(gap, axis=1) - guard)
            keep = ids != a
            if self.radius_m is not None:
                keep &= lower <= self.radius_m
            js = np.flatnonzero(keep)
            if self.order == "margin":
                # Pair overrides, groups, model tolerances and zone rules all
                # affect the answer. A class-level default is not a safe bound.
                required = np.empty(len(js))
                for start in range(0, len(js), _BLOCK):
                    for pos, j in enumerate(js[start:start + _BLOCK], start):
                        rule = s.rule_for(a, self.b_ids[j])
                        required[pos] = rule[0] if rule is not None else np.nan
                    yield
                applicable = ~np.isnan(required)
                ranked = js[applicable]
                # Box overlap might be containment. Test all such candidates
                # before applying a finite margin threshold.
                score = lower[ranked]
                score = np.where(score == 0., -np.inf, np.nextafter(score - required[applicable], -np.inf))
                rows = yield from self._search(a, ranked, score)
                exempt = js[~applicable]
                rows.extend((yield from self._search(a, exempt, lower[exempt], exempt=True)))
            else:
                rows = yield from self._search(a, js, lower[js])
            self._check_size(len(rows))
            self.rows.extend(rows)
            pending = sum(r["candidate"] == "review" for r in rows)
            self.pending += pending
            if not any(r["candidate"] == "ranked" for r in rows):
                # An uncertain candidate takes priority over any exempt ones.
                if pending:
                    reason = "review"
                elif rows:
                    reason = "no_rule"
                elif self.b_ids == (a,):
                    reason = "self_only"
                else:
                    reason = "outside_radius"
                self.unranked[a] = reason
            self.done += 1
            yield
        self.status = ("REVIEW" if self.pending else
                       "NO_CANDIDATES" if self.missing == self.total else "COMPLETE")

    def _search(self, a, indices, lower, *, exempt=False):
        margin = self.order == "margin" and not exempt
        rows, upper = [], []
        # Negated max heap holds the k tightest verified upper bounds. Keep
        # equality and all potential ties. A REVIEW never tightens the limit.
        best, cutoff = [], math.inf
        for pos in np.argsort(lower, kind="stable"):
            if lower[pos] > cutoff:
                break
            b = self.b_ids[indices[pos]]
            row = measure_interference(self.snapshot, a, b, abs_tol_m=self.tol_m)
            self.queries += 1
            row.update(rank=None, distance_m=None, candidate="review", radius_boundary=False)
            lo = lower[pos]
            if row["complete"]:
                lo, hi = _bounds(row, margin)
                if self.radius_m is not None and row["geometry"] not in ("contained", "overlap"):
                    if row["lower_m"] > self.radius_m:
                        yield
                        continue
                    row["radius_boundary"] = row["upper_m"] > self.radius_m
                if not row["radius_boundary"]:
                    row["candidate"] = "no_rule" if exempt else "ranked"
                    limit = math.nextafter(hi + self.tol_m, math.inf) if math.isfinite(hi) else hi
                    upper.append(limit)
                    if self.k is not None:
                        if len(best) < self.k:
                            heappush(best, -limit)
                        elif limit < -best[0]:
                            heapreplace(best, -limit)
                        if len(best) == self.k:
                            cutoff = -best[0]
            rows.append((lo, row))
            # All radius matches survive. In a nearest search a future, better
            # bound may still eliminate early candidates, but never the first
            # min(k, number of verified matches) result slots.
            self._check_size(len(rows) if self.k is None else len(best))
            yield

        # A lower bound wins a new rank only when a preceding upper bound
        # strictly beats it, even after allowing the requested tolerance.
        upper.sort()
        result = []
        for lo, row in sorted(rows, key=lambda x: (x[0], not x[1]["overlap_m3"], x[1]["b"])):
            if lo > cutoff:
                break
            if row["candidate"] == "ranked":
                row["rank"] = 1 + bisect_left(upper, lo)
            result.append(row)
        return result
