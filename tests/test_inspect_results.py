"""Check ordering and bounds independently of any one plant's IDs."""
from pathlib import Path
import sys

from fabclash.fab import STRUCT

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/interview"))
from inspect_results import Results, status
import presentation as p


def test_inspect_path_uses_sorted_matches_across_pages_and_rejects_new_revision():
    count = 1001
    class Model:
        tag = ["wall"] + ["Line-A" if i % 5 else "Line-B" for i in range(count)]
        cls = [STRUCT] * (count + 1)

        def __len__(self):
            return len(self.tag)

    model = Model()
    # Names repeat and IDs are not the ordering key.
    rows = [dict(a=0, b=i+1, revision=4, complete=True, shortfall_m=(73*i % count) / 100)
            for i in range(count)]
    path = Results(rows, model, "Short", "LINE-A")
    assert len(path.indices) == 800
    assert all(rows[i]["shortfall_m"] >= rows[j]["shortfall_m"]
               for i, j in zip(path.indices, path.indices[1:]))
    for pos, i in enumerate(path.indices):
        assert path.position(rows[i]) == pos
        assert path.position(dict(rows[i], revision=5)) is None
        assert path.at(pos) == (i, pos//20+1)
        assert path.page(pos//20+1).items[pos%20] == i
    assert path.at(-1) is path.at(800) is None
    assert Results(rows, model, "All", "missing").indices == ()
    assert Results(rows, model, "All", "#904").indices == (903,)
    assert Results(rows, model, "All", "", 2).at(820)[1] == 42


def test_volume_bounds_keep_measured_gap_and_policy_separate():
    r = dict(a=1, b=2, complete=True, verdict="BLOCKED", volume_issue="subresolution_overlap",
             volume_upper_m3=1.47e-15, surface_gap_m=.0002, pa_m=(0., 0., 0.), pb_m=(0., .0002, 0.),
             point_kind="nearest", overlap_m3=None)
    rows = [r, dict(a=2, b=3, overlap_m3=.5)]
    assert Results(rows, None, "Bounds").indices == (0,)
    assert Results(rows, None, "All", order=1).indices == (1, 0)
    card = p.evidence_card(r)
    assert card["status"] == "BLOCKED" and "0.200 mm" in card["metric"]
    assert "resolution" in card["note"] and "1.47e-15" in card["note"]
    report = dict(rows=[r], complete=True, pending_count=0)
    assert status(report) == "BLOCKED"
    assert status(dict(report, rows=[])) == "CLEAR"
    assert status(dict(report, pending_count=1)) == "REVIEW"
    assert status(dict(report, complete=False, rows=[])) == "REVIEW"
