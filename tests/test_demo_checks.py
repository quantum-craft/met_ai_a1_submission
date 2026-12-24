"""Guard the two checks used immediately before an interview."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "docs"), str(ROOT / "examples" / "interview")]
import check_gui
import check_refs


def test_guide_checks_definitions_and_anchors(tmp_path):
    (tmp_path / "example.py").write_text(
        "class Demo:\n    def commit(self): pass\n# commit()\ndef precommit(): pass\n", encoding="utf-8")
    doc = tmp_path / "guide.md"
    good = "[Demo.commit](example.py#L2)"
    doc.write_text(good, encoding="utf-8")
    assert check_refs.check(str(doc)) == (1, [])
    for wrong in ("L0", "L1", "L3", "L4", "L5", "LX", "L-1", "2"):
        doc.write_text(good.replace("L2", wrong), encoding="utf-8")
        assert check_refs.check(str(doc))[1], wrong
    for wrong in ("Other.commit", "Demo.precommit"):
        doc.write_text(good.replace("Demo.commit", wrong), encoding="utf-8")
        assert check_refs.check(str(doc))[1]


def test_kit_zero_exit_does_not_override_failed_check(tmp_path):
    log = tmp_path / "run.log"
    ok = "[app] PLANT CHECKS OK\n[app] REPAIR CHECKS OK\n[app] MOVE CHECKS OK\n[app] WORKSPACE CHECKS OK\n[app] LAYOUT CHECKS OK\n[app] SELFTEST STEPS OK\n"
    log.write_text(ok.replace("[app] LAYOUT CHECKS OK\n", ""))
    with pytest.raises(ValueError):
        check_gui.validate(tmp_path, 0)
    for bad in ("", "[app] SELFTEST STEPS OK\n", ok * 2, ok + "[app] SELFTEST FAILED", "Traceback (most recent call last):\n" + ok,
                "VkResult: ERROR_OUT_OF_DEVICE_MEMORY\n" + ok, "Out of GPU memory\n" + ok, "Rendering failed.\n" + ok,
                "NGX CreateFeature failed\n" + ok, "vkAllocateMemory failed\n" + ok,
                "Texture creation failed for the device: 0\n" + ok):
        log.write_text(bad)
        with pytest.raises(ValueError):
            check_gui.validate(tmp_path, 0)
    log.write_text(ok)
    with pytest.raises(ValueError):
        check_gui.validate(tmp_path, 1)
    with pytest.raises(FileNotFoundError):
        check_gui.validate(tmp_path, 0)
    (tmp_path / (check_gui.SHOTS[0] + ".png")).write_bytes(b"broken")
    with pytest.raises(OSError):
        check_gui.validate(tmp_path, 0)
