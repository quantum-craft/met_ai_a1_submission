"""Run the GUI in a child process: Kit shutdown can mask a Python exception."""
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image

SHOTS = """
01_clean_outside 02_clean_level4 03_injected_list 04_violation_0 04_violation_11
04_violation_7 05_cuda 06_move_1000_blocked 07_move_1000_above 08_move_180
08_move_190 08_move_215 09_commit_50 10_replay_stale 11_rule_40mm 12_instrument
13_review 14_drag_600 15_drag_100 16_drag_under_slab 17_drag_view_150
18_drag_view_230 19_drag_view_instrument 19_drag_view_review
20_stairs 21_overlap_only 22_alternative 23_gap 24_column_short
25_column_clear 26_drag_detail 27_column_equal 28_riser
30_xyz_handles 31_xy_drag 32_world_xyz 33_z_review 34_pipe_xyz 39_layout
40_edit_pair 41_cart 42_restore 43_repaired
44_workshop 45_measured 46_thousand 47_shortfall 48_crossing 49_target
""".split()


def validate(out: Path, code: int) -> None:
    log = (out / "run.log").read_text(encoding="utf-8", errors="replace")
    failures = ("FAILED", "Traceback (", "ERROR_OUT_OF_DEVICE_MEMORY", "Out of GPU memory", "Rendering failed.",
                "NGX CreateFeature failed", "vkAllocateMemory failed", "Texture creation failed for the device")
    done = ("[app] PLANT CHECKS OK", "[app] REPAIR CHECKS OK", "[app] MOVE CHECKS OK", "[app] WORKSPACE CHECKS OK", "[app] LAYOUT CHECKS OK",
            "[app] SELFTEST STEPS OK")
    if code or any(log.splitlines().count(m) != 1 for m in done) or any(m in log for m in failures):
        raise ValueError(f"Kit exit {code}. Check {out / 'run.log'}")
    for name in SHOTS:
        for suffix in (".png", "_viewport.png"):
            with Image.open(out / (name + suffix)) as image:
                image.load()  # verify compressed image data, not just the header


def run_checked(directory: str, scenario: str, render_scale: float = 1.0) -> int:
    out = Path(directory).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        out = Path(tempfile.mkdtemp(prefix="run-", dir=out))
    print(f"[app] selftest output: {out}", flush=True)
    app = Path(__file__).with_name("app.py").resolve()
    # Keep any Kit-generated files away from the project directory.
    command = [sys.executable, "-B", str(app), "--plant", str(app.parents[1]/"plants"/"workshop.json"),
               "--render-scale", str(render_scale),
               "--kit-child", "--selftest", str(out)]
    with (out / "run.log").open("wb") as log:
        result = subprocess.run(command, cwd=out, stdout=log, stderr=subprocess.STDOUT)
    try:
        validate(out, result.returncode)
    except (ValueError, OSError) as exc:
        print(f"[app] SELFTEST FAILED: {exc}", file=sys.stderr)
        return 1
    for line in (out / "run.log").read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("[app]") and "SELFTEST STEPS" not in line:
            print(line)
    print("[app] SELFTEST OK")
    return 0
