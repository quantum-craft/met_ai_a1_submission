"""Run Kit in separate processes. A zero exit alone does not prove a completed capture."""
from pathlib import Path
import argparse
import subprocess
import tempfile

from PIL import Image


# Physical pixels and Kit's logical-to-physical scale. Never change Windows settings.
CASES = ((1360, 980, 1.), (1600, 900, 1.25), (1920, 1080, 1.5),
         (1916, 1996, 1.5), (1280, 720, 1.5))


def verify(out, size):
    log = (out / "kit.log").read_text(encoding="utf-8", errors="replace")
    if (log.splitlines().count("[app] PANEL CHECKS OK") != 1 or
            any(x in log for x in ("[Error]", "Traceback (", "[app] FAILED"))):
        raise RuntimeError(f"Check {out / 'kit.log'}")
    names = ["inspect", "edit", "finder", "contact", "contact_bottom"]
    names.extend(f"column{um}" for um in (24999, 25000, 25001))
    names.extend(f"{state}{width}{suffix}" for state in ("overlap", "gap")
                 for width in (380, 460, 560) for suffix in ("", "_bottom"))
    for name in names:
        with Image.open(out / "shots" / (name + ".png")) as image:
            image.load()
            if image.size != size or image.convert("L").getextrema()[1] < 150:
                raise ValueError(f"Missing or invalid frame {out.name}/{name}")
    return len(names)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--kit", type=Path, default=Path("C:/isaacsim/python.bat"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="panels-", dir=args.output.resolve()))
    print(root, flush=True)
    entry = Path(__file__).resolve().with_name("app.py")
    failures = []
    for w, h, dpi in CASES:
        out = root / f"{w}x{h}-{round(100*dpi)}"
        out.mkdir()
        with (out / "kit.log").open("wb") as log:
            code = subprocess.call([str(args.kit.resolve()), "-B", str(entry), "--render-scale", "0.5",
                                    "--check-panel", str(out / "shots"), "--test-size", str(w), str(h),
                                    "--test-dpi", str(dpi)], stdout=log, stderr=subprocess.STDOUT, cwd=out)
        try:
            if code:
                raise RuntimeError(f"Kit exit {code}")
            print(out.name, verify(out, (w, h)), "frames OK", flush=True)
        except (OSError, RuntimeError, ValueError) as exc:
            print(out.name, exc, flush=True)
            failures.append(out.name)
    if failures:
        raise SystemExit(f"Failed cases {failures}")


if __name__ == "__main__":
    main()
