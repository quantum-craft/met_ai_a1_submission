"""Run the offline evidence reader with third-party packages disabled."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
COMMAND = [sys.executable, "-I", "-S", ROOT / "examples" / "check_evidence.py"]


class TestEvidence(unittest.TestCase):
    def test_bundled_data(self):
        run = subprocess.run(COMMAND, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        for part in ("No collision engine is run", "k=1000", "BLOCKED/CLEAR/CLEAR", "4950 overlapping"):
            self.assertIn(part, run.stdout)

    def check_rejection(self, name, mutate):
        with tempfile.TemporaryDirectory() as temp:
            for filename in ("layout.json", "precision.json", "dense.json"):
                shutil.copyfile(ROOT / "docs" / "measurements" / filename, Path(temp) / filename)
            path = Path(temp) / name
            data = json.loads(path.read_text(encoding="utf-8"))
            mutate(data)
            path.write_text(json.dumps(data), encoding="utf-8")
            run = subprocess.run([*COMMAND, temp], capture_output=True, text=True)
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertIn(name, run.stderr)

    def test_stale_percentile(self):
        def change(data):
            data["cases"][0]["timings"]["reuse_incremental_total"]["p95"] += 1
        self.check_rejection("layout.json", change)

    def test_wrong_boundary(self):
        def change(data):
            case = next(c for c in data["cases"] if c["reference_um"] == 25000)
            case["phases"]["first"]["verdict"] = "BLOCKED"
        self.check_rejection("precision.json", change)

    def test_missing_pair(self):
        def change(data):
            data["rows"][-1]["violations"] -= 1
        self.check_rejection("dense.json", change)


if __name__ == "__main__":
    unittest.main()
