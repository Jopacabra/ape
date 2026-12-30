"""analysis/run_analysis.py: where the output of a run goes, what happens if an analysis fails, and that the scripts use the directories they are given.
Needs no configuration. The scripts are replaced by stand-ins here: they are not run on events."""
import contextlib
import importlib.util
import io
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("run_analysis", ROOT / "analysis" / "run_analysis.py")
run_analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_analysis)

STAGE1 = """
import json, os, sys
out = os.environ["APE_FEATURE_DIR"]
json.dump({"files": 100, "failed": FAILED}, open(os.path.join(out, "stats_m.json"), "w"))
json.dump([sys.argv[1], os.environ["APE_HEPMC_DIR"]], open(os.path.join(out, "features.json"), "w"))
"""
STAGE2 = """
import os
features = open(os.path.join(os.environ["APE_FEATURE_DIR"], "features.json")).read()
open(os.path.join(os.environ["APE_PLOT_DIR"], "plot.png"), "w").write(os.environ["APE_LABEL"] + os.environ["APE_INCLUDE_SOFT"])
"""


class TestRun(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp = Path(directory.name).resolve()
        self.run_dir = self.tmp / "my_run"
        for case in ("m", "v", "s"):
            (self.run_dir / "hepmc" / case).mkdir(parents=True)
            (self.run_dir / "hepmc" / case / "1.dat.gz").touch()
        scripts = self.tmp / "checkout" / "analysis"
        scripts.mkdir(parents=True)
        for prefix in run_analysis.ANALYSES.values():
            (scripts / f"{prefix}_stage1.py").write_text(STAGE1.replace("FAILED", "0"))
            (scripts / f"{prefix}_stage2.py").write_text(STAGE2)
        self.scripts = scripts
        patch = mock.patch.object(run_analysis, "HERE", scripts)
        patch.start()
        self.addCleanup(patch.stop)

    def main(self, *args):
        """(exit status, analysis.json, printed text)"""
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            status = run_analysis.main([*map(str, args), "--workers", "2"])
        return status, json.loads(next(self.run_dir.glob("analysis*/analysis.json")).read_text()), text.getvalue()

    def test_all_analyses_next_to_the_events(self):
        status, record, _ = self.main(self.run_dir / "hepmc")
        self.assertEqual(status, 0)
        self.assertEqual({name: r["status"] for name, r in record["analyses"].items()}, dict.fromkeys(run_analysis.ANALYSES, "ok"))
        for name in run_analysis.ANALYSES:
            out = self.run_dir / "analysis"
            self.assertEqual(json.loads((out / "features" / name / "features.json").read_text()), ["2", str(self.run_dir / "hepmc")])
            self.assertIn("my_run", (out / "plots" / name / "plot.png").read_text())

    def test_run_directory_and_control(self):
        self.assertEqual(run_analysis.find_hepmc_dir(self.run_dir), self.run_dir / "hepmc")
        self.assertEqual(run_analysis.default_out_dir(self.run_dir / "hepmc_keep"), self.run_dir / "analysis_keep")
        self.assertEqual(run_analysis.default_label(self.run_dir / "hepmc_keep"), "my_run (keep)")
        with self.assertRaises(SystemExit):
            run_analysis.find_hepmc_dir(self.tmp)

    def test_a_failure_does_not_stop_the_others(self):
        (self.scripts / "RAA_stage2.py").write_text("raise ValueError('broken')")
        (self.scripts / "RAA_jet_stage1.py").write_text(STAGE1.replace("FAILED", "50"))
        status, record, text = self.main(self.run_dir / "hepmc")
        self.assertEqual(status, 1)
        self.assertIn("ValueError: broken", text)
        states = {name: r["status"] for name, r in record["analyses"].items()}
        self.assertEqual(states.pop("hadron_raa"), "stage 2 failed")
        self.assertIn("50.0%", states.pop("jet_raa"))
        self.assertEqual(set(states.values()), {"ok"})

    def test_plots_only_keeps_the_features(self):
        self.main(self.run_dir / "hepmc")
        for script in self.scripts.glob("*_stage1.py"):
            script.write_text("raise ValueError")
        self.assertEqual(self.main(self.run_dir / "hepmc", "--plots-only")[0], 0)

    def test_soft_particles_need_the_cross_section(self):
        plot = self.run_dir / "analysis" / "plots" / "hadron_raa" / "plot.png"
        _, record, _ = self.main(self.run_dir / "hepmc", "--only", "hadron_raa")
        self.assertTrue(plot.read_text().endswith("0"))
        self.assertEqual(len(record["notes"]), 1)
        (self.run_dir / "cross_section.json").write_text("{}")
        _, record, _ = self.main(self.run_dir / "hepmc", "--only", "hadron_raa")
        self.assertTrue(plot.read_text().endswith("1"))
        self.assertEqual(record["notes"], [])

    def test_no_soft_events(self):
        (self.run_dir / "hepmc" / "s" / "1.dat.gz").unlink()
        status, record, _ = self.main(self.run_dir / "hepmc")
        self.assertEqual(status, 1)
        self.assertEqual({name for name, r in record["analyses"].items() if r["status"] != "ok"}, set(run_analysis.NEED_SOFT))


class TestScripts(unittest.TestCase):
    def test_scripts_use_the_directories(self):
        for prefix in run_analysis.ANALYSES.values():
            stage1, stage2 = ((ROOT / "analysis" / f"{prefix}_stage{k}.py").read_text() for k in (1, 2))
            with self.subTest(script=prefix):
                for name in ("APE_HEPMC_DIR", "APE_FEATURE_DIR"):
                    self.assertIn(f'os.environ.get("{name}"', stage1)
                for name in ("APE_FEATURE_DIR", "APE_PLOT_DIR", "APE_LABEL"):
                    self.assertIn(f'os.environ.get("{name}"', stage2)
                for target in re.findall(r"savefig\((.*)", stage2):
                    # Joined to plot_dir at the call or, as a name, where it is defined
                    name = target.split(",")[0]
                    joined = "plot_dir" in target or re.search(rf"^{re.escape(name)} = os\.path\.join\((plot_dir|os\.environ\.get\(\"APE_PLOT_DIR\")", stage2, re.M)
                    self.assertTrue(joined, target)


if __name__ == "__main__":
    unittest.main()
