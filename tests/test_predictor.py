import os
import py_compile
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from predictor_engine import JobFamilyPredictor


class TestITJobFitSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_path = ROOT_DIR / "job_family_classifier_g3a.pkl"
        assert cls.model_path.exists(), f"找不到模型檔案: {cls.model_path}"
        cls.predictor = JobFamilyPredictor(str(cls.model_path))

    def test_python_files_compile(self):
        for fname in ["app.py", "predictor_engine.py", "llm_advisor.py"]:
            fpath = ROOT_DIR / fname
            if fpath.exists():
                py_compile.compile(str(fpath), doraise=True)

    def test_prediction_schema_and_probabilities(self):
        out = self.predictor.predict(["cert_PMP"], ["project management", "python"])
        self.assertIn("top_job_family", out)
        self.assertIn("rankings", out)
        rankings = out["rankings"]
        self.assertEqual(len(rankings), 6, "應輸出 6 大 IT 職務家族機率")

        probs = [float(r["probability"]) for r in rankings]
        self.assertAlmostEqual(sum(probs), 1.0, places=3, msg="6 類機率總和應為 1.0")
        self.assertEqual(probs, sorted(probs, reverse=True), "rankings 應依機率由高到低排序")
        self.assertEqual(out["top_job_family"], rankings[0]["job_family"])

    def test_unknown_inputs_do_not_crash(self):
        out = self.predictor.predict(["cert_NON_EXISTENT"], ["unknown_skill_xyz"])
        self.assertIn("top_job_family", out)
        self.assertEqual(len(out["rankings"]), 6)


if __name__ == "__main__":
    unittest.main()
