"""Exercise ML queries against real datasets and isolated local runs."""

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ml_api as api


class MLApiTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=api.OUTPUT)
        self.addCleanup(temporary.cleanup)
        runs = patch.object(api, "RUNS", Path(temporary.name))
        runs.start()
        self.addCleanup(runs.stop)

    def test_original_pr2_and_archived_wsg_datasets(self):
        for name, pairing in [("pr2", "PR2/cube_small"), ("wsg", "WSG-50/grasp_cylinder")]:
            info = api.get_dataset_details(f"integration_v1/{name}/balanced")
            self.assertEqual(info["pairing"], pairing)
            self.assertEqual(info["class_counts"], {"0": 120, "1": 120})
            self.assertEqual(info["selected_rows"], 240)
            self.assertEqual(info["feature_columns"], api.FEATURE_COLUMNS)
            json.dumps(info)

    def test_model_options_follow_pairing(self):
        self.assertEqual(api.list_models(), api.list_models("PR2/cube_small"))
        self.assertEqual([m["model_id"] for m in api.list_models("LEAP/grasp_cylinder")],
                         ["decision_tree", "random_forest", "svm"])
        with self.assertRaisesRegex(ValueError, "Unsupported pairing"):
            api.list_models("LEAP/cube_small")
        with self.assertRaisesRegex(ValueError, "unavailable"):
            api.train_model("integration_v1/pr2/balanced", "svm")
        with self.assertRaisesRegex(ValueError, "unavailable"):
            api.train_model("leap_cylinder_v1/balanced", "logistic_regression")

    def test_pilot_is_too_small_for_current_leap_protocol(self):
        with self.assertRaisesRegex(ValueError, "Need 1000 per class"):
            api.prepare_training_data("leap_cylinder_v1/batch_2001")
        with self.assertRaisesRegex(ValueError, "1,000 samples per class"):
            api.train_model("leap_cylinder_v1/balanced", "decision_tree")

    def test_leap_svm_training_and_independent_test(self):
        with contextlib.redirect_stdout(io.StringIO()):
            data = api.prepare_training_data("integration_v2/leap")
        self.assertEqual(data["pairing"], "LEAP/grasp_cylinder")
        self.assertEqual(data["class_counts"], {"0": 1000, "1": 1000})
        dataset_id = data["dataset_id"]
        self.assertEqual(api.get_dataset_details(dataset_id)["selected_rows"], 2000)
        trained = api.train_model(dataset_id, "svm")
        self.assertEqual((trained["training_rows"], trained["validation_rows"]), (1600, 400))
        run_id = trained["model_run_id"]
        details = api.get_model_details(run_id)
        self.assertEqual(details["classifier_params"]["kernel"], "rbf")
        with contextlib.redirect_stdout(io.StringIO()):
            result = api.test_model(run_id, 10)
        self.assertEqual(len(result["trials"]), 10)
        self.assertEqual(api.get_test_history(run_id)[0]["accuracy"], result["accuracy"])

    def test_leap_batch_rejects_unrelated_hand_assets(self):
        source = api.OUTPUT / "leap_cylinder_v1/batch_2001"
        batch = api.RUNS / "wrong_hand"
        batch.mkdir()
        for name in ("attempts.csv", "grasps.csv"):
            shutil.copyfile(source / name, batch / name)
        config = json.loads((source / "config.json").read_text())
        config["gripper"] = "another_hand/robot.urdf"
        (batch / "config.json").write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "LEAP hand URDF"):
            api.prepare_training_data(batch.relative_to(api.OUTPUT).as_posix())

    def test_invalid_ids_and_missing_run(self):
        for value in (None, "", "../outside"):
            with self.assertRaises(ValueError):
                api.get_dataset_details(value)
            with self.assertRaises(ValueError):
                api.get_model_details(value)
        with self.assertRaises(FileNotFoundError):
            api.get_test_history("0" * 32)

    def test_training_details_and_legacy_manifest(self):
        for option in api.list_models():
            training = api.train_model("integration_v1/wsg/balanced", option["model_id"])
            run_id = training["model_run_id"]
            with patch.object(api.joblib, "load", side_effect=AssertionError):
                details = api.get_model_details(run_id)
            for key, value in training.items():
                self.assertEqual(details[key], value)
            self.assertTrue(details["classifier_params"])
            self.assertTrue(details["trained_at"])
            json.dumps(details)
            path = api.RUNS / run_id / "search_manifest.json"
            saved = json.loads(path.read_text())
            del saved["classifier_params"], saved["trained_at"]
            path.write_text(json.dumps(saved))
            legacy = api.get_model_details(run_id)
            self.assertIsNone(legacy["classifier_params"])
            self.assertIsNone(legacy["trained_at"])

    def test_short_batch_leaves_no_prepared_dataset(self):
        from pr2_gripper import PR2Hand

        source = api.RUNS / "short"
        with contextlib.redirect_stdout(io.StringIO()):
            PR2Hand(gui=False, seed=42).run_demo(n_samples=3, output_dir=source)
        with self.assertRaisesRegex(ValueError, "Need 120 per class"):
            api.prepare_training_data(source.relative_to(api.OUTPUT).as_posix())
        self.assertEqual(list((api.RUNS / "datasets").iterdir()), [])
        self.assertTrue((source / "grasps.csv").is_file())

    def test_invalid_choices(self):
        with self.assertRaisesRegex(ValueError, "Unknown model"):
            api.train_model("integration_v1/pr2/balanced", "unknown")
        for count in (9, 10.5, True):
            with self.assertRaisesRegex(ValueError, "at least ten"):
                api.test_model("0" * 32, count)

    def test_previous_run_after_switching_pair_and_model(self):
        saved = []
        for name, model in [("pr2", "decision_tree"), ("wsg", "logistic_regression")]:
            prepared = api.prepare_training_data(f"integration_v1/{name}")
            dataset_id = prepared["dataset_id"]
            dataset = api.get_dataset_details(dataset_id)
            self.assertEqual(dataset["class_counts"], {"0": 120, "1": 120})
            trained = api.train_model(dataset_id, model)
            saved.append(trained["model_run_id"])

        for name, run_id in zip(("PR2/cube_small", "WSG-50/grasp_cylinder"), saved):
            details = api.get_model_details(run_id)
            self.assertEqual(details["pairing"], name)
            self.assertEqual(api.get_test_history(run_id), [])
            with contextlib.redirect_stdout(io.StringIO()):
                result = api.test_model(run_id, 10)
            self.assertEqual(len(result["trials"]), 10)
            history = api.get_test_history(run_id)
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0]["model_run_id"], run_id)
            self.assertEqual(history[0]["output"], result["output"])

    def test_history_matches_test_and_rejects_wrong_model(self):
        first = api.train_model("integration_v1/pr2/balanced", "decision_tree")
        second = api.train_model("integration_v1/pr2/balanced", "decision_tree")
        run_id = first["model_run_id"]
        self.assertEqual(api.get_test_history(run_id), [])
        with contextlib.redirect_stdout(io.StringIO()):
            result = api.test_model(run_id, 10)
        other = second["model_run_id"]
        self.assertEqual(api.get_test_history(other), [])
        history = api.get_test_history(run_id)
        self.assertEqual(len(history), 1)
        row = history[0]
        for key in ("seed", "accuracy", "model_run_id", "output"):
            self.assertEqual(row[key], result[key])
        self.assertEqual(row["n_trials"], 10)
        self.assertEqual(row["physical_grasp_success_rate"],
                         sum(t["actual_success"] for t in result["trials"]) / 10)
        json.dumps(history)
        tests = api.RUNS / run_id / "tests"
        tests.rename(api.RUNS / other / "tests")
        with self.assertRaisesRegex(ValueError, "Inconsistent test records"):
            api.get_test_history(other)
