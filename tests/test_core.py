import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import patch
import uuid

import numpy as np
import pandas as pd

from m5_forecasting.data import FULL_M5_LEVEL_NAMES, M5Data, chronological_splits
from m5_forecasting.experiment import consolidate_metrics, fit_model, predict, record_metrics, run_experiments
from m5_forecasting.metrics import m5_wrmsse, summarize
from m5_forecasting.models import build_model
from m5_forecasting.reconcile import bottom_up


class CoreExperimentTests(unittest.TestCase):
    def test_notebook_selects_lambda_by_m5_style_wrmsse(self):
        import torch

        notebook_path = Path(__file__).resolve().parents[1] / "M5_Forecasting_Standalone.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
        namespace = {"__name__": "__main__", "LOOKBACK": 56, "HORIZON": 28}
        exec(cells["standalone-definitions"], namespace)
        data = SimpleNamespace(
            splits={"validation_origin": 0}, lookback=56, horizon=28, embedding_sizes={},
            example=lambda start, variant: (np.zeros((1, 56, 1)), np.zeros((1, 28)), np.zeros((28, 1))),
        )
        def fake_fit(data, variant, weight, *args, **kwargs):
            model = torch.nn.Linear(1, 1)
            with torch.no_grad():
                model.weight.fill_(weight)
            return model, [{"epoch": 1, "train_loss": 1.0, "validation_loss": 1.0}]

        def fake_predict(model, *args):
            value = float(model.weight.detach()[0, 0])
            return np.zeros((1, 28)), np.full((1, 28), value)

        def fake_summary(actual, forecast, data, **kwargs):
            value = float(forecast[0, 0])
            return {"wrmsse_proxy": value, "wrmsse_m5_style": 1.0 - value}

        saved = []
        namespace.update({
            "RUN_M3": True, "DEVICE": "cpu", "STORE_SCOPE": "CA_1", "DATA": data,
            "LAMBDAS": (0.0, 1.0), "EPOCHS": 1, "STEPS_PER_EPOCH": 1, "SEED": 230,
            "CHECKPOINT_DIR": Path("unused"), "SAVE_CHECKPOINTS": True,
            "fit_model": fake_fit, "predict": fake_predict, "summarize": fake_summary,
            "build_model": lambda **kwargs: torch.nn.Linear(1, 1), "display": lambda value: None,
            "record_notebook_result": lambda *args: None, "_checkpoint_data_metadata": lambda data: {},
            "_save_model_checkpoint": lambda model, path, config, metadata: saved.append(metadata),
        })
        exec(cells["standalone-m3"], namespace)
        self.assertEqual(namespace["M3_SELECTED_LAMBDA"], 1.0)
        self.assertEqual(saved[-1]["selected_by"], "validation_wrmsse_m5_style")
        self.assertEqual(saved[0]["validation_wrmsse_proxy"], 0.0)
        self.assertEqual(saved[1]["validation_wrmsse_m5_style"], 0.0)

    def test_m5_wrmsse_matches_competitors_guide_example(self):
        history_a = np.array([0, 0, 5, 0] + [0] * 24 + [5, 0], dtype=float)
        history_b = np.array([0, 0, 6, 0] + [0] * 24 + [6, 0], dtype=float)
        values = np.vstack([
            np.append(history_a, [1, 2]),
            np.append(history_b, [2, 1]),
            np.append(history_a + history_b, [3, 3]),
        ])
        data: Any = SimpleNamespace(
            series_ids=["a", "b", "total"], values=values, prices=np.ones_like(values),
            level_indices={"bottom": np.array([0, 1]), "total": np.array([2])},
            child_map=[(2, np.array([0, 1]))],
        )
        scales = []
        for history in values[:, :30]:
            first = np.flatnonzero(history)[0]
            scales.append(np.sqrt(np.mean(np.diff(history[first:]) ** 2)))
        actual = values[:, 30:32]
        forecast = actual + np.array([0.8, 0.7, 0.77])[:, None] * np.array(scales)[:, None]
        score = m5_wrmsse(actual, forecast, data, 30)
        expected = (0.8 * 10 / 22 + 0.7 * 12 / 22 + 0.77) / 2
        self.assertAlmostEqual(score, expected)
        self.assertAlmostEqual(score, 0.758, places=3)
        notebook_path = Path(__file__).resolve().parents[1] / "M5_Forecasting_Standalone.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        definitions = next("".join(cell["source"]) for cell in notebook["cells"] if cell.get("id") == "standalone-definitions")
        namespace = {"__name__": "__main__", "LOOKBACK": 56, "HORIZON": 28}
        exec(definitions, namespace)
        self.assertAlmostEqual(namespace["m5_wrmsse"](actual, forecast, data, 30), expected)

    def test_m5_wrmsse_uses_first_sale_and_forecast_origin(self):
        first = np.array([0, 0] + [1, 3] * 17, dtype=float)
        second = np.array([0, 2, 0, 4] * 9, dtype=float)
        values = np.vstack([first, second, first + second])
        prices = np.vstack([np.ones(36), np.full(36, 2.0), np.ones(36)])
        data: Any = SimpleNamespace(
            series_ids=["a", "b", "total"], values=values, prices=prices,
            level_indices={"bottom": np.array([0, 1]), "total": np.array([2])},
            child_map=[(2, np.array([0, 1]))],
        )
        for origin in (30, 31):
            actual = values[:, origin:origin + 2].copy()
            forecast = actual + np.array([[1.0], [2.0], [3.0]])
            series_scores = []
            for index in range(3):
                history = values[index, :origin]
                start = np.flatnonzero(history)[0]
                scale = np.mean(np.diff(history[start:]) ** 2)
                series_scores.append(np.sqrt(np.mean((actual[index] - forecast[index]) ** 2) / scale))
            revenue = (values[:2, origin - 28:origin] * prices[:2, origin - 28:origin]).sum(axis=1)
            expected = (np.dot(revenue / revenue.sum(), series_scores[:2]) + series_scores[2]) / 2
            self.assertAlmostEqual(m5_wrmsse(actual, forecast, data, origin), expected)
            changed_values = values.copy()
            changed_values[:, origin:] += 1000
            changed: Any = SimpleNamespace(**{**vars(data), "values": changed_values})
            self.assertAlmostEqual(m5_wrmsse(actual, forecast, changed, origin), expected)

    def test_m5_wrmsse_handles_undefined_inputs_explicitly(self):
        values = np.array([[0, 0] + [1, 3] * 17, [0] * 36], dtype=float)
        data: Any = SimpleNamespace(
            series_ids=["active", "no revenue"], values=values, prices=np.ones_like(values),
            level_indices={"bottom": np.array([0, 1])}, child_map=[],
        )
        actual = values[:, 30:32]
        self.assertTrue(np.isfinite(m5_wrmsse(actual, actual + 1, data, 30)))
        missing_price = data.prices.copy()
        missing_price[0, 3] = np.nan
        data.prices = missing_price
        with self.assertRaisesRegex(ValueError, "positive sales have missing"):
            m5_wrmsse(actual, actual + 1, data, 30)
        data.prices = np.ones_like(values)
        data.values = np.array([[1] * 36, [0] * 36], dtype=float)
        with self.assertRaisesRegex(ValueError, "undefined or zero scale"):
            m5_wrmsse(actual, actual + 1, data, 30)
        data.values = np.zeros_like(values)
        with self.assertRaisesRegex(ValueError, "zero revenue"):
            m5_wrmsse(actual, actual + 1, data, 30)

    def test_notebook_and_python_models_match_at_112_days(self):
        import torch

        notebook_path = Path(__file__).resolve().parents[1] / "M5_Forecasting_Standalone.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        definitions = next("".join(cell["source"]) for cell in notebook["cells"] if cell.get("id") == "standalone-definitions")
        namespace = {"__name__": "__main__", "LOOKBACK": 112, "HORIZON": 28}
        exec(definitions, namespace)
        settings = {"input_features": 3, "embedding_sizes": {}, "use_static": False,
                    "future_features": 0, "horizon": 28, "lookback": 112}
        history = torch.ones((2, 112, 3))
        outputs = []
        for builder in (build_model, namespace["build_model"]):
            torch.manual_seed(230)
            model = builder(**settings)
            model.eval()
            with torch.no_grad():
                outputs.append(model(history))
        self.assertEqual(tuple(outputs[0].shape), (2, 28))
        self.assertTrue(torch.equal(outputs[0], outputs[1]))

    def test_notebook_loaders_use_current_lookback(self):
        notebook_path = Path(__file__).resolve().parents[1] / "M5_Forecasting_Standalone.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        definitions = next("".join(cell["source"]) for cell in notebook["cells"] if cell.get("id") == "standalone-definitions")
        namespace = {"__name__": "__main__", "LOOKBACK": 56, "HORIZON": 28}
        exec(definitions, namespace)
        namespace["LOOKBACK"] = 365
        n_days = 500
        days = [f"d_{day}" for day in range(1, n_days + 1)]
        with TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            pd.DataFrame([{
                "id": "FOODS_1_001_CA_1_evaluation", "item_id": "FOODS_1_001",
                "dept_id": "FOODS_1", "cat_id": "FOODS", "store_id": "CA_1", "state_id": "CA",
                **{day: index % 7 for index, day in enumerate(days)},
            }]).to_csv(data_dir / "sales_train_evaluation.csv", index=False)
            pd.DataFrame({
                "d": days, "wm_yr_wk": [1000 + day // 7 for day in range(n_days)],
                "wday": [day % 7 + 1 for day in range(n_days)], "month": [day // 28 % 12 + 1 for day in range(n_days)],
                "event_name_1": [None] * n_days, "event_name_2": [None] * n_days,
                "snap_CA": [0] * n_days, "snap_TX": [0] * n_days, "snap_WI": [0] * n_days,
            }).to_csv(data_dir / "calendar.csv", index=False)
            pd.DataFrame([{"store_id": "CA_1", "item_id": "FOODS_1_001", "wm_yr_wk": week, "sell_price": 1.0}
                          for week in range(1000, 1000 + (n_days + 6) // 7)]).to_csv(data_dir / "sell_prices.csv", index=False)
            for loader in (M5Data, namespace["M5Data"]):
                for scope in ("CA_1", "ALL"):
                    data = loader.load(data_dir, store_id=scope, lookback=namespace["LOOKBACK"], horizon=namespace["HORIZON"])
                    for split in ("validation_origin", "test_origin"):
                        history, target, _ = data.example(data.splits[split], "M1")
                        self.assertEqual(history.shape[1], 365)
                        self.assertEqual(target.shape[1], 28)
                    self.assertEqual(data.splits["train_days"], 444)
            data = M5Data.load(data_dir, store_id="CA_1", lookback=112)
            model_python, log_python = fit_model(data, "M2", 4.0, 1, 1, 230, "cpu")
            model_notebook, log_notebook = namespace["fit_model"](data, "M2", 4.0, 1, 1, 230, "cpu")
            _, prediction_python = predict(model_python, data, data.splits["validation_origin"], "M2", "cpu")
            _, prediction_notebook = namespace["predict"](model_notebook, data, data.splits["validation_origin"], "M2", "cpu")
            self.assertAlmostEqual(log_python[0]["validation_loss"], log_notebook[0]["validation_loss"], places=6)
            np.testing.assert_allclose(prediction_python, prediction_notebook, rtol=1e-6, atol=1e-6)
            output_dir = data_dir / "results" / "baseline"
            result = run_experiments(data_dir, output_dir, store_id="ALL", baseline_only=True, lookback=112)
            saved = pd.read_csv(output_dir / "metrics.csv")
            assessment = pd.read_csv(output_dir.parent / "assessment" / "metrics.csv")
            self.assertTrue(result["wrmsse_m5_style"].notna().all())
            self.assertEqual(list(saved["m5_forecast_start_day"]), [445.0, 473.0])
            np.testing.assert_allclose(saved["wrmsse_m5_style"], assessment["wrmsse_m5_style"])
            self.assertIn("M5-style WRMSSE", (output_dir / "experiment_results.md").read_text(encoding="utf-8"))

    def test_python_sweep_saves_configurable_checkpoints(self):
        import torch

        class TinyModel(torch.nn.Module):
            def __init__(self, value=1.0):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(value))

        data = SimpleNamespace(
            series_ids=["item"], level_indices={"item": np.array([0])},
            splits={"train_days": 200, "validation_origin": 0, "test_origin": 1},
            lookback=112, horizon=28, embedding_sizes={}, calendar_features=np.ones((250, 1)),
            example=lambda start, variant: (np.zeros((1, 112, 1)), np.zeros((1, 28)), np.zeros((28, 1))),
        )
        values = np.zeros((1, 28))
        log = [{"epoch": 1, "train_loss": 1.0, "validation_loss": 0.5}]
        def fake_summary(actual, forecast, data, *, forecast_start=None):
            assert forecast_start is not None
            value = float(np.mean(forecast))
            return {"wrmsse_proxy": abs(value - 4.0) + 0.1,
                "wrmsse_m5_style": abs(value - 6.0) + 0.1,
                "m5_forecast_start_day": float(forecast_start + 1), "nce": 0.0}

        with TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "results" / "run"
            with patch("m5_forecasting.experiment.M5Data.load", return_value=data) as load, \
                 patch("m5_forecasting.experiment.seasonal_naive", return_value=(values, values)), \
                 patch("m5_forecasting.experiment.predict", side_effect=lambda model, *args: (values, values + float(model.weight.detach()))), \
                 patch("m5_forecasting.experiment.summarize", side_effect=fake_summary), \
                 patch("m5_forecasting.experiment._checkpoint_data_metadata", return_value={}), \
                 patch("m5_forecasting.experiment.fit_model", side_effect=lambda *args, **kwargs: (TinyModel(args[2]), log)), \
                 patch("m5_forecasting.experiment.build_model", side_effect=lambda **kwargs: TinyModel()), \
                 patch("m5_forecasting.experiment.bottom_up", side_effect=lambda forecast, data: forecast):
                rows = run_experiments("unused", output_dir, m3_only=True, epochs=1, steps_per_epoch=1,
                                       device_name="cpu", lookback=112, lambdas=(4.0, 6.0))
            self.assertEqual(load.call_args.kwargs["lookback"], 112)
            self.assertEqual(list(rows.loc[rows["model"] == "M3", "lambda"]), [4.0, 6.0])
            self.assertEqual(rows.loc[rows["model"] == "M3 selected", "lambda"].iloc[0], 6.0)
            self.assertAlmostEqual(rows.loc[rows["model"] == "M3 selected", "wrmsse_m5_style"].iloc[0], 0.1)
            for path in (output_dir / "metrics.csv", output_dir.parent / "assessment" / "metrics.csv"):
                saved = pd.read_csv(path)
                self.assertIn("wrmsse_m5_style", saved.columns)
                self.assertTrue(saved["wrmsse_m5_style"].notna().all())
                self.assertEqual(set(saved["m5_forecast_start_day"]), {113.0, 114.0})
            checkpoints = list((output_dir / "checkpoints").glob("*.pt"))
            self.assertEqual(len(checkpoints), 3)
            checkpoint = torch.load(checkpoints[0], map_location="cpu", weights_only=False)
            self.assertEqual(checkpoint["model_config"]["lookback"], 112)
            self.assertEqual(checkpoint["metadata"]["lookback_days"], 112)
            selected_path = next(path for path in checkpoints if path.name.startswith("m3_selected_model_"))
            selected_checkpoint = torch.load(selected_path, map_location="cpu", weights_only=False)
            self.assertEqual(selected_checkpoint["metadata"]["selected_by"], "validation_wrmsse_m5_style")
            self.assertEqual(selected_checkpoint["metadata"]["coherence_lambda"], 6.0)
            self.assertEqual(saved.loc[saved["model"] == "M3 selected", "selection"].iloc[0], "validation M5-style WRMSSE")
            config = json.loads((output_dir / "run_config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["lambdas"], [4.0, 6.0])
            self.assertEqual(config["lookback_days"], 112)
            self.assertEqual(config["lambda_selection_metric"], "wrmsse_m5_style")
            self.assertIn("M3 selects λ on validation M5-style WRMSSE", (output_dir / "experiment_results.md").read_text(encoding="utf-8"))

    def test_interrupted_python_sweep_keeps_completed_results(self):
        import torch

        data = SimpleNamespace(
            series_ids=["item"], level_indices={"item": np.array([0])},
            splits={"train_days": 100, "validation_origin": 0, "test_origin": 1},
            lookback=56, horizon=28, embedding_sizes={}, calendar_features=np.ones((100, 1)),
            example=lambda start, variant: (np.zeros((1, 56, 1)), np.zeros((1, 28)), np.zeros((28, 1))),
        )
        actual = np.zeros((1, 28))
        log = [{"epoch": 1, "train_loss": 1.0, "validation_loss": 0.5}]
        with TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "results" / "run"
            with patch("m5_forecasting.experiment.M5Data.load", return_value=data), \
                 patch("m5_forecasting.experiment.seasonal_naive", return_value=(actual, actual)), \
                 patch("m5_forecasting.experiment.predict", return_value=(actual, actual)), \
                 patch("m5_forecasting.experiment.summarize", return_value={"wrmsse_proxy": 0.5, "wrmsse_m5_style": 0.4, "nce": 0.0}), \
                 patch("m5_forecasting.experiment._checkpoint_data_metadata", return_value={}), \
                 patch("m5_forecasting.experiment.fit_model", side_effect=[(torch.nn.Linear(1, 1), log), RuntimeError("interrupted")]):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    run_experiments("unused", output_dir, m3_only=True, epochs=1, steps_per_epoch=1, device_name="cpu")
            rows = pd.read_csv(output_dir / "metrics.csv")
            self.assertEqual(list(rows["model"]), ["M0 seasonal naive", "M0 seasonal naive", "M3"])
            self.assertEqual(rows.iloc[2]["lambda"], 0.0)
            self.assertEqual(len(list((output_dir / "checkpoints").glob("m3_lambda_0_*.pt"))), 1)
            self.assertTrue((output_dir.parent / "assessment" / "metrics.csv").exists())

    def test_metrics_keep_prior_runs_and_consolidate_without_recursion(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            record_metrics(root / "first", [{"model": "M1", "split": "validation"}], {"run_id": "one", "epochs": 16})
            record_metrics(root / "second", [{"model": "M2", "split": "test"}], {"run_id": "two", "epochs": 8})
            record_metrics(root / "first", [{"model": "M1", "split": "test"}], {"run_id": "one", "epochs": 16})
            consolidate_metrics(root)
            result = pd.read_csv(consolidate_metrics(root))
            self.assertEqual(len(result), 3)
            self.assertEqual(set(result["run_id"]), {"one", "two"})
            self.assertEqual(set(result["source_metrics_file"]), {"first/metrics.csv", "second/metrics.csv"})

    def test_existing_legacy_metrics_are_not_replaced(self):
        with TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            pd.DataFrame([{"model": "M3", "split": "validation", "wrmsse_proxy": 1.0}]).to_csv(
                output_dir / "metrics.csv", index=False,
            )
            record_metrics(output_dir, [{"model": "M2", "split": "test", "wrmsse_proxy": 1.1}], {"run_id": "new"})
            result = pd.read_csv(output_dir / "metrics.csv")
            self.assertEqual(list(result["model"]), ["M3", "M2"])

    def test_repeated_results_are_also_recorded(self):
        with TemporaryDirectory() as temp_dir:
            row = {"model": "M3", "split": "validation", "wrmsse_proxy": 1.0}
            record_metrics(temp_dir, [row], {"run_id": "same"})
            record_metrics(temp_dir, [row], {"run_id": "same"})
            self.assertEqual(len(pd.read_csv(Path(temp_dir) / "metrics.csv")), 2)

    def test_standalone_setup_can_resume_existing_folder(self):
        notebook_path = Path(__file__).resolve().parents[1] / "M5_Forecasting_Standalone.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        setup = next("".join(cell["source"]) for cell in notebook["cells"] if cell.get("id") == "standalone-setup")
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "M5 Datasets").mkdir()
            run_dir = root / "results" / "existing_run"
            run_dir.mkdir(parents=True)
            existing = pd.DataFrame([{"model": "M3", "split": "validation"}])
            existing.to_csv(run_dir / "metrics.csv", index=False)
            setup = setup.replace("RESUME_OUTPUT_DIR = None", f"RESUME_OUTPUT_DIR = {str(run_dir)!r}")
            namespace = {"__name__": "__main__"}
            with patch.object(Path, "cwd", return_value=root):
                exec(setup, namespace)
            self.assertEqual(namespace["OUTPUT_DIR"], run_dir.resolve())
            self.assertEqual(pd.read_csv(run_dir / "metrics.csv").iloc[0]["model"], "M3")

    def test_standalone_stages_record_each_completed_model_run(self):
        import torch

        notebook_path = Path(__file__).resolve().parents[1] / "M5_Forecasting_Standalone.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
        namespace = {"__name__": "__main__", "LOOKBACK": 56, "HORIZON": 28}
        exec(cells["standalone-definitions"], namespace)
        data = SimpleNamespace(
            series_ids=["item"], level_indices={"item": np.array([0])},
            splits={"train_days": 100, "validation_origin": 0, "test_origin": 1},
            embedding_sizes={}, lookback=56, horizon=28,
            example=lambda start, variant: (np.zeros((1, 56, 1)), np.zeros((1, 28)), np.zeros((28, 2))),
        )
        training_log = [{"epoch": 1, "train_loss": 1.0, "validation_loss": 0.5}]
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output_dir = root / "results" / "standalone_CA_1_test"
            namespace.update({
                "DATA": data, "PROJECT_ROOT": root, "OUTPUT_DIR": output_dir,
                "CHECKPOINT_DIR": output_dir / "checkpoints", "EXPERIMENT_ID": uuid.uuid4().hex,
                "STORE_SCOPE": "CA_1", "SEED": 230, "EPOCHS": 1, "STEPS_PER_EPOCH": 1,
                "DEVICE": "cpu", "SAVE_CHECKPOINTS": False, "RUN_M1": True,
                "RUN_M2": True, "RUN_M3": True, "LAMBDAS": (0.0, 1.0),
                "display": lambda value: None,
                "seasonal_naive": lambda data, origin: (np.zeros((1, 28)), np.zeros((1, 28))),
                "fit_model": lambda *args, **kwargs: (torch.nn.Linear(1, 1), training_log),
                "predict": lambda *args: (np.zeros((1, 28)), np.zeros((1, 28))),
                "summarize": lambda *args, **kwargs: {"wrmsse_proxy": 0.5, "wrmsse_m5_style": 0.4,
                                                      "m5_forecast_start_day": kwargs["forecast_start"] + 1, "nce": 0.0},
                "bottom_up": lambda forecast, data: forecast,
                "build_model": lambda **kwargs: torch.nn.Linear(1, 1),
            })
            for name in ("standalone-m0", "standalone-m1", "standalone-m2", "standalone-m2", "standalone-m3", "standalone-m4"):
                exec(cells[name], namespace)
            result = pd.read_csv(output_dir / "metrics.csv")
            assessment = pd.read_csv(root / "results" / "assessment" / "metrics.csv")
            self.assertEqual(len(result), 12)
            self.assertEqual(len(assessment), 12)
            self.assertTrue((result["wrmsse_m5_style"] == 0.4).all())
            self.assertTrue((assessment["wrmsse_m5_style"] == 0.4).all())
            self.assertEqual(set(result.loc[result["split"] == "validation", "m5_forecast_start_day"]), {57})
            self.assertEqual(set(result.loc[result["split"] == "test", "m5_forecast_start_day"]), {58})
            self.assertEqual(result.loc[result["model"] == "M2", "run_id"].nunique(), 2)
            self.assertEqual(len(result.loc[result["model"] == "M3"]), 2)
            self.assertEqual(result.loc[result["model"] == "M2", "selected_epoch"].iloc[0], 1)
            self.assertEqual(json.loads(result.loc[result["model"] == "M2", "training_log_json"].iloc[0]), training_log)
            exec(cells["standalone-m2"], namespace)
            exec(cells["standalone-m4"], namespace)
            result = pd.read_csv(output_dir / "metrics.csv")
            self.assertEqual(len(result.loc[result["model"] == "M2"]), 6)
            self.assertEqual(len(result.loc[result["model"] == "M3"]), 2)
            self.assertEqual(len(result.loc[result["model"] == "M3 selected"]), 2)
            self.assertEqual(len(result.loc[result["model"] == "M4 bottom-up"]), 2)

    def test_chronological_split_matches_milestone(self):
        splits = chronological_splits(1941)
        self.assertEqual(splits["train_days"], 1885)
        self.assertEqual(splits["validation_origin"], 1829)
        self.assertEqual(splits["test_origin"], 1857)
        starts = splits["train_starts"]
        self.assertEqual(int(starts[0]), 0)
        self.assertEqual(int(starts[-1] + 56 + 28), 1885)

    def test_bottom_up_is_coherent_at_every_level(self):
        class Hierarchy:
            level_indices = {
                "item": np.array([0, 1, 2]),
                "department": np.array([3, 4]),
                "category": np.array([5]),
                "store": np.array([6]),
            }
            child_map = [
                (3, np.array([0, 1])),
                (4, np.array([2])),
                (5, np.array([3, 4])),
                (6, np.array([5])),
            ]

        raw = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [80.0, 80.0], [70.0, 70.0], [60.0, 60.0], [50.0, 50.0]])
        reconciled = bottom_up(raw, Hierarchy())
        self.assertTrue(np.allclose(reconciled[3], reconciled[[0, 1]].sum(axis=0)))
        self.assertTrue(np.allclose(reconciled[4], reconciled[[2]].sum(axis=0)))
        self.assertTrue(np.allclose(reconciled[5], reconciled[[3, 4]].sum(axis=0)))
        self.assertTrue(np.allclose(reconciled[6], reconciled[[5]].sum(axis=0)))
        self.assertTrue(np.array_equal(raw[:3], reconciled[:3]))

    def test_full_m5_loader_builds_all_12_levels_and_scores(self):
        stores = (("CA_1", "CA"), ("CA_2", "CA"), ("TX_1", "TX"))
        items = (
            ("FOODS_1_001", "FOODS_1", "FOODS"),
            ("FOODS_1_002", "FOODS_1", "FOODS"),
            ("HOBBIES_1_001", "HOBBIES_1", "HOBBIES"),
            ("HOBBIES_1_002", "HOBBIES_1", "HOBBIES"),
        )
        n_days = 140
        day_columns = [f"d_{day}" for day in range(1, n_days + 1)]

        with TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            sales_rows = []
            price_rows = []
            row_number = 0
            for store_id, state_id in stores:
                for item_id, dept_id, cat_id in items:
                    sales_rows.append({
                        "id": f"{item_id}_{store_id}_evaluation",
                        "item_id": item_id,
                        "dept_id": dept_id,
                        "cat_id": cat_id,
                        "store_id": store_id,
                        "state_id": state_id,
                        **{column: float((row_number + day) % 7) for day, column in enumerate(day_columns)},
                    })
                    row_number += 1
                    for week in range(20):
                        price_rows.append({
                            "store_id": store_id,
                            "item_id": item_id,
                            "wm_yr_wk": 1000 + week,
                            "sell_price": 1.0 + week / 10,
                        })

            calendar = pd.DataFrame({
                "d": day_columns,
                "wm_yr_wk": [1000 + (day // 7) for day in range(n_days)],
                "wday": [(day % 7) + 1 for day in range(n_days)],
                "month": [((day // 28) % 12) + 1 for day in range(n_days)],
                "event_name_1": [None] * n_days,
                "event_name_2": [None] * n_days,
                "snap_CA": [int(day % 3 == 0) for day in range(n_days)],
                "snap_TX": [int(day % 4 == 0) for day in range(n_days)],
                "snap_WI": [int(day % 5 == 0) for day in range(n_days)],
            })
            pd.DataFrame(sales_rows).to_csv(data_dir / "sales_train_evaluation.csv", index=False)
            calendar.to_csv(data_dir / "calendar.csv", index=False)
            pd.DataFrame(price_rows).to_csv(data_dir / "sell_prices.csv", index=False)

            data = M5Data.load(data_dir, store_id="ALL")

        self.assertEqual(tuple(data.level_indices), FULL_M5_LEVEL_NAMES)
        expected_counts = {
            "item_store": 12,
            "item_state": 8,
            "item": 4,
            "store_department": 6,
            "store_category": 6,
            "state_department": 4,
            "state_category": 4,
            "department": 2,
            "category": 2,
            "store": 3,
            "state": 2,
            "total": 1,
        }
        self.assertEqual(
            {level: len(indices) for level, indices in data.level_indices.items()},
            expected_counts,
        )
        self.assertEqual(len(data.series_ids), sum(expected_counts.values()))
        self.assertEqual(data.calendar_features.shape, (n_days, 9))
        history, target, future = data.example(0, "M2")
        self.assertEqual(history.shape, (len(data.series_ids), 56, 12))
        self.assertEqual(target.shape, (len(data.series_ids), 28))
        self.assertEqual(future.shape, (28, 9))

        for parent_index, child_indices in data.child_map:
            self.assertTrue(np.allclose(data.values[parent_index], data.values[child_indices].sum(axis=0)))

        forecasts = np.ones((len(data.series_ids), 28), dtype=np.float64)
        reconciled = bottom_up(forecasts, data)
        for parent_index, child_indices in data.child_map:
            self.assertTrue(np.allclose(reconciled[parent_index], reconciled[child_indices].sum(axis=0)))
        scores = summarize(data.values[:, -28:], data.values[:, -28:], data)
        self.assertEqual(scores["wrmsse_proxy"], 0.0)
        self.assertEqual(scores["nce"], 0.0)
        self.assertEqual(len([key for key in scores if key.startswith("rmsse_")]), 12)


if __name__ == "__main__":
    unittest.main()