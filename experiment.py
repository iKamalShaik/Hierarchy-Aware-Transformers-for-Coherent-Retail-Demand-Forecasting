"""Run M0-M4 in a chronological CA_1 experiment and persist the results."""

from __future__ import annotations

import argparse
import copy
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .data import HORIZON, LOOKBACK, M5Data
from .metrics import summarize
from .models import build_model, require_torch
from .reconcile import bottom_up


def seasonal_naive(data: M5Data, origin: int) -> tuple[np.ndarray, np.ndarray]:
    context_end = origin + data.lookback
    actual = data.values[:, context_end:context_end + data.horizon]
    last_week = data.values[:, context_end - 7:context_end]
    forecast = np.tile(last_week, (1, (data.horizon + 6) // 7))[:, :data.horizon]
    return actual, forecast


def _static_tensors(data: M5Data, device):
    torch = require_torch()
    return {key: torch.as_tensor(value, dtype=torch.long, device=device) for key, value in data.static_ids.items()}


def predict(model, data: M5Data, origin: int, variant: str, device) -> tuple[np.ndarray, np.ndarray]:
    torch = require_torch()
    history, target, future = data.example(origin, variant)
    x = torch.as_tensor(history, dtype=torch.float32, device=device)
    y = torch.as_tensor(target, dtype=torch.float32, device=device)
    future_tensor = None
    if future is not None:
        future_tensor = torch.as_tensor(future, dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        normalized_forecast = model(
            x,
            _static_tensors(data, device) if variant != "M1" else None,
            future_tensor,
        )
    return y.cpu().numpy() * data.scales[:, None], normalized_forecast.cpu().numpy() * data.scales[:, None]


def _coherence_index_tensors(data: M5Data, device, torch):
    if not data.child_map:
        return None
    parent_indices = np.fromiter((parent for parent, _ in data.child_map), dtype=np.int64)
    child_counts = np.fromiter((len(children) for _, children in data.child_map), dtype=np.int64)
    parent_slots = np.repeat(np.arange(len(data.child_map), dtype=np.int64), child_counts)
    child_indices = np.concatenate([children for _, children in data.child_map])
    parent_scales = np.maximum(data.scales[parent_indices], 1e-8)
    return (
        torch.as_tensor(parent_indices, dtype=torch.long, device=device),
        torch.as_tensor(child_indices, dtype=torch.long, device=device),
        torch.as_tensor(parent_slots, dtype=torch.long, device=device),
        torch.as_tensor(parent_scales, dtype=torch.float32, device=device),
    )


def _coherence_loss(forecast, coherence_indices, torch):
    if coherence_indices is None:
        return forecast.new_zeros(())
    parent_indices, child_indices, parent_slots, parent_scales = coherence_indices
    child_sums = forecast.new_zeros((len(parent_indices), forecast.shape[1]))
    child_sums.index_add_(0, parent_slots, forecast[child_indices])
    residual = (forecast[parent_indices] - child_sums) / parent_scales.unsqueeze(1)
    return residual.square().mean()


def overfit_check(data: M5Data, seed: int, device, series_count: int = 64, steps: int = 64) -> dict[str, float | bool]:
    torch = require_torch()
    torch.manual_seed(seed)
    history, target, _ = data.example(int(data.splits["train_starts"][0]), "M1")
    history = torch.as_tensor(history[:series_count], dtype=torch.float32, device=device)
    target = torch.as_tensor(target[:series_count], dtype=torch.float32, device=device)
    model = build_model(
        input_features=history.shape[-1],
        embedding_sizes=data.embedding_sizes,
        use_static=False,
        future_features=0,
        horizon=data.horizon,
        lookback=data.lookback,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    with torch.no_grad():
        initial_loss = float(torch.nn.functional.mse_loss(model(history), target).cpu())
    for _ in tqdm(range(steps), desc="M1 overfit check", unit="step", leave=True):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(history), target)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        final_loss = float(torch.nn.functional.mse_loss(model(history), target).cpu())
    return {
        "series_count": min(series_count, len(data.series_ids)),
        "steps": steps,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "passed": final_loss < initial_loss,
    }


def fit_model(
    data: M5Data,
    variant: str,
    coherence_weight: float,
    epochs: int,
    steps_per_epoch: int,
    seed: int,
    device,
    progress_label: str | None = None,
):
    torch = require_torch()
    torch.manual_seed(seed)
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    history, _, _ = data.example(0, variant)
    future_width = data.calendar_features.shape[1] if variant != "M1" else 0
    model = build_model(
        input_features=history.shape[-1],
        embedding_sizes=data.embedding_sizes,
        use_static=variant != "M1",
        future_features=future_width,
        horizon=data.horizon,
        lookback=data.lookback,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_starts = np.asarray(data.splits["train_starts"])
    validation_origin = int(data.splits["validation_origin"])
    validation_history, validation_target, validation_future = data.example(validation_origin, variant)
    static = _static_tensors(data, device) if variant != "M1" else None
    coherence_indices = _coherence_index_tensors(data, device, torch) if coherence_weight else None
    random = np.random.default_rng(seed)
    best_loss = float("inf")
    best_state = None
    log = []
    updates_per_epoch = min(steps_per_epoch, len(train_starts))
    progress_label = progress_label or f"{variant} lambda={coherence_weight:g}"

    with tqdm(
        total=epochs * updates_per_epoch,
        desc=progress_label,
        unit="window",
        dynamic_ncols=True,
        leave=True,
    ) as progress:
        for epoch in range(epochs):
            model.train()
            sampled_starts = random.choice(train_starts, size=updates_per_epoch, replace=False)
            total_loss = 0.0
            for start in sampled_starts:
                x_array, y_array, future_array = data.example(int(start), variant)
                x = torch.as_tensor(x_array, dtype=torch.float32, device=device)
                y = torch.as_tensor(y_array, dtype=torch.float32, device=device)
                future = None if future_array is None else torch.as_tensor(future_array, dtype=torch.float32, device=device)
                optimizer.zero_grad(set_to_none=True)
                forecast = model(x, static, future)
                loss = torch.nn.functional.mse_loss(forecast, y)
                if coherence_weight:
                    raw_forecast = forecast * torch.as_tensor(data.scales, device=device).unsqueeze(1)
                    loss = loss + coherence_weight * _coherence_loss(raw_forecast, coherence_indices, torch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += float(loss.detach().cpu())
                progress.update(1)
                del x, y, future, forecast, loss
                if coherence_weight:
                    del raw_forecast

            model.eval()
            with torch.no_grad():
                validation_x = torch.as_tensor(validation_history, dtype=torch.float32, device=device)
                validation_y = torch.as_tensor(validation_target, dtype=torch.float32, device=device)
                validation_future_tensor = None if validation_future is None else torch.as_tensor(
                    validation_future, dtype=torch.float32, device=device
                )
                validation_forecast = model(validation_x, static, validation_future_tensor)
                validation_loss = float(torch.nn.functional.mse_loss(validation_forecast, validation_y).cpu())
                del validation_x, validation_y, validation_future_tensor, validation_forecast
            average_train_loss = total_loss / len(sampled_starts)
            log.append({
                "epoch": epoch + 1,
                "train_loss": average_train_loss,
                "validation_loss": validation_loss,
            })
            progress.set_postfix({
                "epoch": f"{epoch + 1}/{epochs}",
                "train": f"{average_train_loss:.4f}",
                "val": f"{validation_loss:.4f}",
            })
            if validation_loss < best_loss:
                best_loss = validation_loss
                best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, log


def _metric_row(model_name: str, split: str, actual: np.ndarray, forecast: np.ndarray, data: M5Data, weight=None):
    forecast_start = int(data.splits[f"{split}_origin"]) + data.lookback
    row = {"model": model_name, "split": split, **summarize(actual, forecast, data, forecast_start=forecast_start)}
    if weight is not None:
        row["lambda"] = weight
    return row


def record_metrics(output_dir: str | Path, rows: list[dict], metadata: dict) -> pd.DataFrame:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "metrics.csv"
    new_rows = pd.DataFrame([{**metadata, **row} for row in rows])
    if path.exists():
        existing = pd.read_csv(path)
        metrics = pd.concat([existing, new_rows], ignore_index=True, sort=False)
    else:
        metrics = new_rows
    temporary_path = output_dir / f".metrics-{uuid.uuid4().hex}.tmp"
    try:
        metrics.to_csv(temporary_path, index=False)
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return metrics


def consolidate_metrics(results_dir: str | Path) -> Path:
    results_dir = Path(results_dir)
    assessment_path = results_dir / "assessment" / "metrics.csv"
    tables = []
    for path in sorted(results_dir.rglob("*metrics.csv")):
        if path == assessment_path:
            continue
        table = pd.read_csv(path)
        table["source_metrics_file"] = path.relative_to(results_dir).as_posix()
        config_path = path.parent / "run_config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            legacy = table["run_id"].isna() if "run_id" in table else pd.Series(True, index=table.index)
            table.loc[legacy, "adjacent_run_config_json"] = json.dumps(config, separators=(",", ":"))
            table.loc[legacy, "adjacent_config_note"] = "Unverified: adjacent config may not describe every historical row"
        tables.append(table)
    if not tables:
        raise ValueError(f"No metrics CSV files found under {results_dir}")
    assessment_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = assessment_path.parent / f".metrics-{uuid.uuid4().hex}.tmp"
    try:
        pd.concat(tables, ignore_index=True, sort=False).to_csv(temporary_path, index=False)
        temporary_path.replace(assessment_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return assessment_path


def result_metadata(data: M5Data, *, experiment_id: str, run_id: str, store: str,
                    model: str, seed: int, epochs: int, steps_per_epoch: int,
                    device: str, weight: float | None = None, log: list | None = None) -> dict:
    baseline = model == "M0 seasonal naive"
    demand_only = model == "M1"
    selected_epoch = min(log, key=lambda epoch: epoch["validation_loss"])["epoch"] if log else None
    return {
        "experiment_id": experiment_id, "run_id": run_id, "store_scope": store,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_series": len(data.series_ids), "hierarchy_levels": json.dumps(list(data.level_indices)),
        "train_days": int(data.splits["train_days"]), "validation_days": data.horizon,
        "test_days": data.horizon, "lookback_days": data.lookback, "horizon_days": data.horizon,
        "model_design": ("7-day seasonal naive" if baseline else
                         "demand-only Transformer" if demand_only else
                         "covariate and static-embedding Transformer"),
        "input_features": ("demand" if demand_only else "not applicable" if baseline else
                           "demand, historical price and availability, historical calendar, static IDs, future calendar"),
        "coherence_penalty": weight if weight is not None else (None if baseline else 0.0),
        "reconciliation": "bottom-up" if model == "M4 bottom-up" else "none",
        "selection": "validation M5-style WRMSSE" if model in {"M3 selected", "M4 bottom-up"} else "not selected",
        "seed": None if baseline else seed, "epochs": 0 if baseline else epochs,
        "steps_per_epoch": 0 if baseline else steps_per_epoch, "device": device,
        "optimizer": "none" if baseline else "Adam", "learning_rate": None if baseline else 0.001,
        "gradient_clip_norm": None if baseline else 1.0,
        "d_model": None if baseline else 32, "n_heads": None if baseline else 4,
        "layers": None if baseline else 2, "dropout": None if baseline else 0.1,
        "embedding_dimensions_json": None if baseline or demand_only else json.dumps(
            {"item_id": 8, "dept_id": 4, "cat_id": 4, "store_id": 2, "state_id": 2, "level": 2}),
        "training_objective": ("not applicable" if baseline else
                               "normalized MSE plus lambda times squared normalized coherence error"),
        "metric_definition": "revenue-weighted seasonal-lag-7 RMSSE proxy, equally averaged across loaded levels",
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
        "torch_version": None if baseline else require_torch().__version__,
        "checkpoint_selection": "not applicable" if baseline else "minimum validation MSE",
        "selected_epoch": selected_epoch,
        "training_log_json": json.dumps(log) if log is not None else None,
    }


def _checkpoint_data_metadata(data: M5Data) -> dict:
    vocabularies = {}
    for field, encoded_ids in data.static_ids.items():
        labels = data.metadata[field].fillna("__UNK__").astype(str).to_numpy()
        vocabulary = {}
        for label, encoded_id in zip(labels, encoded_ids):
            vocabulary.setdefault(label, int(encoded_id))
        vocabularies[field] = vocabulary
    return {
        "series_ids": data.series_ids,
        "static_id_vocabularies": vocabularies,
        "embedding_sizes": {key: int(value) for key, value in data.embedding_sizes.items()},
    }


def _save_model_checkpoint(model, path: Path, model_config: dict, metadata: dict) -> None:
    torch = require_torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
    }
    torch.save({
        "format_version": 1,
        "model_config": model_config,
        "metadata": metadata,
        "model_state_dict": state_dict,
    }, path)


def run_experiments(
    data_dir: str | Path,
    output_dir: str | Path,
    store_id: str = "CA_1",
    epochs: int = 16,
    steps_per_epoch: int = 32,
    seed: int = 230,
    device_name: str = "auto",
    baseline_only: bool = False,
    m3_only: bool = False,
    *,
    lookback: int = LOOKBACK,
    horizon: int = HORIZON,
    lambdas: tuple[float, ...] = (0.0, 0.01, 0.1, 1.0),
) -> pd.DataFrame:
    if baseline_only and m3_only:
        raise ValueError("--baseline-only and --m3-only cannot be used together")
    if not lambdas or any(not np.isfinite(weight) or weight < 0 for weight in lambdas):
        raise ValueError("lambdas must contain finite nonnegative values")
    data = M5Data.load(data_dir, store_id, lookback=lookback, horizon=horizon)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if baseline_only:
        device = None
    else:
        torch = require_torch()
        device = "cuda" if device_name == "auto" and torch.cuda.is_available() else device_name
        if device == "auto":
            device = "cpu"

    rows = []
    training_logs = {}
    experiment_id = uuid.uuid4().hex
    selected_lambda = None
    overfit_result = None
    def persist(row, run_id, model, weight=None, log=None):
        rows.append(row)
        record_metrics(output_dir, [row], result_metadata(
            data, experiment_id=experiment_id, run_id=run_id, store=store_id,
            model=model, seed=seed, epochs=epochs, steps_per_epoch=steps_per_epoch,
            device=str(device) if device is not None else "not used", weight=weight, log=log,
        ))
        results_root = output_dir if output_dir.name == "results" else output_dir.parent
        consolidate_metrics(results_root)

    validation_origin = int(data.splits["validation_origin"])
    test_origin = int(data.splits["test_origin"])
    validation_actual, validation_forecast = seasonal_naive(data, validation_origin)
    test_actual, test_forecast = seasonal_naive(data, test_origin)
    baseline_run_id = uuid.uuid4().hex
    persist(_metric_row("M0 seasonal naive", "validation", validation_actual, validation_forecast, data), baseline_run_id, "M0 seasonal naive")
    persist(_metric_row("M0 seasonal naive", "test", test_actual, test_forecast, data), baseline_run_id, "M0 seasonal naive")
    print("Scoring M0 seasonal-naive baseline...", flush=True)

    model_checkpoints = []
    m4_forecasts_path = None
    checkpoint_dir = output_dir / "checkpoints"

    def model_config(variant):
        return {
            "input_features": int(data.example(0, variant)[0].shape[-1]),
            "embedding_sizes": {key: int(value) for key, value in data.embedding_sizes.items()},
            "use_static": variant != "M1",
            "future_features": int(data.calendar_features.shape[1]) if variant != "M1" else 0,
            "horizon": data.horizon, "lookback": data.lookback,
            "d_model": 32, "n_heads": 4, "layers": 2, "dropout": 0.1,
        }

    def save_checkpoint(model, filename, variant, model_name, weight, log, **extra):
        _save_model_checkpoint(model, checkpoint_dir / filename, model_config(variant), {
            **_checkpoint_data_metadata(data), "experiment_id": experiment_id,
            "model": model_name, "store_scope": store_id, "coherence_lambda": weight,
            "lookback_days": data.lookback, "horizon_days": data.horizon,
            "epochs": epochs, "steps_per_epoch": steps_per_epoch, "seed": seed,
            "device_used_for_training": str(device), "training_log": log, **extra,
        })
        model_checkpoints.append(f"checkpoints/{filename}")

    if not baseline_only:
        if m3_only:
            print("M3-only mode: skipping standalone M1/M2 fits and the M1 overfit check.", flush=True)
        else:
            print("Running fixed-batch M1 overfit check...", flush=True)
            overfit_result = overfit_check(data, seed, device)
            for model_name in ("M1", "M2"):
                print(f"Training {model_name}...", flush=True)
                model, log = fit_model(
                    data, model_name, 0.0, epochs, steps_per_epoch, seed, device,
                    progress_label=model_name,
                )
                training_logs[model_name] = log
                model_run_id = uuid.uuid4().hex
                val_actual, val_forecast = predict(model, data, validation_origin, model_name, device)
                persist(_metric_row(model_name, "validation", val_actual, val_forecast, data), model_run_id, model_name, log=log)
                test_actual, test_forecast = predict(model, data, test_origin, model_name, device)
                persist(_metric_row(model_name, "test", test_actual, test_forecast, data), model_run_id, model_name, log=log)
                save_checkpoint(model, f"{model_name.lower()}_model_{model_run_id}.pt", model_name, model_name, 0.0, log, run_id=model_run_id)
                del model
                if str(device).startswith("cuda"):
                    torch.cuda.empty_cache()

        print("Training M3 coherence-weight candidates...", flush=True)
        best_score = float("inf")
        best_state = None
        for lambda_index, weight in enumerate(lambdas):
            print(f"Training M3 lambda={weight:g} ({lambda_index + 1}/{len(lambdas)})...", flush=True)
            model, log = fit_model(
                data, "M2", weight, epochs, steps_per_epoch, seed, device,
                progress_label=f"M3 lambda={weight:g}",
            )
            training_logs[f"M3_lambda_{weight:g}"] = log
            candidate_run_id = uuid.uuid4().hex
            val_actual, val_forecast = predict(model, data, validation_origin, "M2", device)
            val_metrics = summarize(val_actual, val_forecast, data, forecast_start=validation_origin + data.lookback)
            persist({"model": "M3", "split": "validation", "lambda": weight, **val_metrics}, candidate_run_id, "M3", weight, log)
            save_checkpoint(model, f"m3_lambda_{weight:g}_{candidate_run_id}.pt", "M2", "M3", weight, log,
                            run_id=candidate_run_id, validation_wrmsse_proxy=float(val_metrics["wrmsse_proxy"]),
                            validation_wrmsse_m5_style=float(val_metrics["wrmsse_m5_style"]))
            if val_metrics["wrmsse_m5_style"] < best_score:
                best_score = val_metrics["wrmsse_m5_style"]
                selected_lambda, selected_run_id, selected_log = weight, candidate_run_id, log
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            del model
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
        if best_state is None:
            raise ValueError("No M3 candidate had a finite validation score")
        selected_model = build_model(**model_config("M2")).to(device)
        selected_model.load_state_dict(best_state)
        save_checkpoint(selected_model, f"m3_selected_model_{selected_run_id}.pt", "M2", "M3 selected",
                        selected_lambda, selected_log, run_id=selected_run_id, selected_by="validation_wrmsse_m5_style")
        print(f"Selected lambda={selected_lambda:g} using validation M5-style WRMSSE={best_score:.4f}; evaluating selected model on test...", flush=True)
        test_actual, m3_forecast = predict(selected_model, data, test_origin, "M2", device)
        m4_forecast = bottom_up(m3_forecast, data)
        print("Applying M4 bottom-up reconciliation...", flush=True)
        persist(_metric_row("M3 selected", "test", test_actual, m3_forecast, data, selected_lambda), selected_run_id, "M3 selected", selected_lambda, selected_log)
        persist(_metric_row("M4 bottom-up", "test", test_actual, m4_forecast, data, selected_lambda), uuid.uuid4().hex, "M4 bottom-up", selected_lambda, selected_log)
        m4_forecasts_path = output_dir / f"m4_bottom_up_test_forecasts_{selected_run_id}.npz"
        np.savez_compressed(m4_forecasts_path, series_ids=np.asarray(data.series_ids, dtype=str),
                    actual=test_actual, forecast=m4_forecast, selected_lambda=np.asarray(selected_lambda))

    metrics = pd.DataFrame(rows)
    print(f"Saving experiment outputs to {output_dir}...", flush=True)
    config = {
        "experiment_id": experiment_id,
        "store": store_id,
        "lookback_days": data.lookback,
        "forecast_horizon_days": data.horizon,
        "train_days": int(data.splits["train_days"]),
        "validation_days": data.horizon,
        "test_days": data.horizon,
        "n_series": len(data.series_ids),
        "levels": {name: int(len(indices)) for name, indices in data.level_indices.items()},
        "seed": seed,
        "epochs": 0 if baseline_only else epochs,
        "steps_per_epoch": 0 if baseline_only else steps_per_epoch,
        "device": str(device) if device is not None else "not used (baseline only)",
        "selected_lambda": selected_lambda,
        "lambda_selection_metric": "wrmsse_m5_style" if selected_lambda is not None else None,
        "lambdas": list(lambdas),
        "overfit_check": overfit_result,
        "baseline_only": baseline_only,
        "m3_only": m3_only,
        "training_logs": training_logs,
        "model_checkpoints": model_checkpoints,
    }
    if m4_forecasts_path is not None:
        config["m4_test_forecasts"] = m4_forecasts_path.name
        print(f"Saved {len(model_checkpoints)} model checkpoints to {checkpoint_dir}.", flush=True)
        print(f"Saved M4 reconciled test forecasts to {m4_forecasts_path}.", flush=True)
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    _write_report(metrics, config, output_dir / "experiment_results.md")
    return metrics


def _write_report(metrics: pd.DataFrame, config: dict, path: Path) -> None:
    display = metrics.copy()
    for column in display.select_dtypes(include="number").columns:
        display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{value:.4f}")
    level_names = list(config["levels"])
    level_columns = [f"rmsse_{level}" for level in level_names]
    level_labels = [level.replace("_", "-").title() for level in level_names]
    if len(level_names) == 12:
        metric_description = "Revenue-weighted RMSSE averaged equally across all 12 M5 aggregation levels for this project's chronological split; it is not the official competition score."
    else:
        metric_description = f"Revenue-weighted RMSSE averaged equally over the {len(level_names)} loaded hierarchy levels; it is a subset proxy, not the official 12-level M5 WRMSSE."
    table_headers = ["Model", "Split", "λ", "WRMSSE proxy", "M5-style WRMSSE", *level_labels, "NCE"]
    report_scope = "Full M5" if str(config["store"]).upper() in {"ALL", "ALL_STORES"} else str(config["store"])
    lines = [
        f"# {report_scope} Experiment Results",
        "",
        f"Generated for {config['store']} using {config['n_series']} series across {len(level_names)} hierarchy levels.",
        f"Split: {config['train_days']} training days, {config['validation_days']} validation days, {config['test_days']} test days; input {config['lookback_days']} days, horizon {config['forecast_horizon_days']} days.",
        "",
        f"`wrmsse_proxy`: {metric_description} `rmsse_*` reports mean series RMSSE by level; `nce` is normalized absolute parent/child disagreement.",
        "`wrmsse_m5_style` uses one-day scaling after first sale and revenue weights from the 28 days before each forecast. Full-M5 historical scores are not automatically official competition leaderboard scores; subset scores use fewer levels.",
        "",
        "| " + " | ".join(table_headers) + " |",
        "|" + "|".join(["---"] * 5 + ["---:"] * (len(level_names) + 1)) + "|",
    ]
    for _, row in display.iterrows():
        values = [
            row.get("model", ""), row.get("split", ""), row.get("lambda", ""),
            row.get("wrmsse_proxy", ""), row.get("wrmsse_m5_style", ""), *(row.get(column, "") for column in level_columns),
            row.get("nce", ""),
        ]
        lines.append("| " + " | ".join(str(value) for value in values) + " |")
    lines.extend((
        "",
        "M0 is the seasonal-naive benchmark (repeat the last seven observed days four times). M1 uses demand only. M2 adds historical price/calendar features, static identifiers, and future-known calendar features. M3 selects λ on validation M5-style WRMSSE. M4 applies bottom-up reconciliation to the selected M3 forecast.",
        "",
        "The evaluation targets are from `sales_train_evaluation.csv`; no test metrics are used for model selection. Future sell prices are never passed to the model.",
    ))
    if config["baseline_only"]:
        lines.extend(("", "This output was generated with `--baseline-only`; M1-M4 results are pending a full neural run."))
    elif config["overfit_check"] is not None:
        check = config["overfit_check"]
        lines.extend((
            "",
            f"M1 fixed-batch overfit check: {check['initial_loss']:.4f} to {check['final_loss']:.4f} over {check['steps']} updates (passed: {check['passed']}).",
        ))
    baseline_test = display.loc[
        (display["model"] == "M0 seasonal naive") & (display["split"] == "test")
    ]
    if not baseline_test.empty:
        score = baseline_test.iloc[0]["wrmsse_proxy"]
        lines.extend(("", f"M0 test WRMSSE proxy: **{score}**."))
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("M5 Datasets"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--store", default="CA_1")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--steps-per-epoch", type=int, default=32)
    parser.add_argument("--lookback", type=int, default=LOOKBACK)
    parser.add_argument("--horizon", type=int, default=HORIZON)
    parser.add_argument("--lambdas", type=float, nargs="+", default=(0.0, 0.01, 0.1, 1.0))
    parser.add_argument("--seed", type=int, default=230)
    parser.add_argument("--device", default="auto", help="auto, cpu, or a PyTorch device such as cuda")
    run_mode = parser.add_mutually_exclusive_group()
    run_mode.add_argument("--baseline-only", action="store_true", help="Run M0 without requiring PyTorch")
    run_mode.add_argument("--m3-only", action="store_true", help="Run M0, M3 lambda selection, and M4; skip M1/M2 standalone fits")
    args = parser.parse_args()
    metrics = run_experiments(
        args.data_dir, args.output_dir, args.store, args.epochs,
        args.steps_per_epoch, args.seed, args.device, args.baseline_only, args.m3_only,
        lookback=args.lookback, horizon=args.horizon, lambdas=tuple(args.lambdas),
    )
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()