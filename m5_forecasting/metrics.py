"""Scale-aware accuracy and hierarchy consistency metrics."""

from __future__ import annotations

import numpy as np

from .data import M5Data


def rmsse_by_level(actual: np.ndarray, forecast: np.ndarray, data: M5Data) -> dict[str, float]:
    train_days = int(data.splits["train_days"])
    training = data.values[:, :train_days]
    denominator = np.mean((training[:, 7:] - training[:, :-7]) ** 2, axis=1)
    denominator = np.maximum(denominator, 1e-8)
    per_series = np.sqrt(np.mean((actual - forecast) ** 2, axis=1) / denominator)
    return {
        level: float(per_series[indices].mean())
        for level, indices in data.level_indices.items()
    }


def revenue_weighted_wrmsse_proxy(actual: np.ndarray, forecast: np.ndarray, data: M5Data) -> float:
    """Revenue-weighted RMSSE averaged equally over the hierarchy levels loaded."""
    train_days = int(data.splits["train_days"])
    training = data.values[:, :train_days]
    scale_sq = np.mean((training[:, 7:] - training[:, :-7]) ** 2, axis=1)
    scale_sq = np.maximum(scale_sq, 1e-8)
    per_series = np.sqrt(np.mean((actual - forecast) ** 2, axis=1) / scale_sq)

    recent_start = max(0, train_days - 28)
    bottom_level = next(iter(data.level_indices))
    bottom_indices = data.level_indices[bottom_level]
    bottom_revenue = np.nan_to_num(
        data.values[bottom_indices, recent_start:train_days]
        * data.prices[bottom_indices, recent_start:train_days],
        nan=0.0,
    ).sum(axis=1)
    revenue = np.zeros(len(data.series_ids), dtype=np.float64)
    revenue[bottom_indices] = bottom_revenue
    for parent_index, child_indices in sorted(data.child_map, key=lambda pair: pair[0]):
        if parent_index not in bottom_indices:
            revenue[parent_index] = revenue[child_indices].sum()

    level_scores = []
    for indices in data.level_indices.values():
        weights = revenue[indices]
        if weights.sum() <= 0:
            weights = np.ones(len(indices), dtype=np.float64)
        weights = weights / weights.sum()
        level_scores.append(float(np.dot(weights, per_series[indices])))
    return float(np.mean(level_scores))


def m5_wrmsse(actual: np.ndarray, forecast: np.ndarray, data: M5Data, forecast_start: int) -> float:
    """Score the loaded hierarchy using M5 scaling and forecast-origin revenue weights."""
    actual = np.asarray(actual, dtype=np.float64)
    forecast = np.asarray(forecast, dtype=np.float64)
    n_series = len(data.series_ids)
    if actual.ndim != 2 or actual.shape != forecast.shape or actual.shape[0] != n_series or actual.shape[1] == 0:
        raise ValueError("actual and forecast must have matching nonempty (series, horizon) shapes")
    if not np.isfinite(actual).all() or not np.isfinite(forecast).all():
        raise ValueError("actual and forecast must contain only finite values")
    if forecast_start < 28 or forecast_start + actual.shape[1] > data.values.shape[1]:
        raise ValueError("forecast_start must leave 28 historical days and a complete evaluation horizon")

    scale_sq = np.full(n_series, np.nan, dtype=np.float64)
    for offset in range(0, n_series, 512):
        history = np.asarray(data.values[offset:offset + 512, :forecast_start], dtype=np.float64)
        if not np.isfinite(history).all():
            raise ValueError("historical sales must contain only finite values")
        started = history != 0
        has_sales = started.any(axis=1)
        first = started.argmax(axis=1)
        differences = np.diff(history, axis=1)
        eligible = np.arange(forecast_start - 1)[None, :] >= first[:, None]
        counts = eligible.sum(axis=1)
        squared_sum = np.sum(np.square(differences) * eligible, axis=1)
        np.divide(squared_sum, counts, out=scale_sq[offset:offset + len(history)], where=has_sales & (counts > 0))

    bottom_indices = np.asarray(next(iter(data.level_indices.values())), dtype=np.int64)
    sales = np.asarray(data.values[bottom_indices, forecast_start - 28:forecast_start], dtype=np.float64)
    prices = np.asarray(data.prices[bottom_indices, forecast_start - 28:forecast_start], dtype=np.float64)
    if not np.isfinite(sales).all() or np.any(sales < 0):
        raise ValueError("weight-period sales must be finite and nonnegative")
    valid_prices = np.isfinite(prices) & (prices > 0)
    if np.any((sales > 0) & ~valid_prices):
        raise ValueError("cannot calculate M5 revenue weights: positive sales have missing or nonpositive prices")
    revenue = np.zeros(n_series, dtype=np.float64)
    revenue[bottom_indices] = (sales * np.where(valid_prices, prices, 0.0)).sum(axis=1)
    is_bottom = np.zeros(n_series, dtype=bool)
    is_bottom[bottom_indices] = True
    for parent_index, child_indices in sorted(data.child_map, key=lambda pair: pair[0]):
        if not is_bottom[parent_index]:
            revenue[parent_index] = revenue[child_indices].sum()

    errors = np.mean(np.square(actual - forecast), axis=1)
    level_scores = []
    for indices in data.level_indices.values():
        indices = np.asarray(indices, dtype=np.int64)
        positive = indices[revenue[indices] > 0]
        if not len(positive):
            raise ValueError("cannot calculate M5 weights for a level with zero revenue")
        if np.any(~np.isfinite(scale_sq[positive]) | (scale_sq[positive] <= 0)):
            raise ValueError("cannot calculate M5 RMSSE: a positive-weight series has an undefined or zero scale")
        weights = revenue[positive] / revenue[positive].sum()
        level_scores.append(float(np.dot(weights, np.sqrt(errors[positive] / scale_sq[positive]))))
    if not level_scores:
        raise ValueError("the hierarchy must contain at least one level")
    return float(np.mean(level_scores))


def normalized_coherence_error(forecast: np.ndarray, data: M5Data) -> float:
    if not data.child_map:
        return 0.0
    parent_indices = np.fromiter((parent for parent, _ in data.child_map), dtype=np.int64)
    child_counts = np.fromiter((len(children) for _, children in data.child_map), dtype=np.int64)
    parent_slots = np.repeat(np.arange(len(data.child_map), dtype=np.int64), child_counts)
    child_indices = np.concatenate([children for _, children in data.child_map])
    child_sums = np.zeros((len(data.child_map), forecast.shape[1]), dtype=np.float64)
    np.add.at(child_sums, parent_slots, forecast[child_indices])
    residual = forecast[parent_indices] - child_sums
    scales = np.maximum(data.scales[parent_indices], 1e-8)
    return float((np.abs(residual) / scales[:, None]).mean())


def summarize(actual: np.ndarray, forecast: np.ndarray, data: M5Data, *,
              forecast_start: int | None = None) -> dict[str, float]:
    result = {
        "wrmsse_proxy": revenue_weighted_wrmsse_proxy(actual, forecast, data),
        "nce": normalized_coherence_error(forecast, data),
    }
    result.update({f"rmsse_{level}": score for level, score in rmsse_by_level(actual, forecast, data).items()})
    if forecast_start is not None:
        result["wrmsse_m5_style"] = m5_wrmsse(actual, forecast, data, forecast_start)
        result["m5_forecast_start_day"] = float(forecast_start + 1)
    return result