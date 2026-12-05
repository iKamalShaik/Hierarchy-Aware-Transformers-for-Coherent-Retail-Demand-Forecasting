"""M5 data loading, hierarchy construction, and rolling-window examples."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd


LOOKBACK = 56
HORIZON = 28
LEVEL_NAMES = ("item", "department", "category", "store")
FULL_M5_LEVEL_GROUPS = (
    ("item_state", ("item_id", "dept_id", "cat_id", "state_id")),
    ("item", ("item_id", "dept_id", "cat_id")),
    ("store_department", ("store_id", "state_id", "dept_id", "cat_id")),
    ("store_category", ("store_id", "state_id", "cat_id")),
    ("state_department", ("state_id", "dept_id", "cat_id")),
    ("state_category", ("state_id", "cat_id")),
    ("department", ("dept_id", "cat_id")),
    ("category", ("cat_id",)),
    ("store", ("store_id", "state_id")),
    ("state", ("state_id",)),
    ("total", ()),
)
FULL_M5_LEVEL_NAMES = ("item_store", *(name for name, _ in FULL_M5_LEVEL_GROUPS))
STATIC_FIELDS = ("item_id", "dept_id", "cat_id", "store_id", "state_id", "level")


class ChronologicalSplits(TypedDict):
    train_days: int
    validation_start: int
    test_start: int
    train_starts: np.ndarray
    validation_origin: int
    test_origin: int


def chronological_splits(
    n_days: int, lookback: int = LOOKBACK, horizon: int = HORIZON,
    validation_days: int = HORIZON, test_days: int = HORIZON,
) -> ChronologicalSplits:
    """Return day counts and zero-based rolling-window origins without overlap leakage."""
    train_days = n_days - validation_days - test_days
    if train_days < lookback + horizon:
        raise ValueError("Not enough days for the requested train/validation/test split")
    validation_start = train_days - lookback
    test_start = train_days + validation_days - lookback
    train_starts = np.arange(train_days - lookback - horizon + 1, dtype=np.int64)
    return {
        "train_days": train_days,
        "validation_start": validation_start,
        "test_start": test_start,
        "train_starts": train_starts,
        "validation_origin": validation_start,
        "test_origin": test_start,
    }


@dataclass
class M5Data:
    series_ids: list[str]
    metadata: pd.DataFrame
    values: np.ndarray
    prices: np.ndarray
    calendar_features: np.ndarray
    static_ids: dict[str, np.ndarray]
    embedding_sizes: dict[str, int]
    child_map: list[tuple[int, np.ndarray]]
    level_indices: dict[str, np.ndarray]
    splits: ChronologicalSplits
    scales: np.ndarray
    price_scale: float
    lookback: int = LOOKBACK
    horizon: int = HORIZON

    @classmethod
    def load(cls, data_dir: str | Path, store_id: str | None = "CA_1", *,
             lookback: int = LOOKBACK, horizon: int = HORIZON) -> "M5Data":
        data_dir = Path(data_dir)
        sales_path = data_dir / "sales_train_evaluation.csv"
        calendar_path = data_dir / "calendar.csv"
        prices_path = data_dir / "sell_prices.csv"
        for path in (sales_path, calendar_path, prices_path):
            if not path.exists():
                raise FileNotFoundError(f"Required M5 file not found: {path}")
        if store_id is None or str(store_id).strip().upper() in {"ALL", "ALL_STORES"}:
            return cls._load_full_dataset(data_dir, sales_path, calendar_path, prices_path, lookback, horizon)

        calendar = pd.read_csv(calendar_path)
        calendar["day_number"] = calendar["d"].str.removeprefix("d_").astype(int)
        calendar = calendar.sort_values("day_number")
        sales_columns = set(pd.read_csv(sales_path, nrows=0).columns)
        day_columns = [f"d_{day}" for day in calendar["day_number"] if f"d_{day}" in sales_columns]
        calendar = calendar.loc[calendar["d"].isin(day_columns)].reset_index(drop=True)
        use_columns = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id", *day_columns]
        sales_parts = []
        for chunk in pd.read_csv(sales_path, usecols=use_columns, chunksize=512):
            selected = chunk.loc[chunk["store_id"] == store_id]
            if not selected.empty:
                sales_parts.append(selected)
        if not sales_parts:
            raise ValueError(f"No sales rows found for store {store_id!r}")
        bottom = pd.concat(sales_parts, ignore_index=True).sort_values("item_id").reset_index(drop=True).copy()
        bottom_values = bottom[day_columns].to_numpy(dtype=np.float32)
        n_days = bottom_values.shape[1]
        splits = chronological_splits(n_days, lookback=lookback, horizon=horizon, validation_days=horizon, test_days=horizon)
        train_days = int(splits["train_days"])

        bottom_meta = bottom[["id", *STATIC_FIELDS[:-1]]].copy()
        bottom_meta["level"] = "item"
        value_parts = [bottom_values]
        metadata_parts = [bottom_meta]

        for level_name, group_fields, id_field in (
            ("department", ["dept_id", "cat_id", "store_id", "state_id"], "dept_id"),
            ("category", ["cat_id", "store_id", "state_id"], "cat_id"),
        ):
            grouped = bottom.groupby(group_fields, sort=True, observed=True)[day_columns].sum().reset_index()
            records = grouped[group_fields].copy()
            records["id"] = records[id_field].astype(str) + "_" + store_id
            records["item_id"] = None
            if level_name == "department":
                records["dept_id"] = grouped["dept_id"]
                records["cat_id"] = grouped["cat_id"]
            else:
                records["dept_id"] = None
                records["cat_id"] = grouped["cat_id"]
            records["store_id"] = store_id
            records["state_id"] = grouped["state_id"]
            records["level"] = level_name
            metadata_parts.append(records[["id", *STATIC_FIELDS]])
            value_parts.append(grouped[day_columns].to_numpy(dtype=np.float32))

        store_meta = pd.DataFrame([{
            "id": store_id,
            "item_id": None,
            "dept_id": None,
            "cat_id": None,
            "store_id": store_id,
            "state_id": str(bottom["state_id"].iloc[0]),
            "level": "store",
        }])
        metadata_parts.append(store_meta)
        value_parts.append(bottom_values.sum(axis=0, keepdims=True))
        metadata = pd.concat(metadata_parts, ignore_index=True)
        values = np.concatenate(value_parts, axis=0)
        series_ids = metadata["id"].astype(str).tolist()
        id_to_index = {series_id: index for index, series_id in enumerate(series_ids)}

        child_groups: dict[str, list[int]] = {}
        for index, row in metadata.iloc[:len(bottom)].iterrows():
            parent_id = f"{row['dept_id']}_{store_id}"
            child_groups.setdefault(parent_id, []).append(index)
        for index, row in metadata.iloc[len(bottom):].iterrows():
            if row["level"] == "department":
                parent_id = f"{row['cat_id']}_{store_id}"
            elif row["level"] == "category":
                parent_id = store_id
            else:
                continue
            child_groups.setdefault(parent_id, []).append(index)
        child_map = [
            (id_to_index[parent_id], np.asarray(children, dtype=np.int64))
            for parent_id, children in child_groups.items()
        ]

        price_parts = []
        for chunk in pd.read_csv(
            prices_path,
            usecols=["store_id", "item_id", "wm_yr_wk", "sell_price"],
            chunksize=250_000,
        ):
            selected = chunk.loc[chunk["store_id"] == store_id, ["item_id", "wm_yr_wk", "sell_price"]]
            if not selected.empty:
                price_parts.append(selected)
        price_rows = pd.concat(price_parts, ignore_index=True) if price_parts else pd.DataFrame(
            columns=["item_id", "wm_yr_wk", "sell_price"]
        )
        weeks = calendar["wm_yr_wk"].to_numpy()
        if price_rows.empty:
            bottom_prices = np.full((len(bottom), n_days), np.nan, dtype=np.float32)
        else:
            weekly = price_rows.pivot_table(
                index="item_id", columns="wm_yr_wk", values="sell_price", aggfunc="last"
            ) 
            weekly = weekly.reindex(index=bottom["item_id"], columns=pd.Index(weeks).unique())
            week_lookup = {week: column for column, week in enumerate(weekly.columns)}
            column_indices = np.asarray([week_lookup.get(week, -1) for week in weeks])
            safe_indices = np.maximum(column_indices, 0)
            bottom_prices = weekly.to_numpy(dtype=np.float32)[:, safe_indices]
            bottom_prices[:, column_indices < 0] = np.nan

        prices = np.full(values.shape, np.nan, dtype=np.float32)
        prices[:len(bottom)] = bottom_prices
        for level_name in LEVEL_NAMES[1:]:
            level_indices = np.flatnonzero(metadata["level"].to_numpy() == level_name)
            for parent_index, child_indices in child_map:
                if parent_index in level_indices:
                    children = prices[child_indices]
                    valid_count = np.isfinite(children).sum(axis=0)
                    prices[parent_index] = np.divide(
                        np.nansum(children, axis=0), valid_count,
                        out=np.full(n_days, np.nan, dtype=np.float32), where=valid_count > 0,
                    )

        calendar_features = cls._make_calendar_features(calendar)
        vocabularies: dict[str, dict[str, int]] = {}
        static_ids: dict[str, np.ndarray] = {}
        embedding_sizes: dict[str, int] = {}
        for field in STATIC_FIELDS:
            labels = metadata[field].fillna("__UNK__").astype(str)
            vocabulary = {"__UNK__": 0}
            for label in labels:
                if label not in vocabulary:
                    vocabulary[label] = len(vocabulary)
            vocabularies[field] = vocabulary
            static_ids[field] = labels.map(vocabulary).to_numpy(dtype=np.int64)
            embedding_sizes[field] = len(vocabulary)

        level_indices = {
            level: np.flatnonzero(metadata["level"].to_numpy() == level)
            for level in LEVEL_NAMES
        }
        scales = np.maximum(values[:, :train_days].mean(axis=1), 1.0).astype(np.float32)
        observed_training_prices = bottom_prices[:, :train_days]
        valid_prices = observed_training_prices[np.isfinite(observed_training_prices) & (observed_training_prices > 0)]
        price_scale = float(np.median(valid_prices)) if valid_prices.size else 1.0
        return cls(
            series_ids, metadata, values, prices, calendar_features, static_ids,
            embedding_sizes, child_map, level_indices, splits, scales, price_scale, lookback, horizon,
        )

    @classmethod
    def _load_full_dataset(
        cls,
        data_dir: Path,
        sales_path: Path,
        calendar_path: Path,
        prices_path: Path,
        lookback: int,
        horizon: int,
    ) -> "M5Data":
        calendar = pd.read_csv(calendar_path)
        calendar["day_number"] = calendar["d"].str.removeprefix("d_").astype(int)
        calendar = calendar.sort_values("day_number")
        sales_columns = set(pd.read_csv(sales_path, nrows=0).columns)
        day_columns = [f"d_{day}" for day in calendar["day_number"] if f"d_{day}" in sales_columns]
        calendar = calendar.loc[calendar["d"].isin(day_columns)].reset_index(drop=True)
        use_columns = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id", *day_columns]
        sales_parts = list(pd.read_csv(sales_path, usecols=use_columns, chunksize=512))
        if not sales_parts:
            raise ValueError("No M5 sales rows found")
        bottom = pd.concat(sales_parts, ignore_index=True)
        bottom = bottom.sort_values(["store_id", "item_id"]).reset_index(drop=True).copy()
        bottom_values = bottom[day_columns].to_numpy(dtype=np.float32)
        n_days = bottom_values.shape[1]
        splits = chronological_splits(n_days, lookback=lookback, horizon=horizon, validation_days=horizon, test_days=horizon)
        train_days = int(splits["train_days"])

        bottom_meta = bottom[["id", *STATIC_FIELDS[:-1]]].copy()
        bottom_meta["level"] = "item_store"
        metadata_parts = [bottom_meta]
        value_parts = [bottom_values]
        child_map: list[tuple[int, np.ndarray]] = []
        next_index = len(bottom)

        for level_name, group_fields in FULL_M5_LEVEL_GROUPS:
            if group_fields:
                grouped = bottom.groupby(
                    list(group_fields), sort=True, observed=True
                )[day_columns].sum().reset_index()
                grouped_keys = [
                    tuple(str(value) for value in row)
                    for row in grouped[list(group_fields)].itertuples(index=False, name=None)
                ]
                children_by_key: dict[tuple[str, ...], list[int]] = {}
                for child_index, row in enumerate(
                    bottom[list(group_fields)].itertuples(index=False, name=None)
                ):
                    key = tuple(str(value) for value in row)
                    children_by_key.setdefault(key, []).append(child_index)
                grouped_values = grouped[day_columns].to_numpy(dtype=np.float32)
                records = grouped[list(group_fields)].copy()
            else:
                grouped_keys = [()]
                children_by_key = {(): list(range(len(bottom)))}
                grouped_values = bottom_values.sum(axis=0, keepdims=True)
                records = pd.DataFrame(index=[0])

            for field in STATIC_FIELDS[:-1]:
                if field not in records:
                    records[field] = None
            records["id"] = [
                f"{level_name}__{'__'.join(key) if key else 'all'}"
                for key in grouped_keys
            ]
            records["level"] = level_name
            records = records[["id", *STATIC_FIELDS]]
            for offset, key in enumerate(grouped_keys):
                child_map.append((next_index + offset, np.asarray(children_by_key[key], dtype=np.int64)))
            metadata_parts.append(records)
            value_parts.append(grouped_values)
            next_index += len(records)

        metadata = pd.concat(metadata_parts, ignore_index=True)
        values = np.concatenate(value_parts, axis=0)
        series_ids = metadata["id"].astype(str).tolist()

        price_parts = []
        for chunk in pd.read_csv(
            prices_path,
            usecols=["store_id", "item_id", "wm_yr_wk", "sell_price"],
            chunksize=250_000,
        ):
            price_parts.append(chunk)
        price_rows = pd.concat(price_parts, ignore_index=True) if price_parts else pd.DataFrame(
            columns=["store_id", "item_id", "wm_yr_wk", "sell_price"]
        )
        weeks = calendar["wm_yr_wk"].to_numpy()
        if price_rows.empty:
            bottom_prices = np.full((len(bottom), n_days), np.nan, dtype=np.float32)
        else:
            weekly = price_rows.pivot_table(
                index=["store_id", "item_id"],
                columns="wm_yr_wk",
                values="sell_price",
                aggfunc="last",
            )
            bottom_price_index = pd.MultiIndex.from_frame(bottom[["store_id", "item_id"]])
            weekly = weekly.reindex(index=bottom_price_index, columns=pd.Index(weeks).unique())
            week_lookup = {week: column for column, week in enumerate(weekly.columns)}
            column_indices = np.asarray([week_lookup.get(week, -1) for week in weeks])
            safe_indices = np.maximum(column_indices, 0)
            bottom_prices = weekly.to_numpy(dtype=np.float32)[:, safe_indices]
            bottom_prices[:, column_indices < 0] = np.nan

        prices = np.full(values.shape, np.nan, dtype=np.float32)
        prices[:len(bottom)] = bottom_prices
        for parent_index, child_indices in child_map:
            children = prices[child_indices]
            valid_count = np.isfinite(children).sum(axis=0)
            prices[parent_index] = np.divide(
                np.nansum(children, axis=0),
                valid_count,
                out=np.full(n_days, np.nan, dtype=np.float32),
                where=valid_count > 0,
            )

        calendar_features = cls._make_calendar_features(calendar, include_all_snap=True)
        static_ids: dict[str, np.ndarray] = {}
        embedding_sizes: dict[str, int] = {}
        for field in STATIC_FIELDS:
            labels = metadata[field].fillna("__UNK__").astype(str)
            vocabulary = {"__UNK__": 0}
            for label in labels:
                if label not in vocabulary:
                    vocabulary[label] = len(vocabulary)
            static_ids[field] = labels.map(vocabulary).to_numpy(dtype=np.int64)
            embedding_sizes[field] = len(vocabulary)

        level_indices = {
            level: np.flatnonzero(metadata["level"].to_numpy() == level)
            for level in FULL_M5_LEVEL_NAMES
        }
        scales = np.maximum(values[:, :train_days].mean(axis=1), 1.0).astype(np.float32)
        observed_training_prices = bottom_prices[:, :train_days]
        valid_prices = observed_training_prices[
            np.isfinite(observed_training_prices) & (observed_training_prices > 0)
        ]
        price_scale = float(np.median(valid_prices)) if valid_prices.size else 1.0
        return cls(
            series_ids, metadata, values, prices, calendar_features, static_ids,
            embedding_sizes, child_map, level_indices, splits, scales, price_scale, lookback, horizon,
        )

    @staticmethod
    def _make_calendar_features(calendar: pd.DataFrame, include_all_snap: bool = False) -> np.ndarray:
        weekday = calendar["wday"].to_numpy(dtype=np.float32)
        month = calendar["month"].to_numpy(dtype=np.float32)
        features = [
            np.sin(2 * np.pi * weekday / 7),
            np.cos(2 * np.pi * weekday / 7),
            np.sin(2 * np.pi * month / 12),
            np.cos(2 * np.pi * month / 12),
            calendar["event_name_1"].notna().to_numpy(dtype=np.float32),
            calendar["event_name_2"].notna().to_numpy(dtype=np.float32),
        ]
        snap_columns = ("snap_CA", "snap_TX", "snap_WI") if include_all_snap else ("snap_CA",)
        features.extend(calendar[column].to_numpy(dtype=np.float32) for column in snap_columns if column in calendar)
        return np.column_stack(features).astype(np.float32)

    def example(self, start: int, variant: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        end = start + self.lookback
        target_end = end + self.horizon
        if start < 0 or target_end > self.values.shape[1]:
            raise IndexError(f"Rolling window is outside the available days: start={start}, lookback={self.lookback}, horizon={self.horizon}, available_days={self.values.shape[1]}.")
        demand = self.values[:, start:end] / self.scales[:, None]
        if variant == "M1":
            history = demand[..., None]
            future = None
        else:
            raw_prices = self.prices[:, start:end]
            has_price = np.isfinite(raw_prices)
            normalized_price = np.nan_to_num(raw_prices / self.price_scale, nan=0.0, posinf=0.0, neginf=0.0)
            history = np.concatenate((
                demand[..., None],
                normalized_price[..., None],
                has_price.astype(np.float32)[..., None],
                np.broadcast_to(self.calendar_features[None, start:end], (len(self.series_ids), self.lookback, self.calendar_features.shape[1])),
            ), axis=-1)
            future = self.calendar_features[end:target_end]
        target = self.values[:, end:target_end] / self.scales[:, None]
        return history.astype(np.float32), target.astype(np.float32), future