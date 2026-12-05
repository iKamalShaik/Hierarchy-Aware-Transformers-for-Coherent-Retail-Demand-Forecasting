"""Hard bottom-up forecast reconciliation."""

from __future__ import annotations

import numpy as np
from typing import Protocol


class ReconciliationHierarchy(Protocol):
    level_indices: dict[str, np.ndarray]
    child_map: list[tuple[int, np.ndarray]]


def bottom_up(forecast: np.ndarray, data: ReconciliationHierarchy) -> np.ndarray:
    """Replace each aggregate forecast with the sum of its reconciled children."""
    reconciled = np.array(forecast, dtype=np.float64, copy=True)
    level_names = list(data.level_indices)
    for level in level_names[1:]:
        level_indices = set(data.level_indices[level].tolist())
        for parent_index, child_indices in data.child_map:
            if parent_index in level_indices:
                reconciled[parent_index] = reconciled[child_indices].sum(axis=0)
    return reconciled