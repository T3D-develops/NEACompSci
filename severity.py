"""Severity classification (Design 6.3 SeverityClassifier, 7.6, module D).

Classes (Design 8): 0 regrowth high, 1 regrowth low, 2 unburnt, 3 low,
4 moderate-low, 5 moderate-high, 6 high, 255 no data. Burnt regions smaller
than the minimum mapping unit are set to unburnt, then small unburnt holes
inside a burn are filled.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

import validation
from config import DEFAULT_CLASS_BOUNDS
from stack import pixel_ha

REGROWTH_HIGH = 0
REGROWTH_LOW = 1
UNBURNT = 2
LOW = 3
MODERATE_LOW = 4
MODERATE_HIGH = 5
HIGH = 6
NO_DATA = 255

BURNT_CLASSES = (LOW, MODERATE_LOW, MODERATE_HIGH, HIGH)

CLASS_NAMES = {
    REGROWTH_HIGH: "Regrowth high",
    REGROWTH_LOW: "Regrowth low",
    UNBURNT: "Unburnt",
    LOW: "Low",
    MODERATE_LOW: "Moderate-low",
    MODERATE_HIGH: "Moderate-high",
    HIGH: "High",
    NO_DATA: "No data",
}

_STEPS_4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
_STEPS_8 = _STEPS_4 + ((-1, -1), (-1, 1), (1, -1), (1, 1))


def mmu_pixels(mmu_ha: float, resolution_m: float) -> int:
    """Minimum mapping unit in whole pixels, rounded up (0.5 ha is 13 at 20 m)."""
    return max(1, math.ceil(round(mmu_ha / pixel_ha(resolution_m), 6)))


def label_regions(mask: np.ndarray, connectivity: int = 8) -> tuple[np.ndarray, list[int]]:
    """Label connected True regions with a breadth-first flood fill.

    Returns a label array (0 for background, 1 upwards for regions) and a list
    of region sizes in pixels, where sizes[k] is the size of region k.
    """
    if connectivity == 8:
        steps = _STEPS_8
    elif connectivity == 4:
        steps = _STEPS_4
    else:
        raise ValueError("Connectivity must be 4 or 8.")

    mask = np.asarray(mask, dtype=bool)
    rows, cols = mask.shape
    # Python lists are much faster than NumPy for single-pixel access.
    grid = mask.tolist()
    labels = [[0] * cols for _ in range(rows)]
    sizes = [0]

    start_rows, start_cols = np.nonzero(mask)
    for row, col in zip(start_rows.tolist(), start_cols.tolist()):
        if labels[row][col]:
            continue
        current = len(sizes)
        labels[row][col] = current
        queue = deque([(row, col)])
        size = 0
        while queue:
            r, c = queue.popleft()
            size += 1
            for dr, dc in steps:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < rows and 0 <= nc < cols):
                    continue
                if grid[nr][nc] and not labels[nr][nc]:
                    labels[nr][nc] = current
                    queue.append((nr, nc))
        sizes.append(size)

    return np.array(labels, dtype=np.int32).reshape(rows, cols), sizes


class SeverityClassifier:
    """Turns a dNBR raster into a cleaned severity class raster."""

    def __init__(self, bounds: list[float] | None = None, mmu_px: int = 13) -> None:
        self.bounds = validation.validate_class_bounds(
            list(DEFAULT_CLASS_BOUNDS) if bounds is None else list(bounds)
        )
        if int(mmu_px) < 1:
            raise validation.ValidationError(
                "The minimum mapping unit must be at least 1 pixel."
            )
        self.mmu_px = int(mmu_px)

    @classmethod
    def from_config(cls, config, resolution_m: float) -> "SeverityClassifier":
        """Build from the saved settings and the pixel size in metres."""
        return cls(bounds=config.class_bounds,
                   mmu_px=mmu_pixels(config.mmu_ha, resolution_m))

    def classify(self, dnbr: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
        """Class raster (uint8). NaN, invalid or out-of-range pixels are 255."""
        dnbr = np.asarray(dnbr, dtype=np.float32)
        # Compare in float32 so a value equal to a boundary lands in the right class.
        bounds = np.array(self.bounds, dtype=np.float32)
        lowest, highest = bounds[0], bounds[-1]
        inside = np.isfinite(dnbr) & (dnbr >= lowest) & (dnbr <= highest)
        if valid_mask is not None:
            inside &= np.asarray(valid_mask, dtype=bool)

        classes = np.full(dnbr.shape, NO_DATA, dtype=np.uint8)
        # Each class runs from its lower bound up to the next; the top bound is included.
        index = np.searchsorted(bounds, dnbr[inside], side="right") - 1
        classes[inside] = np.minimum(index, HIGH).astype(np.uint8)
        return classes

    def apply_mmu(self, classes: np.ndarray) -> np.ndarray:
        """Remove burnt regions below the MMU, then fill small unburnt holes."""
        result = np.array(classes, dtype=np.uint8, copy=True)

        # Burnt regions use 8-connectivity, so diagonal pixels join one burn.
        burnt = np.isin(result, BURNT_CLASSES)
        labels, sizes = label_regions(burnt, connectivity=8)
        too_small = np.array(sizes) < self.mmu_px
        too_small[0] = False
        result[too_small[labels]] = UNBURNT

        return self._fill_holes(result)

    def _fill_holes(self, classes: np.ndarray) -> np.ndarray:
        """Fill unburnt regions below the MMU that are fully enclosed by burnt pixels.

        A hole takes the most common burnt class around its edge. Holes use
        4-connectivity, the partner of the 8-connectivity used for burns.
        """
        labels, sizes = label_regions(classes == UNBURNT, connectivity=4)
        rows, cols = classes.shape
        # The border counts as no data, so regions touching the edge are never holes.
        padded = np.pad(classes, 1, constant_values=NO_DATA)

        neighbour_counts: dict[int, dict[int, int]] = {}
        for dr, dc in _STEPS_4:
            neighbour = padded[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
            edge = (labels > 0) & (neighbour != UNBURNT)
            for region, value in zip(labels[edge].tolist(), neighbour[edge].tolist()):
                counts = neighbour_counts.setdefault(region, {})
                counts[value] = counts.get(value, 0) + 1

        fill = np.zeros(len(sizes), dtype=bool)
        fill_class = np.zeros(len(sizes), dtype=np.uint8)
        for region, counts in neighbour_counts.items():
            if sizes[region] >= self.mmu_px:
                continue
            if all(value in BURNT_CLASSES for value in counts):
                fill[region] = True
                # Ties go to the more severe class.
                fill_class[region] = max(counts, key=lambda value: (counts[value], value))

        result = classes.copy()
        holes = fill[labels]
        result[holes] = fill_class[labels][holes]
        return result

    def run(self, dnbr: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
        """Classify a dNBR raster and apply the minimum mapping unit."""
        return self.apply_mmu(self.classify(dnbr, valid_mask))
