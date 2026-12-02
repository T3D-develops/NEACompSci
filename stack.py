"""Analysis-ready bands for one scene (Design 6.3 SceneStack, 8 stack).

Also holds the shared pixels to hectares sub-procedure (Design 6.1), used by
severity classification, vectorisation and reporting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class ProcessingError(RuntimeError):
    """Raised when imagery cannot be processed or compared."""


# Pixel size in metres for each resampling order (Design 8).
RESOLUTION_M = {"aggregate_20m": 20.0, "upsample_10m": 10.0}

_M2_PER_HA = 10_000.0


def pixel_ha(resolution_m: float) -> float:
    """Area of one square pixel in hectares (0.04 at 20 m, 0.01 at 10 m)."""
    return resolution_m * resolution_m / _M2_PER_HA


def pixels_to_ha(count: int | float, resolution_m: float) -> float:
    """Convert a pixel count to hectares."""
    return float(count) * pixel_ha(resolution_m)


@dataclass
class SceneStack:
    """Bands of one scene on one grid, with a valid-pixel mask."""

    bands: np.ndarray  # float32 reflectance, (bands, rows, columns)
    band_names: tuple[str, ...]  # keys from the sensor band_map, e.g. ("nir", "swir2")
    valid_mask: np.ndarray  # bool, (rows, columns), False where not usable
    transform: object = None  # grid position, set by preprocessing
    resolution: float = 20.0  # metres
    order: str = "aggregate_20m"  # or "upsample_10m"

    def __post_init__(self) -> None:
        self.bands = np.asarray(self.bands, dtype=np.float32)
        self.valid_mask = np.asarray(self.valid_mask, dtype=bool)
        self.band_names = tuple(self.band_names)
        if self.bands.ndim != 3:
            raise ProcessingError("Bands must be stacked as (bands, rows, columns).")
        if len(self.band_names) != self.bands.shape[0]:
            raise ProcessingError("There must be one band name for each band.")
        if self.valid_mask.shape != self.bands.shape[1:]:
            raise ProcessingError("The valid-pixel mask does not match the band grid.")
        if self.order not in RESOLUTION_M:
            raise ProcessingError(
                "Map detail must be 'aggregate_20m' (20 m) or 'upsample_10m' (10 m)."
            )

    def band(self, name: str) -> np.ndarray:
        """One band by name, as a 2D array."""
        if name not in self.band_names:
            raise ProcessingError(f"The scene has no '{name}' band.")
        return self.bands[self.band_names.index(name)]

    def valid_fraction(self) -> float:
        """Fraction of pixels that are usable, from 0 to 1."""
        if self.valid_mask.size == 0:
            return 0.0
        return float(self.valid_mask.mean())

    @property
    def pixel_ha(self) -> float:
        """Area of one pixel in hectares."""
        return pixel_ha(self.resolution)
