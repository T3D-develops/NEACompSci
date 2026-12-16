"""Before-fire baseline (Design 6.3 BaselineSelector, 7.4 Baseline selection).

Looks 1 to 3 years before the fire, at the same time of year (within 30 days
either side), so the baseline and the after-fire image show the vegetation at
the same season. Usable scenes from the first year that has any are combined
with a per-pixel median.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable

import numpy as np

from stack import ProcessingError, SceneStack

# A scene must have at least this fraction of valid pixels to be used (Design 7.4).
MIN_VALID_FRACTION = 0.5


@dataclass
class Baseline:
    """The baseline stack and the image dates it was made from."""

    stack: SceneStack
    dates: list[str]
    scene_ids: list[str]


def same_day_other_year(day: date, years_back: int) -> date:
    """The same calendar day in an earlier year (29 February becomes 28 February)."""
    try:
        return day.replace(year=day.year - years_back)
    except ValueError:
        return day.replace(year=day.year - years_back, day=28)


class BaselineSelector:
    """Finds and builds the before-fire baseline."""

    def __init__(self, years_back: int = 3, doy_window: int = 30) -> None:
        self.years_back = years_back
        self.doy_window = doy_window

    def windows(self, fire_day: date) -> list[tuple[date, date]]:
        """Search windows, nearest year first."""
        result = []
        for years in range(1, self.years_back + 1):
            centre = same_day_other_year(fire_day, years)
            result.append((centre - timedelta(days=self.doy_window),
                           centre + timedelta(days=self.doy_window)))
        return result

    def select(self, fire_day: date,
               find_scenes: Callable[[date, date], list[tuple[object, SceneStack]]]
               ) -> Baseline | None:
        """Baseline for a fire day, or None if no year has a usable scene.

        find_scenes(start, end) returns (record, stack) pairs for that window.
        """
        for start, end in self.windows(fire_day):
            usable = [(record, stack) for record, stack in find_scenes(start, end)
                      if stack.valid_fraction() >= MIN_VALID_FRACTION]
            if usable:
                stack = self.composite([stack for _, stack in usable])
                return Baseline(
                    stack=stack,
                    dates=sorted(record.acq_date for record, _ in usable),
                    scene_ids=[record.scene_id for record, _ in usable],
                )
        return None

    @staticmethod
    def composite(stacks: list[SceneStack]) -> SceneStack:
        """Per-pixel median of each band, ignoring pixels that are not valid."""
        if not stacks:
            raise ProcessingError("There are no scenes to combine.")
        first = stacks[0]
        for other in stacks[1:]:
            if other.order != first.order or other.bands.shape != first.bands.shape:
                raise ProcessingError("Baseline scenes are not on the same grid.")
            if other.band_names != first.band_names:
                raise ProcessingError("Baseline scenes do not have the same bands.")
        if len(stacks) == 1:
            return first

        # (scenes, bands, rows, columns), with NaN where a scene is not valid.
        data = np.stack([np.where(s.valid_mask, s.bands, np.nan) for s in stacks])
        valid = np.any([s.valid_mask for s in stacks], axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN pixels
            median = np.nanmedian(data, axis=0)
        median = np.nan_to_num(median, nan=0.0)
        return SceneStack(bands=median, band_names=first.band_names, valid_mask=valid,
                          transform=first.transform, resolution=first.resolution,
                          order=first.order)
