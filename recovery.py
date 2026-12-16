"""Recovery tracking (Design 6.3 RecoveryTracker, 7.8 Recovery tracking).

d = mean NBR over the burn - mean NBR over an unburnt control area.
recovery % = (d(t) - d(post-fire)) / (d(pre-fire) - d(post-fire)) x 100,
so 0% is the state just after the fire and 100% means the burn again matches
the control area the way it did before the fire.

The design has the user draw the control area. This version picks it
automatically: unburnt pixels in the area that are not right next to the burn.
"""

from __future__ import annotations

from datetime import date

import numpy as np

from stack import ProcessingError

MIN_VALID_FRACTION = 0.5  # each area must be at least this clear in a scene (Design 7.8)
MIN_CONTROL_VALID = 0.8  # the control area must be this clear after the fire (Design 9)
NO_SIGNAL = 1e-3  # d(pre) and d(post) closer than this count as equal


def grow(mask: np.ndarray, pixels: int) -> np.ndarray:
    """Grow a True region outwards by a number of pixels (8-connected)."""
    result = np.asarray(mask, dtype=bool).copy()
    for _ in range(pixels):
        padded = np.pad(result, 1, constant_values=False)
        rows, cols = result.shape
        grown = result.copy()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                grown |= padded[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
        result = grown
    return result


def auto_control(unburnt: np.ndarray, burnt: np.ndarray, gap_px: int = 3) -> np.ndarray:
    """Control area: unburnt pixels at least gap_px pixels away from the burn."""
    control = np.asarray(unburnt, dtype=bool) & ~grow(burnt, gap_px)
    if not control.any():
        raise ProcessingError(
            "There is no unburnt ground in the area to compare the burn with. "
            "Make the area larger."
        )
    return control


class RecoveryTracker:
    """Builds the recovery series for one burn."""

    def __init__(self, burnt: np.ndarray, control: np.ndarray) -> None:
        self.burnt = np.asarray(burnt, dtype=bool)
        self.control = np.asarray(control, dtype=bool)
        if (self.burnt & self.control).any():
            raise ProcessingError("The control area overlaps the burn.")
        if not self.burnt.any():
            raise ProcessingError("There is no burnt area to track.")
        self.d_pre: float | None = None
        self.d_post: float | None = None
        self.series: list[tuple[date, float, float]] = []

    def difference(self, nbr: np.ndarray) -> float | None:
        """d for one NBR raster, or None if either area is less than half clear."""
        clear = np.isfinite(nbr)
        for area in (self.burnt, self.control):
            if clear[area].mean() < MIN_VALID_FRACTION:
                return None
        return float(np.mean(nbr[self.burnt & clear]) - np.mean(nbr[self.control & clear]))

    def set_reference(self, nbr_pre: np.ndarray, nbr_post: np.ndarray) -> None:
        """Set d(pre-fire) and d(post-fire). Raises if there is no burn signal."""
        d_pre = self.difference(nbr_pre)
        d_post = self.difference(nbr_post)
        if d_pre is None or d_post is None:
            raise ProcessingError(
                "The before-fire or after-fire image is too cloudy over the burn "
                "or the control area."
            )
        if abs(d_pre - d_post) < NO_SIGNAL:
            raise ProcessingError("No burn signal: the burn and control area changed equally.")
        self.d_pre, self.d_post = d_pre, d_post

    def recovery_pct(self, d: float) -> float:
        if self.d_pre is None or self.d_post is None:
            raise ProcessingError("Set the before and after-fire reference first.")
        return (d - self.d_post) / (self.d_pre - self.d_post) * 100.0

    def add_scene(self, day: date, nbr: np.ndarray) -> bool:
        """Add one later scene. Returns False if it was skipped as too cloudy."""
        d = self.difference(nbr)
        if d is None:
            return False
        self.series.append((day, d, self.recovery_pct(d)))
        self.series.sort(key=lambda item: item[0])
        return True

    def curve(self) -> list[tuple[date, float, float]]:
        """The recovery series as (date, d, recovery %) tuples, oldest first."""
        return list(self.series)
