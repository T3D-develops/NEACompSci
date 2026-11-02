"""Input validation (Design section 9)."""

from __future__ import annotations

import math
import os
from datetime import date


class ValidationError(ValueError):
    """Raised when an input fails a rule."""


# UK limits (Design 9).
LAT_MIN, LAT_MAX = 49.0, 61.0
LON_MIN, LON_MAX = -9.0, 2.0
AREA_MIN_KM2, AREA_MAX_KM2 = 1.0, 2500.0

# WGS84 mean radius (m).
_EARTH_RADIUS_M = 6_371_008.8


def bbox_area_km2(north: float, south: float, west: float, east: float) -> float:
    """Area of a lat/lon box in square kilometres."""
    lat1, lat2 = math.radians(south), math.radians(north)
    dlon = math.radians(east - west)
    area_m2 = _EARTH_RADIUS_M ** 2 * dlon * (math.sin(lat2) - math.sin(lat1))
    return abs(area_m2) / 1e6


def _as_number(value: object, name: str) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValidationError(f"{name} must be a number.")


def validate_bbox(north: float, south: float, west: float, east: float) -> float:
    """Validate a bounding box and return its area in km2."""
    north = _as_number(north, "North edge")
    south = _as_number(south, "South edge")
    west = _as_number(west, "West edge")
    east = _as_number(east, "East edge")

    if south >= north:
        raise ValidationError("The south edge must be below the north edge.")
    if west >= east:
        raise ValidationError("The west edge must be left of the east edge.")

    for lat, name in ((south, "South edge"), (north, "North edge")):
        if not LAT_MIN <= lat <= LAT_MAX:
            raise ValidationError(f"{name} ({lat:g} deg) is outside the UK (49 to 61 N).")
    for lon, name in ((west, "West edge"), (east, "East edge")):
        if not LON_MIN <= lon <= LON_MAX:
            raise ValidationError(f"{name} ({lon:g} deg) is outside the UK (9 W to 2 E).")

    area = bbox_area_km2(north, south, west, east)
    if not AREA_MIN_KM2 <= area <= AREA_MAX_KM2:
        raise ValidationError(
            f"The area is {area:,.1f} km2; it must be between 1 and 2,500 km2."
        )
    return area


def validate_date_window(start: date, end: date, today: date | None = None) -> int:
    """Validate the post-fire date window and return its length in days."""
    if not isinstance(start, date) or not isinstance(end, date):
        raise ValidationError("The post-fire dates are not valid calendar dates.")
    today = today or date.today()
    if end > today:
        raise ValidationError("The end date cannot be in the future.")
    length = (end - start).days
    if length < 1:
        raise ValidationError("The end date must be after the start date.")
    if length > 90:
        raise ValidationError("The date window must be 90 days or shorter.")
    return length


def clean_cloud(value: object) -> float:
    """Return a 0 to 100 cloud percentage, or 20 if invalid."""
    try:
        pct = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 20.0
    if not 0.0 <= pct <= 100.0:
        return 20.0
    return pct


def validate_class_bounds(bounds: list[float]) -> list[float]:
    """Validate 8 strictly ascending class boundaries."""
    if len(bounds) != 8:
        raise ValidationError("There must be exactly 8 class boundaries.")
    numbers = [_as_number(b, "Class boundary") for b in bounds]
    if any(b >= a for b, a in zip(numbers, numbers[1:])):
        raise ValidationError("Class boundaries must increase from left to right.")
    return numbers


def validate_mmu(mmu_ha: float) -> float:
    """Validate the minimum mapping unit (0.04 to 10 ha)."""
    value = _as_number(mmu_ha, "Minimum mapping unit")
    if not 0.04 <= value <= 10.0:
        raise ValidationError("The minimum mapping unit must be between 0.04 and 10 ha.")
    return value


def validate_output_folder(path: str) -> str:
    """Validate the output folder exists and is writable."""
    if not path or not os.path.isdir(path):
        raise ValidationError("The output folder does not exist.")
    if not os.access(path, os.W_OK):
        raise ValidationError("The output folder cannot be written to.")
    return path
