"""Burn polygons and area table (Design 6.3 Vectoriser, 7.7, 7.9 uncertainty).

to_polygons traces each burnt region into a polygon with rasterio. summary
gives hectares by severity class with an uncertainty range. The habitat and
designated-site intersection (Design 7.7) is not in this version.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from severity import BURNT_CLASSES, CLASS_NAMES, NO_DATA, SeverityClassifier
from stack import pixels_to_ha

DNBR_UNC = 0.08  # index uncertainty from residual haze (Design 8)


@dataclass
class ClassArea:
    """One row of the area table."""

    class_value: int
    name: str
    hectares: float
    uncertainty: float  # +/- hectares
    share_pct: float  # share of the burnt area; 0 for classes that are not burnt


def ring_area(ring: list) -> float:
    """Area of a closed ring of (x, y) points in square metres (shoelace formula)."""
    total = 0.0
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def boundary_pixels(mask: np.ndarray) -> int:
    """Pixels in a region that touch a pixel outside it (4-connected)."""
    padded = np.pad(mask, 1, constant_values=False)
    rows, cols = mask.shape
    inner = mask.copy()
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        inner &= padded[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
    return int((mask & ~inner).sum())


class Vectoriser:
    """Turns the class raster into polygons and area figures."""

    def __init__(self, resolution_m: float, simplify_m: float = 0.0) -> None:
        self.resolution_m = resolution_m
        self.simplify_m = simplify_m

    @property
    def pixel_ha(self) -> float:
        return pixels_to_ha(1, self.resolution_m)

    def summary(self, classes: np.ndarray, dnbr: np.ndarray,
                classifier: SeverityClassifier) -> list[ClassArea]:
        """Hectares per class. Each class's uncertainty comes from reclassifying dNBR +/- 0.08."""
        counts = {value: int((classes == value).sum()) for value in CLASS_NAMES if value != NO_DATA}
        low = classifier.classify(dnbr - DNBR_UNC)
        high = classifier.classify(dnbr + DNBR_UNC)
        burnt_total = sum(counts[value] for value in BURNT_CLASSES)

        rows = []
        for value in sorted(counts, reverse=True):
            area = pixels_to_ha(counts[value], self.resolution_m)
            spread = [abs(pixels_to_ha(int((other == value).sum()), self.resolution_m) - area)
                      for other in (low, high)]
            share = 100.0 * counts[value] / burnt_total if value in BURNT_CLASSES and burnt_total else 0.0
            rows.append(ClassArea(value, CLASS_NAMES[value], area, max(spread), share))
        return rows

    def burnt_uncertainty(self, classes: np.ndarray) -> float:
        """+/- hectares on the total burnt area: boundary pixels x pixel area / 2 (Design 7.9)."""
        burnt = np.isin(classes, BURNT_CLASSES)
        return boundary_pixels(burnt) * self.pixel_ha / 2.0

    def to_polygons(self, classes: np.ndarray, grid) -> list[dict]:
        """GeoJSON-style features in British National Grid, one per burnt region and class."""
        from rasterio.features import shapes  # type: ignore

        burnt = np.isin(classes, BURNT_CLASSES)
        features = []
        for geometry, value in shapes(classes.astype(np.uint8), mask=burnt,
                                      transform=grid.transform):
            rings = geometry["coordinates"]
            area_m2 = ring_area(rings[0]) - sum(ring_area(hole) for hole in rings[1:])
            value = int(value)
            features.append({
                "type": "Feature",
                "geometry": geometry,
                "properties": {
                    "class": value,
                    "severity": CLASS_NAMES[value],
                    "area_ha": round(area_m2 / 10_000.0, 3),
                },
            })
        return features
