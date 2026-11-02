"""Area of interest (Design 6.3 AreaOfInterest, 8 aoi).

Geometry is a lat/lon bounding box so the core runs without shapely. from_file
and to_working_crs import their geospatial libraries only when used.
"""

from __future__ import annotations

from dataclasses import dataclass

import validation

# British National Grid (Design 8).
WORKING_CRS = "EPSG:27700"
WGS84 = "EPSG:4326"


@dataclass
class AreaOfInterest:
    """A validated area to analyse, as a lat/lon bounding box."""

    north: float
    south: float
    west: float
    east: float
    crs: str = WGS84

    @classmethod
    def from_bbox(cls, north: float, south: float, west: float, east: float) -> "AreaOfInterest":
        """Build from four edges, validating them first."""
        validation.validate_bbox(north=north, south=south, west=west, east=east)
        return cls(north=float(north), south=float(south),
                   west=float(west), east=float(east))

    @classmethod
    def from_file(cls, path: str) -> "AreaOfInterest":
        """Build from a .shp/.gpkg/.geojson polygon file. Needs geopandas."""
        import os

        if os.path.splitext(path)[1].lower() not in (".shp", ".gpkg", ".geojson"):
            raise validation.ValidationError(
                f"{path}: area files must be .shp, .gpkg or .geojson."
            )
        if not os.path.isfile(path):
            raise validation.ValidationError(f"{path}: file not found.")
        try:
            import geopandas  # type: ignore
        except ImportError:
            raise validation.ValidationError(
                f"{path}: reading area files needs the 'geopandas' package "
                "(pip install geopandas)."
            )
        gdf = geopandas.read_file(path)
        if gdf.crs is None:
            raise validation.ValidationError(f"{path}: the file has no CRS defined.")
        if gdf.empty or not gdf.geometry.is_valid.all():
            raise validation.ValidationError(f"{path}: the file has no valid polygons.")
        minx, miny, maxx, maxy = gdf.to_crs(WGS84).total_bounds
        return cls.from_bbox(north=maxy, south=miny, west=minx, east=maxx)

    def area_ha(self) -> float:
        """Area in hectares."""
        return validation.bbox_area_km2(
            self.north, self.south, self.west, self.east
        ) * 100.0

    def to_working_crs(self) -> tuple[float, float, float, float]:
        """Bounding box in British National Grid metres. Needs pyproj."""
        try:
            from pyproj import Transformer  # type: ignore
        except ImportError:
            raise validation.ValidationError(
                "Reprojecting to British National Grid needs the 'pyproj' package "
                "(pip install pyproj)."
            )
        transformer = Transformer.from_crs(WGS84, WORKING_CRS, always_xy=True)
        min_e, min_n = transformer.transform(self.west, self.south)
        max_e, max_n = transformer.transform(self.east, self.north)
        return (min_e, min_n, max_e, max_n)

    def stac_bbox(self) -> list[float]:
        """Bounding box as [west, south, east, north] for a STAC search."""
        return [self.west, self.south, self.east, self.north]
