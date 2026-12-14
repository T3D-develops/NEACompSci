"""Satellite connections (Design 6.3 Catalogue family, 6.2 module A).

The two sources inherit from one abstract parent. search uses the provider STAC
APIs over urllib. read_band needs rasterio. valid_mask works on a NumPy array.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from datetime import date

import numpy as np


class CatalogueError(RuntimeError):
    """Raised when a search or download cannot be completed."""


@dataclass
class SceneRecord:
    """One satellite scene (Design 6.3 SceneRecord)."""

    scene_id: str
    sensor: str
    tile: str | None
    acq_date: str  # ISO date
    cloud_pct: float | None
    path: str | None = None  # local file once downloaded
    provenance: dict = field(default_factory=dict)

    def to_row(self) -> dict:
        """Flatten to a dict for the cache or CSV."""
        row = asdict(self)
        row["provenance"] = json.dumps(self.provenance)
        return row

    @classmethod
    def from_row(cls, row: dict) -> "SceneRecord":
        """Rebuild from a cache or CSV row."""
        data = dict(row)
        prov = data.get("provenance")
        if isinstance(prov, str):
            data["provenance"] = json.loads(prov) if prov else {}
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


class Catalogue(ABC):
    """Abstract parent for a satellite data source (Design 6.3)."""

    SENSOR: str = "unknown"
    STAC_URL: str = ""  # STAC API base, no trailing slash
    COLLECTION: str = ""  # STAC collection id
    CLOUD_PROP: str = "eo:cloud_cover"
    TILE_PROP: str = "grid:code"

    # reflectance = DN * scale + offset (Design 8).
    scale: float = 1.0
    offset: float = 0.0
    # Band name to provider key (Design 8).
    band_map: dict[str, str] = {}

    def __init__(self, timeout: float = 30.0) -> None:
        self.timeout = timeout

    def search(self, aoi, start: date, end: date, max_cloud: float) -> list[SceneRecord]:
        """Find scenes over the area and dates with cloud <= max_cloud, newest first."""
        body = {
            "collections": [self.COLLECTION],
            "bbox": aoi.stac_bbox(),
            "datetime": f"{start.isoformat()}T00:00:00Z/{end.isoformat()}T23:59:59Z",
            "query": {self.CLOUD_PROP: {"lte": max_cloud}},
            "limit": 100,
        }
        geojson = self._post_json(f"{self.STAC_URL}/search", body)
        records = self._parse_items(geojson)
        records.sort(key=lambda r: r.acq_date, reverse=True)
        return records

    def _parse_items(self, geojson: dict) -> list[SceneRecord]:
        """Turn a STAC FeatureCollection into SceneRecords."""
        records: list[SceneRecord] = []
        for feature in geojson.get("features", []):
            props = feature.get("properties", {})
            datetime_str = props.get("datetime") or props.get("start_datetime") or ""
            cloud = props.get(self.CLOUD_PROP)
            tile = props.get(self.TILE_PROP) or props.get("grid:code")
            records.append(
                SceneRecord(
                    scene_id=feature.get("id", ""),
                    sensor=self.SENSOR,
                    tile=tile,
                    acq_date=datetime_str[:10],
                    cloud_pct=float(cloud) if cloud is not None else None,
                    provenance={
                        "collection": self.COLLECTION,
                        "assets": feature.get("assets", {}),
                        "properties": props,
                    },
                )
            )
        return records

    def _post_json(self, url: str, body: dict) -> dict:
        """POST a JSON body and return the parsed response."""
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as error:
            raise CatalogueError(f"Could not reach {self.SENSOR} catalogue: {error}")
        except json.JSONDecodeError as error:
            raise CatalogueError(f"{self.SENSOR} catalogue returned bad data: {error}")

    @abstractmethod
    def valid_mask(self, quality_band: np.ndarray) -> np.ndarray:
        """Boolean array, False where cloud, shadow, water, snow or no data (Design 8)."""

    def read_band(self, path: str, band_name: str) -> np.ndarray:
        """Read one band as reflectance. Needs rasterio."""
        try:
            import rasterio  # type: ignore
        except ImportError:
            raise CatalogueError(
                "Reading imagery needs the 'rasterio' package (pip install rasterio)."
            )
        key = self.band_map[band_name]
        with rasterio.open(path) as dataset:
            index = dataset.descriptions.index(key) + 1 if key in (
                dataset.descriptions or ()
            ) else 1
            raw = dataset.read(index).astype("float32")
        return raw * self.scale + self.offset


class SentinelCatalogue(Catalogue):
    """Sentinel-2, via the Copernicus Data Space STAC API."""

    SENSOR = "Sentinel-2"
    STAC_URL = "https://stac.dataspace.copernicus.eu/v1"
    COLLECTION = "sentinel-2-l2a"
    CLOUD_PROP = "eo:cloud_cover"
    TILE_PROP = "grid:code"

    # reflectance = DN/10000 - 0.1 (baseline 04.00).
    scale = 1.0 / 10000.0
    offset = -0.1
    band_map = {"nir": "B8A", "swir1": "B11", "swir2": "B12", "nir_10m": "B08", "scl": "SCL"}

    _VALID_SCL = (4, 5, 7)  # vegetation, bare soil, unclassified

    def valid_mask(self, scl: np.ndarray) -> np.ndarray:
        """Valid where SCL is vegetation, bare or unclassified."""
        mask = np.zeros(scl.shape, dtype=bool)
        for value in self._VALID_SCL:
            mask |= scl == value
        return mask


class LandsatCatalogue(Catalogue):
    """Landsat Collection 2 Level-2, via the USGS LandsatLook STAC API."""

    SENSOR = "Landsat"
    STAC_URL = "https://landsatlook.usgs.gov/stac-server"
    COLLECTION = "landsat-c2l2-sr"
    CLOUD_PROP = "eo:cloud_cover"
    TILE_PROP = "landsat:wrs_path"

    # reflectance = DN * 0.0000275 - 0.2.
    scale = 0.0000275
    offset = -0.2
    band_map = {"nir": "SR_B5", "swir1": "SR_B6", "swir2": "SR_B7", "qa": "QA_PIXEL"}

    # QA_PIXEL bits meaning a pixel cannot be trusted.
    _BAD_BITS = (
        (1 << 0)  # fill
        | (1 << 1)  # dilated cloud
        | (1 << 2)  # cirrus
        | (1 << 3)  # cloud
        | (1 << 4)  # cloud shadow
        | (1 << 5)  # snow
        | (1 << 7)  # water
    ) # 6 skipped for clear

    def valid_mask(self, qa_pixel: np.ndarray) -> np.ndarray:
        """Valid where no bad QA_PIXEL bit is set."""
        return (qa_pixel.astype(np.uint16) & self._BAD_BITS) == 0
