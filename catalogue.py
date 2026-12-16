"""Satellite connections (Design 6.3 Catalogue family, 6.2 modules A and B).

The two sources inherit from one abstract parent. search uses the provider STAC
APIs over urllib. download needs rasterio: it reads only the pixels inside the
area (the files are cloud-optimised GeoTIFFs) and warps them straight onto the
one British National Grid grid, which covers Reproject, Align grids and
Resample in the systems diagram.

Data sources (both free, no account needed):
- Sentinel-2 L2A from Earth Search (Element 84, AWS open data).
- Landsat 8 and 9 Collection 2 Level-2 from Microsoft Planetary Computer.
"""

from __future__ import annotations

import json
import ssl
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from datetime import date

import numpy as np

from stack import RESOLUTION_M, SceneStack


class CatalogueError(RuntimeError):
    """Raised when a search or download cannot be completed."""


def _ssl_context() -> ssl.SSLContext:
    """HTTPS context. Uses certifi when present (python.org builds lack root certificates)."""
    try:
        import certifi  # type: ignore

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


# Settings for reading remote GeoTIFFs quickly through GDAL.
_GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "1",
}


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

    @property
    def date(self) -> date:
        return date.fromisoformat(self.acq_date)


class Catalogue(ABC):
    """Abstract parent for a satellite data source (Design 6.3)."""

    SENSOR: str = "unknown"
    STAC_URL: str = ""  # STAC API base, no trailing slash
    COLLECTION: str = ""  # STAC collection id
    CLOUD_PROP: str = "eo:cloud_cover"
    TILE_PROP: str = "grid:code"
    EXTRA_QUERY: dict = {}  # extra STAC query filters
    MAX_PAGES: int = 10

    # reflectance = DN * scale + offset (Design 8).
    scale: float = 1.0
    offset: float = 0.0
    # Band name to STAC asset key (Design 8). "quality" is the cloud mask layer.
    band_map: dict[str, str] = {}
    quality_nodata: int = 0  # quality value used for pixels outside the image

    def __init__(self, timeout: float = 60.0) -> None:
        self.timeout = timeout

    # Searching

    def search(self, aoi, start: date, end: date, max_cloud: float) -> list[SceneRecord]:
        """Find scenes over the area and dates with cloud <= max_cloud, newest first."""
        query = {self.CLOUD_PROP: {"lte": max_cloud}}
        query.update(self.EXTRA_QUERY)
        body = {
            "collections": [self.COLLECTION],
            "bbox": aoi.stac_bbox(),
            "datetime": f"{start.isoformat()}T00:00:00Z/{end.isoformat()}T23:59:59Z",
            "query": query,
            "limit": 100,
        }
        records: list[SceneRecord] = []
        url: str | None = f"{self.STAC_URL}/search"
        pages = 0
        while url and pages < self.MAX_PAGES:
            geojson = self._request_json(url, body)
            records.extend(self._parse_items(geojson))
            pages += 1
            url, body = self._next_page(geojson)
        records.sort(key=lambda r: r.acq_date, reverse=True)
        return records

    @staticmethod
    def _next_page(geojson: dict) -> tuple[str | None, dict | None]:
        """The URL and body of the next page of results, if there is one."""
        for link in geojson.get("links", []):
            if link.get("rel") == "next":
                if link.get("method", "GET").upper() == "POST":
                    return link["href"], link.get("body")
                return link["href"], None
        return None, None

    def _parse_items(self, geojson: dict) -> list[SceneRecord]:
        """Turn a STAC FeatureCollection into SceneRecords."""
        records: list[SceneRecord] = []
        for feature in geojson.get("features", []):
            props = feature.get("properties", {})
            datetime_str = props.get("datetime") or props.get("start_datetime") or ""
            cloud = props.get(self.CLOUD_PROP)
            tile = props.get(self.TILE_PROP)
            assets = feature.get("assets", {})
            records.append(
                SceneRecord(
                    scene_id=feature.get("id", ""),
                    sensor=self._sensor_name(props),
                    tile=str(tile) if tile is not None else None,
                    acq_date=datetime_str[:10],
                    cloud_pct=float(cloud) if cloud is not None else None,
                    provenance={
                        "collection": self.COLLECTION,
                        # Only the links to the bands that are used are kept.
                        "hrefs": {
                            name: assets[key]["href"]
                            for name, key in self.band_map.items() if key in assets
                        },
                    },
                )
            )
        return records

    def _sensor_name(self, props: dict) -> str:
        """Plain name of the satellite, e.g. "Landsat 9"."""
        platform = str(props.get("platform", ""))
        if platform.startswith("landsat-"):
            return "Landsat " + platform.split("-", 1)[1]
        return self.SENSOR

    def _request_json(self, url: str, body: dict | None) -> dict:
        """POST a JSON body (or GET when body is None) and return the parsed response."""
        if body is None:
            request = urllib.request.Request(url, headers={"Accept": "application/json"})
        else:
            request = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                method="POST",
            )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout,
                                        context=_ssl_context()) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as error:
            raise CatalogueError(f"Could not reach the {self.SENSOR} catalogue: {error}")
        except json.JSONDecodeError as error:
            raise CatalogueError(f"The {self.SENSOR} catalogue returned bad data: {error}")

    # Downloading and preprocessing

    def sign(self, href: str) -> str:
        """Make a file link readable. Overridden where the provider needs a token."""
        return href

    def _read_warped(self, href: str, grid, resampling, nodata: int) -> np.ndarray:
        """Read the pixels covering the grid, warped onto it. Needs rasterio."""
        try:
            import rasterio  # type: ignore
            from rasterio.vrt import WarpedVRT  # type: ignore
        except ImportError:
            raise CatalogueError(
                "Reading imagery needs the 'rasterio' package (pip install rasterio)."
            )
        try:
            with rasterio.Env(**_GDAL_ENV), rasterio.open(self.sign(href)) as source:
                with WarpedVRT(source, crs=grid.crs, transform=grid.transform,
                               width=grid.width, height=grid.height,
                               resampling=resampling, src_nodata=nodata,
                               nodata=nodata) as vrt:
                    return vrt.read(1)
        except rasterio.errors.RasterioError as error:
            raise CatalogueError(f"Could not read {href.rsplit('/', 1)[-1]}: {error}")

    def download(self, record: SceneRecord, aoi, order: str = "aggregate_20m",
                 band_names: tuple[str, ...] = ("nir", "swir2")) -> SceneStack:
        """Download the area of one scene as an analysis-ready stack (Design 7.3)."""
        from rasterio.enums import Resampling  # type: ignore

        if order not in RESOLUTION_M:
            raise CatalogueError(f"Unknown map detail '{order}'.")
        grid = aoi.working_grid(RESOLUTION_M[order])
        hrefs = record.provenance.get("hrefs", {})
        missing = [name for name in band_names + ("quality",) if name not in hrefs]
        if missing:
            raise CatalogueError(
                f"Scene {record.scene_id} has no {', '.join(missing)} band."
            )

        quality = self._read_warped(hrefs["quality"], grid, Resampling.nearest,
                                    self.quality_nodata)
        valid = self.valid_mask(quality)
        bands = []
        for name in band_names:
            raw = self._read_warped(hrefs[name], grid, Resampling.bilinear, 0)
            valid &= raw != 0  # 0 is no data in both sensors
            bands.append(raw.astype(np.float32) * self.scale + self.offset)

        # Check for empty bands (Design 7.3).
        if not valid.any():
            raise CatalogueError(
                f"Scene {record.scene_id} has no usable pixels over the area."
            )
        return SceneStack(bands=np.stack(bands), band_names=band_names,
                          valid_mask=valid, transform=grid,
                          resolution=grid.resolution, order=order)

    @abstractmethod
    def valid_mask(self, quality_band: np.ndarray) -> np.ndarray:
        """Boolean array, False where cloud, shadow, water, snow or no data (Design 8)."""


class SentinelCatalogue(Catalogue):
    """Sentinel-2 L2A, via the Earth Search STAC API (public files on AWS)."""

    SENSOR = "Sentinel-2"
    STAC_URL = "https://earth-search.aws.element84.com/v1"
    COLLECTION = "sentinel-2-c1-l2a"
    CLOUD_PROP = "eo:cloud_cover"
    TILE_PROP = "grid:code"

    # reflectance = DN/10000 - 0.1 (baseline 04.00).
    scale = 1.0 / 10000.0
    offset = -0.1
    # nir08 is B8A, swir22 is B12, swir16 is B11, nir is B08, scl is the SCL layer.
    band_map = {"nir": "nir08", "swir1": "swir16", "swir2": "swir22",
                "nir_10m": "nir", "quality": "scl"}
    quality_nodata = 0

    _VALID_SCL = (4, 5, 7)  # vegetation, bare soil (includes burn scars), unclassified

    def valid_mask(self, scl: np.ndarray) -> np.ndarray:
        """Valid where SCL is vegetation, bare or unclassified."""
        return np.isin(scl, self._VALID_SCL)


class LandsatCatalogue(Catalogue):
    """Landsat 8 and 9 Collection 2 Level-2, via Microsoft Planetary Computer."""

    SENSOR = "Landsat"
    STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
    COLLECTION = "landsat-c2-l2"
    CLOUD_PROP = "eo:cloud_cover"
    TILE_PROP = "landsat:wrs_path"
    EXTRA_QUERY = {"platform": {"in": ["landsat-8", "landsat-9"]}}
    TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/landsat-c2-l2"

    # reflectance = DN * 0.0000275 - 0.2.
    scale = 0.0000275
    offset = -0.2
    # nir08 is SR_B5, swir22 is SR_B7, swir16 is SR_B6, qa_pixel is QA_PIXEL.
    band_map = {"nir": "nir08", "swir1": "swir16", "swir2": "swir22",
                "quality": "qa_pixel"}
    quality_nodata = 1  # the fill bit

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

    def __init__(self, timeout: float = 60.0) -> None:
        super().__init__(timeout)
        self._token: str | None = None
        self._token_time = 0.0

    def sign(self, href: str) -> str:
        """Add a free read token. Tokens last about an hour, so one is reused for 30 min."""
        if self._token is None or time.time() - self._token_time > 1800:
            self._token = self._request_json(self.TOKEN_URL, None)["token"]
            self._token_time = time.time()
        return f"{href}?{self._token}"

    def valid_mask(self, qa_pixel: np.ndarray) -> np.ndarray:
        """Valid where no bad QA_PIXEL bit is set."""
        return (qa_pixel.astype(np.uint16) & self._BAD_BITS) == 0
