"""Reports and exports (Design 6.3 ReportBuilder, 7.9 Report and export).

Writes the severity GeoTIFF, burn polygons, CSV tables and a PDF report into
one output folder. The PDF is drawn with matplotlib. Polygons are written as
GeoJSON (opens in QGIS and ArcGIS) because a shapefile needs extra libraries.
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime

import numpy as np

import validation
from severity import CLASS_NAMES, NO_DATA

DISCLAIMER = "Not real-time. Not the sole basis for an operational decision."

# Published USGS burn severity colours (Design 10.1). Unburnt is left unshaded.
CLASS_COLOURS = {
    0: "#7a8737", 1: "#acbe4d", 2: "#f4f4f4", 3: "#fff70b",
    4: "#ffaf38", 5: "#ff641b", 6: "#a41fd6", NO_DATA: "#bdbdbd",
}


class ReportError(RuntimeError):
    """Raised when a report would be missing a source or uncertainty."""


def _hex_to_rgb(colour: str) -> tuple[float, float, float]:
    colour = colour.lstrip("#")
    return tuple(int(colour[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore


def class_image(classes: np.ndarray) -> np.ndarray:
    """RGB image of a class raster in the published colours."""
    image = np.zeros(classes.shape + (3,), dtype=np.float32)
    for value, colour in CLASS_COLOURS.items():
        image[classes == value] = _hex_to_rgb(colour)
    return image


class ReportBuilder:
    """Writes every output file for one assessment."""

    def __init__(self, out_dir: str, provenance: dict) -> None:
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir = validation.validate_output_folder(out_dir)
        self.provenance = provenance

    def _path(self, name: str) -> str:
        return os.path.join(self.out_dir, name)

    def check(self, summary) -> None:
        """Refuse to report a figure without its source or uncertainty (Design 7.9)."""
        if not self.provenance.get("post_fire_scene") or not self.provenance.get("baseline_dates"):
            raise ReportError("The report is missing the images its figures came from.")
        for row in summary:
            if row.uncertainty is None or not np.isfinite(row.uncertainty):
                raise ReportError(f"The {row.name} area has no uncertainty.")

    def export_geotiff(self, classes: np.ndarray, grid) -> str:
        """Severity classes as a GeoTIFF in British National Grid."""
        import rasterio  # type: ignore

        path = self._path("severity.tif")
        with rasterio.open(path, "w", driver="GTiff", width=grid.width, height=grid.height,
                           count=1, dtype="uint8", crs=grid.crs, transform=grid.transform,
                           nodata=NO_DATA, compress="deflate") as dataset:
            dataset.write(classes.astype(np.uint8), 1)
            dataset.update_tags(**{f"class_{k}": v for k, v in CLASS_NAMES.items()})
        return path

    def export_vector(self, features: list[dict], crs: str) -> str:
        """Burn polygons as GeoJSON in latitude and longitude."""
        from pyproj import Transformer  # type: ignore

        transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        out = []
        for feature in features:
            rings = []
            for ring in feature["geometry"]["coordinates"]:
                xs, ys = zip(*ring)
                lons, lats = transformer.transform(xs, ys)
                rings.append([[round(x, 6), round(y, 6)] for x, y in zip(lons, lats)])
            out.append({**feature, "geometry": {"type": "Polygon", "coordinates": rings}})
        path = self._path("burn_polygons.geojson")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"type": "FeatureCollection", "features": out}, handle)
        return path

    def export_csv(self, summary, recovery: list | None) -> list[str]:
        """Area table, and the recovery series if there is one."""
        paths = []
        path = self._path("areas_by_class.csv")
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["class", "severity", "hectares", "uncertainty_ha", "share_of_burnt_pct"])
            for row in summary:
                writer.writerow([row.class_value, row.name, f"{row.hectares:.2f}",
                                 f"{row.uncertainty:.2f}", f"{row.share_pct:.1f}"])
        paths.append(path)
        if recovery:
            path = self._path("recovery.csv")
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["date", "difference_from_control", "recovered_pct"])
                for day, d, pct in recovery:
                    writer.writerow([day.isoformat(), f"{d:.4f}", f"{pct:.1f}"])
            paths.append(path)
        return paths

    def build_pdf(self, result) -> str:
        """PDF with the disclaimer, map, area table, provenance and recovery curve."""
        from matplotlib.backends.backend_pdf import PdfPages  # type: ignore
        from matplotlib.figure import Figure  # type: ignore
        from matplotlib.patches import Patch  # type: ignore

        path = self._path("report.pdf")
        grid = result.grid
        extent = [grid.west / 1000, (grid.west + grid.width * grid.resolution) / 1000,
                  (grid.north - grid.height * grid.resolution) / 1000, grid.north / 1000]
        with PdfPages(path) as pdf:
            # Page 1: map and area table.
            fig = Figure(figsize=(8.27, 11.69))
            fig.text(0.5, 0.965, "Wildfire burn severity report", ha="center",
                     fontsize=16, weight="bold")
            fig.text(0.5, 0.94, DISCLAIMER, ha="center", fontsize=10, color="#8a6d00",
                     bbox={"facecolor": "#fff3b0", "edgecolor": "#e0c200"})
            fig.text(0.5, 0.915, result.verdict, ha="center", fontsize=11)

            ax = fig.add_axes([0.08, 0.47, 0.84, 0.42])
            ax.imshow(class_image(result.classes), extent=extent, interpolation="nearest")
            ax.set_xlabel("Easting (km, British National Grid)")
            ax.set_ylabel("Northing (km)")
            prov = self.provenance
            ax.set_title(f"After-fire image: {prov['post_fire_sensor']} {prov['post_fire_date']}  |  "
                         f"Before-fire: {', '.join(prov['baseline_dates'])}", fontsize=8)
            handles = [Patch(color=CLASS_COLOURS[v], label=f"{v} {CLASS_NAMES[v]}")
                       for v in (6, 5, 4, 3, 2, 1, 0)]
            ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7,
                      title="Burn severity (USGS)", title_fontsize=7)

            lines = [f"{'Class':<16}{'Hectares':>12}{'+/- ha':>10}{'Share':>9}"]
            for row in result.summary:
                share = f"{row.share_pct:.1f}%" if row.share_pct else "-"
                lines.append(f"{row.name:<16}{row.hectares:>12,.1f}{row.uncertainty:>10,.1f}{share:>9}")
            lines.append(f"{'Total burnt':<16}{result.burnt_ha:>12,.1f}{result.burnt_unc_ha:>10,.1f}")
            lines.append("")
            lines.append("Uncertainty: dNBR +/- 0.08 for each class (residual haze); "
                         "boundary pixels x pixel area / 2 for the total.")
            fig.text(0.08, 0.43, "\n".join(lines), family="monospace", fontsize=8, va="top")

            prov_lines = [f"{key}: {value}" for key, value in prov.items()]
            fig.text(0.08, 0.17, "Provenance\n" + "\n".join(prov_lines),
                     fontsize=6.5, va="top", wrap=True)
            pdf.savefig(fig)

            # Page 2: recovery curve, if recovery was chosen.
            if result.recovery:
                fig = Figure(figsize=(8.27, 5.8))
                ax = fig.add_subplot(1, 1, 1)
                days = [day for day, _, _ in result.recovery]
                pcts = [pct for _, _, pct in result.recovery]
                ax.plot(days, pcts, marker="o", color="#2e7d32")
                ax.axhline(100, color="grey", linestyle="--", linewidth=0.8)
                ax.axhline(0, color="grey", linewidth=0.8)
                ax.set_ylabel("Recovered relative to control area (%)")
                ax.set_title("Recovery: 100% means the burn again matches the control area")
                fig.autofmt_xdate()
                fig.text(0.5, 0.01, DISCLAIMER, ha="center", fontsize=8)
                pdf.savefig(fig)

            info = pdf.infodict()
            info["Title"] = "Wildfire burn severity report"
            info["CreationDate"] = datetime.now()
        return path
