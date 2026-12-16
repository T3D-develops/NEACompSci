"""Runs a whole assessment (Design 6.3 Pipeline, 7.1 Overall program flow).

Steps:
1. Search for after-fire images over the area and dates.
2. Download the clearest after-fire image.
3. Find a before-fire baseline at the same time of year in an earlier year.
4. Compute NBR and dNBR.
5. Classify burn severity and decide whether there was a fire.
6. (If chosen) track recovery on every month of images since the fire.
7. Write the GeoTIFF, polygons, CSVs and PDF.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Callable

import numpy as np

from area import AreaOfInterest, Grid
from baseline import MIN_VALID_FRACTION, Baseline, BaselineSelector
from cache import SceneCache
from catalogue import Catalogue, CatalogueError, LandsatCatalogue, SceneRecord, SentinelCatalogue
from config import Config
from indices import IndexCalculator
from recovery import RecoveryTracker, auto_control
from report import ReportBuilder
from severity import (BURNT_CLASSES, HIGH, MODERATE_HIGH, MODERATE_LOW, UNBURNT,
                      SeverityClassifier, label_regions)
from stack import RESOLUTION_M, ProcessingError, SceneStack, pixels_to_ha
from vectorise import ClassArea, Vectoriser

SOFTWARE_VERSION = "0.2"

STEPS = (
    "Searching for after-fire images",
    "Downloading the after-fire image",
    "Finding a before-fire image",
    "Computing the burn index",
    "Classifying burn severity",
    "Tracking recovery",
    "Writing the report",
)

DOWNLOAD_ATTEMPTS = 3  # Design 7.2 and 9: retry 3 times, then error
POST_FIRE_READS = 4  # most after-fire candidates to download
BASELINE_READS = 3  # most baseline candidates per year
RECOVERY_MAX_IMAGES = 24  # most months sampled for the recovery curve


# A fire is confirmed when one connected patch of moderate-low or worse severity
# is at least this big. Smaller scattered patches are usually cloud edges, cut
# grass or seasonal change (tested: Lake District fells with no fire, largest
# patch 2.6 ha; Dava Moor 2025 fire, largest patch 2,715 ha).
CONFIRM_PATCH_HA = 5.0
SERIOUS_CLASSES = (MODERATE_LOW, MODERATE_HIGH, HIGH)


def largest_patch_ha(classes: np.ndarray, resolution_m: float) -> float:
    """Hectares of the biggest connected patch of moderate-low or worse severity."""
    _, sizes = label_regions(np.isin(classes, SERIOUS_CLASSES), connectivity=8)
    return pixels_to_ha(max(sizes[1:], default=0), resolution_m)


class Cancelled(Exception):
    """Raised when the user presses Cancel."""


class NoUsableScenes(ProcessingError):
    """Raised when no image is clear enough to use."""


@dataclass
class AssessmentResult:
    """Everything the results screen and report need."""

    aoi: AreaOfInterest
    grid: Grid
    post_record: SceneRecord
    baseline: Baseline
    dnbr: np.ndarray
    classes: np.ndarray
    summary: list[ClassArea]
    burnt_ha: float
    burnt_unc_ha: float
    serious_ha: float  # moderate-low or worse
    fire_confirmed: bool
    verdict: str
    recovery: list = field(default_factory=list)
    recovery_note: str = ""
    outputs: list[str] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class Pipeline:
    """Connects every module in the order of the overall program flow."""

    def __init__(self, config: Config | None = None, cache: SceneCache | None = None,
                 catalogues: list[Catalogue] | None = None,
                 progress: Callable[[int, int, str], None] | None = None,
                 is_cancelled: Callable[[], bool] | None = None) -> None:
        self.config = config or Config()
        self.cache = cache or SceneCache(self.config.cache_dir, self.config.cache_cap_gb)
        self.catalogues = catalogues or [SentinelCatalogue(), LandsatCatalogue()]
        self._by_collection = {c.COLLECTION: c for c in self.catalogues}
        self._progress = progress
        self._is_cancelled = is_cancelled
        self._used_keys: set[str] = set()
        self.notes: list[str] = []

    # Progress and cancel

    def _step(self, number: int, detail: str = "") -> None:
        self._check_cancel()
        message = STEPS[number - 1] + (f" - {detail}" if detail else "")
        if self._progress:
            self._progress(number, len(STEPS), message)

    def _check_cancel(self) -> None:
        if self._is_cancelled and self._is_cancelled():
            raise Cancelled("The assessment was cancelled.")

    # Acquisition (module A)

    def search(self, aoi: AreaOfInterest, start: date, end: date) -> list[SceneRecord]:
        """Scenes from every source with cloud at or below the limit, clearest first."""
        records: list[SceneRecord] = []
        errors = []
        for catalogue in self.catalogues:
            try:
                records.extend(catalogue.search(aoi, start, end, self.config.cloud_max))
            except CatalogueError as error:
                errors.append(str(error))
        if errors and not records:
            raise CatalogueError(" ".join(errors))
        for error in errors:
            self._note(f"{error} Using the other satellite only.")
        records.sort(key=lambda r: (r.cloud_pct if r.cloud_pct is not None else 100.0,
                                    r.acq_date))
        return records

    def fetch(self, record: SceneRecord, aoi: AreaOfInterest) -> SceneStack | None:
        """One scene over the area, from the cache or downloaded. None if it fails."""
        order = self.config.resample_order
        grid = aoi.working_grid(RESOLUTION_M[order])
        key = SceneCache.make_key(record.scene_id, grid, order)
        self._used_keys.add(key)
        stack = self.cache.lookup(key)
        if stack is not None:
            return stack

        catalogue = self._by_collection.get(record.provenance.get("collection"))
        if catalogue is None:
            return None
        last_error = None
        for _ in range(DOWNLOAD_ATTEMPTS):
            self._check_cancel()
            try:
                stack = catalogue.download(record, aoi, order)
                break
            except CatalogueError as error:
                last_error = error
        else:
            self._note(f"Skipped image {record.scene_id}: {last_error}")
            return None
        self.cache.add(key, record, stack)
        return stack

    def find_scenes(self, aoi: AreaOfInterest, start: date, end: date,
                    max_reads: int) -> list[tuple[SceneRecord, SceneStack]]:
        """Download up to max_reads of the clearest scenes in a window."""
        found = []
        for record in self.search(aoi, start, end)[:max_reads]:
            stack = self.fetch(record, aoi)
            if stack is not None:
                found.append((record, stack))
        return found

    # The whole assessment

    def run_assessment(self, aoi: AreaOfInterest, start: date, end: date,
                       recovery: bool = False, out_dir: str | None = None) -> AssessmentResult:
        self.notes = []
        self._used_keys = set()
        config = self.config
        grid = aoi.working_grid(RESOLUTION_M[config.resample_order])

        # 1 and 2: the after-fire image.
        self._step(1)
        candidates = self.search(aoi, start, end)
        if not candidates:
            raise NoUsableScenes(
                "No usable scenes: no image in those dates had cloud at or below "
                f"{config.cloud_max:g}%. Try a longer date window or a higher cloud limit."
            )
        post_record, post = self._clearest(aoi, candidates[:POST_FIRE_READS])

        # 3: the baseline.
        self._step(3, f"same weeks, 1 to 3 years before {post_record.acq_date}")
        selector = BaselineSelector()
        baseline = selector.select(
            post_record.date,
            lambda s, e: self.find_scenes(aoi, s, e, BASELINE_READS),
        )
        if baseline is None:
            raise NoUsableScenes(
                "No suitable baseline: there was no clear image of the area at the same "
                "time of year in the 3 years before the fire."
            )

        # 4: burn index.
        self._step(4)
        calculator = IndexCalculator()
        dnbr, dnbr_valid = calculator.dnbr(baseline.stack, post)

        # 5: severity and the fire decision.
        self._step(5)
        classifier = SeverityClassifier.from_config(config, grid.resolution)
        classes = classifier.run(dnbr, dnbr_valid)
        vectoriser = Vectoriser(grid.resolution)
        summary = vectoriser.summary(classes, dnbr, classifier)
        burnt_px = int(np.isin(classes, BURNT_CLASSES).sum())
        serious_px = int(np.isin(classes, SERIOUS_CLASSES).sum())
        burnt_ha = pixels_to_ha(burnt_px, grid.resolution)
        serious_ha = pixels_to_ha(serious_px, grid.resolution)
        burnt_unc = vectoriser.burnt_uncertainty(classes)
        largest_ha = largest_patch_ha(classes, grid.resolution)
        fire_confirmed = largest_ha >= CONFIRM_PATCH_HA
        if fire_confirmed:
            verdict = (f"Fire confirmed: about {burnt_ha:,.1f} ha burnt (+/- {burnt_unc:,.1f}), "
                       f"{serious_ha:,.1f} ha of it moderate to high severity.")
        elif burnt_px:
            verdict = (f"No clear fire: only scattered changes (largest patch {largest_ha:.1f} ha), "
                       "which are more likely cloud edges, cutting or seasonal change.")
        else:
            verdict = "No fire found: nothing burnt between the before and after-fire images."

        result = AssessmentResult(
            aoi=aoi, grid=grid, post_record=post_record, baseline=baseline, dnbr=dnbr,
            classes=classes, summary=summary, burnt_ha=burnt_ha, burnt_unc_ha=burnt_unc,
            serious_ha=serious_ha, fire_confirmed=fire_confirmed, verdict=verdict,
        )

        # 6: recovery.
        if recovery:
            if fire_confirmed:
                self._track_recovery(result, calculator, post)
            else:
                result.recovery_note = "Recovery was not tracked because no burn was found."

        # 7: report.
        self._step(7)
        result.provenance = self._provenance(result)
        folder = out_dir or os.path.join(
            config.output_dir,
            f"burn_{post_record.acq_date}_{datetime.now():%Y%m%d_%H%M%S}",
        )
        builder = ReportBuilder(folder, result.provenance)
        builder.check(summary)
        result.outputs.append(builder.export_geotiff(classes, grid))
        if burnt_px:
            features = vectoriser.to_polygons(classes, grid)
            result.outputs.append(builder.export_vector(features, grid.crs))
        result.outputs.extend(builder.export_csv(summary, result.recovery))
        result.outputs.append(builder.build_pdf(result))

        # Cache over its size limit: remove the oldest, never this run's images.
        self.cache.evict_lru(keep=self._used_keys)
        result.notes = list(self.notes)
        return result

    def _clearest(self, aoi, records) -> tuple[SceneRecord, SceneStack]:
        """Download candidates and keep the one with the most valid pixels."""
        best = None
        for index, record in enumerate(records, start=1):
            self._step(2, f"{record.sensor} {record.acq_date} ({index} of {len(records)})")
            stack = self.fetch(record, aoi)
            if stack is None:
                continue
            if best is None or stack.valid_fraction() > best[1].valid_fraction():
                best = (record, stack)
            if stack.valid_fraction() >= 0.9:
                break
        if best is None or best[1].valid_fraction() < MIN_VALID_FRACTION:
            raise NoUsableScenes(
                "No usable scenes: every after-fire image was too cloudy over the area."
            )
        return best

    def _track_recovery(self, result: AssessmentResult, calculator: IndexCalculator,
                        post: SceneStack) -> None:
        """Fill result.recovery with one point per month since the fire (Design 7.8)."""
        burnt = np.isin(result.classes, BURNT_CLASSES)
        try:
            control = auto_control(result.classes == UNBURNT, burnt)
            tracker = RecoveryTracker(burnt, control)
            tracker.set_reference(calculator.stack_nbr(result.baseline.stack),
                                  calculator.stack_nbr(post))
        except ProcessingError as error:
            result.recovery_note = str(error)
            return
        result.provenance["control_area_ha"] = round(
            pixels_to_ha(int(control.sum()), result.grid.resolution), 1)

        start = result.post_record.date + timedelta(days=1)
        today = date.today()
        if start >= today:
            result.recovery_note = "There are no images after the after-fire image yet."
            return
        self._step(6, "searching for later images")
        by_month: OrderedDict[str, list[SceneRecord]] = OrderedDict()
        for record in sorted(self.search(result.aoi, start, today),
                             key=lambda r: r.acq_date):
            by_month.setdefault(record.acq_date[:7], []).append(record)
        months = list(by_month)
        if len(months) > RECOVERY_MAX_IMAGES:
            step = -(-len(months) // RECOVERY_MAX_IMAGES)  # ceiling division
            months = months[::step]

        tracker.add_scene(result.post_record.date, calculator.stack_nbr(post))
        for index, month in enumerate(months, start=1):
            self._step(6, f"month {index} of {len(months)} ({month})")
            # Clearest two images of the month; the first clear enough is used.
            for record in sorted(by_month[month], key=lambda r: r.cloud_pct or 0.0)[:2]:
                stack = self.fetch(record, result.aoi)
                if stack is not None and tracker.add_scene(record.date,
                                                           calculator.stack_nbr(stack)):
                    break
        result.recovery = tracker.curve()
        if len(result.recovery) < 2:
            result.recovery_note = "No later image was clear enough over the burn."

    def _provenance(self, result: AssessmentResult) -> dict:
        post = result.post_record
        aoi = result.aoi
        provenance = {
            "post_fire_scene": post.scene_id,
            "post_fire_sensor": post.sensor,
            "post_fire_date": post.acq_date,
            "baseline_dates": result.baseline.dates,
            "baseline_scenes": result.baseline.scene_ids,
            "area_bbox": f"N {aoi.north} S {aoi.south} W {aoi.west} E {aoi.east}",
            "resample_order": self.config.resample_order,
            "class_bounds": self.config.class_bounds,
            "mmu_ha": self.config.mmu_ha,
            "cloud_max_pct": self.config.cloud_max,
            "data_sources": "Sentinel-2 L2A (Earth Search, AWS); Landsat C2 L2 (Planetary Computer)",
            "software_version": SOFTWARE_VERSION,
            "generated": datetime.now().isoformat(timespec="seconds"),
        }
        if result.provenance.get("control_area_ha") is not None:
            provenance["control_area_ha"] = result.provenance["control_area_ha"]
        if result.recovery_note:
            provenance["recovery_note"] = result.recovery_note
        return provenance

    def _note(self, text: str) -> None:
        self.notes.append(text)
