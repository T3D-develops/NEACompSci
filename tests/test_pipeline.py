"""Tests for the cache, baseline, recovery, vectorising, reporting and the whole
pipeline. No internet is needed: a fake catalogue makes synthetic images.
Run: python -m unittest discover -s tests
"""

import csv
import os
import sys
import tempfile
import time
import unittest
from datetime import date, timedelta

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from area import AreaOfInterest, Grid
from baseline import BaselineSelector, same_day_other_year
from cache import SceneCache
from catalogue import Catalogue, LandsatCatalogue, SceneRecord
from config import Config
from pipeline import CONFIRM_PATCH_HA, Pipeline, largest_patch_ha
from recovery import RecoveryTracker, auto_control, grow
from report import ReportBuilder
from severity import HIGH, NO_DATA, UNBURNT, SeverityClassifier
from stack import ProcessingError, SceneStack
from vectorise import Vectoriser, boundary_pixels, ring_area

GRID = Grid(west=400000.0, north=500000.0, width=10, height=8, resolution=20.0)


def make_stack(nir, swir, valid=None, grid=GRID):
    nir = np.asarray(nir, dtype=np.float32)
    swir = np.asarray(swir, dtype=np.float32)
    if valid is None:
        valid = np.ones(nir.shape, dtype=bool)
    return SceneStack(bands=np.stack([nir, swir]), band_names=("nir", "swir2"),
                      valid_mask=valid, transform=grid, resolution=grid.resolution)


def record(scene_id, day="2025-07-14", cloud=5.0):
    return SceneRecord(scene_id, "Sentinel-2", "30UWF", day, cloud)


class TestGrid(unittest.TestCase):
    def test_grid_snaps_to_whole_pixels(self):
        aoi = AreaOfInterest.from_bbox(54.312, 54.268, -2.104, -2.021)
        grid = aoi.working_grid(20.0)
        self.assertEqual(grid.west % 20, 0)
        self.assertEqual(grid.north % 20, 0)
        # About 5.4 km wide and 4.9 km tall at 20 m.
        self.assertTrue(250 < grid.width < 300, grid.width)
        self.assertTrue(230 < grid.height < 270, grid.height)

    def test_grid_list_round_trip(self):
        self.assertEqual(Grid.from_list(GRID.to_list()), GRID)


class TestSceneCache(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.cache = SceneCache(self.folder.name, cap_gb=100)

    def tearDown(self):
        self.cache.close()
        self.folder.cleanup()

    def test_add_then_lookup(self):
        stack = make_stack(np.full((8, 10), 0.4), np.full((8, 10), 0.1))
        key = SceneCache.make_key("S2A_1", GRID, "aggregate_20m")
        self.cache.add(key, record("S2A_1"), stack)
        back = self.cache.lookup(key)
        self.assertIsNotNone(back)
        np.testing.assert_array_equal(back.bands, stack.bands)
        self.assertEqual(back.band_names, ("nir", "swir2"))
        self.assertEqual(back.transform, GRID)

    def test_unknown_key_is_none(self):
        self.assertIsNone(self.cache.lookup("nothing"))

    def test_damaged_file_is_removed(self):
        stack = make_stack(np.ones((8, 10)), np.ones((8, 10)))
        path = self.cache.add("k", record("k"), stack)
        with open(path, "ab") as handle:
            handle.write(b"damage")
        self.assertIsNone(self.cache.lookup("k"))
        self.assertFalse(os.path.exists(path))
        self.assertEqual(self.cache.total_bytes(), 0)

    def test_lookup_updates_last_used(self):
        stack = make_stack(np.ones((8, 10)), np.ones((8, 10)))
        self.cache.add("k", record("k"), stack)
        before = self.cache.conn.execute("SELECT last_used FROM scenes").fetchone()[0]
        time.sleep(0.01)
        self.cache.lookup("k")
        after = self.cache.conn.execute("SELECT last_used FROM scenes").fetchone()[0]
        self.assertGreater(after, before)

    def test_evict_least_recently_used_but_not_kept(self):
        stack = make_stack(np.random.rand(8, 10), np.random.rand(8, 10))
        for key in ("old", "middle", "new"):
            self.cache.add(key, record(key), stack)
            time.sleep(0.01)
        one_file = self.cache.total_bytes() / 3
        # Room for about one and a half files: two must go, but "old" is kept.
        self.cache.cap_gb = one_file * 1.5 / 1024 ** 3
        evicted = self.cache.evict_lru(keep={"old"})
        self.assertEqual(evicted, ["middle", "new"])
        self.assertIsNotNone(self.cache.lookup("old"))


class TestBaseline(unittest.TestCase):
    def test_windows_are_same_weeks_earlier_years(self):
        windows = BaselineSelector().windows(date(2025, 7, 14))
        self.assertEqual(len(windows), 3)
        self.assertEqual(windows[0], (date(2024, 6, 14), date(2024, 8, 13)))
        self.assertEqual(windows[2][0].year, 2022)

    def test_leap_day(self):
        self.assertEqual(same_day_other_year(date(2024, 2, 29), 1), date(2023, 2, 28))

    def test_median_ignores_invalid_pixels(self):
        valid = np.ones((8, 10), dtype=bool)
        cloudy = valid.copy()
        cloudy[0, 0] = False
        stacks = [make_stack(np.full((8, 10), v), np.full((8, 10), 0.1), m)
                  for v, m in ((0.2, valid), (0.3, valid), (0.9, cloudy))]
        result = BaselineSelector.composite(stacks)
        self.assertAlmostEqual(float(result.bands[0, 0, 0]), 0.25, places=5)  # 0.9 ignored
        self.assertAlmostEqual(float(result.bands[0, 1, 1]), 0.3, places=5)

    def test_skips_years_with_no_clear_scene(self):
        clear = make_stack(np.full((8, 10), 0.4), np.full((8, 10), 0.1))
        cloudy = make_stack(np.full((8, 10), 0.4), np.full((8, 10), 0.1),
                            np.zeros((8, 10), dtype=bool))

        def find(start, end):
            if start.year == 2024:
                return [(record("cloudy", "2024-07-10"), cloudy)]
            return [(record("clear", f"{start.year}-07-10"), clear)]

        baseline = BaselineSelector().select(date(2025, 7, 14), find)
        self.assertEqual(baseline.dates, ["2023-07-10"])

    def test_no_baseline(self):
        self.assertIsNone(BaselineSelector().select(date(2025, 7, 14), lambda s, e: []))


class TestRecovery(unittest.TestCase):
    def setUp(self):
        self.burnt = np.zeros((10, 10), dtype=bool)
        self.burnt[:, :3] = True
        self.control = np.zeros((10, 10), dtype=bool)
        self.control[:, 6:] = True
        self.tracker = RecoveryTracker(self.burnt, self.control)

    def nbr(self, burn_value, control_value=0.6):
        values = np.full((10, 10), control_value, dtype=np.float32)
        values[self.burnt] = burn_value
        return values

    def test_zero_after_fire_and_hundred_when_back_to_before(self):
        self.tracker.set_reference(self.nbr(0.6), self.nbr(-0.2))
        self.assertTrue(self.tracker.add_scene(date(2025, 8, 1), self.nbr(-0.2)))
        self.assertTrue(self.tracker.add_scene(date(2026, 8, 1), self.nbr(0.6)))
        self.assertTrue(self.tracker.add_scene(date(2025, 12, 1), self.nbr(0.2)))
        curve = self.tracker.curve()
        self.assertEqual([round(p) for _, _, p in curve], [0, 50, 100])
        self.assertEqual(curve[1][0], date(2025, 12, 1))  # kept in date order

    def test_no_burn_signal(self):
        with self.assertRaises(ProcessingError):
            self.tracker.set_reference(self.nbr(0.5), self.nbr(0.5))

    def test_cloudy_scene_skipped(self):
        self.tracker.set_reference(self.nbr(0.6), self.nbr(-0.2))
        cloudy = self.nbr(0.1)
        cloudy[:, :3] = np.nan  # the whole burn is cloud
        self.assertFalse(self.tracker.add_scene(date(2025, 9, 1), cloudy))
        self.assertEqual(self.tracker.curve(), [])

    def test_control_cannot_overlap_burn(self):
        with self.assertRaises(ProcessingError):
            RecoveryTracker(self.burnt, self.burnt)

    def test_auto_control_keeps_a_gap(self):
        unburnt = ~self.burnt
        control = auto_control(unburnt, self.burnt, gap_px=2)
        self.assertFalse(control[:, :5].any())
        self.assertTrue(control[:, 5:].all())

    def test_grow(self):
        mask = np.zeros((5, 5), dtype=bool)
        mask[2, 2] = True
        self.assertEqual(int(grow(mask, 1).sum()), 9)


class TestVectoriser(unittest.TestCase):
    def test_ring_area(self):
        square = [(0, 0), (20, 0), (20, 20), (0, 20), (0, 0)]
        self.assertEqual(ring_area(square), 400)

    def test_boundary_pixels(self):
        mask = np.zeros((5, 5), dtype=bool)
        mask[1:4, 1:4] = True
        self.assertEqual(boundary_pixels(mask), 8)  # all but the centre

    def test_polygons_and_summary(self):
        classes = np.full((8, 10), UNBURNT, dtype=np.uint8)
        classes[2:6, 2:6] = HIGH  # 16 pixels = 0.64 ha
        classes[0, 9] = NO_DATA
        vectoriser = Vectoriser(20.0)
        features = vectoriser.to_polygons(classes, GRID)
        self.assertEqual(len(features), 1)
        self.assertAlmostEqual(features[0]["properties"]["area_ha"], 0.64)
        dnbr = np.where(classes == HIGH, 1.0, 0.0).astype(np.float32)
        summary = vectoriser.summary(classes, dnbr, SeverityClassifier())
        by_name = {row.name: row for row in summary}
        self.assertAlmostEqual(by_name["High"].hectares, 0.64)
        self.assertAlmostEqual(by_name["High"].share_pct, 100.0)
        self.assertAlmostEqual(by_name["Unburnt"].hectares, 63 * 0.04)

    def test_largest_patch(self):
        classes = np.full((20, 20), UNBURNT, dtype=np.uint8)
        classes[0:2, 0:2] = HIGH  # 4 px
        classes[10:20, 10:20] = HIGH  # 100 px = 4 ha
        self.assertAlmostEqual(largest_patch_ha(classes, 20.0), 4.0)


class TestReport(unittest.TestCase):
    def test_csv_and_geotiff(self):
        classes = np.full((8, 10), UNBURNT, dtype=np.uint8)
        classes[2:6, 2:6] = HIGH
        summary = Vectoriser(20.0).summary(classes, np.zeros((8, 10), np.float32),
                                           SeverityClassifier())
        with tempfile.TemporaryDirectory() as folder:
            builder = ReportBuilder(folder, {"post_fire_scene": "x", "baseline_dates": ["d"]})
            builder.check(summary)
            paths = builder.export_csv(summary, [(date(2025, 8, 1), -0.5, 0.0)])
            with open(paths[0]) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["severity"], "High")
            tif = builder.export_geotiff(classes, GRID)
            import rasterio

            with rasterio.open(tif) as dataset:
                self.assertEqual(dataset.crs.to_epsg(), 27700)
                np.testing.assert_array_equal(dataset.read(1), classes)

    def test_missing_source_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            from report import ReportError

            with self.assertRaises(ReportError):
                ReportBuilder(folder, {}).check([])


class TestLandsatNames(unittest.TestCase):
    def test_platform_name(self):
        self.assertEqual(LandsatCatalogue()._sensor_name({"platform": "landsat-9"}), "Landsat 9")


# A whole assessment with synthetic images

FIRE_DAY = date(2025, 7, 10)


class FakeCatalogue(Catalogue):
    """One clear image on the 14th of every month. A square burns on FIRE_DAY and
    grows back over 12 months."""

    SENSOR = "Fake"
    COLLECTION = "fake"

    def search(self, aoi, start, end, max_cloud):
        records = []
        day = date(start.year, start.month, 14)
        while day <= end:
            if day >= start:
                records.append(SceneRecord(f"fake_{day}", "Fake", "T1", day.isoformat(), 1.0,
                                           provenance={"collection": "fake"}))
            day = date(day.year + day.month // 12, day.month % 12 + 1, 14)
        return records

    def download(self, record, aoi, order="aggregate_20m", band_names=("nir", "swir2")):
        grid = aoi.working_grid(20.0)
        nir = np.full(grid.shape, 0.4, dtype=np.float32)
        swir = np.full(grid.shape, 0.1, dtype=np.float32)
        day = record.date
        if day > FIRE_DAY:
            months = (day - FIRE_DAY).days / 30.0
            grown = min(1.0, months / 12.0)
            rows, cols = grid.shape
            burn = (slice(rows // 4, rows // 2), slice(cols // 4, cols // 2))
            nir[burn] = 0.1 + 0.3 * grown
            swir[burn] = 0.3 - 0.2 * grown
        return SceneStack(bands=np.stack([nir, swir]), band_names=band_names,
                          valid_mask=np.ones(grid.shape, dtype=bool), transform=grid,
                          resolution=20.0, order=order)

    def valid_mask(self, quality_band):
        return np.ones(quality_band.shape, dtype=bool)


class TestWholePipeline(unittest.TestCase):
    def test_fire_found_and_recovery_tracked(self):
        aoi = AreaOfInterest.from_bbox(54.30, 54.28, -2.08, -2.05)
        with tempfile.TemporaryDirectory() as folder:
            config = Config(cache_dir=os.path.join(folder, "cache"),
                            output_dir=os.path.join(folder, "out"))
            steps = []
            pipeline = Pipeline(config, catalogues=[FakeCatalogue()],
                                progress=lambda n, total, msg: steps.append(n))
            result = pipeline.run_assessment(aoi, date(2025, 7, 12), date(2025, 8, 1),
                                             recovery=True)
            pipeline.cache.close()

            self.assertTrue(result.fire_confirmed, result.verdict)
            self.assertGreater(result.burnt_ha, CONFIRM_PATCH_HA)
            self.assertEqual(result.post_record.acq_date, "2025-07-14")
            self.assertEqual(result.baseline.dates, ["2024-06-14", "2024-07-14"])  # +/- 30 days
            pcts = [pct for _, _, pct in result.recovery]
            self.assertAlmostEqual(pcts[0], 0.0, places=3)
            self.assertGreater(pcts[-1], 90.0)
            self.assertEqual(steps[0], 1)
            self.assertEqual(steps[-1], 7)
            for path in result.outputs:
                self.assertTrue(os.path.isfile(path), path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
