"""Tests for the core modules. Run: python -m unittest discover -s tests"""

import json
import os
import sys
import tempfile
import unittest
from datetime import date

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import validation
from area import AreaOfInterest
from config import Config
from catalogue import LandsatCatalogue, SceneRecord, SentinelCatalogue


class TestBboxValidation(unittest.TestCase):
    def test_valid_box_returns_area(self):
        area = validation.validate_bbox(north=54.312, south=54.268,
                                        west=-2.104, east=-2.021)
        self.assertAlmostEqual(area, 26.5, delta=1.0)

    def test_area_formula_sanity(self):
        # 0.09 deg lat is about 10 km; 0.09 deg lon at 54N is about 5.9 km.
        km2 = validation.bbox_area_km2(north=54.09, south=54.0, west=-2.09, east=-2.0)
        self.assertTrue(50 < km2 < 65, km2)

    def test_south_not_below_north(self):
        with self.assertRaises(validation.ValidationError):
            validation.validate_bbox(north=54.0, south=54.3, west=-2.1, east=-2.0)

    def test_outside_uk_rejected(self):
        with self.assertRaises(validation.ValidationError):
            validation.validate_bbox(north=48.0, south=47.0, west=-2.1, east=-2.0)

    def test_too_large_rejected(self):
        with self.assertRaises(validation.ValidationError):
            validation.validate_bbox(north=55.0, south=50.0, west=-5.0, east=1.0)

    def test_non_numeric_rejected(self):
        with self.assertRaises(validation.ValidationError):
            validation.validate_bbox(north="abc", south=54.0, west=-2.1, east=-2.0)


class TestOtherValidation(unittest.TestCase):
    def test_date_window_ok(self):
        length = validation.validate_date_window(
            date(2025, 7, 12), date(2025, 8, 2), today=date(2026, 11, 2)
        )
        self.assertEqual(length, 21)

    def test_date_window_future_rejected(self):
        with self.assertRaises(validation.ValidationError):
            validation.validate_date_window(
                date(2026, 1, 1), date(2027, 1, 1), today=date(2026, 11, 2)
            )

    def test_date_window_too_long_rejected(self):
        with self.assertRaises(validation.ValidationError):
            validation.validate_date_window(
                date(2025, 1, 1), date(2025, 6, 1), today=date(2026, 11, 2)
            )

    def test_cloud_reset_to_20(self):
        self.assertEqual(validation.clean_cloud(150), 20.0)
        self.assertEqual(validation.clean_cloud("x"), 20.0)
        self.assertEqual(validation.clean_cloud(35), 35.0)

    def test_class_bounds_must_ascend(self):
        good = [-0.5, -0.25, -0.1, 0.1, 0.27, 0.44, 0.66, 1.3]
        self.assertEqual(validation.validate_class_bounds(good), good)
        with self.assertRaises(validation.ValidationError):
            validation.validate_class_bounds([0, 0, 1, 2, 3, 4, 5, 6])

    def test_mmu_range(self):
        self.assertEqual(validation.validate_mmu(0.5), 0.5)
        with self.assertRaises(validation.ValidationError):
            validation.validate_mmu(20)


class TestArea(unittest.TestCase):
    def test_area_ha_matches_km2(self):
        aoi = AreaOfInterest.from_bbox(54.312, 54.268, -2.104, -2.021)
        self.assertAlmostEqual(aoi.area_ha(), 2650, delta=150)

    def test_invalid_box_raises(self):
        with self.assertRaises(validation.ValidationError):
            AreaOfInterest.from_bbox(10, 9, 0, 1)

    def test_stac_bbox_order(self):
        aoi = AreaOfInterest.from_bbox(54.312, 54.268, -2.104, -2.021)
        self.assertEqual(aoi.stac_bbox(), [-2.104, 54.268, -2.021, 54.312])


class TestConfig(unittest.TestCase):
    def test_defaults_validate(self):
        Config().validate()

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            cfg = Config(cloud_max=30, mmu_ha=0.8)
            cfg.save(path)
            loaded = Config.load(path)
            self.assertEqual(loaded.cloud_max, 30)
            self.assertEqual(loaded.mmu_ha, 0.8)
            self.assertEqual(loaded.class_bounds, cfg.class_bounds)

    def test_bad_resample_order_rejected(self):
        with self.assertRaises(validation.ValidationError):
            Config(resample_order="nonsense").validate()

    def test_password_not_persisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            Config(copernicus_user="me@example.com").save(path)
            with open(path) as handle:
                text = handle.read()
            self.assertNotIn("password", text.lower())


class TestCatalogueParsing(unittest.TestCase):
    SAMPLE = {
        "type": "FeatureCollection",
        "features": [
            {
                "id": "S2A_MSIL2A_20250714",
                "properties": {"datetime": "2025-07-14T11:00:00Z",
                               "eo:cloud_cover": 3.2, "grid:code": "30UVF"},
                "assets": {"B12": {"href": "http://example/B12.tif"}},
            },
            {
                "id": "S2B_MSIL2A_20250601",
                "properties": {"datetime": "2025-06-01T11:00:00Z",
                               "eo:cloud_cover": 8.0, "grid:code": "30UVF"},
                "assets": {},
            },
        ],
    }

    def test_parse_and_sort_newest_first(self):
        records = SentinelCatalogue()._parse_items(self.SAMPLE)
        records.sort(key=lambda r: r.acq_date, reverse=True)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0].acq_date, "2025-07-14")
        self.assertEqual(records[0].cloud_pct, 3.2)
        self.assertEqual(records[0].sensor, "Sentinel-2")
        self.assertEqual(records[0].tile, "30UVF")

    def test_scene_record_row_round_trip(self):
        record = SceneRecord("id1", "Sentinel-2", "30UVF", "2025-07-14", 3.2,
                             provenance={"collection": "SENTINEL-2"})
        row = record.to_row()
        self.assertIsInstance(row["provenance"], str)
        back = SceneRecord.from_row(row)
        self.assertEqual(back.provenance, {"collection": "SENTINEL-2"})
        self.assertEqual(back.scene_id, "id1")


class TestValidMask(unittest.TestCase):
    def test_sentinel_scl_mask(self):
        # Keep 4, 5, 7; drop 6 water, 8 cloud, 11 snow.
        scl = np.array([[4, 5, 7], [6, 8, 11]], dtype=np.uint8)
        mask = SentinelCatalogue().valid_mask(scl)
        self.assertTrue(mask[0].all())
        self.assertFalse(mask[1].any())

    def test_landsat_qa_mask(self):
        clear = 0
        cloud = 1 << 3
        water = 1 << 7
        qa = np.array([[clear, cloud, water]], dtype=np.uint16)
        mask = LandsatCatalogue().valid_mask(qa)
        self.assertEqual(list(mask[0]), [True, False, False])

    def test_reflectance_scale(self):
        sentinel = SentinelCatalogue()
        self.assertAlmostEqual(2000 * sentinel.scale + sentinel.offset, 0.1)
        landsat = LandsatCatalogue()
        self.assertAlmostEqual(10000 * landsat.scale + landsat.offset, 0.075)


if __name__ == "__main__":
    unittest.main(verbosity=2)
