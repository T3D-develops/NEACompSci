"""Tests for the analysis modules. Run: python -m unittest discover -s tests"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import validation
from config import Config
from indices import IndexCalculator
from severity import (
    HIGH,
    LOW,
    MODERATE_HIGH,
    MODERATE_LOW,
    NO_DATA,
    REGROWTH_HIGH,
    REGROWTH_LOW,
    UNBURNT,
    SeverityClassifier,
    label_regions,
    mmu_pixels,
)
from stack import ProcessingError, SceneStack, pixel_ha, pixels_to_ha


def make_stack(nir, swir, valid=None, order="aggregate_20m"):
    """Build a two-band stack from small lists."""
    nir = np.array(nir, dtype=np.float32)
    swir = np.array(swir, dtype=np.float32)
    if valid is None:
        valid = np.ones(nir.shape, dtype=bool)
    resolution = 20.0 if order == "aggregate_20m" else 10.0
    return SceneStack(np.stack([nir, swir]), ("nir", "swir2"), valid,
                      resolution=resolution, order=order)


class TestPixelArea(unittest.TestCase):
    def test_pixel_ha(self):
        self.assertAlmostEqual(pixel_ha(20), 0.04)
        self.assertAlmostEqual(pixel_ha(10), 0.01)

    def test_pixels_to_ha(self):
        self.assertAlmostEqual(pixels_to_ha(25, 20), 1.0)

    def test_mmu_pixels(self):
        # 0.5 ha is 12.5 pixels at 20 m, rounded up to 13 (Design 8).
        self.assertEqual(mmu_pixels(0.5, 20), 13)
        self.assertEqual(mmu_pixels(0.04, 20), 1)
        self.assertEqual(mmu_pixels(0.5, 10), 50)


class TestSceneStack(unittest.TestCase):
    def test_band_by_name(self):
        stack = make_stack([[0.4]], [[0.1]])
        self.assertAlmostEqual(float(stack.band("swir2")[0, 0]), 0.1)

    def test_missing_band_rejected(self):
        with self.assertRaises(ProcessingError):
            make_stack([[0.4]], [[0.1]]).band("swir1")

    def test_valid_fraction(self):
        stack = make_stack([[0.4, 0.4]], [[0.1, 0.1]], valid=[[True, False]])
        self.assertEqual(stack.valid_fraction(), 0.5)

    def test_mask_shape_must_match(self):
        with self.assertRaises(ProcessingError):
            make_stack([[0.4, 0.4]], [[0.1, 0.1]], valid=[[True]])

    def test_bad_order_rejected(self):
        with self.assertRaises(ProcessingError):
            make_stack([[0.4]], [[0.1]], order="nonsense")


class TestIndexCalculator(unittest.TestCase):
    def test_nbr_formula(self):
        nbr = IndexCalculator().nbr(np.array([0.4, 0.1]), np.array([0.1, 0.3]))
        self.assertAlmostEqual(float(nbr[0]), 0.6, places=5)
        self.assertAlmostEqual(float(nbr[1]), -0.5, places=5)
        self.assertEqual(nbr.dtype, np.float32)

    def test_zero_sum_is_no_data(self):
        nbr = IndexCalculator().nbr(np.array([0.0, 0.2]), np.array([0.0, -0.2]))
        self.assertTrue(np.isnan(nbr).all())

    def test_invalid_pixel_is_no_data(self):
        nbr = IndexCalculator().nbr(np.array([0.4, 0.4]), np.array([0.1, 0.1]),
                                    valid_mask=np.array([True, False]))
        self.assertFalse(np.isnan(nbr[0]))
        self.assertTrue(np.isnan(nbr[1]))

    def test_band_shapes_must_match(self):
        with self.assertRaises(ProcessingError):
            IndexCalculator().nbr(np.zeros((2, 2)), np.zeros((3, 3)))

    def test_dnbr_is_pre_minus_post(self):
        # Before: NBR 0.6. After: NBR -0.2. dNBR = 0.8.
        pre = make_stack([[0.4]], [[0.1]])
        post = make_stack([[0.2]], [[0.3]])
        dnbr, valid = IndexCalculator().dnbr(pre, post)
        self.assertAlmostEqual(float(dnbr[0, 0]), 0.8, places=5)
        self.assertTrue(valid[0, 0])

    def test_dnbr_masked_if_invalid_in_either_scene(self):
        pre = make_stack([[0.4, 0.4, 0.4]], [[0.1, 0.1, 0.1]],
                         valid=[[True, False, True]])
        post = make_stack([[0.2, 0.2, 0.2]], [[0.3, 0.3, 0.3]],
                          valid=[[True, True, False]])
        dnbr, valid = IndexCalculator().dnbr(pre, post)
        self.assertEqual(list(valid[0]), [True, False, False])
        self.assertTrue(np.isnan(dnbr[0, 1]) and np.isnan(dnbr[0, 2]))

    def test_different_orders_refused(self):
        # Criterion 6.
        pre = make_stack([[0.4]], [[0.1]], order="aggregate_20m")
        post = make_stack([[0.2]], [[0.3]], order="upsample_10m")
        with self.assertRaises(ProcessingError):
            IndexCalculator().dnbr(pre, post)

    def test_different_grids_refused(self):
        pre = make_stack([[0.4]], [[0.1]])
        post = make_stack([[0.2, 0.2]], [[0.3, 0.3]])
        with self.assertRaises(ProcessingError):
            IndexCalculator().dnbr(pre, post)


class TestClassify(unittest.TestCase):
    def test_one_value_per_class(self):
        dnbr = np.array([-0.4, -0.2, 0.0, 0.2, 0.3, 0.5, 0.9])
        classes = SeverityClassifier().classify(dnbr)
        self.assertEqual(list(classes), [REGROWTH_HIGH, REGROWTH_LOW, UNBURNT, LOW,
                                         MODERATE_LOW, MODERATE_HIGH, HIGH])
        self.assertEqual(classes.dtype, np.uint8)

    def test_boundaries_start_the_next_class(self):
        dnbr = np.array([-0.5, -0.25, -0.1, 0.1, 0.27, 0.44, 0.66, 1.3])
        classes = SeverityClassifier().classify(dnbr)
        self.assertEqual(list(classes), [0, 1, 2, 3, 4, 5, 6, 6])

    def test_out_of_range_and_nan_are_no_data(self):
        dnbr = np.array([-0.51, 1.31, np.nan])
        classes = SeverityClassifier().classify(dnbr)
        self.assertEqual(list(classes), [NO_DATA] * 3)

    def test_valid_mask_applied(self):
        classes = SeverityClassifier().classify(np.array([0.5, 0.5]),
                                                valid_mask=np.array([True, False]))
        self.assertEqual(list(classes), [MODERATE_HIGH, NO_DATA])

    def test_custom_bounds(self):
        bounds = [-1, -0.5, 0, 0.2, 0.4, 0.6, 0.8, 1]
        classes = SeverityClassifier(bounds=bounds).classify(np.array([0.1, 0.7]))
        self.assertEqual(list(classes), [UNBURNT, MODERATE_HIGH])

    def test_bad_bounds_rejected(self):
        with self.assertRaises(validation.ValidationError):
            SeverityClassifier(bounds=[0, 0, 1, 2, 3, 4, 5, 6])

    def test_from_config(self):
        classifier = SeverityClassifier.from_config(Config(mmu_ha=0.5), 20)
        self.assertEqual(classifier.mmu_px, 13)


class TestLabelRegions(unittest.TestCase):
    def test_two_regions(self):
        mask = np.array([[1, 1, 0, 0],
                         [0, 0, 0, 1],
                         [0, 0, 0, 1]], dtype=bool)
        labels, sizes = label_regions(mask)
        self.assertEqual(sizes, [0, 2, 2])
        self.assertEqual(labels[0, 0], labels[0, 1])
        self.assertNotEqual(labels[0, 0], labels[1, 3])
        self.assertEqual(labels[2, 0], 0)

    def test_diagonal_joins_only_with_8(self):
        mask = np.array([[1, 0],
                         [0, 1]], dtype=bool)
        self.assertEqual(label_regions(mask, connectivity=8)[1], [0, 2])
        self.assertEqual(label_regions(mask, connectivity=4)[1], [0, 1, 1])

    def test_empty_mask(self):
        labels, sizes = label_regions(np.zeros((3, 3), dtype=bool))
        self.assertEqual(sizes, [0])
        self.assertFalse(labels.any())

    def test_bad_connectivity_rejected(self):
        with self.assertRaises(ValueError):
            label_regions(np.zeros((2, 2), dtype=bool), connectivity=6)


class TestMinimumMappingUnit(unittest.TestCase):
    def test_small_burn_set_to_unburnt(self):
        classes = np.full((6, 6), UNBURNT, dtype=np.uint8)
        classes[1:3, 1:3] = HIGH  # 4 pixels
        result = SeverityClassifier(mmu_px=5).apply_mmu(classes)
        self.assertTrue((result == UNBURNT).all())

    def test_large_burn_kept(self):
        classes = np.full((6, 6), UNBURNT, dtype=np.uint8)
        classes[1:4, 1:4] = LOW  # 9 pixels
        result = SeverityClassifier(mmu_px=5).apply_mmu(classes)
        self.assertTrue((result[1:4, 1:4] == LOW).all())

    def test_mixed_classes_count_as_one_burn(self):
        # 3 high + 3 low pixels touching make one 6-pixel burn.
        classes = np.full((5, 5), UNBURNT, dtype=np.uint8)
        classes[1, 1:4] = HIGH
        classes[2, 1:4] = LOW
        result = SeverityClassifier(mmu_px=5).apply_mmu(classes)
        np.testing.assert_array_equal(result, classes)

    def test_regrowth_and_no_data_untouched(self):
        classes = np.array([[REGROWTH_HIGH, NO_DATA, UNBURNT]], dtype=np.uint8)
        result = SeverityClassifier(mmu_px=5).apply_mmu(classes)
        np.testing.assert_array_equal(result, classes)

    def test_small_hole_filled_with_surrounding_class(self):
        classes = np.full((7, 7), UNBURNT, dtype=np.uint8)
        classes[1:6, 1:6] = MODERATE_LOW
        classes[3, 3] = UNBURNT
        result = SeverityClassifier(mmu_px=5).apply_mmu(classes)
        self.assertEqual(result[3, 3], MODERATE_LOW)
        # Unburnt ground outside the burn is not a hole.
        self.assertEqual(result[0, 0], UNBURNT)

    def test_hole_takes_most_common_neighbour(self):
        classes = np.full((5, 5), HIGH, dtype=np.uint8)
        classes[:, :2] = LOW
        classes[2, 2] = UNBURNT  # neighbours: 1 low, 3 high
        result = SeverityClassifier(mmu_px=5).apply_mmu(classes)
        self.assertEqual(result[2, 2], HIGH)

    def test_large_hole_kept(self):
        classes = np.full((7, 7), HIGH, dtype=np.uint8)
        classes[2:5, 2:5] = UNBURNT  # 9 pixels
        result = SeverityClassifier(mmu_px=5).apply_mmu(classes)
        self.assertTrue((result[2:5, 2:5] == UNBURNT).all())

    def test_hole_touching_no_data_kept(self):
        classes = np.full((5, 5), HIGH, dtype=np.uint8)
        classes[2, 2] = UNBURNT
        classes[2, 3] = NO_DATA
        result = SeverityClassifier(mmu_px=5).apply_mmu(classes)
        self.assertEqual(result[2, 2], UNBURNT)

    def test_input_not_changed(self):
        classes = np.full((4, 4), UNBURNT, dtype=np.uint8)
        classes[1, 1] = HIGH
        SeverityClassifier(mmu_px=5).apply_mmu(classes)
        self.assertEqual(classes[1, 1], HIGH)


class TestEndToEnd(unittest.TestCase):
    def test_synthetic_burn(self):
        # 20 x 20 healthy scene; a 6 x 6 burn and one noisy burnt pixel afterwards.
        pre = make_stack(np.full((20, 20), 0.4), np.full((20, 20), 0.1))
        nir_post = np.full((20, 20), 0.4)
        swir_post = np.full((20, 20), 0.1)
        nir_post[5:11, 5:11] = 0.15
        swir_post[5:11, 5:11] = 0.3
        nir_post[17, 17] = 0.15
        swir_post[17, 17] = 0.3
        post = make_stack(nir_post, swir_post)

        dnbr, valid = IndexCalculator().dnbr(pre, post)
        classes = SeverityClassifier.from_config(Config(), post.resolution).run(dnbr, valid)

        self.assertTrue((classes[5:11, 5:11] == HIGH).all())
        self.assertEqual(classes[17, 17], UNBURNT)
        burnt_ha = pixels_to_ha(int((classes == HIGH).sum()), post.resolution)
        self.assertAlmostEqual(burnt_ha, 36 * 0.04)


if __name__ == "__main__":
    unittest.main(verbosity=2)
