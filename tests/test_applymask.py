import unittest
import numpy.testing as testing
import numpy as np
import hpgeom as hpg

import healsparse


class ApplyMaskTestCase(unittest.TestCase):
    def test_apply_mask_int(self):
        """
        Test apply_mask on an integer map
        """

        # Create an integer mask map, using a box...

        nside_coverage = 32
        nside_sparse = 2**15

        box = healsparse.geom.Polygon(ra=[200.0, 200.2, 200.2, 200.0],
                                      dec=[10.0, 10.0, 10.2, 10.2],
                                      value=4)

        mask_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, np.int16, sentinel=0)
        healsparse.geom.realize_geom(box, mask_map)

        # Create an integer value map, using a bigger box...

        box2 = healsparse.geom.Polygon(ra=[199.8, 200.4, 200.4, 199.8],
                                       dec=[9.8, 9.8, 10.4, 10.4],
                                       value=1)
        int_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, np.int16, sentinel=0)
        healsparse.geom.realize_geom(box2, int_map)

        # First tests are with duplicates for reuse
        valid_pixels = int_map.valid_pixels

        # Default, mask all bits
        masked_map = int_map.apply_mask(mask_map, in_place=False)
        masked_pixels = mask_map.valid_pixels

        # Masked pixels should be zero
        testing.assert_array_equal(masked_map.get_values_pix(masked_pixels), 0)

        # Pixels that are in the original but are not in the masked pixels should be 1
        still_good0, = np.where((int_map.get_values_pix(valid_pixels) > 0) &
                                (mask_map.get_values_pix(valid_pixels) == 0))
        testing.assert_array_equal(masked_map.get_values_pix(valid_pixels[still_good0]), 1)

        # Pixels in the original map should all be 1
        testing.assert_array_equal(int_map.get_values_pix(valid_pixels), 1)

        # Mask specific bits (in the mask)
        masked_map = int_map.apply_mask(mask_map, mask_bits=4, in_place=False)
        masked_pixels = mask_map.valid_pixels

        # Masked pixels should be zero
        testing.assert_array_equal(masked_map.get_values_pix(masked_pixels), 0)

        # Pixels that are in the original but are not in the masked pixels should be 1
        still_good, = np.where((int_map.get_values_pix(valid_pixels) > 0) &
                               (mask_map.get_values_pix(valid_pixels) == 0))
        testing.assert_array_equal(masked_map.get_values_pix(valid_pixels[still_good]), 1)

        # Mask specific bits (not in the mask)
        masked_map = int_map.apply_mask(mask_map, mask_bits=16, in_place=False)
        masked_pixels = (mask_map & 16).valid_pixels

        testing.assert_equal(masked_pixels.size, 0)

        still_good, = np.where((int_map.get_values_pix(valid_pixels) > 0) &
                               ((mask_map.get_values_pix(valid_pixels) & 16) == 0))
        testing.assert_array_equal(masked_map.get_values_pix(valid_pixels[still_good]), 1)

        # Final test is in-place

        int_map.apply_mask(mask_map, in_place=True)
        masked_pixels = mask_map.valid_pixels

        # Masked pixels should be zero
        testing.assert_array_equal(int_map.get_values_pix(masked_pixels), 0)

        # Pixels that are in the original but are not in the masked pixels should be 1
        testing.assert_array_equal(int_map.get_values_pix(valid_pixels[still_good0]), 1)

    def test_apply_mask_float32(self):
        """
        Test apply_mask on a float map
        """

        # Create an integer mask map, using a box...

        nside_coverage = 32
        nside_sparse = 2**15

        box = healsparse.geom.Polygon(ra=[200.0, 200.2, 200.2, 200.0],
                                      dec=[10.0, 10.0, 10.2, 10.2],
                                      value=4)

        mask_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, np.int16, sentinel=0)
        healsparse.geom.realize_geom(box, mask_map)

        # Create a float value map, using a bigger box...

        box2 = healsparse.geom.Polygon(ra=[199.8, 200.4, 200.4, 199.8],
                                       dec=[9.8, 9.8, 10.4, 10.4],
                                       value=1)
        int_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, np.int16, sentinel=0)
        healsparse.geom.realize_geom(box2, int_map)

        float_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, np.float32)
        float_map.update_values_pix(int_map.valid_pixels,
                                    np.ones(int_map.valid_pixels.size, dtype=np.float32))

        # First tests are with duplicates for reuse
        valid_pixels = float_map.valid_pixels

        # Default, mask all bits
        masked_map = float_map.apply_mask(mask_map, in_place=False)
        masked_pixels = mask_map.valid_pixels

        # Masked pixels should be UNSEEN
        delta = masked_map.get_values_pix(masked_pixels) - hpg.UNSEEN
        testing.assert_array_almost_equal(delta, 0.0)

        # Pixels that are in the original but are not in the masked pixels should be 1
        still_good0, = np.where((float_map.get_values_pix(valid_pixels) > hpg.UNSEEN) &
                                (mask_map.get_values_pix(valid_pixels) == 0))
        testing.assert_almost_equal(masked_map.get_values_pix(valid_pixels[still_good0]), 1.0)

        # Pixels in the original map should all be 1
        testing.assert_almost_equal(float_map.get_values_pix(valid_pixels), 1.0)

        # Mask specific bits (in the mask)
        masked_map = float_map.apply_mask(mask_map, mask_bits=4, in_place=False)
        masked_pixels = mask_map.valid_pixels

        # Masked pixels should be UNSEEN
        delta = masked_map.get_values_pix(masked_pixels) - hpg.UNSEEN
        testing.assert_array_almost_equal(delta, 0.0)

        # Pixels that are in the original but are not in the masked pixels should be 1
        still_good, = np.where((float_map.get_values_pix(valid_pixels) > 0) &
                               (mask_map.get_values_pix(valid_pixels) == 0))
        testing.assert_almost_equal(masked_map.get_values_pix(valid_pixels[still_good]), 1.0)

        # Mask specific bits (not in the mask)
        masked_map = float_map.apply_mask(mask_map, mask_bits=16, in_place=False)
        masked_pixels = (mask_map & 16).valid_pixels

        testing.assert_equal(masked_pixels.size, 0)

        still_good, = np.where((float_map.get_values_pix(valid_pixels) > 0) &
                               ((mask_map.get_values_pix(valid_pixels) & 16) == 0))
        testing.assert_almost_equal(masked_map.get_values_pix(valid_pixels[still_good]), 1.0)

        # Final test is in-place

        float_map.apply_mask(mask_map, in_place=True)
        masked_pixels = mask_map.valid_pixels

        # Masked pixels should be UNSEEN
        delta = float_map.get_values_pix(masked_pixels) - hpg.UNSEEN
        testing.assert_array_almost_equal(delta, 0.0)

        # Pixels that are in the original but are not in the masked pixels should be 1
        testing.assert_almost_equal(float_map.get_values_pix(valid_pixels[still_good0]), 1.0)

    def _make_target_maps(self, nside_coverage, nside_sparse, pixels):
        """Make a set of maps of different types with the given pixels set."""
        rng = np.random.default_rng(12345)

        maps = {}

        m = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, np.int32, sentinel=0)
        m[pixels] = rng.integers(1, 100, size=pixels.size).astype(np.int32)
        maps["int32"] = m

        m = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, np.float64)
        m[pixels] = rng.uniform(size=pixels.size)
        maps["float64"] = m

        dtype = [("a", "f4"), ("b", "i4")]
        m = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, dtype, primary="a")
        vals = np.zeros(pixels.size, dtype=dtype)
        vals["a"] = rng.uniform(size=pixels.size)
        vals["b"] = rng.integers(1, 100, size=pixels.size)
        m[pixels] = vals
        maps["recarray"] = m

        m = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, healsparse.WIDE_MASK,
                                                wide_mask_maxbits=16)
        m.set_bits_pix(pixels, [3])
        m.set_bits_pix(pixels[::2], [12])
        maps["wide"] = m

        m = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, np.bool_)
        m[pixels] = True
        maps["bool"] = m

        m = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, np.bool_, bit_packed=True)
        m[pixels] = True
        maps["bit_packed"] = m

        return maps

    def _make_mask_maps(self, nside_coverage, nside_sparse, pixels):
        """Make a set of masks of different types with the given pixels set."""
        masks = {}

        m = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, np.int16, sentinel=0)
        m[pixels] = 4
        m[pixels[::3]] = 6
        masks["int16"] = m

        m = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, healsparse.WIDE_MASK,
                                                wide_mask_maxbits=40)
        m.set_bits_pix(pixels, [2])
        m.set_bits_pix(pixels[::3], [35])
        masks["wide"] = m

        m = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, np.bool_)
        m[pixels] = True
        # Set some False pixels within the coverage.
        m[pixels[::5]] = False
        masks["bool"] = m

        m = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, np.bool_, bit_packed=True)
        m[pixels] = True
        m[pixels[::5]] = False
        masks["bit_packed"] = m

        return masks

    def _check_apply_mask(self, target, mask, **kwargs):
        """Check apply_mask against a brute-force computation."""
        valid_pixels = target.valid_pixels
        orig_values = target[valid_pixels]

        # Brute-force computation of the bad pixels.
        mask_values = mask.get_values_pix(valid_pixels, nside=target.nside_sparse)
        if mask.dtype == np.bool_:
            if kwargs.get("invert", False):
                bad = mask_values
            else:
                bad = ~mask_values
        elif mask.is_wide_mask_map:
            if kwargs.get("mask_bit_arr") is None:
                bad = np.any(mask_values > 0, axis=1)
            else:
                bad = mask.check_bits_pix(valid_pixels // 4**int(np.log2(target.nside_sparse //
                                                                         mask.nside_sparse)),
                                          kwargs["mask_bit_arr"])
        elif kwargs.get("mask_bits") is None:
            bad = mask_values > 0
        else:
            bad = (mask_values & kwargs["mask_bits"]) > 0

        # Not in place.
        n_valid_orig = target.n_valid
        masked = target.apply_mask(mask, in_place=False, **kwargs)
        self.assertIsNot(masked, target)

        testing.assert_array_equal(masked.valid_pixels, valid_pixels[~bad])
        testing.assert_array_equal(masked[valid_pixels[~bad]], orig_values[~bad])
        self.assertEqual(masked.n_valid, (~bad).sum())

        # Original should be unchanged.
        testing.assert_array_equal(target.valid_pixels, valid_pixels)
        self.assertEqual(target.n_valid, n_valid_orig)

        # In place (n_valid cache must be updated).
        target_copy = target.copy()
        _ = target_copy.n_valid
        masked2 = target_copy.apply_mask(mask, in_place=True, **kwargs)
        self.assertIs(masked2, target_copy)
        testing.assert_array_equal(target_copy.valid_pixels, valid_pixels[~bad])
        testing.assert_array_equal(target_copy[valid_pixels[~bad]], orig_values[~bad])
        self.assertEqual(target_copy.n_valid, (~bad).sum())

        return bad

    def test_apply_mask_all_types(self):
        """
        Test apply_mask for all map and mask types, and different
        nside / nside_coverage combinations.
        """
        # (map nside_coverage, map nside, mask nside_coverage, mask nside)
        configs = [
            (32, 1024, 32, 1024),
            # Mask coverage coarser than map coverage.
            (32, 1024, 16, 1024),
            # Mask coverage finer than map coverage (multiple mask
            # coverage pixels per chunk).
            (16, 1024, 64, 1024),
            # Coarser mask.
            (32, 1024, 32, 256),
            (32, 1024, 16, 256),
            (16, 1024, 64, 256),
            # Very coarse mask (each map chunk within one mask pixel).
            (32, 1024, 4, 32),
        ]

        for nside_cov, nside, mask_nside_cov, mask_nside in configs:
            map_pixels = hpg.query_circle(nside, 100.0, 10.0, 3.0, nest=True)
            mask_pixels = hpg.query_circle(mask_nside, 101.0, 10.5, 2.0, nest=True, inclusive=True)

            targets = self._make_target_maps(nside_cov, nside, map_pixels)
            masks = self._make_mask_maps(mask_nside_cov, mask_nside, mask_pixels)

            for tname, target in targets.items():
                for mname, mask in masks.items():
                    with self.subTest(config=(nside_cov, nside, mask_nside_cov, mask_nside),
                                      target=tname, mask=mname):
                        bad = self._check_apply_mask(target, mask)
                        # Make sure the test is non-trivial.
                        self.assertGreater(bad.sum(), 0)
                        self.assertGreater((~bad).sum(), 0)

                        if mname == "int16":
                            self._check_apply_mask(target, mask, mask_bits=2)
                            self._check_apply_mask(target, mask, mask_bits=8)
                        elif mname == "wide":
                            self._check_apply_mask(target, mask, mask_bit_arr=[35])
                            self._check_apply_mask(target, mask, mask_bit_arr=[2, 35])
                            self._check_apply_mask(target, mask, mask_bit_arr=[5])
                        else:
                            bad_inv = self._check_apply_mask(target, mask, invert=True)
                            self.assertGreater(bad_inv.sum(), 0)
                            self.assertGreater((~bad_inv).sum(), 0)

    def test_apply_mask_bool_inverted(self):
        """
        Test applying an inverted boolean mask.
        """
        nside_cov = 32
        nside = 1024

        map_pixels = hpg.query_circle(nside, 100.0, 10.0, 3.0, nest=True)
        mask_pixels = hpg.query_circle(nside, 101.0, 10.5, 2.0, nest=True)

        targets = self._make_target_maps(nside_cov, nside, map_pixels)

        for bit_packed in [False, True]:
            mask = healsparse.HealSparseMap.make_empty(nside_cov, nside, np.bool_, bit_packed=bit_packed)
            mask[mask_pixels] = True

            for tname, target in targets.items():
                with self.subTest(target=tname, bit_packed=bit_packed):
                    # Keep the True pixels.
                    masked = target.apply_mask(mask, in_place=False)
                    testing.assert_array_equal(masked.valid_pixels,
                                               np.intersect1d(map_pixels, mask_pixels))

                    # Reject the True pixels; pixels outside the mask
                    # coverage are kept.
                    masked = target.apply_mask(mask, invert=True, in_place=False)
                    expected = np.setdiff1d(map_pixels, mask_pixels)
                    testing.assert_array_equal(masked.valid_pixels, expected)

                    # Make sure that this test includes pixels both inside
                    # and outside the mask coverage.
                    in_cov = mask.coverage_mask[expected >> mask._cov_map.bit_shift]
                    self.assertGreater(in_cov.sum(), 0)
                    self.assertGreater((~in_cov).sum(), 0)

                    # Compare to inverting the map, where pixels outside the
                    # mask coverage are cleared.
                    masked = target.apply_mask(~mask, in_place=False)
                    testing.assert_array_equal(masked.valid_pixels, expected[in_cov])

    def test_apply_mask_large_coverage_pixels(self):
        """
        Test apply_mask when coverage pixels are larger than the chunk size.
        """
        nside_cov = 8
        nside = 2**15

        map_pixels = hpg.query_circle(nside, 100.0, 10.0, 0.2, nest=True)
        mask_pixels = hpg.query_circle(nside // 2, 100.05, 10.05, 0.15, nest=True)

        target = healsparse.HealSparseMap.make_empty(nside_cov, nside, np.bool_, bit_packed=True)
        target[map_pixels] = True
        self.assertGreater(target._cov_map.nfine_per_cov, 2**22)

        target_int = healsparse.HealSparseMap.make_empty(nside_cov, nside, np.uint8, sentinel=0)
        target_int[map_pixels] = 1

        for mask_bit_packed in [False, True]:
            mask = healsparse.HealSparseMap.make_empty(32, nside // 2, np.bool_,
                                                       bit_packed=mask_bit_packed)
            mask[mask_pixels] = True
            mask[mask_pixels[::4]] = False

            with self.subTest(mask_bit_packed=mask_bit_packed):
                self._check_apply_mask(target, mask)
                self._check_apply_mask(target_int, mask)

    def test_apply_mask_bad_inputs(self):
        """
        Test apply_mask with bad inputs.
        """
        nside_cov = 32
        nside = 1024

        target = healsparse.HealSparseMap.make_empty(nside_cov, nside, np.float32)
        target[0: 100] = 1.0

        float_mask = healsparse.HealSparseMap.make_empty(nside_cov, nside, np.float32)
        self.assertRaises(RuntimeError, target.apply_mask, float_mask)

        bool_mask = healsparse.HealSparseMap.make_empty(nside_cov, nside, np.bool_)
        self.assertRaises(RuntimeError, target.apply_mask, bool_mask, mask_bits=1)
        self.assertRaises(RuntimeError, target.apply_mask, bool_mask, mask_bit_arr=[1])

        packed_mask = healsparse.HealSparseMap.make_empty(nside_cov, nside, np.bool_, bit_packed=True)
        self.assertRaises(RuntimeError, target.apply_mask, packed_mask, mask_bits=1)

        int_mask = healsparse.HealSparseMap.make_empty(nside_cov, nside, np.int16, sentinel=0)
        self.assertRaises(RuntimeError, target.apply_mask, int_mask, invert=True)

        wide_mask = healsparse.HealSparseMap.make_empty(nside_cov, nside, healsparse.WIDE_MASK,
                                                        wide_mask_maxbits=16)
        self.assertRaises(RuntimeError, target.apply_mask, wide_mask, mask_bits=1)

        fine_mask = healsparse.HealSparseMap.make_empty(nside_cov, nside*2, np.int16, sentinel=0)
        self.assertRaises(ValueError, target.apply_mask, fine_mask)


if __name__ == '__main__':
    unittest.main()
