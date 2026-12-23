import unittest
import numpy.testing as testing
import numpy as np
import hpgeom as hpg
from numpy import random
import tempfile
import shutil
import os
import pytest
import pathlib

import healsparse


if not healsparse.parquet_shim.use_pyarrow:
    pytest.skip("Skipping pyarrow/parquet tests", allow_module_level=True)


class ParquetIoTestCase(unittest.TestCase):
    def test_parquet_writeread(self):
        """
        Test parquet i/o functionality.
        """
        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        n_rand = 1000
        ra = np.random.random(n_rand) * 360.0
        dec = np.random.random(n_rand) * 180.0 - 90.0

        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        # Generate a random map

        full_map = np.zeros(hpg.nside_to_npixel(nside_map)) + hpg.UNSEEN
        full_map[0: 20000] = np.random.random(size=20000)

        ipnest = hpg.angle_to_pixel(nside_map, ra, dec)
        test_values = full_map[ipnest]

        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage,
                                                         nside_map,
                                                         full_map.dtype)
        u, = np.where(full_map > hpg.UNSEEN)
        sparse_map[u] = full_map[u]

        for mode in ("str", "path"):
            if mode == "str":
                readfile = os.path.join(self.test_dir, "healsparse_map.hsparquet")
            else:
                readfile = self.test_dir / pathlib.Path("healsparse_map2.hsparquet")

                # Write it in healsparse parquet format
                sparse_map.write(readfile, format="parquet")

                # Read in healsparse format (full map)
                sparse_map = healsparse.HealSparseMap.read(readfile)
                # Check that we can do a basic lookup
                testing.assert_almost_equal(sparse_map.get_values_pix(ipnest), test_values)

                # Try to read in healsparse format, non-unique pixels
                self.assertRaises(RuntimeError, healsparse.HealSparseMap.read,
                                  readfile, pixels=[0, 0])

                # Read in healsparse (two pixels)
                sparse_map_small = healsparse.HealSparseMap.read(readfile, pixels=[0, 1])

                # Test the coverage map only has two pixels
                cov_mask = sparse_map_small.coverage_mask
                self.assertEqual(cov_mask.sum(), 2)

                # Test lookup of values in those two pixels
                ipnestCov = np.right_shift(ipnest, sparse_map_small._cov_map.bit_shift)
                outside_small, = np.where(ipnestCov > 1)
                test_values2 = test_values.copy()
                test_values2[outside_small] = hpg.UNSEEN

                testing.assert_almost_equal(sparse_map_small.get_values_pix(ipnest), test_values2)

                # Read in healsparse format (all pixels)
                sparse_map_full = healsparse.HealSparseMap.read(
                    readfile,
                    pixels=np.arange(hpg.nside_to_npixel(nside_coverage)),
                )
                testing.assert_almost_equal(sparse_map_full.get_values_pix(ipnest), test_values)

    def test_parquet_read_outoforder(self):
        """
        Test reading parquet maps that have been written with out-of-order pixels
        """
        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        n_rand = 1000
        ra = np.random.random(n_rand) * 360.0
        dec = np.random.random(n_rand) * 180.0 - 90.0

        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        # Create an empty map
        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        fname = os.path.join(self.test_dir, 'healsparse_map_outoforder.hsparquet')

        # Fill it out of order
        pixel = np.arange(4000, 20000)
        values = np.random.random(pixel.size)
        sparse_map.update_values_pix(pixel, values)
        pixel2 = np.arange(1000)
        values2 = np.random.random(pixel2.size)
        sparse_map.update_values_pix(pixel2, values2)

        sparse_map.write(fname, format='parquet')

        # And read it in...
        sparse_map = healsparse.HealSparseMap.read(fname)

        # Test some values
        ipnest = hpg.angle_to_pixel(nside_map, ra, dec)
        test_map = np.zeros(hpg.nside_to_npixel(nside_map)) + hpg.UNSEEN
        test_map[pixel] = values
        test_map[pixel2] = values2

        testing.assert_almost_equal(sparse_map.get_values_pix(ipnest), test_map[ipnest])

        # Read in the first two and the Nth pixel

        # These pixels are chosen because they are covered by the random test points
        sparse_map_small = healsparse.HealSparseMap.read(fname, pixels=[0, 1, 3179])

        # Test some values
        ipnest_cov = np.right_shift(ipnest, sparse_map_small._cov_map.bit_shift)
        test_values_small = test_map[ipnest]
        outside_small, = np.where((ipnest_cov != 0) & (ipnest_cov != 1) & (ipnest_cov != 3179))
        test_values_small[outside_small] = hpg.UNSEEN

        testing.assert_almost_equal(sparse_map_small.get_values_pix(ipnest), test_values_small)

    def test_parquet_writeread_withheader(self):
        """
        Test parquet i/o functionality with a header
        """
        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')
        fname = os.path.join(self.test_dir, 'sparsemap_with_header.hs')

        full_map = np.zeros(hpg.nside_to_npixel(nside_map)) + hpg.UNSEEN
        full_map[0: 20000] = np.random.random(size=20000)

        sparse_map = healsparse.HealSparseMap(healpix_map=full_map,
                                              nside_coverage=nside_coverage, nest=True)

        hdr = {}
        hdr['TESTING'] = 1.0

        sparse_map.metadata = hdr
        sparse_map.write(fname, format='parquet')

        ret_map, ret_hdr = healsparse.HealSparseMap.read(fname, header=True)

        self.assertEqual(hdr['TESTING'], ret_hdr['TESTING'])

    def test_parquet_writeread_highres(self):
        """
        Test parquet i/o functionality at very high resolution
        """
        random.seed(seed=12345)

        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')
        fname = os.path.join(self.test_dir, 'healsparse_map.hsparquet')

        nside_coverage = 32
        nside_map = 2**17

        sparse_map = healsparse.HealSparseMap.make_empty(nside_sparse=nside_map,
                                                         nside_coverage=nside_coverage,
                                                         dtype=bool)
        sparse_map[1_000_000: 20_000_000] = True
        sparse_map[1_700_000_000: 1_720_000_000] = True

        valid_pixels = sparse_map.valid_pixels

        sparse_map.write(fname, format='parquet')

        sparse_map2 = healsparse.HealSparseMap.read(fname)
        valid_pixels2 = sparse_map2.valid_pixels

        testing.assert_array_equal(valid_pixels2, valid_pixels)
        testing.assert_array_equal(sparse_map2.get_values_pix(valid_pixels2), True)

        # And read pixel by pixel
        for covpix_map in sparse_map.get_covpix_maps():
            covpix, = np.where(covpix_map.coverage_mask)

            covpix_map2 = healsparse.HealSparseMap.read(fname, pixels=covpix)

            testing.assert_array_equal(covpix_map2.valid_pixels, covpix_map.valid_pixels)

    def test_write_bad_nside_io(self):
        """
        Test raising when trying to write with bad nside_io values.
        """
        random.seed(seed=12345)

        nside_coverage = 8
        nside_map = 64

        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        # Generate a random map

        full_map = np.zeros(hpg.nside_to_npixel(nside_map)) + hpg.UNSEEN
        full_map[0: 20000] = np.random.random(size=20000)

        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage,
                                                         nside_map,
                                                         full_map.dtype)
        u, = np.where(full_map > hpg.UNSEEN)
        sparse_map[u] = full_map[u]

        fname = os.path.join(self.test_dir, 'healsparse_map.hsparquet')

        # This nside_io is larger than the nside_coverage
        self.assertRaises(ValueError, sparse_map.write, fname,
                          format='parquet', nside_io=16)

        sparse_map2 = healsparse.HealSparseMap.make_empty(64, nside_map, full_map.dtype)
        sparse_map2[u] = full_map[u]

        # This nside_io is larger than 16
        self.assertRaises(ValueError, sparse_map2.write, fname,
                          format='parquet', nside_io=32)

    def test_parquet_writeread_bool(self):
        """Test writing and reading a bool map."""
        nside_coverage = 32
        nside_map = 64

        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, bool)
        sparse_map[30000: 30005] = True

        # Write it to healsparse format
        sparse_map.write(os.path.join(self.test_dir, 'healsparse_map.hsparquet'), format='parquet')

        # Read in healsparse format (full map)
        sparse_map2 = healsparse.HealSparseMap.read(os.path.join(self.test_dir, 'healsparse_map.hsparquet'))

        # Check that we can do a basic lookup
        testing.assert_array_equal(sparse_map2[30000: 30005], True)

        self.assertEqual(len(sparse_map2.valid_pixels), 5)

    def _compare_maps(self, map1, map2):
        """Compare two maps, which may have different memory layouts."""
        self.assertEqual(map1.dtype, map2.dtype)
        self.assertEqual(map1.nside_sparse, map2.nside_sparse)
        self.assertEqual(map1.sentinel, map2.sentinel)
        valid_pixels = np.sort(map2.valid_pixels)
        self.assertGreater(valid_pixels.size, 0)
        testing.assert_array_equal(np.sort(map1.valid_pixels), valid_pixels)
        testing.assert_array_equal(map1[valid_pixels], map2[valid_pixels])

    def test_parquet_writeread_empty(self):
        """
        Test parquet i/o for maps that are empty.
        """
        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        for name, kwargs in {
            'float32': {'dtype': np.float32},
            'int32': {'dtype': np.int32, 'sentinel': 0},
            'bit_packed': {'dtype': np.bool_, 'bit_packed': True},
            'wide_mask': {'dtype': healsparse.WIDE_MASK, 'wide_mask_maxbits': 20},
            'recarray': {'dtype': [('a', 'f4'), ('b', 'i4')], 'primary': 'a'},
        }.items():
            with self.subTest(name=name):
                sparse_map = healsparse.HealSparseMap.make_empty(32, 256, **kwargs)
                fname = os.path.join(self.test_dir, f'healsparse_{name}.hsparquet')
                sparse_map.write(fname, format='parquet')

                sparse_map2 = healsparse.HealSparseMap.read(fname)
                self.assertEqual(sparse_map2.dtype, sparse_map.dtype)
                self.assertEqual(sparse_map2.nside_sparse, sparse_map.nside_sparse)
                self.assertEqual(sparse_map2.nside_coverage, sparse_map.nside_coverage)
                self.assertEqual(sparse_map2.sentinel, sparse_map.sentinel)
                self.assertEqual(sparse_map2.is_bit_packed_map, sparse_map.is_bit_packed_map)
                self.assertEqual(sparse_map2.wide_mask_maxbits, sparse_map.wide_mask_maxbits)
                self.assertEqual(sparse_map2.n_valid, 0)

                # Make sure the map can still be used.
                values = np.ones(10, dtype=sparse_map.dtype)
                if name == 'wide_mask':
                    values = np.ones((10, sparse_map.wide_mask_width), dtype=sparse_map.dtype)
                sparse_map2[0: 10] = values
                self.assertEqual(sparse_map2.n_valid, 10)

    def test_parquet_degrade_on_read(self):
        """Test degrade-on-read for different types of maps."""
        nside_coverage = 32
        nside_map = 256
        nside_out = 64

        self.test_dir = tempfile.mkdtemp(dir="./", prefix="TestHealSparse-")

        rng = np.random.default_rng(12345)
        nfine_per_cov = (nside_map//nside_coverage)**2

        dtype = [("a", "f4"), ("b", "i4")]
        configs = {
            "float32": ({"dtype": np.float32}, ["mean", "max", "sum"]),
            "int32": ({"dtype": np.int32}, ["mean", "or"]),
            "bool": ({"dtype": np.bool_}, ["mean", "and", "or"]),
            "bit_packed": ({"dtype": np.bool_, "bit_packed": True}, ["mean", "sum", "and", "or"]),
            "recarray": ({"dtype": dtype, "primary": "a"}, ["mean"]),
            "wide": ({"dtype": healsparse.WIDE_MASK, "wide_mask_maxbits": 12}, ["and", "or"]),
        }

        for name, (kwargs, reductions) in configs.items():
            sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, **kwargs)
            sparse_map.metadata = {"TESTKEY": 5}
            # Set coverage pixels out of order.
            for cov_pix in [100, 10, 50]:
                use = (rng.uniform(size=nfine_per_cov) < 0.8)
                # Ensure there are some fully covered output pixels.
                use[: nfine_per_cov//4] = True
                pixels, = np.where(use)
                pixels += cov_pix*nfine_per_cov
                if name == "wide":
                    sparse_map.set_bits_pix(pixels, [2, 10])
                elif name == "recarray":
                    values = np.zeros(pixels.size, dtype=dtype)
                    values["a"] = rng.uniform(size=pixels.size)
                    values["b"] = rng.integers(1, 100, size=pixels.size)
                    sparse_map[pixels] = values
                elif sparse_map.dtype == np.bool_:
                    sparse_map[pixels] = True
                else:
                    sparse_map[pixels] = rng.uniform(1, 100, size=pixels.size).astype(sparse_map.dtype)

            fname = os.path.join(self.test_dir, f"healsparse_map_{name}.hsparquet")
            sparse_map.write(fname, format="parquet")

            for reduction in reductions:
                with self.subTest(name=name, reduction=reduction):
                    degraded = healsparse.HealSparseMap.read(fname, degrade_nside=nside_out,
                                                             reduction=reduction)
                    self._compare_maps(degraded, sparse_map.degrade(nside_out, reduction=reduction))

                    # And read a subset of the pixels, with the header.
                    degraded, header = healsparse.HealSparseMap.read(fname, pixels=[10, 100],
                                                                     degrade_nside=nside_out,
                                                                     reduction=reduction, header=True)
                    self.assertEqual(header["TESTKEY"], 5)
                    sub_map = healsparse.HealSparseMap.read(fname, pixels=[10, 100])
                    self._compare_maps(degraded, sub_map.degrade(nside_out, reduction=reduction))
                    testing.assert_array_equal(np.where(degraded.coverage_mask)[0], [10, 100])

            for bad_nside in [nside_map, nside_map*2]:
                self.assertRaises(ValueError, healsparse.HealSparseMap.read, fname, degrade_nside=bad_nside)

    def test_parquet_degrade_on_read_weights(self):
        """Test degrade-on-read with a weight map."""
        nside_coverage = 32
        nside_map = 256
        nside_out = 64

        self.test_dir = tempfile.mkdtemp(dir="./", prefix="TestHealSparse-")
        fname = os.path.join(self.test_dir, "healsparse_map.hsparquet")

        rng = np.random.default_rng(12345)
        nfine_per_cov = (nside_map//nside_coverage)**2

        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        weights = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        # This has the same memory layout as the map; the first does not.
        weights_ordered = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)

        pixel_lists = [cov_pix*nfine_per_cov + np.arange(0, nfine_per_cov, 3) for cov_pix in [100, 10, 50]]
        for pixels in pixel_lists:
            sparse_map[pixels] = rng.uniform(size=pixels.size)
            weights_ordered[pixels] = rng.uniform(0.5, 1.5, size=pixels.size)
        for pixels in pixel_lists[::-1]:
            weights[pixels] = weights_ordered[pixels]

        sparse_map.write(fname, format="parquet")

        expected = sparse_map.degrade(nside_out, reduction="wmean", weights=weights_ordered)

        for format in ["parquet", "fits"]:
            with self.subTest(format=format):
                fname_weight = os.path.join(self.test_dir, f"healsparse_weights.{format}")
                weights.write(fname_weight, format=format)

                degraded = healsparse.HealSparseMap.read(fname, degrade_nside=nside_out, reduction="wmean",
                                                         weightfile=fname_weight)
                self._compare_maps(degraded, expected)

                degraded = healsparse.HealSparseMap.read(fname, degrade_nside=nside_out, reduction="wmean",
                                                         weightfile=fname_weight, pixels=[50, 100])
                testing.assert_array_equal(np.where(degraded.coverage_mask)[0], [50, 100])
                testing.assert_array_equal(degraded[degraded.valid_pixels], expected[degraded.valid_pixels])

        # The weights are ignored with other reductions.
        with self.assertWarns(UserWarning):
            degraded = healsparse.HealSparseMap.read(fname, degrade_nside=nside_out, reduction="mean",
                                                     weightfile=fname_weight)
        self._compare_maps(degraded, sparse_map.degrade(nside_out))

        # The weights are required for wmean.
        self.assertRaises(ValueError, healsparse.HealSparseMap.read, fname, degrade_nside=nside_out,
                          reduction="wmean")

        # The weights must match the map.
        weights[pixel_lists[0]] = None
        fname_weight = os.path.join(self.test_dir, "healsparse_weights_bad.hsparquet")
        weights.write(fname_weight, format="parquet")
        self.assertRaises(ValueError, healsparse.HealSparseMap.read, fname, degrade_nside=nside_out,
                          reduction="wmean", weightfile=fname_weight)

    def setUp(self):
        self.test_dir = None

    def tearDown(self):
        if self.test_dir is not None:
            if os.path.exists(self.test_dir):
                shutil.rmtree(self.test_dir, True)


if __name__ == '__main__':
    unittest.main()
