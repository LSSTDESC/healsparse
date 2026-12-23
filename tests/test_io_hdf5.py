import unittest
import numpy.testing as testing
import numpy as np
import hpgeom as hpg
from numpy import random
import tempfile
import shutil
import os
import pathlib
import pytest

import healsparse


if not healsparse.io_map_hdf5.use_hdf5:
    pytest.skip("Skipping hdf5 tests", allow_module_level=True)


class Hdf5IoTestCase(unittest.TestCase):
    def test_hdf5_writeread(self):
        """
        Test HDF5 i/o functionality.
        """
        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        n_rand = 1000
        ra = np.random.random(n_rand) * 360.0
        dec = np.random.random(n_rand) * 180.0 - 90.0

        self.test_dir = tempfile.mkdtemp(dir="./", prefix="TestHealSparse-")

        # Generate a random map
        full_map = np.zeros(hpg.nside_to_npixel(nside_map)) + hpg.UNSEEN
        full_map[0:20000] = np.random.random(size=20000)

        ipnest = hpg.angle_to_pixel(nside_map, ra, dec)
        test_values = full_map[ipnest]

        sparse_map = healsparse.HealSparseMap.make_empty(
            nside_coverage, nside_map, full_map.dtype
        )
        (u,) = np.where(full_map > hpg.UNSEEN)
        sparse_map[u] = full_map[u]

        for mode in ("str", "path"):
            if mode == "str":
                fname = os.path.join(self.test_dir, "healsparse_map.hdf5")
            else:
                fname = pathlib.Path(self.test_dir) / "healsparse_map2.hdf5"

            # Write map
            sparse_map.write(fname, format="hdf5")

            # Read full map
            sparse_map2 = healsparse.HealSparseMap.read(fname)

            testing.assert_almost_equal(sparse_map2.get_values_pix(ipnest), test_values)

            # Non-unique pixels should error
            self.assertRaises(
                RuntimeError, healsparse.HealSparseMap.read, fname, pixels=[0, 0]
            )

            # Read two coverage pixels
            sparse_map_small = healsparse.HealSparseMap.read(fname, pixels=[0, 1])

            cov_mask = sparse_map_small.coverage_mask
            self.assertEqual(cov_mask.sum(), 2)

            ipnest_cov = np.right_shift(ipnest, sparse_map_small._cov_map.bit_shift)

            test_values2 = test_values.copy()
            (outside_small,) = np.where(ipnest_cov > 1)
            test_values2[outside_small] = hpg.UNSEEN

            testing.assert_almost_equal(
                sparse_map_small.get_values_pix(ipnest), test_values2
            )

            # Read all coverage pixels explicitly
            sparse_map_full = healsparse.HealSparseMap.read(
                fname,
                pixels=np.arange(hpg.nside_to_npixel(nside_coverage)),
            )

            testing.assert_almost_equal(
                sparse_map_full.get_values_pix(ipnest), test_values
            )

    def test_hdf5_read_outoforder(self):
        """
        Test reading HDF5 maps written with out-of-order pixels.
        """
        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        n_rand = 1000
        ra = np.random.random(n_rand) * 360.0
        dec = np.random.random(n_rand) * 180.0 - 90.0

        self.test_dir = tempfile.mkdtemp(dir="./", prefix="TestHealSparse-")
        fname = os.path.join(self.test_dir, "healsparse_map_outoforder.hdf5")

        sparse_map = healsparse.HealSparseMap.make_empty(
            nside_coverage, nside_map, np.float64
        )

        pixel = np.arange(4000, 20000)
        values = np.random.random(pixel.size)
        sparse_map.update_values_pix(pixel, values)

        pixel2 = np.arange(1000)
        values2 = np.random.random(pixel2.size)
        sparse_map.update_values_pix(pixel2, values2)

        sparse_map.write(fname, format="hdf5")

        sparse_map2 = healsparse.HealSparseMap.read(fname)

        ipnest = hpg.angle_to_pixel(nside_map, ra, dec)
        test_map = np.zeros(hpg.nside_to_npixel(nside_map)) + hpg.UNSEEN
        test_map[pixel] = values
        test_map[pixel2] = values2

        testing.assert_almost_equal(
            sparse_map2.get_values_pix(ipnest), test_map[ipnest]
        )

        # test if out of order pixel load works
        sparse_map3 = healsparse.HealSparseMap.read(fname, pixels=[1, 2, 4988])
        hp3 = sparse_map3.generate_healpix_map()
        select = hp3 != hpg.UNSEEN
        testing.assert_almost_equal(hp3[select], test_map[select])

        sparse_map_small = healsparse.HealSparseMap.read(fname, pixels=[0, 1, 3179])

        ipnest_cov = np.right_shift(ipnest, sparse_map_small._cov_map.bit_shift)

        test_values_small = test_map[ipnest]
        (outside_small,) = np.where(
            (ipnest_cov != 0) & (ipnest_cov != 1) & (ipnest_cov != 3179)
        )
        test_values_small[outside_small] = hpg.UNSEEN

        testing.assert_almost_equal(
            sparse_map_small.get_values_pix(ipnest), test_values_small
        )

    def test_hdf5_writeread_withheader(self):
        """
        Test HDF5 i/o functionality with metadata.
        """
        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        self.test_dir = tempfile.mkdtemp(dir="./", prefix="TestHealSparse-")
        fname = os.path.join(self.test_dir, "sparsemap_with_header.hdf5")

        full_map = np.zeros(hpg.nside_to_npixel(nside_map)) + hpg.UNSEEN
        full_map[0:20000] = np.random.random(size=20000)

        sparse_map = healsparse.HealSparseMap(
            healpix_map=full_map, nside_coverage=nside_coverage, nest=True
        )

        hdr = {"TESTING": 1.0}
        sparse_map.metadata = hdr

        sparse_map.write(fname, format="hdf5")

        ret_map, ret_hdr = healsparse.HealSparseMap.read(fname, header=True)

        self.assertEqual(hdr["TESTING"], ret_hdr["TESTING"])

    def test_hdf5_writeread_highres(self):
        """
        Test HDF5 i/o functionality at very high resolution.
        """
        random.seed(seed=12345)

        self.test_dir = tempfile.mkdtemp(dir="./", prefix="TestHealSparse-")
        fname = os.path.join(self.test_dir, "healsparse_map.hdf5")

        nside_coverage = 32
        nside_map = 2**17

        sparse_map = healsparse.HealSparseMap.make_empty(
            nside_sparse=nside_map, nside_coverage=nside_coverage, dtype=bool
        )

        sparse_map[1_000_000:20_000_000] = True
        sparse_map[1_700_000_000:1_720_000_000] = True

        valid_pixels = sparse_map.valid_pixels

        sparse_map.write(fname, format="hdf5")

        sparse_map2 = healsparse.HealSparseMap.read(fname)

        testing.assert_array_equal(sparse_map2.valid_pixels, valid_pixels)

        testing.assert_array_equal(sparse_map2.get_values_pix(valid_pixels), True)

        for covpix_map in sparse_map.get_covpix_maps():
            (covpix,) = np.where(covpix_map.coverage_mask)

            covpix_map2 = healsparse.HealSparseMap.read(fname, pixels=covpix)

            testing.assert_array_equal(
                covpix_map2.valid_pixels, covpix_map.valid_pixels
            )

    def test_hdf5_writeread_bool(self):
        """Test writing and reading a bool map."""
        nside_coverage = 32
        nside_map = 64

        self.test_dir = tempfile.mkdtemp(dir="./", prefix="TestHealSparse-")
        fname = os.path.join(self.test_dir, "healsparse_map.hdf5")

        sparse_map = healsparse.HealSparseMap.make_empty(
            nside_coverage, nside_map, bool
        )
        sparse_map[30000:30005] = True

        sparse_map.write(fname, format="hdf5")

        sparse_map2 = healsparse.HealSparseMap.read(fname)

        testing.assert_array_equal(sparse_map2[30000:30005], True)

        self.assertEqual(len(sparse_map2.valid_pixels), 5)

    def test_hdf5_writeread_bool_bitpacked(self):
        """Test writing and reading a bool map."""
        nside_coverage = 32
        nside_map = 128

        self.test_dir = tempfile.mkdtemp(dir="./", prefix="TestHealSparse-")
        fname = os.path.join(self.test_dir, "healsparse_map.hdf5")

        sparse_map = healsparse.HealSparseMap.make_empty(
            nside_coverage, nside_map, bool, bit_packed=True
        )
        sparse_map[30000:30005] = True

        sparse_map.write(fname, format="hdf5")

        sparse_map2 = healsparse.HealSparseMap.read(fname)

        testing.assert_array_equal(sparse_map2[30000:30005], True)

        self.assertEqual(len(sparse_map2.valid_pixels), 5)

    def test_hdf5_writeread_rec(self):
        """Test writing and reading a recarray map."""
        nside_coverage = 32
        nside_map = 64

        self.test_dir = tempfile.mkdtemp(dir="./", prefix="TestHealSparse-")
        fname = os.path.join(self.test_dir, "healsparse_map.hdf5")

        dtype = [('gal_delta', 'f8'), ('star_num', 'i4'), ('sky_brightness', 'f4')]

        sparse_map = healsparse.HealSparseMap.make_empty(
            nside_coverage, nside_map, dtype=dtype, primary='gal_delta'
        )

        npop = 5
        pixels = np.arange(30000, 30000+npop)
        pix_vals = np.zeros(npop, dtype=dtype)
        pix_vals['gal_delta'] = -1 + 10*np.random.random(npop)
        pix_vals['star_num'] = np.random.randint(low=0, high=10, size=npop)
        pix_vals['sky_brightness'] = 3000 + 10000*np.random.random(size=npop)
        sparse_map.update_values_pix(pixels, pix_vals)

        sparse_map.write(fname, format="hdf5")

        sparse_map2 = healsparse.HealSparseMap.read(fname)

        testing.assert_array_equal(
            sparse_map['gal_delta'][30000:30005],
            sparse_map2['gal_delta'][30000:30005])
        testing.assert_array_equal(
            sparse_map['star_num'][30000:30005],
            sparse_map2['star_num'][30000:30005])
        testing.assert_array_equal(
            sparse_map['sky_brightness'][30000:30005],
            sparse_map2['sky_brightness'][30000:30005])

        self.assertEqual(len(sparse_map2.valid_pixels), npop)

    def test_hdf5_writeread_wide_mask(self):
        """Test writing and reading a wide mask map."""
        self.test_dir = tempfile.mkdtemp(dir="./", prefix="TestHealSparse-")
        fname = os.path.join(self.test_dir, "healsparse_map.hdf5")

        # Test with one and multiple columns.
        for maxbits in [7, 20]:
            with self.subTest(maxbits=maxbits):
                sparse_map = healsparse.HealSparseMap.make_empty(32, 128, healsparse.WIDE_MASK,
                                                                 wide_mask_maxbits=maxbits)
                sparse_map.set_bits_pix(np.arange(30000, 30010), [2])
                sparse_map.set_bits_pix(np.arange(1005, 1015), [maxbits - 1])

                sparse_map.write(fname, format="hdf5", clobber=True)
                sparse_map2 = healsparse.HealSparseMap.read(fname)

                self.assertTrue(sparse_map2.is_wide_mask_map)
                self.assertEqual(sparse_map2.wide_mask_maxbits, sparse_map.wide_mask_maxbits)
                testing.assert_array_equal(sparse_map2.valid_pixels, sparse_map.valid_pixels)
                testing.assert_array_equal(sparse_map2[sparse_map2.valid_pixels],
                                           sparse_map[sparse_map.valid_pixels])

    def _compare_maps(self, map1, map2):
        """Compare two maps, which may have different memory layouts."""
        self.assertEqual(map1.dtype, map2.dtype)
        self.assertEqual(map1.nside_sparse, map2.nside_sparse)
        self.assertEqual(map1.sentinel, map2.sentinel)
        valid_pixels = np.sort(map2.valid_pixels)
        self.assertGreater(valid_pixels.size, 0)
        testing.assert_array_equal(np.sort(map1.valid_pixels), valid_pixels)
        testing.assert_array_equal(map1[valid_pixels], map2[valid_pixels])

    def test_hdf5_degrade_on_read(self):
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

            fname = os.path.join(self.test_dir, f"healsparse_map_{name}.hdf5")
            sparse_map.write(fname, format="hdf5")

            for reduction in reductions:
                with self.subTest(name=name, reduction=reduction):
                    degraded = healsparse.HealSparseMap.read(fname, degrade_nside=nside_out,
                                                             reduction=reduction)
                    self._compare_maps(degraded, sparse_map.degrade(nside_out, reduction=reduction))
                    self.assertEqual(degraded.metadata["TESTKEY"], 5)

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

    def test_hdf5_degrade_on_read_weights(self):
        """Test degrade-on-read with a weight map."""
        nside_coverage = 32
        nside_map = 256
        nside_out = 64

        self.test_dir = tempfile.mkdtemp(dir="./", prefix="TestHealSparse-")
        fname = os.path.join(self.test_dir, "healsparse_map.hdf5")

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

        sparse_map.write(fname, format="hdf5")

        expected = sparse_map.degrade(nside_out, reduction="wmean", weights=weights_ordered)

        for format in ["hdf5", "fits"]:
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
        fname_weight = os.path.join(self.test_dir, "healsparse_weights_bad.hdf5")
        weights.write(fname_weight, format="hdf5")
        self.assertRaises(ValueError, healsparse.HealSparseMap.read, fname, degrade_nside=nside_out,
                          reduction="wmean", weightfile=fname_weight)

    def setUp(self):
        self.test_dir = None

    def tearDown(self):
        if self.test_dir is not None and os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, True)


if __name__ == "__main__":
    unittest.main()
