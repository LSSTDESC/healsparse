import unittest
import warnings
import numpy.testing as testing
import numpy as np
import hpgeom as hpg
from numpy import random
import tempfile
import os
import shutil
import pytest
import healsparse
from healsparse.utils import reduce_array
from healsparse import WIDE_MASK

try:
    import healpy as hp
    has_healpy = True
except ImportError:
    has_healpy = False


class DegradeMapTestCase(unittest.TestCase):
    @pytest.mark.skipif(not has_healpy, reason="Requires healpy")
    def test_degrade_map_float(self):
        """
        Test HealSparse.degrade functionality with float quantities
        """
        random.seed(12345)
        nside_coverage = 32
        nside_map = 1024
        nside_new = 256
        full_map = random.random(hpg.nside_to_npixel(nside_map))

        # Generate sparse map

        sparse_map = healsparse.HealSparseMap(healpix_map=full_map, nside_coverage=nside_coverage,
                                              nside_sparse=nside_map)

        # Degrade original HEALPix map

        deg_map = hp.ud_grade(full_map, nside_out=nside_new, order_in='NESTED', order_out='NESTED')

        # Degrade sparse map and compare to original

        new_map = sparse_map.degrade(nside_out=nside_new)

        # Test the coverage map generation and lookup

        testing.assert_almost_equal(deg_map, new_map.generate_healpix_map())

        # Test degrade-on-read
        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        fname = os.path.join(self.test_dir, 'test_float_degrade.hs')
        sparse_map.write(fname)

        new_map2 = healsparse.HealSparseMap.read(fname, degrade_nside=nside_new)

        testing.assert_almost_equal(deg_map, new_map2.generate_healpix_map())

    @pytest.mark.skipif(not has_healpy, reason="Requires healpy")
    def test_degrade_map_float_outoforder(self):
        """
        Test HealSparse.degrade functionality with float quantities and
        an out-of-order map.
        """
        nside_coverage = 32
        nside_map = 1024
        nside_new = 256

        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map,
                                                         np.float32)
        sparse_map[100000: 110000] = 1.0
        sparse_map[10000: 20000] = 2.0

        full_map = sparse_map.generate_healpix_map()

        deg_map = hp.ud_grade(full_map, nside_out=nside_new, order_in='NESTED', order_out='NESTED')

        new_map = sparse_map.degrade(nside_out=nside_new)

        testing.assert_almost_equal(new_map.generate_healpix_map(), deg_map)

    @pytest.mark.skipif(not has_healpy, reason="Requires healpy")
    def test_degrade_map_int(self):
        """
        Test HealSparse.degrade functionality with int quantities
        """
        random.seed(12345)
        nside_coverage = 32
        nside_map = 1024
        nside_new = 256
        full_map = random.poisson(size=hpg.nside_to_npixel(nside_map), lam=2)

        # Generate sparse map
        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.int64)
        sparse_map.update_values_pix(np.arange(full_map.size), full_map)

        # Degrade original HEALPix map

        deg_map = hp.ud_grade(full_map.astype(np.float64), nside_out=nside_new,
                              order_in='NESTED', order_out='NESTED')

        # Degrade sparse map and compare to original
        new_map = sparse_map.degrade(nside_out=nside_new)

        # Test the coverage map generation and lookup
        testing.assert_almost_equal(deg_map, new_map.generate_healpix_map())

        # Test degrade-on-read
        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        fname = os.path.join(self.test_dir, 'test_int_degrade.hs')
        sparse_map.write(fname)

        new_map2 = healsparse.HealSparseMap.read(fname, degrade_nside=nside_new)

        testing.assert_almost_equal(deg_map, new_map2.generate_healpix_map())

    @pytest.mark.skipif(not has_healpy, reason="Requires healpy")
    def test_degrade_map_recarray(self):
        """
        Test HealSparse.degrade functionality with recarray quantities
        """
        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 1024
        nside_new = 256

        dtype = [('col1', 'f8'), ('col2', 'f8'), ('col3', 'i4')]
        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype, primary='col1')
        pixel = np.arange(20000)
        values = np.zeros_like(pixel, dtype=dtype)
        values['col1'] = random.random(size=pixel.size)
        values['col2'] = random.random(size=pixel.size)
        values['col3'] = random.poisson(size=pixel.size, lam=2)
        sparse_map.update_values_pix(pixel, values)

        ra, dec = hpg.pixel_to_angle(nside_map, pixel)

        # Make the test values
        hpmap_col1 = np.zeros(hpg.nside_to_npixel(nside_map)) + hpg.UNSEEN
        hpmap_col2 = np.zeros(hpg.nside_to_npixel(nside_map)) + hpg.UNSEEN
        hpmap_col3 = np.zeros(hpg.nside_to_npixel(nside_map)) + hpg.UNSEEN
        hpmap_col1[pixel] = values['col1']
        hpmap_col2[pixel] = values['col2']
        hpmap_col3[pixel] = values['col3']

        # Degrade healpix maps
        hpmap_col1 = hp.ud_grade(hpmap_col1, nside_out=nside_new, order_in='NESTED', order_out='NESTED')
        hpmap_col2 = hp.ud_grade(hpmap_col2, nside_out=nside_new, order_in='NESTED', order_out='NESTED')
        hpmap_col3 = hp.ud_grade(hpmap_col3, nside_out=nside_new, order_in='NESTED', order_out='NESTED')
        ipnest_test = hpg.angle_to_pixel(nside_new, ra, dec)

        # Degrade the old map
        new_map = sparse_map.degrade(nside_out=nside_new)
        testing.assert_almost_equal(new_map.get_values_pos(ra, dec, lonlat=True)['col1'],
                                    hpmap_col1[ipnest_test])
        testing.assert_almost_equal(new_map.get_values_pos(ra, dec, lonlat=True)['col2'],
                                    hpmap_col2[ipnest_test])
        testing.assert_almost_equal(new_map.get_values_pos(ra, dec, lonlat=True)['col3'],
                                    hpmap_col3[ipnest_test])

        # Test degrade-on-read
        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        fname = os.path.join(self.test_dir, 'test_recarray_degrade.hs')
        sparse_map.write(fname)

        new_map2 = healsparse.HealSparseMap.read(fname, degrade_nside=nside_new)

        testing.assert_almost_equal(new_map2.get_values_pos(ra, dec, lonlat=True)['col1'],
                                    hpmap_col1[ipnest_test])
        testing.assert_almost_equal(new_map2.get_values_pos(ra, dec, lonlat=True)['col2'],
                                    hpmap_col2[ipnest_test])
        testing.assert_almost_equal(new_map2.get_values_pos(ra, dec, lonlat=True)['col3'],
                                    hpmap_col3[ipnest_test])

    def test_degrade_widemask_or(self):
        """
        Test HealSparse.degrade OR functionality with WIDE_MASK
        """

        nside_coverage = 32
        nside_map = 256
        nside_map2 = 64
        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map,
                                                         WIDE_MASK, wide_mask_maxbits=7)
        sparse_map_or = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map2,
                                                            WIDE_MASK, wide_mask_maxbits=7)
        # Fill some pixels in the "high-resolution" map
        pixel = np.arange(4000, 8000)
        sparse_map.set_bits_pix(pixel, [4])

        # Check which pixels will be full in the "low-resolution" map and fill them
        pixel2 = np.unique(np.right_shift(pixel, healsparse.utils._compute_bitshift(nside_map2, nside_map)))
        sparse_map_or.set_bits_pix(pixel2, [4])

        # Degrade with or
        sparse_map_test = sparse_map.degrade(nside_map2, reduction='or')

        # Check the results
        testing.assert_almost_equal(sparse_map_or._sparse_map, sparse_map_test._sparse_map)

        # Repeat for maxbits > 8
        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map,
                                                         WIDE_MASK, wide_mask_maxbits=16)
        sparse_map_or = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map2,
                                                            WIDE_MASK, wide_mask_maxbits=16)
        # Fill some pixels in the "high-resolution" map
        pixel = np.arange(0, 1024)
        pixel = np.concatenate([pixel[:512], pixel[512::3]]).ravel()
        sparse_map.set_bits_pix(pixel, [4, 12])
        sparse_map.clear_bits_pix(pixel[:16], [4])  # set low value in the first pixel

        # Check which pixels will be full in the "low-resolution" map and fill them
        # Note that we are filling more than the ones that are going to be True
        # since we want to preserve the coverage_map
        pixel2_all = np.unique(np.right_shift(pixel,
                               healsparse.utils._compute_bitshift(nside_map2, nside_map)))
        sparse_map_or.set_bits_pix(pixel2_all, [4, 12])

        # Get the pixel number of the bad pixels
        pixel2_bad = np.asarray([0])
        sparse_map_or.clear_bits_pix(pixel2_bad, [4])  # set low value in the first pixel

        # Degrade with or
        sparse_map_test = sparse_map.degrade(nside_map2, reduction='or')

        # Check the results
        testing.assert_almost_equal(sparse_map_test._sparse_map, sparse_map_or._sparse_map)

        # Test degrade-on-read
        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        fname = os.path.join(self.test_dir, 'test_wide_degrade.hs')
        sparse_map.write(fname)

        sparse_map_test2 = healsparse.HealSparseMap.read(fname, degrade_nside=nside_map2, reduction='or')
        testing.assert_almost_equal(sparse_map_test2._sparse_map, sparse_map_or._sparse_map)

    def test_degrade_widemask_and(self):
        """
        Test HealSparse.degrade AND functionality with WIDE_MASK
        """

        nside_coverage = 32
        nside_map = 256
        nside_map2 = 64
        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map,
                                                         WIDE_MASK, wide_mask_maxbits=7)
        sparse_map_and = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map2,
                                                             WIDE_MASK, wide_mask_maxbits=7)
        # Fill some pixels in the "high-resolution" map
        pixel = np.arange(0, 1024)
        pixel = np.concatenate([pixel[:512], pixel[512::3]]).ravel()
        sparse_map.set_bits_pix(pixel, [4])

        # Check which pixels will be full in the "low-resolution" map and fill them
        pixel2_all = np.unique(np.right_shift(pixel,
                               healsparse.utils._compute_bitshift(nside_map2, nside_map)))
        sparse_map_and.set_bits_pix(pixel2_all, [4])

        # Get the pixel number of the bad pixels
        pixel2_bad = np.unique(np.right_shift(pixel[512:],
                               healsparse.utils._compute_bitshift(nside_map2, nside_map)))
        sparse_map_and.clear_bits_pix(pixel2_bad, [4])

        # Degrade with and
        sparse_map_test = sparse_map.degrade(nside_map2, reduction='and')

        # Check the results
        testing.assert_almost_equal(sparse_map_and._sparse_map, sparse_map_test._sparse_map)

        # Repeat for maxbits > 8
        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map,
                                                         WIDE_MASK, wide_mask_maxbits=16)
        sparse_map_and = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map2,
                                                             WIDE_MASK, wide_mask_maxbits=16)
        # Fill some pixels in the "high-resolution" map
        pixel = np.arange(0, 1024)
        pixel = np.concatenate([pixel[:512], pixel[512::3]]).ravel()
        sparse_map.set_bits_pix(pixel, [4, 12])
        sparse_map.clear_bits_pix(pixel[:16], [4])  # set low value in the first pixel

        # Check which pixels will be full in the "low-resolution" map and fill them
        # Note that we are filling more than the ones that are going to be True
        # since we want to preserve the coverage_map
        pixel2_all = np.unique(np.right_shift(pixel,
                               healsparse.utils._compute_bitshift(nside_map2, nside_map)))
        sparse_map_and.set_bits_pix(pixel2_all, [4, 12])

        # Get the pixel number of the bad pixels
        pixel2_bad = np.unique(np.right_shift(pixel[512:],
                               healsparse.utils._compute_bitshift(nside_map2, nside_map)))
        sparse_map_and.clear_bits_pix(pixel2_bad, [4, 12])
        sparse_map_and.clear_bits_pix(pixel2_all[0], [4])  # set low value in the first pixel

        # Degrade with and
        sparse_map_test = sparse_map.degrade(nside_map2, reduction='and')

        # Check the results
        testing.assert_almost_equal(sparse_map_and._sparse_map, sparse_map_test._sparse_map)

        # Testing the degrade-on-read is redundant from the or case.

    def test_degrade_int_or(self):
        """
        Test HealSparse.degrade OR functionality with integer maps
        """

        nside_coverage = 32
        nside_map = 256
        nside_map2 = 64
        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map,
                                                         np.int64)
        sparse_map_or = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map2,
                                                            np.int64)
        # Fill some pixels in the "high-resolution" map
        pixel = np.arange(4000, 8000)
        sparse_map.update_values_pix(pixel, pixel)

        # Check which pixels will be full in the "low-resolution" map and fill them
        pixel2 = np.unique(np.right_shift(pixel,
                           healsparse.utils._compute_bitshift(nside_map2, nside_map)))
        px2val = np.arange(4000+(nside_map//nside_map2)**2-1,
                           8000+(nside_map//nside_map2)**2-1,
                           (nside_map//nside_map2)**2)
        sparse_map_or.update_values_pix(pixel2, px2val)

        # Degrade with or
        sparse_map_test = sparse_map.degrade(nside_map2, reduction='or')

        # Check the results
        testing.assert_almost_equal(sparse_map_test._sparse_map, sparse_map_or._sparse_map)

        # Test degrade-on-read
        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        fname = os.path.join(self.test_dir, 'test_intor_degrade.hs')
        sparse_map.write(fname)

        sparse_map_test2 = healsparse.HealSparseMap.read(fname, degrade_nside=nside_map2, reduction='or')
        testing.assert_almost_equal(sparse_map_test2._sparse_map, sparse_map_or._sparse_map)

    def test_degrade_int_and(self):
        """
        Test HealSparse.degrade AND functionality with integer maps
        """

        nside_coverage = 32
        nside_map = 256
        nside_map2 = 64
        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map,
                                                         np.int64)
        sparse_map_and = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map2,
                                                             np.int64)
        # Fill some pixels in the "high-resolution" map
        pixel = np.arange(4000, 8000)
        sparse_map.update_values_pix(pixel, pixel)

        # Check which pixels will be full in the "low-resolution" map and fill them
        pixel2 = np.unique(np.right_shift(pixel,
                           healsparse.utils._compute_bitshift(nside_map2, nside_map)))
        px2val = np.arange(4000, 8000,
                           (nside_map//nside_map2)**2)
        sparse_map_and.update_values_pix(pixel2, px2val)

        # Degrade with or
        sparse_map_test = sparse_map.degrade(nside_map2, reduction='and')

        # Check the results
        testing.assert_almost_equal(sparse_map_and._sparse_map, sparse_map_test._sparse_map)

        # Testing the degrade-on-read is redundant from the or case.

    def test_degrade_map_float_prod(self):
        """
        Test HealSparse.degrade product with floats
        """
        nside_coverage = 32
        nside_map = 1024
        nside_new = 512
        full_map = np.full(hpg.nside_to_npixel(nside_map), 2.)
        # Generate sparse map

        sparse_map = healsparse.HealSparseMap(healpix_map=full_map, nside_coverage=nside_coverage,
                                              nside_sparse=nside_map)

        # Degrade original HEALPix map

        deg_map = np.full(hpg.nside_to_npixel(nside_new), 2.**4)
        # Degrade sparse map and compare to original

        new_map = sparse_map.degrade(nside_out=nside_new, reduction='prod')

        # Test the coverage map generation and lookup

        testing.assert_almost_equal(deg_map, new_map.generate_healpix_map())

    def test_degrade_map_int_prod(self):
        """
        Test HealSparse.degrade product with integers
        """
        nside_coverage = 32
        nside_map = 1024
        nside_new = 512
        full_map = np.full(hpg.nside_to_npixel(nside_map), 2, dtype=np.int64)
        # Generate sparse map

        sparse_map = healsparse.HealSparseMap(healpix_map=full_map, nside_coverage=nside_coverage,
                                              nside_sparse=nside_map, sentinel=0)

        # Degrade original HEALPix map

        deg_map = np.full(hpg.nside_to_npixel(nside_new), 2**4, dtype=np.int64)
        # Degrade sparse map and compare to original

        new_map = sparse_map.degrade(nside_out=nside_new, reduction='prod')
        # Test the coverage map generation and lookup

        testing.assert_almost_equal(deg_map, new_map.generate_healpix_map())

    def test_degrade_map_float_sum(self):
        """
        Test HealSparse.degrade sum with float
        """
        nside_coverage = 32
        nside_map = 1024
        nside_new = 512
        full_map = np.full(hpg.nside_to_npixel(nside_map), 1.)
        # Generate sparse map

        sparse_map = healsparse.HealSparseMap(healpix_map=full_map, nside_coverage=nside_coverage,
                                              nside_sparse=nside_map)

        # Degrade original HEALPix map

        deg_map = np.full(hpg.nside_to_npixel(nside_new), 4.)
        # Degrade sparse map and compare to original

        new_map = sparse_map.degrade(nside_out=nside_new, reduction='sum')

        # Test the coverage map generation and lookup

        testing.assert_almost_equal(deg_map, new_map.generate_healpix_map())

    def test_degrade_map_int_sum(self):
        """
        Test HealSparse.degrade sum with integers
        """
        nside_coverage = 32
        nside_map = 1024
        nside_new = 512
        full_map = np.full(hpg.nside_to_npixel(nside_map), 1, dtype=np.int64)
        # Generate sparse map

        sparse_map = healsparse.HealSparseMap(healpix_map=full_map, nside_coverage=nside_coverage,
                                              nside_sparse=nside_map, sentinel=0)

        # Degrade original HEALPix map

        deg_map = np.full(hpg.nside_to_npixel(nside_new), 4, dtype=np.int64)
        # Degrade sparse map and compare to original

        new_map = sparse_map.degrade(nside_out=nside_new, reduction='sum')
        # Test the coverage map generation and lookup

        testing.assert_almost_equal(deg_map, new_map.generate_healpix_map())

    def test_degrade_sum_prod_empty(self):
        """
        Test that sum/prod are UNSEEN where there are no valid pixels.
        """
        nside_coverage = 32
        nside_map = 256
        nside_new = 128

        # Fill part of a coverage pixel, with one partially filled output pixel.
        pixels = np.arange(4*10 + 2)
        valid = np.arange(11)
        counts = np.array([4]*10 + [2])

        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        rec_dtype = [('a', 'f4'), ('b', 'i4')]
        for mode in ['float32', 'int32', 'bool', 'bit_packed', 'recarray']:
            value = 2
            if mode == 'recarray':
                sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, rec_dtype,
                                                                 primary='a')
                values = np.zeros(pixels.size, dtype=rec_dtype)
                values['a'] = value
                values['b'] = value
                sparse_map[pixels] = values
            elif mode in ['bool', 'bit_packed']:
                value = 1
                sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.bool_,
                                                                 bit_packed=(mode == 'bit_packed'))
                sparse_map[pixels] = True
            else:
                dtype = np.dtype(mode).type
                sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype)
                sparse_map[pixels] = np.full(pixels.size, value, dtype=dtype)

            fname = os.path.join(self.test_dir, f'test_{mode}.hs')
            sparse_map.write(fname)

            for reduction in ['sum', 'prod']:
                expected = np.full(hpg.nside_to_npixel(nside_new), hpg.UNSEEN)
                expected[valid] = value*counts if reduction == 'sum' else float(value)**counts

                maps = [sparse_map.degrade(nside_new, reduction=reduction)]
                if mode != 'bit_packed':
                    # Degrade-on-read does not support bit-packed fits maps.
                    maps.append(healsparse.HealSparseMap.read(fname, degrade_nside=nside_new,
                                                              reduction=reduction))

                for new_map in maps:
                    with self.subTest(mode=mode, reduction=reduction):
                        testing.assert_array_equal(new_map.valid_pixels, valid)
                        new_values = new_map[np.arange(expected.size)]
                        if mode == 'recarray':
                            testing.assert_array_equal(new_values['a'], expected.astype(np.float32))
                            testing.assert_array_equal(new_values['b'][valid], expected[valid])
                        else:
                            testing.assert_array_equal(new_values, expected.astype(new_values.dtype))

    def test_degrade_on_read_below_coverage(self):
        """
        Test degrade-on-read below the coverage nside.
        """
        nside_coverage = 32
        nside_map = 128
        nside_new = 8

        rng = np.random.default_rng(12345)
        # Use two separate regions; the first has some output pixels which are
        # full, and the rest have some missing pixels.
        pixels = np.concatenate([np.arange(1024),
                                 1024 + rng.choice(4000, size=2000, replace=False),
                                 100_000 + rng.choice(5000, size=2000, replace=False)])
        cov_pixels = np.unique(pixels // (nside_map//nside_coverage)**2)[: 200]

        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        weights = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        weights[pixels] = rng.uniform(0.5, 1.5, size=pixels.size)
        fname_weight = os.path.join(self.test_dir, 'test_weights.hs')
        weights.write(fname_weight)

        rec_dtype = [('a', 'f4'), ('b', 'i4')]
        for mode, reductions in [('float32', ['mean', 'median', 'sum', 'wmean']),
                                 ('int32', ['mean', 'or', 'wmean']),
                                 ('bool', ['mean', 'and', 'or']),
                                 ('recarray', ['mean', 'max']),
                                 ('wide_mask', ['and', 'or'])]:
            values = rng.integers(1, 100, size=pixels.size)
            if mode == 'recarray':
                sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, rec_dtype,
                                                                 primary='a')
                rec_values = np.zeros(pixels.size, dtype=rec_dtype)
                rec_values['a'] = values
                rec_values['b'] = values
                sparse_map[pixels] = rec_values
            elif mode == 'wide_mask':
                sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, WIDE_MASK,
                                                                 wide_mask_maxbits=12)
                sparse_map.set_bits_pix(pixels, [3])
                sparse_map.set_bits_pix(pixels[::3], [10])
            else:
                dtype = np.dtype(mode).type
                sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype)
                sparse_map[pixels] = values.astype(dtype)
            sparse_map.metadata = {'TESTING': 1}

            fname = os.path.join(self.test_dir, f'test_{mode}.hs')
            sparse_map.write(fname)

            for reduction in reductions:
                for read_pixels in [None, cov_pixels]:
                    with self.subTest(mode=mode, reduction=reduction, pixels=read_pixels is not None):
                        kwargs, read_kwargs = {}, {}
                        if reduction == 'wmean':
                            kwargs['weights'] = healsparse.HealSparseMap.read(fname_weight,
                                                                              pixels=read_pixels)
                            read_kwargs['weightfile'] = fname_weight
                        expected = healsparse.HealSparseMap.read(fname, pixels=read_pixels)
                        expected = expected.degrade(nside_new, reduction=reduction, **kwargs)
                        new_map, hdr = healsparse.HealSparseMap.read(fname, degrade_nside=nside_new,
                                                                     reduction=reduction, pixels=read_pixels,
                                                                     header=True, **read_kwargs)

                        self.assertEqual(new_map.nside_sparse, nside_new)
                        self.assertEqual(new_map.dtype, expected.dtype)
                        self.assertEqual(new_map.sentinel, expected.sentinel)
                        self.assertEqual(new_map.metadata['TESTING'], 1)
                        self.assertEqual(hdr['TESTING'], 1)
                        self.assertGreater(new_map.n_valid, 0)
                        all_pixels = np.arange(hpg.nside_to_npixel(nside_new))
                        testing.assert_array_equal(new_map[all_pixels], expected[all_pixels])

            # Weights are only allowed with wmean.
            with self.assertRaises(Warning):
                healsparse.HealSparseMap.read(fname, degrade_nside=nside_new, reduction='or',
                                              weightfile=fname_weight)

    def test_degrade_int_and_or_sentinel(self):
        """
        Test and/or for integer maps with different sentinels.
        """
        nside_coverage = 32
        nside_map = 256
        nside_new = 64
        npix_new = hpg.nside_to_npixel(nside_new)

        rng = np.random.default_rng(12345)
        # The first output pixels are full, the next are partially filled.
        pixels = np.append(np.arange(160), 160 + rng.choice(1600, size=800, replace=False))
        values = rng.integers(1, 128, size=pixels.size)

        # Pixels that are not valid have no bits set.
        full_map = np.zeros(hpg.nside_to_npixel(nside_map), dtype=np.int64)
        full_map[pixels] = values
        valid = (full_map > 0).reshape((npix_new, -1)).any(axis=1)

        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        for dtype, sentinel in [(np.int32, None), (np.int32, 0), (np.int64, -1), (np.int16, 1000)]:
            sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype,
                                                             sentinel=sentinel)
            sparse_map[pixels] = values.astype(dtype)

            fname = os.path.join(self.test_dir, f'test_{dtype.__name__}_{sentinel}.hs')
            sparse_map.write(fname)

            for reduction, func in [('and', np.bitwise_and), ('or', np.bitwise_or)]:
                expected = func.reduce(full_map.reshape((npix_new, -1)), axis=1)
                expected[~valid] = sparse_map.sentinel

                for new_map in [
                    sparse_map.degrade(nside_new, reduction=reduction),
                    healsparse.HealSparseMap.read(fname, degrade_nside=nside_new, reduction=reduction),
                ]:
                    with self.subTest(dtype=dtype, sentinel=sentinel, reduction=reduction):
                        self.assertEqual(new_map.dtype, dtype)
                        self.assertEqual(new_map.sentinel, sparse_map.sentinel)
                        testing.assert_array_equal(new_map[np.arange(npix_new)], expected)

    def test_degrade_map_wmean(self):
        """
        Test HealSparse.degrade wmean functionality with float quantities
        """
        nside_coverage = 32
        nside_map = 1024
        nside_new = 256
        full_map = np.ones(hpg.nside_to_npixel(nside_map))
        weights = np.ones_like(full_map)
        full_map[::32] = 0.5  # We lower the value in 1 pixel every 32
        weights[::32] = 0.5  # We downweight 1 pixel every 32
        deg_map = np.ones(hpg.nside_to_npixel(nside_new))
        deg_map[::2] = 15.25/15.5
        # Generate sparse map

        sparse_map = healsparse.HealSparseMap(healpix_map=full_map, nside_coverage=nside_coverage,
                                              nside_sparse=nside_map)
        weights = healsparse.HealSparseMap(healpix_map=weights, nside_coverage=nside_coverage,
                                           nside_sparse=nside_map)

        # Degrade sparse map and compare to original
        new_map = sparse_map.degrade(nside_out=nside_new, reduction='wmean', weights=weights)

        # Test the coverage map generation and lookup
        testing.assert_almost_equal(new_map.generate_healpix_map(), deg_map)

        # Test degrade-on-read with weights
        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        fname = os.path.join(self.test_dir, 'test_float_degrade.hs')
        sparse_map.write(fname)
        fname_weight = os.path.join(self.test_dir, 'test_float_degrade_weights.hs')
        weights.write(fname_weight)

        new_map2 = healsparse.HealSparseMap.read(fname, degrade_nside=nside_new, reduction='wmean',
                                                 weightfile=fname_weight)
        testing.assert_almost_equal(new_map2.generate_healpix_map(), deg_map)

    def test_degrade_on_read_weightfile(self):
        """
        Test that degrade-on-read uses and checks the weightfile properly.
        """
        nside_coverage = 32
        nside_map = 256
        nside_new = 64
        npix_new = hpg.nside_to_npixel(nside_new)

        rng = np.random.default_rng(12345)
        # Leave some of the output pixels partially filled.
        pixels = rng.choice(2000, size=1000, replace=False)
        values = rng.integers(1, 100, size=pixels.size)
        weight_values = rng.uniform(0.5, 1.5, size=pixels.size)

        out_pixels = pixels // (nside_map//nside_new)**2
        denominator = np.bincount(out_pixels, weights=weight_values, minlength=npix_new)
        numerator = np.bincount(out_pixels, weights=values*weight_values, minlength=npix_new)
        expected = np.full(npix_new, hpg.UNSEEN)
        valid = (denominator > 0)
        expected[valid] = numerator[valid]/denominator[valid]

        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')
        fname = os.path.join(self.test_dir, 'test_map.hs')
        fname_weight = os.path.join(self.test_dir, 'test_weights.hs')

        def _write(filename, dtype, nside, pix, vals, **kwargs):
            m = healsparse.HealSparseMap.make_empty(nside_coverage, nside, dtype, **kwargs)
            m[pix] = vals.astype(dtype)
            m.write(filename, clobber=True)

        def _read():
            return healsparse.HealSparseMap.read(fname, degrade_nside=nside_new, reduction='wmean',
                                                 weightfile=fname_weight)

        # The map and weights can have different types and sentinels.
        for dtype, sentinel in [(np.float64, None), (np.float64, -1.0), (np.float32, None),
                                (np.int32, None), (np.int16, 0)]:
            _write(fname, dtype, nside_map, pixels, values, sentinel=sentinel)
            for weight_sentinel in [None, 0.0, -1.0]:
                with self.subTest(dtype=dtype, sentinel=sentinel, weight_sentinel=weight_sentinel):
                    _write(fname_weight, np.float64, nside_map, pixels, weight_values,
                           sentinel=weight_sentinel)
                    testing.assert_allclose(_read()[np.arange(npix_new)], expected, rtol=1e-6)

        # The weights are required, above and below the coverage nside.
        for nside_out in [nside_new, nside_coverage//2]:
            self.assertRaises(ValueError, healsparse.HealSparseMap.read, fname, degrade_nside=nside_out,
                              reduction='wmean')

        # And these are not valid weights.
        for mode, args in [
            ('nside', (np.float64, 2*nside_map, pixels, weight_values)),
            ('integer', (np.int32, nside_map, pixels, values)),
            ('missing', (np.float64, nside_map, pixels[1:], weight_values[1:])),
            ('extra', (np.float64, nside_map, np.append(pixels, np.setdiff1d(np.arange(2000), pixels)[0]),
                       np.append(weight_values, 1.0))),
        ]:
            with self.subTest(mode=mode):
                _write(fname_weight, *args)
                self.assertRaises(ValueError, _read)

    def test_degrade_map_int_wmean(self):
        """
        Test HealSparse.degrade wmean with integers
        """
        nside_coverage = 32
        nside_map = 1024
        nside_new = 512
        full_map = np.full(hpg.nside_to_npixel(nside_map), 1, dtype=np.int64)
        # Generate sparse map

        sparse_map = healsparse.HealSparseMap(healpix_map=full_map, nside_coverage=nside_coverage,
                                              nside_sparse=nside_map, sentinel=0)
        weights = healsparse.HealSparseMap(healpix_map=np.ones(len(full_map)), nside_coverage=nside_coverage,
                                           nside_sparse=nside_map)
        # Degrade original HEALPix map

        deg_map = np.full(hpg.nside_to_npixel(nside_new), 1, dtype=np.int64)
        # Degrade sparse map and compare to original

        new_map = sparse_map.degrade(nside_out=nside_new, reduction='wmean', weights=weights)
        # Test the coverage map generation and lookup
        testing.assert_almost_equal(deg_map, new_map.generate_healpix_map())

    def test_degrade_widemask_wmean(self):
        """
        Test HealSparse.degrade AND functionality with WIDE_MASK
        """

        nside_coverage = 32
        nside_map = 256
        nside_out = 64
        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map,
                                                         WIDE_MASK, wide_mask_maxbits=7)

        weights = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float32)

        testing.assert_raises(NotImplementedError,
                              sparse_map.degrade, nside_out=nside_out, reduction='wmean',
                              weights=weights)

    def test_degrade_lowres_float(self):
        """
        Test HealSparse.degrade in the case where the target resolution
        is smaller than the original coverage resolution (nside_out < nside_coverage)
        """
        random.seed(12345)
        nside_coverage = 32
        nside_map = 256
        nside_out = 8
        pxnums = np.arange(2000)
        pxvalues = random.random(size=2000).astype(np.float64)
        weights = 0.5+0.5*random.random(size=2000).astype(np.float64)
        methods = ['mean', 'std', 'max', 'mean', 'median', 'wmean', 'sum', 'prod']
        for method in methods:
            if method != 'wmean':
                wgt = None
                wgt2 = None
            else:
                wgt = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype=np.float64)
                wgt2 = healsparse.HealSparseMap.make_empty(nside_out, nside_map, dtype=np.float64)
                wgt[pxnums] = weights
                wgt2[pxnums] = weights
            sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype=np.float64)
            sparse_map2 = healsparse.HealSparseMap.make_empty(nside_out, nside_map, dtype=np.float64)
            sparse_map.update_values_pix(pxnums, pxvalues)
            sparse_map2.update_values_pix(pxnums, pxvalues)
            sparse_map2 = sparse_map2.degrade(nside_out, reduction=method, weights=wgt2)
            with self.assertWarns(ResourceWarning):
                sparse_map = sparse_map.degrade(nside_out, reduction=method, weights=wgt)
            testing.assert_almost_equal(sparse_map.coverage_map, sparse_map2.coverage_map)
            testing.assert_almost_equal(sparse_map._sparse_map, sparse_map2._sparse_map)

    def test_degrade_lowres_int(self):
        """
        Test HealSparse.degrade in the case where the target resolution
        is smaller than the original coverage resolution (nside_out < nside_coverage)
        """
        random.seed(12345)
        nside_coverage = 32
        nside_map = 256
        nside_out = 8
        pxnums = np.arange(2000)
        pxvalues = random.randint(1, 5, size=2000)
        weights = 0.5+0.5*random.random(size=2000).astype(np.float64)
        methods = ['mean', 'std', 'max', 'mean', 'median', 'wmean', 'sum', 'prod', 'and', 'or']
        for method in methods:
            if method != 'wmean':
                wgt = None
                wgt2 = None
            else:
                wgt = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype=np.float64)
                wgt2 = healsparse.HealSparseMap.make_empty(nside_out, nside_map, dtype=np.float64)
                wgt[pxnums] = weights
                wgt2[pxnums] = weights
            sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype=pxvalues.dtype)
            sparse_map2 = healsparse.HealSparseMap.make_empty(nside_out, nside_map, dtype=pxvalues.dtype)
            sparse_map.update_values_pix(pxnums, pxvalues)
            sparse_map2.update_values_pix(pxnums, pxvalues)
            sparse_map2 = sparse_map2.degrade(nside_out, reduction=method, weights=wgt2)
            with self.assertWarns(ResourceWarning):
                sparse_map = sparse_map.degrade(nside_out, reduction=method, weights=wgt)
            testing.assert_almost_equal(sparse_map.coverage_map, sparse_map2.coverage_map)
            testing.assert_almost_equal(sparse_map._sparse_map, sparse_map2._sparse_map)

    def test_degrade_lowres_wide(self):
        """
        Test HealSparse.degrade in the case where the target resolution
        is smaller than the original coverage resolution (nside_out < nside_coverage)
        """

        nside_coverage = 32
        nside_map = 256
        nside_out = 8
        pixel = np.arange(0, 1024)
        pixel = np.concatenate([pixel[:512], pixel[512::3]]).ravel()
        for method in ['and', 'or']:
            sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map,
                                                             WIDE_MASK, wide_mask_maxbits=7)
            sparse_map2 = healsparse.HealSparseMap.make_empty(nside_out, nside_map,
                                                              WIDE_MASK, wide_mask_maxbits=7)

            sparse_map.set_bits_pix(pixel, [4])
            sparse_map2.set_bits_pix(pixel, [4])
            sparse_map2 = sparse_map2.degrade(nside_out, reduction=method)
            with self.assertWarns(ResourceWarning):
                sparse_map = sparse_map.degrade(nside_out, reduction=method)
            testing.assert_almost_equal(sparse_map.coverage_map, sparse_map2.coverage_map)
            testing.assert_almost_equal(sparse_map._sparse_map, sparse_map2._sparse_map)

    @pytest.mark.skipif(not has_healpy, reason="Requires healpy")
    def test_degrade_map_bool(self):
        """
        Test HealSparse.degrade functionality with bool quantities
        """
        random.seed(12345)
        nside_coverage = 32
        nside_map = 1024
        nside_new = 256

        full_map = np.zeros(hpg.nside_to_npixel(nside_map), dtype=bool)
        pixels = np.random.choice(full_map.size, size=full_map.size//4, replace=False)
        full_map[pixels] = True

        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.bool_)
        sparse_map[pixels] = full_map[pixels]

        # Degrade original map
        test_map = full_map.astype(np.float64)
        test_map[~full_map] = hpg.UNSEEN
        deg_map = hp.ud_grade(test_map, nside_out=nside_new,
                              order_in='NESTED', order_out='NESTED')

        # Degrade sparse map and compare to original
        new_map = sparse_map.degrade(nside_out=nside_new)

        # Test the coverage map generation and lookup
        testing.assert_almost_equal(deg_map, new_map.generate_healpix_map())

    def test_degrade_map_bool_and_or(self):
        """
        Test HealSparse.degrade and/or functionality with boolean maps.
        """
        nside_coverage = 32
        nside_map = 256

        # Output pixel 0 is full; 1 is partially covered, 2 is empty, and
        # 3 is full (for nside 128).
        pixels = np.array([0, 1, 2, 3, 5, 12, 13, 14, 15])

        # And one full coverage pixel.
        nfine_per_cov = (nside_map//nside_coverage)**2
        pixels = np.append(pixels, np.arange(nfine_per_cov) + 100*nfine_per_cov)

        for bit_packed in [False, True]:
            sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.bool_,
                                                             bit_packed=bit_packed)
            sparse_map[pixels] = True

            # Compare to a brute-force computation over the full sky.
            full_map = sparse_map[np.arange(hpg.nside_to_npixel(nside_map))]

            for nside_out in [128, 64, 32]:
                groups = full_map.reshape((hpg.nside_to_npixel(nside_out), -1))

                for reduction, func in [('or', np.any), ('and', np.all)]:
                    with self.subTest(bit_packed=bit_packed, nside_out=nside_out, reduction=reduction):
                        new_map = sparse_map.degrade(nside_out, reduction=reduction)

                        self.assertEqual(new_map.dtype, np.dtype(np.bool_))
                        self.assertFalse(new_map.is_bit_packed_map)
                        self.assertIs(new_map.sentinel, False)
                        testing.assert_array_equal(
                            new_map[np.arange(hpg.nside_to_npixel(nside_out))],
                            func(groups, axis=1),
                        )

            or_map = sparse_map.degrade(128, reduction='or')
            testing.assert_array_equal(or_map[np.arange(5)], [True, True, False, True, False])
            and_map = sparse_map.degrade(128, reduction='and')
            testing.assert_array_equal(and_map[np.arange(5)], [True, False, False, True, False])

    def setUp(self):
        self.test_dir = None

    def tearDown(self):
        if self.test_dir is not None:
            if os.path.exists(self.test_dir):
                shutil.rmtree(self.test_dir, True)

    def test_degrade_wmean_weights_unchanged(self):
        """
        Test that degrading with wmean does not modify the weights map.
        """
        nside_coverage = 32
        nside_map = 1024

        pixels = hpg.query_circle(nside_map, 100.0, 10.0, 2.0, nest=True)

        rng = np.random.default_rng(12345)
        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        sparse_map[pixels] = rng.uniform(size=pixels.size)
        weights = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        weights[pixels] = rng.uniform(0.5, 1.5, size=pixels.size)

        weights_sparse_map_orig = weights._sparse_map.copy()

        sparse_map.degrade(256, reduction='wmean', weights=weights)

        testing.assert_array_equal(weights._sparse_map, weights_sparse_map_orig)
        testing.assert_array_equal(weights.valid_pixels, pixels)

    def test_nanmedian(self):
        """Test that the fast median matches np.nanmedian."""
        rng = np.random.default_rng(12345)

        for dtype in [np.float32, np.float64, np.int32]:
            # These are on both sides of the threshold for sorting.
            for nsub in [1, 2, 3, 4, 5, 16, 64, 512, 1024, 1025]:
                for nan_fraction in [0.0, 0.1, 0.9, 1.0]:
                    with self.subTest(dtype=dtype, nsub=nsub, nan_fraction=nan_fraction):
                        x = rng.normal(scale=10.0, size=(1, 50, nsub)).astype(dtype)
                        if dtype != np.int32:
                            x[rng.random(size=x.shape) < 0.05] = np.inf
                            x[rng.random(size=x.shape) < 0.05] = -np.inf
                            x[rng.random(size=x.shape) < nan_fraction] = np.nan
                            # Ensure we have full and empty groups.
                            x[0, 0, :] = 1.5
                            x[0, 1, :] = np.nan
                        x_orig = x.copy()

                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore')
                            expected = np.nanmedian(x, axis=2)
                        median = reduce_array(x, reduction='median')

                        testing.assert_array_equal(median, expected.ravel())
                        self.assertEqual(median.dtype, expected.dtype)
                        testing.assert_array_equal(x, x_orig)

    def test_degrade_chunked(self):
        """
        Test that degrading in small chunks gives the same answer.
        """
        nside_coverage = 16
        nside_map = 512

        rng = np.random.default_rng(12345)

        # Make two regions, set out of order.
        pix1 = hpg.query_circle(nside_map, 200.0, 30.0, 5.0, nest=True)
        pix0 = hpg.query_circle(nside_map, 20.0, -30.0, 4.0, nest=True)

        maps = {}
        maps['float32'] = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float32)
        maps['int32'] = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.int32)
        maps['bool'] = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.bool_)
        for m in maps.values():
            for pix in [pix1, pix0]:
                if m.dtype == np.bool_:
                    m[pix] = True
                else:
                    m[pix] = rng.uniform(1, 100, size=pix.size).astype(m.dtype)

        dtype = [('a', 'f4'), ('b', 'i4')]
        maps['recarray'] = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype, primary='a')
        for pix in [pix1, pix0]:
            vals = np.zeros(pix.size, dtype=dtype)
            vals['a'] = rng.uniform(size=pix.size)
            vals['b'] = rng.integers(1, 100, size=pix.size)
            maps['recarray'][pix] = vals

        maps['wide'] = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, WIDE_MASK,
                                                           wide_mask_maxbits=16)
        maps['wide'].set_bits_pix(pix1, [2])
        maps['wide'].set_bits_pix(pix0, [12])

        # Clear some pixels so that the coarse pixels are partially covered.
        for name, m in maps.items():
            if name == 'wide':
                m.clear_bits_pix(pix1[::5], [2])
            else:
                m[pix1[::5]] = None

        weights = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        for pix in [pix1, pix0]:
            weights[pix] = rng.uniform(0.5, 1.5, size=pix.size)
        weights[pix1[::5]] = None

        tests = [
            ('float32', 'mean'), ('float32', 'median'), ('float32', 'wmean'),
            ('int32', 'mean'), ('int32', 'sum'), ('int32', 'or'),
            ('bool', 'mean'),
            ('recarray', 'mean'), ('recarray', 'wmean'),
            ('wide', 'or'), ('wide', 'and'),
        ]

        default_chunk_size = healsparse.HealSparseMap._degrade_chunk_size
        for name, reduction in tests:
            for nside_out in [256, 64, 16]:
                with self.subTest(name=name, reduction=reduction, nside_out=nside_out):
                    m = maps[name]
                    w = weights if reduction == 'wmean' else None
                    expected = m.degrade(nside_out, reduction=reduction, weights=w)
                    # A chunk smaller than one output pixel is clamped to
                    # a single output pixel.
                    for chunk_size in [1000, 7]:
                        try:
                            healsparse.HealSparseMap._degrade_chunk_size = chunk_size
                            degraded = m.degrade(nside_out, reduction=reduction, weights=w)
                        finally:
                            healsparse.HealSparseMap._degrade_chunk_size = default_chunk_size

                        self.assertEqual(degraded.dtype, expected.dtype)
                        testing.assert_array_equal(degraded._sparse_map, expected._sparse_map)
                        testing.assert_array_equal(degraded.valid_pixels, expected.valid_pixels)

    def test_degrade_wmean_bad_weights(self):
        """
        Test that wmean raises with weights that do not match the map.
        """
        nside_coverage = 32
        nside_map = 1024

        pix1 = hpg.query_circle(nside_map, 100.0, 10.0, 2.0, nest=True)
        pix0 = hpg.query_circle(nside_map, 10.0, -10.0, 2.0, nest=True)

        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        sparse_map[pix1] = 1.0
        sparse_map[pix0] = 1.0

        # Matching weights work.
        weights = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        weights[pix1] = 1.0
        weights[pix0] = 1.0
        sparse_map.degrade(256, reduction='wmean', weights=weights)

        # Different valid pixels.
        weights_bad = weights.copy()
        weights_bad[pix1[0]] = None
        self.assertRaises(ValueError, sparse_map.degrade, 256, reduction='wmean', weights=weights_bad)

        # Same valid pixels, different memory layout.
        weights_bad = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        weights_bad[pix0] = 1.0
        weights_bad[pix1] = 1.0
        self.assertRaises(ValueError, sparse_map.degrade, 256, reduction='wmean', weights=weights_bad)

        # Different nside.
        weights_bad = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map*2, np.float64)
        self.assertRaises(ValueError, sparse_map.degrade, 256, reduction='wmean', weights=weights_bad)


if __name__ == '__main__':
    unittest.main()
