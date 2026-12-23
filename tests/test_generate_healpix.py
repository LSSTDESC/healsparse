import unittest
from unittest import mock
import numpy.testing as testing
import numpy as np
import hpgeom as hpg
from numpy import random
import healsparse
import pytest

try:
    import healpy as hp
    has_healpy = True
except ImportError:
    has_healpy = False


class GenerateHealpixMapTestCase(unittest.TestCase):
    def test_generate_healpix_map_single(self):
        """
        Test the generation of a healpix map from a sparse map for a single-value field
        """
        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        n_rand = 1000
        ra = np.random.random(n_rand) * 360.0
        dec = np.random.random(n_rand) * 180.0 - 90.0
        value = np.random.random(n_rand)

        # Create a HEALPix map
        healpix_map = np.zeros(hpg.nside_to_npixel(nside_map), dtype=np.float64) + hpg.UNSEEN
        idx = hpg.angle_to_pixel(nside_map, ra, dec)
        healpix_map[idx] = value
        # Create a HealSparseMap
        sparse_map = healsparse.HealSparseMap(nside_coverage=nside_coverage, healpix_map=healpix_map)
        hp_out = sparse_map.generate_healpix_map(nside=nside_map)
        testing.assert_almost_equal(healpix_map, hp_out)

        if not has_healpy:
            return

        # Now check that it works specifying a different resolution
        nside_map2 = 32
        hp_out = sparse_map.generate_healpix_map(nside=nside_map2)
        # Let's compare with the original downgraded
        healpix_map = hp.ud_grade(healpix_map, nside_out=nside_map2, order_in='NESTED', order_out='NESTED')
        testing.assert_almost_equal(healpix_map, hp_out)

    def test_generate_healpix_map_recarray(self):
        """
        Testing the generation of a healpix map from recarray healsparsemap
        we also test the pixel and position lookup
        """
        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        n_rand = 1000
        ra = np.random.random(n_rand) * 360.0
        dec = np.random.random(n_rand) * 180.0 - 90.0
        value = np.random.random(n_rand)

        # Make sure our pixels are unique
        ipnest = hpg.angle_to_pixel(nside_map, ra, dec)
        _, uind = np.unique(ipnest, return_index=True)
        ra = ra[uind]
        dec = dec[uind]
        value = value[uind]

        # Create empty healpix map
        healpix_map = np.zeros(hpg.nside_to_npixel(nside_map), dtype='f4') + hpg.UNSEEN
        healpix_map2 = np.zeros(hpg.nside_to_npixel(nside_map), dtype='f8') + hpg.UNSEEN
        healpix_map[hpg.angle_to_pixel(nside_map, ra, dec)] = value
        healpix_map2[hpg.angle_to_pixel(nside_map, ra, dec)] = value

        # Create an empty map
        dtype = [('col1', 'f4'), ('col2', 'f8')]

        self.assertRaises(RuntimeError, healsparse.HealSparseMap.make_empty, nside_coverage, nside_map, dtype)
        # Generate empty map that will be updated
        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype, primary='col1')
        pixel = hpg.angle_to_pixel(nside_map, ra, dec)
        values = np.zeros_like(pixel, dtype=dtype)
        values['col1'] = value
        values['col2'] = value
        # Update values works with the HEALPix-like indexing scheme
        sparse_map.update_values_pix(pixel, values)
        hp_out1 = sparse_map.generate_healpix_map(nside=nside_map, key='col1')
        hp_out2 = sparse_map.generate_healpix_map(nside=nside_map, key='col2')
        testing.assert_almost_equal(healpix_map, hp_out1)
        testing.assert_almost_equal(healpix_map2, hp_out2)

    def test_generate_healpix_map_int(self):
        """
        Testing the generation of a healpix map from an integer map
        """
        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.int64)
        pixel = np.arange(4000, 20000)
        pixel = np.delete(pixel, 15000)
        # Get a random list of integers
        values = np.random.poisson(size=pixel.size, lam=10)
        sparse_map.update_values_pix(pixel, values)

        hpmap = sparse_map.generate_healpix_map()

        ok, = np.where(hpmap > hpg.UNSEEN)

        testing.assert_almost_equal(hpmap[ok], sparse_map.get_values_pix(ok).astype(np.float64))

    @pytest.mark.skipif(not has_healpy, reason="Requires healpy")
    def test_generate_healpix_map_ring(self):
        """
        Test the generation of a healpixmap in ring type
        """
        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        n_rand = 1000
        ra = np.random.random(n_rand) * 360.0
        dec = np.random.random(n_rand) * 180.0 - 90.0
        value = np.random.random(n_rand)

        # Create a HEALPix map
        healpix_map = np.zeros(hpg.nside_to_npixel(nside_map), dtype=np.float64) + hpg.UNSEEN
        idx = hpg.angle_to_pixel(nside_map, ra, dec)
        healpix_map[idx] = value
        # Create a HealSparseMap
        sparse_map = healsparse.HealSparseMap(nside_coverage=nside_coverage, healpix_map=healpix_map)
        hp_out_ring = sparse_map.generate_healpix_map(nside=nside_map, nest=False)
        healpix_map_ring = hp.reorder(healpix_map, n2r=True)
        testing.assert_almost_equal(healpix_map_ring, hp_out_ring)

    def test_generate_healpix_map_bool(self):
        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        n_rand = 1000
        ra = np.random.random(n_rand) * 360.0
        dec = np.random.random(n_rand) * 180.0 - 90.0

        # Create a HEALPix map
        healpix_map = np.zeros(hpg.nside_to_npixel(nside_map), dtype=np.float64) + hpg.UNSEEN
        idx = hpg.angle_to_pixel(nside_map, ra, dec)
        healpix_map[idx] = 1.0
        # Create a HealSparseMap
        sparse_map = healsparse.HealSparseMap.make_empty(
            nside_coverage=nside_coverage,
            nside_sparse=nside_map,
            dtype=np.bool_,
        )
        sparse_map[np.unique(idx)] = True

        hp_out = sparse_map.generate_healpix_map(nside=nside_map)
        testing.assert_almost_equal(healpix_map, hp_out)

        if not has_healpy:
            return

        # Now check that it works specifying a different resolution
        nside_map2 = 32
        hp_out = sparse_map.generate_healpix_map(nside=nside_map2)
        # Let's compare with the original downgraded
        healpix_map = hp.ud_grade(healpix_map, nside_out=nside_map2, order_in='NESTED', order_out='NESTED')
        testing.assert_almost_equal(healpix_map, hp_out)

    def test_generate_healpix_map_chunks(self):
        """
        Test generating healpix maps for different types and chunk sizes.
        """
        nside_coverage = 4
        nside_map = 32
        npix = hpg.nside_to_npixel(nside_map)

        rng = np.random.default_rng(12345)
        # Set these separately so that the coverage pixels are out of order.
        pixels1 = 8000 + rng.choice(1000, size=700, replace=False)
        pixels2 = 100 + rng.choice(1000, size=700, replace=False)
        ring_pixels = hpg.nest_to_ring(nside_map, np.arange(npix))

        rec_dtype = [('a', 'f4'), ('b', 'i4')]
        for mode in ['float32', 'float64', 'int16', 'bool', 'bit_packed', 'recarray']:
            key = None
            if mode == 'recarray':
                key = 'b'
                sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, rec_dtype,
                                                                 primary='a')
            elif mode in ['bool', 'bit_packed']:
                sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.bool_,
                                                                 bit_packed=(mode == 'bit_packed'))
            else:
                sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map,
                                                                 np.dtype(mode).type)

            expected = np.full(npix, hpg.UNSEEN)
            for pixels in [pixels1, pixels2]:
                values = rng.integers(1, 100, size=pixels.size)
                if mode == 'recarray':
                    rec_values = np.zeros(pixels.size, dtype=rec_dtype)
                    rec_values['a'] = 1.0
                    rec_values['b'] = values
                    sparse_map[pixels] = rec_values
                elif mode in ['bool', 'bit_packed']:
                    values[:] = 1
                    sparse_map[pixels] = True
                else:
                    sparse_map[pixels] = values.astype(mode)
                expected[pixels] = values

            if mode == 'recarray':
                # Pixels are valid according to the primary key only.
                sparse_map['a'][pixels1[: 10]] = np.full(10, sparse_map.sentinel, dtype=np.float32)
                expected[pixels1[: 10]] = hpg.UNSEEN

            expected_ring = np.zeros_like(expected)
            expected_ring[ring_pixels] = expected

            dtype = np.float32 if mode == 'float32' else np.float64
            # There are 64 map pixels per coverage pixel.
            for chunk_size in [2**20, 128, 50]:
                with self.subTest(mode=mode, chunk_size=chunk_size), \
                     mock.patch.object(healsparse.HealSparseMap, '_valid_pixels_chunk_size', chunk_size), \
                     mock.patch.object(healsparse.HealSparseMap, '_pixel_chunk_size', chunk_size):
                    hp_map = sparse_map.generate_healpix_map(key=key)
                    self.assertEqual(hp_map.dtype, dtype)
                    testing.assert_array_equal(hp_map, expected.astype(dtype))

                    hp_map = sparse_map.generate_healpix_map(key=key, nest=False)
                    testing.assert_array_equal(hp_map, expected_ring.astype(dtype))


if __name__ == '__main__':
    unittest.main()
