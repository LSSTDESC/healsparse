import unittest
import numpy as np
import hpgeom as hpg

import healsparse


class UniformRandomTestCase(unittest.TestCase):
    def test_uniform_randoms(self):
        """
        Test the uniform randoms
        """

        rng = np.random.RandomState(12345)

        nside_coverage = 32
        nside_map = 128

        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype=np.float32)

        ra, dec = hpg.pixel_to_angle(nside_map, np.arange(hpg.nside_to_npixel(nside_map)))
        # Arbitrarily chosen range
        gd_pix, = np.where((ra > 100.0) & (ra < 180.0) & (dec > 5.0) & (dec < 30.0))
        sparse_map.update_values_pix(gd_pix, np.zeros(gd_pix.size, dtype=np.float32))

        n_random = 100000
        ra_rand, dec_rand = healsparse.make_uniform_randoms(sparse_map, n_random, rng=rng)

        self.assertEqual(ra_rand.size, n_random)
        self.assertEqual(dec_rand.size, n_random)

        # We have to have a cushion here because we have a finite pixel
        # size
        self.assertTrue(ra_rand.min() > (100.0 - 0.5))
        self.assertTrue(ra_rand.max() < (180.0 + 0.5))
        self.assertTrue(dec_rand.min() > (5.0 - 0.5))
        self.assertTrue(dec_rand.max() < (30.0 + 0.5))

        # And these are all in the map
        self.assertTrue(np.all(sparse_map.get_values_pos(ra_rand, dec_rand, lonlat=True) > hpg.UNSEEN))

    def test_uniform_randoms_cross_ra0(self):
        """
        Test the uniform randoms, crossing ra = 0
        """

        rng = np.random.RandomState(12345)

        nside_coverage = 32
        nside_map = 128

        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype=np.float32)

        ra, dec = hpg.pixel_to_angle(nside_map, np.arange(hpg.nside_to_npixel(nside_map)))
        # Arbitrarily chosen range
        gd_pix, = np.where(((ra > 300.0) | (ra < 80.0)) & (dec > -20.0) & (dec < -5.0))
        sparse_map.update_values_pix(gd_pix, np.zeros(gd_pix.size, dtype=np.float32))

        n_random = 100000
        ra_rand, dec_rand = healsparse.make_uniform_randoms(sparse_map, n_random, rng=rng)

        self.assertEqual(ra_rand.size, n_random)
        self.assertEqual(dec_rand.size, n_random)

        self.assertTrue(ra_rand.min() > 0.0)
        self.assertTrue(ra_rand.max() < 360.0)
        self.assertTrue(dec_rand.min() > (-20.0 - 0.5))
        self.assertTrue(dec_rand.max() < (-5.0 + 0.5))

        # And these are all in the map
        self.assertTrue(np.all(sparse_map.get_values_pos(ra_rand, dec_rand, lonlat=True) > hpg.UNSEEN))

    def test_uniform_randoms_fast(self):
        """
        Test the fast uniform randoms
        """

        rng = np.random.RandomState(12345)

        nside_coverage = 32
        nside_map = 128

        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype=np.float32)

        ra, dec = hpg.pixel_to_angle(nside_map, np.arange(hpg.nside_to_npixel(nside_map)))
        # Arbitrarily chosen range
        gd_pix, = np.where((ra > 100.0) & (ra < 180.0) & (dec > 5.0) & (dec < 30.0))
        sparse_map.update_values_pix(gd_pix, np.zeros(gd_pix.size, dtype=np.float32))

        n_random = 100000
        ra_rand, dec_rand = healsparse.make_uniform_randoms_fast(sparse_map, n_random, rng=rng)

        self.assertEqual(ra_rand.size, n_random)
        self.assertEqual(dec_rand.size, n_random)

        # We have to have a cushion here because we have a finite pixel
        # size
        self.assertTrue(ra_rand.min() > (100.0 - 0.5))
        self.assertTrue(ra_rand.max() < (180.0 + 0.5))
        self.assertTrue(dec_rand.min() > (5.0 - 0.5))
        self.assertTrue(dec_rand.max() < (30.0 + 0.5))

        # And these are all in the map
        self.assertTrue(np.all(sparse_map.get_values_pos(ra_rand, dec_rand, lonlat=True) > hpg.UNSEEN))

    def test_uniform_randoms_generators(self):
        """
        Test randoms with the new and legacy numpy random generators.
        """
        sparse_map = healsparse.HealSparseMap.make_empty(32, 128, dtype=np.float32)
        sparse_map[1000: 3000] = np.float32(1.0)

        for func in (healsparse.make_uniform_randoms, healsparse.make_uniform_randoms_fast):
            for make_rng in (np.random.default_rng, np.random.RandomState):
                with self.subTest(func=func.__name__, rng=make_rng.__name__):
                    ra, dec = func(sparse_map, 20000, rng=make_rng(12345))
                    self.assertEqual(ra.size, 20000)
                    self.assertEqual(dec.size, 20000)
                    self.assertTrue(np.all(sparse_map.get_values_pos(ra, dec, valid_mask=True)))

                    # The same seed must give the same randoms.
                    ra2, dec2 = func(sparse_map, 20000, rng=make_rng(12345))
                    np.testing.assert_array_equal(ra2, ra)
                    np.testing.assert_array_equal(dec2, dec)

            with self.subTest(func=func.__name__, rng=None):
                ra, dec = func(sparse_map, 1000)
                self.assertTrue(np.all(sparse_map.get_values_pos(ra, dec, valid_mask=True)))

    def test_uniform_randoms_fast_sub_pixels(self):
        """
        Test that the fast randoms use all the sub-pixels evenly.
        """
        nside_map = 128
        sparse_map = healsparse.HealSparseMap.make_empty(32, nside_map, dtype=np.float32)
        sparse_map[1000] = np.float32(1.0)

        n_random = 16000
        for make_rng in (np.random.default_rng, np.random.RandomState):
            for nside_randoms in (nside_map, 2*nside_map, 4*nside_map):
                with self.subTest(rng=make_rng.__name__, nside_randoms=nside_randoms):
                    ra, dec = healsparse.make_uniform_randoms_fast(
                        sparse_map, n_random, nside_randoms=nside_randoms, rng=make_rng(12345),
                    )
                    n_sub = (nside_randoms//nside_map)**2
                    sub_pixels = hpg.angle_to_pixel(nside_randoms, ra, dec) - 1000*n_sub
                    counts = np.bincount(sub_pixels, minlength=n_sub)
                    self.assertEqual(counts.size, n_sub)
                    expected = n_random/n_sub
                    self.assertLessEqual(np.max(np.abs(counts - expected)), 5*np.sqrt(expected))


if __name__ == '__main__':
    unittest.main()
