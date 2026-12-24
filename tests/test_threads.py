import unittest
from unittest import mock
import numpy.testing as testing
import numpy as np
import hpgeom as hpg
import healsparse


class ThreadsTestCase(unittest.TestCase):
    def setUp(self):
        self.nside_coverage = 32
        self.nside_map = 512

        rng = np.random.default_rng(12345)

        npix = hpg.nside_to_npixel(self.nside_map)
        self.pixels = np.sort(rng.choice(npix, size=npix//2, replace=False))
        self.sparse_map = healsparse.HealSparseMap.make_empty(self.nside_coverage, self.nside_map, np.float64)
        self.sparse_map[self.pixels] = rng.uniform(size=self.pixels.size)

        self.wide_map = healsparse.HealSparseMap.make_empty(self.nside_coverage, self.nside_map,
                                                            healsparse.WIDE_MASK, wide_mask_maxbits=16)
        self.wide_map.set_bits_pix(self.pixels[::2], [3])
        self.wide_map.set_bits_pix(self.pixels[::3], [12])

        self.ra = rng.uniform(low=0.0, high=360.0, size=100_000)
        self.dec = rng.uniform(low=-90.0, high=90.0, size=100_000)

    def _update_values_pos(self, n_threads=1):
        m = healsparse.HealSparseMap.make_empty(self.nside_coverage, self.nside_map, np.float64, sentinel=0.0)
        m.update_values_pos(self.ra, self.dec, np.ones(self.ra.size), operation='add', n_threads=n_threads)
        return m[:]

    def test_n_threads(self):
        """
        Test that the results do not depend on the number of threads.
        """
        functions = {
            'get_values_pos': lambda **kwargs: self.sparse_map.get_values_pos(self.ra, self.dec, **kwargs),
            'valid_mask': lambda **kwargs: self.sparse_map.get_values_pos(self.ra, self.dec, valid_mask=True,
                                                                          **kwargs),
            'check_bits_pos': lambda **kwargs: self.wide_map.check_bits_pos(self.ra, self.dec, [12],
                                                                            **kwargs),
            'interpolate_pos': lambda **kwargs: self.sparse_map.interpolate_pos(self.ra, self.dec, **kwargs),
            'interpolate_partial': lambda **kwargs: self.sparse_map.interpolate_pos(
                self.ra, self.dec, allow_partial=True, **kwargs),
            'valid_pixels_pos': lambda **kwargs: self.sparse_map.valid_pixels_pos(**kwargs),
            'return_pixels': lambda **kwargs: self.sparse_map.valid_pixels_pos(return_pixels=True, **kwargs),
            'update_values_pos': self._update_values_pos,
        }

        for name, func in functions.items():
            expected = func()
            for n_threads in [1, 2, 4]:
                with self.subTest(name=name, n_threads=n_threads):
                    testing.assert_array_equal(func(n_threads=n_threads), expected)

            # And check that the option is actually used.
            for hpg_name in ['angle_to_pixel', 'pixel_to_angle', 'get_interpolation_weights']:
                hpg_func = getattr(hpg, hpg_name)
                with self.subTest(name=name, hpg_name=hpg_name), \
                     mock.patch.object(healsparse.healSparseMap.hpg, hpg_name, wraps=hpg_func) as mocked:
                    func(n_threads=3)
                    for call in mocked.call_args_list:
                        self.assertEqual(call.kwargs['n_threads'], 3)
                    uses = {'interpolate_pos': 'get_interpolation_weights',
                            'interpolate_partial': 'get_interpolation_weights',
                            'valid_pixels_pos': 'pixel_to_angle',
                            'return_pixels': 'pixel_to_angle'}.get(name, 'angle_to_pixel')
                    self.assertEqual(mocked.called, hpg_name == uses)


if __name__ == '__main__':
    unittest.main()
