import unittest
from unittest import mock
import numpy as np
import numpy.testing as testing
import hpgeom as hpg

import healsparse
from healsparse import HealSparseMap, WIDE_MASK


class PixelChunksTestCase(unittest.TestCase):
    """Tests of setting and getting pixels in chunks."""
    nside_coverage = 8
    nside_map = 64
    npix = hpg.nside_to_npixel(64)

    map_configs = {
        'float32': {'dtype': np.float32},
        'int32': {'dtype': np.int32, 'sentinel': 0},
        'bool': {'dtype': np.bool_},
        'bit_packed': {'dtype': np.bool_, 'bit_packed': True},
        'wide_mask': {'dtype': WIDE_MASK, 'wide_mask_maxbits': 20},
        'recarray': {'dtype': [('a', 'f4'), ('b', 'i4')], 'primary': 'a'},
    }

    def _make_map(self, mode):
        return HealSparseMap.make_empty(self.nside_coverage, self.nside_map, **self.map_configs[mode])

    def _make_values(self, mode, n, rng):
        if mode == 'wide_mask':
            return rng.integers(1, 255, size=(n, 3)).astype(np.uint8)
        elif mode == 'recarray':
            values = np.zeros(n, dtype=self.map_configs[mode]['dtype'])
            values['a'] = rng.integers(1, 100, size=n)
            values['b'] = rng.integers(1, 100, size=n)
            return values
        elif mode in ('bool', 'bit_packed'):
            return rng.random(size=n) > 0.5
        else:
            return rng.integers(1, 100, size=n).astype(self.map_configs[mode]['dtype'])

    def test_chunked_set_get(self):
        """Test setting/getting pixels with chunks, compared to full-sky arrays."""
        for mode in self.map_configs:
            for chunk_size in [7, 100, 2**20]:
                with self.subTest(mode=mode, chunk_size=chunk_size), \
                     mock.patch.object(HealSparseMap, '_pixel_chunk_size', chunk_size):
                    rng = np.random.default_rng(12345)
                    sparse_map = self._make_map(mode)
                    truth = sparse_map[np.arange(self.npix)].copy()

                    # The second update has pixels in and out of the coverage.
                    for max_pixel in [self.npix//8, self.npix//3]:
                        pixels = rng.choice(max_pixel, size=1000, replace=False)
                        values = self._make_values(mode, pixels.size, rng)
                        sparse_map.update_values_pix(pixels, values)
                        truth[pixels] = values

                    test_pixels = rng.integers(0, self.npix, size=1200)
                    testing.assert_array_equal(sparse_map.get_values_pix(test_pixels), truth[test_pixels])

                    ring_pixels = hpg.nest_to_ring(self.nside_map, test_pixels)
                    testing.assert_array_equal(sparse_map.get_values_pix(ring_pixels, nest=False),
                                               truth[test_pixels])
                    testing.assert_array_equal(
                        sparse_map.get_values_pix(4*test_pixels + 2, nside=2*self.nside_map),
                        truth[test_pixels],
                    )

                    valid = np.zeros(self.npix, dtype=np.bool_)
                    valid[sparse_map.valid_pixels] = True
                    testing.assert_array_equal(sparse_map.get_values_pix(test_pixels, valid_mask=True),
                                               valid[test_pixels])

                    if mode != 'bit_packed':
                        test_pixels_2d = test_pixels.reshape((-1, 4))
                        testing.assert_array_equal(sparse_map.get_values_pix(test_pixels_2d),
                                                   truth[test_pixels_2d])

                    # Clearing pixels should not add any coverage.
                    cov_mask = sparse_map.coverage_mask.copy()
                    sparse_map.update_values_pix(np.arange(0, self.npix, 5), None)
                    valid[::5] = False
                    testing.assert_array_equal(np.sort(sparse_map.valid_pixels), np.flatnonzero(valid))
                    testing.assert_array_equal(sparse_map.coverage_mask, cov_mask)

    def test_chunked_add_repeated(self):
        """Test adding with repeated pixels that are split between chunks."""
        # Each pixel sums through the sentinel value.
        pixels = np.tile(np.arange(10), 4)
        values = np.repeat([-2, -3, 4, 5], 10)

        for chunk_size in [7, 10, 2**20]:
            for dtype in [np.int32, np.float64]:
                with self.subTest(chunk_size=chunk_size, dtype=dtype), \
                     mock.patch.object(HealSparseMap, '_pixel_chunk_size', chunk_size):
                    sparse_map = HealSparseMap.make_empty(self.nside_coverage, self.nside_map, dtype,
                                                          sentinel=dtype(-5))
                    sparse_map.update_values_pix(pixels, values.astype(dtype), operation='add')
                    testing.assert_array_equal(sparse_map[0: 10], 4)
                    self.assertEqual(sparse_map.n_valid, 10)

    def test_bool_and_or_arrays(self):
        """Test and/or on boolean maps with arrays of (repeated) values."""
        for mode in ['bool', 'bit_packed']:
            for chunk_size in [7, 2**20]:
                for operation in ['and', 'or']:
                    with self.subTest(mode=mode, chunk_size=chunk_size, operation=operation), \
                         mock.patch.object(HealSparseMap, '_pixel_chunk_size', chunk_size):
                        rng = np.random.default_rng(12345)
                        sparse_map = self._make_map(mode)
                        sparse_map[0: 200] = True
                        truth = np.zeros(self.npix, dtype=np.bool_)
                        truth[0: 200] = True

                        pixels = rng.integers(0, 400, size=600)
                        values = rng.random(size=600) > 0.5
                        sparse_map.update_values_pix(pixels, values, operation=operation)
                        func = np.logical_and if operation == 'and' else np.logical_or
                        func.at(truth, pixels, values)

                        testing.assert_array_equal(sparse_map[np.arange(self.npix)], truth)

    def test_get_ring_with_nside(self):
        """Test getting values with higher resolution ring pixels."""
        for chunk_size in [7, 2**20]:
            with self.subTest(chunk_size=chunk_size), \
                 mock.patch.object(HealSparseMap, '_pixel_chunk_size', chunk_size):
                sparse_map = self._make_map('float32')
                sparse_map[0: 5000] = np.arange(5000, dtype=np.float32)

                nside = 4*self.nside_map
                pixels = np.arange(0, 16*6000, 50)
                ring_pixels = hpg.nest_to_ring(nside, pixels)

                testing.assert_array_equal(sparse_map.get_values_pix(ring_pixels, nest=False, nside=nside),
                                           sparse_map[pixels//16])

    def test_bool_and_false(self):
        """Test the and operation on boolean maps when all values are False."""
        for mode in ['bool', 'bit_packed']:
            with self.subTest(mode=mode):
                sparse_map = self._make_map(mode)
                sparse_map[0: 10] = True
                cov_mask = sparse_map.coverage_mask.copy()

                with self.assertRaises(ValueError):
                    sparse_map.update_values_pix(np.arange(5), np.zeros(3, dtype=np.bool_), operation='and')

                # This should not add coverage.
                pixels = np.array([0, 1, self.npix - 1])
                sparse_map.update_values_pix(pixels, np.zeros(3, dtype=np.bool_), operation='and')
                sparse_map.update_values_pix(pixels + np.array([2, 2, 0]), False, operation='and')
                testing.assert_array_equal(sparse_map.valid_pixels, np.arange(4, 10))
                testing.assert_array_equal(sparse_map.coverage_mask, cov_mask)

        # With a True sentinel, pixels must be set.
        sparse_map = HealSparseMap.make_empty(self.nside_coverage, self.nside_map, np.bool_, sentinel=True)
        sparse_map.update_values_pix(np.array([0, self.npix - 1]), False, operation='and')
        testing.assert_array_equal(sparse_map.valid_pixels, [0, self.npix - 1])

    def test_repeated_pixels_raise(self):
        """Test that repeated pixels are found when they are far apart."""
        # Use a gap so that the span is larger than the number of pixels.
        pixels = np.concatenate((np.arange(100), [200, 0]))
        for chunk_size in [7, 2**20]:
            with self.subTest(chunk_size=chunk_size), \
                 mock.patch.object(healsparse.utils, 'DUPLICATES_CHUNK_SIZE', chunk_size):
                self.assertTrue(healsparse.utils.has_duplicates(pixels))
                self.assertFalse(healsparse.utils.has_duplicates(pixels[: -1]))

                sparse_map = self._make_map('float32')
                with self.assertRaises(ValueError):
                    sparse_map.update_values_pix(pixels, np.float32(1.0))


if __name__ == '__main__':
    unittest.main()
