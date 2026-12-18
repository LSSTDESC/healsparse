import unittest
import numpy.testing as testing
import numpy as np
import hpgeom as hpg

import healsparse


def _brute_force_valid_pixels(m):
    """Compute valid pixels using the full sparse map."""
    if m.is_rec_array:
        valid = (m._sparse_map[m.primary] != m.sentinel)
    elif m.is_wide_mask_map:
        valid = np.any(m._sparse_map != m.sentinel, axis=1)
    else:
        valid = (np.asarray(m._sparse_map) != m.sentinel)
    inds, = np.where(valid)

    return inds - m._cov_map[m._cov_map.cov_pixels_from_index(inds)]


class ValidPixelsTestCase(unittest.TestCase):
    def _make_maps(self, nside_coverage, nside_sparse):
        """Make maps of all types with out-of-order and empty coverage pixels."""
        pix1 = hpg.query_circle(nside_sparse, 200.0, 30.0, 10.0, nest=True)
        pix0 = hpg.query_circle(nside_sparse, 20.0, -30.0, 7.0, nest=True)
        # These will be cleared to make empty coverage pixels.
        pix2 = hpg.query_circle(nside_sparse, 100.0, 60.0, 3.0, nest=True)

        maps = {}
        maps['float32'] = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, np.float32)
        maps['int16'] = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, np.int16,
                                                            sentinel=-5)
        maps['bool'] = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, np.bool_)
        maps['bit_packed'] = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, np.bool_,
                                                                 bit_packed=True)
        dtype = [('a', 'f4'), ('b', 'i4')]
        maps['recarray'] = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, dtype,
                                                               primary='a')
        maps['wide'] = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse,
                                                           healsparse.WIDE_MASK, wide_mask_maxbits=40)

        for name, m in maps.items():
            for pix in [pix1, pix0, pix2]:
                if name == 'wide':
                    m.set_bits_pix(pix, [35])
                elif name == 'recarray':
                    values = np.zeros(pix.size, dtype=dtype)
                    values['a'] = 1.0
                    values['b'] = 2
                    m[pix] = values
                elif m.dtype == np.bool_:
                    m[pix] = True
                else:
                    m[pix] = np.ones(pix.size, dtype=m.dtype)

            for pix in [pix1[::3], pix2]:
                if name == 'wide':
                    m.clear_bits_pix(pix, [35])
                else:
                    m[pix] = None

        return maps

    def test_valid_pixels(self):
        """
        Test valid_pixels and n_valid against a brute-force computation.
        """
        default_chunk_size = healsparse.HealSparseMap._valid_pixels_chunk_size
        default_keep_size = healsparse.HealSparseMap._valid_pixels_keep_size

        # Coverage pixels smaller and larger than the chunk sizes.
        for nside_coverage, nside_sparse in [(32, 128), (8, 1024)]:
            maps = self._make_maps(nside_coverage, nside_sparse)
            maps['empty'] = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, np.float32)

            for name, m in maps.items():
                expected = _brute_force_valid_pixels(m)
                if name != 'empty':
                    self.assertGreater(expected.size, 0)

                # A chunk size of 7 does not evenly divide the coverage pixels.
                # A keep size of 0 recomputes all pixels in the second pass,
                # and 50 is a mix of kept and recomputed pixels.
                for chunk_size, keep_size in [(default_chunk_size, default_keep_size),
                                              (default_chunk_size, 0),
                                              (4096, 50),
                                              (7, default_keep_size),
                                              (7, 50)]:
                    with self.subTest(nside_coverage=nside_coverage, name=name,
                                      chunk_size=chunk_size, keep_size=keep_size):
                        try:
                            healsparse.HealSparseMap._valid_pixels_chunk_size = chunk_size
                            healsparse.HealSparseMap._valid_pixels_keep_size = keep_size
                            m._n_valid = None
                            valid_pixels = m.valid_pixels
                            m._n_valid = None
                            n_valid = m.n_valid
                        finally:
                            healsparse.HealSparseMap._valid_pixels_chunk_size = default_chunk_size
                            healsparse.HealSparseMap._valid_pixels_keep_size = default_keep_size

                        self.assertEqual(valid_pixels.dtype, np.int64)
                        testing.assert_array_equal(valid_pixels, expected)
                        self.assertEqual(n_valid, expected.size)

                        # Check the single coverage pixel computation is consistent.
                        for cov_pix in np.where(m.coverage_mask)[0][:3]:
                            single = m.valid_pixels_single_covpix(cov_pix)
                            testing.assert_array_equal(
                                single,
                                expected[(expected >> m._cov_map.bit_shift) == cov_pix],
                            )

    def test_valid_pixels_stale_cache(self):
        """
        Test that valid_pixels is correct even if the n_valid cache is stale.
        """
        nside_coverage = 32
        nside_sparse = 256

        pixels = hpg.query_circle(nside_sparse, 100.0, 10.0, 2.0, nest=True)

        dtype = [('a', 'f4'), ('b', 'i4')]
        m = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, dtype, primary='a')
        values = np.zeros(pixels.size, dtype=dtype)
        values['a'] = 1.0
        m[pixels] = values

        self.assertEqual(m.n_valid, pixels.size)

        # Clearing pixels via a view of the primary field does not reset
        # the cache of the parent map.
        view = m.get_single('a', copy=False)
        view[pixels[:10]] = None

        testing.assert_array_equal(m.valid_pixels, pixels[10:])
        self.assertEqual(m.n_valid, pixels.size - 10)


if __name__ == '__main__':
    unittest.main()
