import unittest
import numpy.testing as testing
import numpy as np
import hpgeom as hpg
import tempfile
import shutil
import os
import warnings
import pytest
from unittest import mock
import astropy.io.fits as fits
import astropy.units as u
from astropy.coordinates import SkyCoord

import healsparse


class HealsparseMocTestCase(unittest.TestCase):
    def test_moc_writeread(self):
        """
        Test healsparse MOC write/read functionality.
        """
        nside_coverage = 32
        nside_map = 2048

        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, bool)
        sparse_map[30000: 70000] = True

        fname = os.path.join(self.test_dir, 'healsparse_moc.fits')

        sparse_map.write_moc(fname)

        bool_map = healsparse.HealSparseMap.read(fname, nside_coverage=nside_coverage)

        # The MOC doesn't store the "native" resolution, so we need to upgrade.
        bool_map_ug = bool_map.upgrade(nside_map)

        self.assertEqual(len(bool_map_ug.valid_pixels), len(sparse_map.valid_pixels))
        testing.assert_array_equal(bool_map_ug.valid_pixels, sparse_map.valid_pixels)

    def test_moc_write_holes(self):
        """
        Test that small holes in large filled regions are preserved.
        """
        nside_coverage = 32
        nside_map = 16384
        nfine_per_cov = (nside_map//nside_coverage)**2

        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        # Fill two coverage pixels (stored out of order), and put a single
        # hole in the second.
        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, bool, bit_packed=True)
        sparse_map[6*nfine_per_cov: 7*nfine_per_cov] = True
        sparse_map[5*nfine_per_cov: 6*nfine_per_cov] = True
        sparse_map[6*nfine_per_cov + 1000] = False

        fname = os.path.join(self.test_dir, 'healsparse_moc.fits')

        sparse_map.write_moc(fname)

        # Expand the multi-order pixels.
        uniq = fits.getdata(fname, ext=1)['UNIQ'].astype(np.int64)
        pixels = []
        for value in uniq:
            order = (int(value).bit_length() - 3)//2
            nsub = (nside_map//2**order)**2
            pixel = value - 4*4**order
            pixels.append(np.arange(pixel*nsub, (pixel + 1)*nsub))
        pixels = np.sort(np.concatenate(pixels))

        testing.assert_array_equal(pixels, np.sort(sparse_map.valid_pixels))
        # The full coverage pixel should be a single entry.
        self.assertIn(4*nside_coverage**2 + 5, uniq)
        self.assertNotIn(4*nside_coverage**2 + 6, uniq)

    def test_moc_write_chunks(self):
        """
        Test the multi-order pixels for different map types and chunk sizes.
        """
        nside_coverage = 4
        nside_map = 64
        npix = hpg.nside_to_npixel(nside_map)
        order_map = 6

        rng = np.random.default_rng(12345)

        # Use a mix of large regions (set out of order), and small holes.
        valid = np.zeros(npix, dtype=np.bool_)
        ranges = [(30_000, 35_000), (100, 3000), (256*50, 256*52), (npix - 700, npix)]
        for start, stop in ranges:
            valid[start: stop] = True
        holes = rng.choice(npix, size=100, replace=False)
        valid[holes] = False

        # Compute the expected pixels, from lowest to highest resolution.
        expected = []
        used = np.zeros(npix, dtype=np.bool_)
        for order in range(2, order_map + 1):
            nsub = 4**(order_map - order)
            full = np.all((valid & ~used).reshape((-1, nsub)), axis=1)
            expected.append(4*4**order + np.flatnonzero(full))
            used |= np.repeat(full, nsub)
        expected = np.concatenate(expected)

        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')
        fname = os.path.join(self.test_dir, 'healsparse_moc.fits')

        for name, kwargs in {
            'float32': {'dtype': np.float32},
            'bool': {'dtype': np.bool_},
            'bit_packed': {'dtype': np.bool_, 'bit_packed': True},
            'wide_mask': {'dtype': healsparse.WIDE_MASK, 'wide_mask_maxbits': 20},
            'recarray': {'dtype': [('a', 'f4'), ('b', 'i4')], 'primary': 'a'},
        }.items():
            sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, **kwargs)
            for start, stop in ranges:
                if name == 'wide_mask':
                    sparse_map.set_bits_pix(np.arange(start, stop), [15])
                else:
                    sparse_map[start: stop] = np.ones(stop - start, dtype=sparse_map.dtype)
            sparse_map[holes] = None
            map_values = sparse_map[np.arange(npix)]

            # These are smaller than, equal to, and multiples of a coverage pixel.
            for chunk_size in [1, 256, 3*256, 2**22]:
                with self.subTest(name=name, chunk_size=chunk_size), \
                     mock.patch.object(healsparse.io_map_fits, 'MOC_CHUNK_SIZE', chunk_size):
                    sparse_map.write_moc(fname, clobber=True)

                    uniq = fits.getdata(fname, ext=1)['UNIQ']
                    testing.assert_array_equal(uniq, expected)
                    self.assertEqual(fits.getheader(fname, ext=1)['MOCORDER'], order_map)

                    # Make sure the map is unchanged.
                    testing.assert_array_equal(sparse_map[np.arange(npix)], map_values)

    def test_moc_writeread_empty(self):
        """
        Test writing and reading a MOC file for an empty map.
        """
        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        # Also check a map with coverage but no valid pixels.
        for i, cov_pixels in enumerate([None, [10]]):
            sparse_map = healsparse.HealSparseMap.make_empty(32, 256, bool, cov_pixels=cov_pixels)

            fname = os.path.join(self.test_dir, f'healsparse_moc_{i}.fits')
            sparse_map.write_moc(fname)

            bool_map = healsparse.HealSparseMap.read(fname, nside_coverage=32)
            self.assertEqual(bool_map.nside_sparse, 256)
            self.assertEqual(bool_map.nside_coverage, 32)
            self.assertEqual(bool_map.n_valid, 0)

    def test_moc_write_hsp_read_mocpy(self):
        """
        Test write healsparse MOC and read with mocpy.
        """
        mocpy = pytest.importorskip("mocpy", minversion="0.21.0")

        nside_coverage = 32
        nside_map = 2048

        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, bool)
        sparse_map[30000: 70000] = True
        sparse_map[80000: 90000] = True

        fname = os.path.join(self.test_dir, 'healsparse_moc.fits')

        sparse_map.write_moc(fname)

        # We use the old deprecated interface because the new one can't read
        # standard FITS files.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            moc = mocpy.MOC.from_fits(fname)

        # There is no mocpy pixel lookup, we must go through ra/dec for some reason.
        ra, dec = hpg.pixel_to_angle(nside_map, np.arange(hpg.nside_to_npixel(nside_map)))
        arr = moc.contains_lonlat(ra*u.degree, dec*u.degree)

        testing.assert_array_equal(arr.nonzero()[0], sparse_map.valid_pixels)

    def test_moc_write_mocpy_read_hsp(self):
        """
        Test write mocpy MOC and read with healsparse.
        """
        mocpy = pytest.importorskip("mocpy", minversion="0.21.0")

        nside_coverage = 32
        nside_map = 2048

        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        sparse_map = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, bool)
        sparse_map[30000: 70000] = True
        sparse_map[80000: 90000] = True

        fname = os.path.join(self.test_dir, 'mocpy_moc.fits')

        # There is no mocpy pixel setting, we must go through ra/dec for some reason.
        ra, dec = sparse_map.valid_pixels_pos()
        skycoords = SkyCoord(ra*u.degree, dec*u.degree)
        moc = mocpy.MOC.from_skycoords(skycoords, int(np.round(np.log2(nside_map))))

        # Use v1_compatible to force NUNIQ ordering.
        moc.save(fname, format="fits", v1_compatible=True)

        bool_map = healsparse.HealSparseMap.read(fname, nside_coverage=nside_coverage)

        # The MOC doesn't store the "native" resolution, so we need to upgrade.
        bool_map_ug = bool_map.upgrade(nside_map)

        self.assertEqual(len(bool_map_ug.valid_pixels), len(sparse_map.valid_pixels))
        testing.assert_array_equal(bool_map_ug.valid_pixels, sparse_map.valid_pixels)

    def setUp(self):
        self.test_dir = None

    def tearDown(self):
        if self.test_dir is not None:
            if os.path.exists(self.test_dir):
                shutil.rmtree(self.test_dir, True)


if __name__ == '__main__':
    unittest.main()
