import sys
import unittest
from unittest import mock
import numpy.testing as testing
import numpy as np
import hpgeom as hpg
import tempfile
import shutil
import os
import healsparse
from healsparse import cat_healsparse_files

# The function has the same name as the module.
cat_module = sys.modules['healsparse.cat_healsparse_files']


class CatFilesTestCase(unittest.TestCase):
    def test_cat_maps(self):
        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        # Make 3 maps of the same type.  These will have different nside_coverage
        # to exercise the up-scale and down-scaling.  The output nside_coverage
        # will be in the middle

        nside_coverage1 = 32
        nside_coverage2 = 64
        nside_coverage3 = 128

        nside_sparse = 1024

        nside_coverage_out = 64

        for t in ['array', 'recarray', 'widemask', 'bitpacked']:
            primary = None
            wide_mask_maxbits = None
            bit_packed = False
            sentinel = hpg.UNSEEN
            if t == 'array':
                dtype = np.float64
                data = np.asarray([100.0], dtype=dtype)
            elif t == 'recarray':
                dtype = [('a', 'f4'),
                         ('b', 'i4')]
                primary = 'a'
                data = np.zeros(1, dtype=dtype)
                data['a'] = 100.0
                data['b'] = 100
            elif t == 'widemask':
                dtype = healsparse.WIDE_MASK
                wide_mask_maxbits = 24
                sentinel = 0
                data = None
            else:
                dtype = np.bool_
                bit_packed = True
                sentinel = False
                data = True

            map1 = healsparse.HealSparseMap.make_empty(
                nside_coverage1,
                nside_sparse,
                dtype,
                primary=primary,
                sentinel=sentinel,
                wide_mask_maxbits=wide_mask_maxbits,
                bit_packed=bit_packed,
            )
            if t == 'widemask':
                map1.set_bits_pix(np.arange(10000, 15000), [1, 12])
            else:
                map1[10000: 15000] = data

            map2 = healsparse.HealSparseMap.make_empty(
                nside_coverage2,
                nside_sparse,
                dtype,
                primary=primary,
                sentinel=sentinel,
                wide_mask_maxbits=wide_mask_maxbits,
                bit_packed=bit_packed,
            )
            if t == 'widemask':
                map2.set_bits_pix(np.arange(15001, 20000), [1, 12])
            else:
                map2[15001: 20000] = data

            map3 = healsparse.HealSparseMap.make_empty(
                nside_coverage3,
                nside_sparse,
                dtype,
                primary=primary,
                sentinel=sentinel,
                wide_mask_maxbits=wide_mask_maxbits,
                bit_packed=bit_packed,
            )
            if t == 'widemask':
                map3.set_bits_pix(np.arange(20001, 25000), [1, 12])
            else:
                map3[20001: 25000] = data

            # Make a combined map for comparison

            # This should have the same nside_coverage as map2
            combined_map = healsparse.HealSparseMap.make_empty_like(map1,
                                                                    nside_coverage=nside_coverage_out)
            combined_map[map1.valid_pixels] = map1[map1.valid_pixels]
            combined_map[map2.valid_pixels] = map2[map2.valid_pixels]
            combined_map[map3.valid_pixels] = map3[map3.valid_pixels]

            filename1 = os.path.join(self.test_dir, 'test_%s_1.hs' % (t))
            filename2 = os.path.join(self.test_dir, 'test_%s_2.hs' % (t))
            filename3 = os.path.join(self.test_dir, 'test_%s_3.hs' % (t))
            map1.write(filename1)
            map2.write(filename2)
            map3.write(filename3)

            file_list = [filename1, filename2, filename3]

            for in_mem in [True, False]:
                outfile = os.path.join(self.test_dir, 'test_%s_combined_%d.hs' %
                                       (t, int(in_mem)))

                if (not healsparse.fits_shim.use_rustfits and not in_mem):
                    # Require rustfits for streaming.
                    self.assertRaises(RuntimeError, cat_healsparse_files,
                                      file_list, outfile, in_memory=in_mem,
                                      nside_coverage_out=nside_coverage_out)
                else:
                    cat_healsparse_files(file_list, outfile, in_memory=in_mem,
                                         nside_coverage_out=nside_coverage_out)

                    map_test = healsparse.HealSparseMap.read(outfile)

                    testing.assert_array_equal(map_test.valid_pixels, combined_map.valid_pixels)
                    if t == 'recarray':
                        for col in map_test.dtype.names:
                            testing.assert_array_almost_equal(map_test[:][col],
                                                              combined_map[:][col])
                    else:
                        testing.assert_array_almost_equal(map_test[:], combined_map[:])

    def test_cat_maps_overlap(self):
        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        # Make 3 maps of the same type.  These will have different nside_coverage
        # to exercise the up-scale and down-scaling.  The output nside_coverage
        # will be in the middle, now we test explicitly for overlap and should
        # raise an error unless the maps are integer

        nside_coverage1 = 32
        nside_coverage2 = 64
        nside_coverage3 = 128

        nside_sparse = 1024

        nside_coverage_out = 64

        for t in ['array', 'bitpacked']:
            primary = None
            wide_mask_maxbits = None
            bit_packed = False
            sentinel = hpg.UNSEEN
            if t == 'array':
                dtype = np.int32
                sentinel = -9999
                data = np.asarray([100.0], dtype=dtype)
            elif t == 'recarray':
                # Not supported.
                dtype = [('a', 'f4'),
                         ('b', 'i4')]
                primary = 'a'
                data = np.zeros(1, dtype=dtype)
                data['a'] = 100.0
                data['b'] = 100
            elif t == 'widemask':
                # Not supported.
                dtype = healsparse.WIDE_MASK
                wide_mask_maxbits = 24
                sentinel = 0
            else:
                dtype = np.bool_
                bit_packed = True
                sentinel = False
                data = True

            map1 = healsparse.HealSparseMap.make_empty(
                nside_coverage1,
                nside_sparse,
                dtype,
                primary=primary,
                sentinel=sentinel,
                wide_mask_maxbits=wide_mask_maxbits,
                bit_packed=bit_packed,
            )
            if t == 'widemask':
                map1.set_bits_pix(np.arange(10000, 15000), [1, 12])
            else:
                map1[10000: 15000] = data

            map2 = healsparse.HealSparseMap.make_empty(
                nside_coverage2,
                nside_sparse,
                dtype,
                primary=primary,
                sentinel=sentinel,
                wide_mask_maxbits=wide_mask_maxbits,
                bit_packed=bit_packed
            )
            if t == 'widemask':
                map2.set_bits_pix(np.arange(14500, 20000), [1, 12])
            else:
                map2[14500: 20000] = data

            map3 = healsparse.HealSparseMap.make_empty(
                nside_coverage3,
                nside_sparse,
                dtype,
                primary=primary,
                sentinel=sentinel,
                wide_mask_maxbits=wide_mask_maxbits,
                bit_packed=bit_packed,
            )
            if t == 'widemask':
                map3.set_bits_pix(np.arange(19500, 25000), [1, 12])
            else:
                map3[19500: 25000] = data

            # Make a combined map for comparison

            # This should have the same nside_coverage as map2
            combined_map = healsparse.HealSparseMap.make_empty_like(map1,
                                                                    nside_coverage=nside_coverage_out,
                                                                    sentinel=sentinel)
            if combined_map.is_integer_map:
                combined_map[map1.valid_pixels] = map1[map1.valid_pixels]
                overlap = np.isin(map2.valid_pixels, combined_map.valid_pixels)
                combined_map[map2.valid_pixels[overlap]] = map2[map2.valid_pixels[overlap]] | \
                    combined_map[map2.valid_pixels[overlap]]
                combined_map[map2.valid_pixels[~overlap]] = map2[map2.valid_pixels[~overlap]]
                overlap = np.isin(map3.valid_pixels, combined_map.valid_pixels)
                combined_map[map3.valid_pixels[overlap]] = map3[map3.valid_pixels[overlap]] | \
                    combined_map[map3.valid_pixels[overlap]]
                combined_map[map3.valid_pixels[~overlap]] = map3[map3.valid_pixels[~overlap]]

            filename1 = os.path.join(self.test_dir, 'test_%s_1.hs' % (t))
            filename2 = os.path.join(self.test_dir, 'test_%s_2.hs' % (t))
            filename3 = os.path.join(self.test_dir, 'test_%s_3.hs' % (t))
            map1.write(filename1)
            map2.write(filename2)
            map3.write(filename3)

            file_list = [filename1, filename2, filename3]

            for in_mem in [True, False]:
                outfile = os.path.join(self.test_dir, 'test_%s_combined_%d.hs' %
                                       (t, int(in_mem)))

                if (not healsparse.fits_shim.use_rustfits and not in_mem):
                    # Require rustfits for streaming.
                    self.assertRaises(RuntimeError, cat_healsparse_files,
                                      file_list, outfile, in_memory=in_mem,
                                      nside_coverage_out=nside_coverage_out,
                                      check_overlap=True, or_overlap=True)
                else:
                    if not combined_map.is_integer_map:
                        self.assertRaises(RuntimeError, cat_healsparse_files,
                                          file_list, outfile, in_memory=in_mem,
                                          nside_coverage_out=nside_coverage_out,
                                          check_overlap=True, or_overlap=True)
                    else:
                        cat_healsparse_files(file_list,
                                             outfile, in_memory=in_mem,
                                             nside_coverage_out=nside_coverage_out,
                                             check_overlap=True, or_overlap=True)
                        map_test = healsparse.HealSparseMap.read(outfile)
                        testing.assert_array_equal(map_test.valid_pixels, combined_map.valid_pixels)
                        testing.assert_array_almost_equal(map_test[map_test.valid_pixels],
                                                          combined_map[combined_map.valid_pixels])

    def test_cat_maps_batches(self):
        """
        Test all map types with different batch sizes, with and without overlap.
        """
        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        nside_sparse = 128
        npix = hpg.nside_to_npixel(nside_sparse)
        all_pixels = np.arange(npix)
        rec_dtype = [('a', 'f4'), ('b', 'i4')]

        rng = np.random.default_rng(12345)
        # These have different coverage nsides, both finer and coarser than
        # the output; and the third overlaps with both of the others.
        nside_coverages = [8, 32, 16]
        pixels = [
            rng.choice(np.append(np.arange(start, start + 3000), np.arange(start2, start2 + 2000)),
                       size=2000, replace=False)
            for start, start2 in [(0, 100_000), (3000, 110_000), (2000, 150_000)]
        ]

        for mode in ['float32', 'int32', 'bool', 'bit_packed', 'recarray', 'wide_mask']:
            full_maps = []
            file_list = []
            for i, (nside_coverage, pix) in enumerate(zip(nside_coverages, pixels)):
                values = rng.integers(1, 128, size=pix.size)
                kwargs = {}
                if mode == 'recarray':
                    dtype = rec_dtype
                    kwargs['primary'] = 'a'
                    map_values = np.zeros(pix.size, dtype=rec_dtype)
                    map_values['a'] = values
                    map_values['b'] = values
                elif mode == 'wide_mask':
                    dtype = healsparse.WIDE_MASK
                    kwargs['wide_mask_maxbits'] = 16
                    map_values = np.stack([values, values[::-1]], axis=1).astype(np.uint8)
                    values = map_values[:, 0] + 256*map_values[:, 1].astype(np.int64)
                elif mode in ['bool', 'bit_packed']:
                    dtype = np.bool_
                    kwargs['bit_packed'] = (mode == 'bit_packed')
                    values[:] = 1
                    map_values = True
                else:
                    dtype = np.dtype(mode).type
                    if mode == 'int32':
                        # The files do not need to have the same sentinel.
                        kwargs['sentinel'] = [-1, 0, 1000][i]
                    map_values = values.astype(dtype)

                m = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, dtype, **kwargs)
                m[pix] = map_values
                file_list.append(os.path.join(self.test_dir, f'test_{mode}_{i}.hs'))
                m.write(file_list[-1])

                full_map = np.zeros(npix, dtype=np.int64)
                full_map[pix] = values
                full_maps.append(full_map)

            # When there is overlap, the last file takes precedence.
            combined = full_maps[0] + full_maps[1]
            combined_last = np.where(full_maps[2] > 0, full_maps[2], combined)
            combined_or = combined | full_maps[2]

            outfile = os.path.join(self.test_dir, f'test_{mode}_out.hs')

            def _check(expected, files, **kwargs):
                cat_healsparse_files(files, outfile, clobber=True, nside_coverage_out=16, **kwargs)
                m = healsparse.HealSparseMap.read(outfile)
                testing.assert_array_equal(np.sort(m.valid_pixels), np.flatnonzero(expected))
                out_values = m[all_pixels]
                valid = (expected > 0)
                if mode == 'recarray':
                    testing.assert_array_equal(out_values['a'][valid], expected[valid])
                    testing.assert_array_equal(out_values['b'][valid], expected[valid])
                elif mode == 'wide_mask':
                    testing.assert_array_equal(out_values[:, 0] + 256*out_values[:, 1].astype(np.int64),
                                               expected)
                else:
                    testing.assert_array_equal(out_values[valid], expected[valid])

            for in_memory in [True, False]:
                if not in_memory and not healsparse.fits_shim.use_rustfits:
                    # Require rustfits for streaming.
                    continue

                # Use a single batch; a few coverage pixels per batch; and one at a time.
                for chunk_size, copy_size in [(2**20, 2**18), (300, 50), (1, 1)]:
                    with self.subTest(mode=mode, in_memory=in_memory, chunk_size=chunk_size), \
                         mock.patch.object(cat_module, 'CAT_CHUNK_SIZE', chunk_size), \
                         mock.patch.object(cat_module, 'CAT_COPY_SIZE', copy_size):
                        _check(combined, file_list[: 2], in_memory=in_memory, check_overlap=True)
                        _check(combined_last, file_list, in_memory=in_memory)
                        self.assertRaises(RuntimeError, cat_healsparse_files, file_list, outfile,
                                          clobber=True, in_memory=in_memory, check_overlap=True)
                        if mode in ['float32', 'recarray']:
                            self.assertRaises(RuntimeError, cat_healsparse_files, file_list, outfile,
                                              clobber=True, in_memory=in_memory, check_overlap=True,
                                              or_overlap=True)
                        else:
                            _check(combined_or, file_list, in_memory=in_memory, check_overlap=True,
                                   or_overlap=True)

    def test_cat_maps_mismatched(self):
        """
        Test that maps which cannot be combined raise.
        """
        self.test_dir = tempfile.mkdtemp(dir='./', prefix='TestHealSparse-')

        filenames = {}
        for name, nside_sparse, dtype in [('float32', 128, np.float32), ('float64', 128, np.float64),
                                          ('nside', 256, np.float32)]:
            m = healsparse.HealSparseMap.make_empty(32, nside_sparse, dtype)
            m[np.arange(10)] = np.ones(10, dtype=dtype)
            filenames[name] = os.path.join(self.test_dir, f'test_{name}.hs')
            m.write(filenames[name])

        outfile = os.path.join(self.test_dir, 'test_out.hs')
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            cat_healsparse_files([filenames['float32'], filenames['float64']], outfile, in_memory=True)
        with self.assertRaisesRegex(RuntimeError, 'different nside_sparse'):
            cat_healsparse_files([filenames['float32'], filenames['nside']], outfile, in_memory=True)

    def setUp(self):
        self.test_dir = None

    def tearDown(self):
        if self.test_dir is not None:
            if os.path.exists(self.test_dir):
                shutil.rmtree(self.test_dir, True)


if __name__ == '__main__':
    unittest.main()
