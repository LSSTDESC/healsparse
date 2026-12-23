import numpy as np
import hpgeom as hpg
import os
import warnings

from .healSparseMap import HealSparseMap
from .healSparseCoverage import HealSparseCoverage
from .fits_shim import HealSparseFits, use_rustfits
from .packedBoolArray import _PackedBoolArray
from .utils import _compute_bitshift, _n_valid_per_pix, _wide_mask_any

# Number of pixels in each batch of coverage pixels to read and write.
CAT_CHUNK_SIZE = 2**20
# Number of pixels to copy at a time.
CAT_COPY_SIZE = 2**18


def cat_healsparse_files(file_list, outfile, check_overlap=False, clobber=False,
                         in_memory=False, nside_coverage_out=None, or_overlap=False):
    """
    Concatenate healsparse files together in a memory-efficient way.

    Parameters
    ----------
    file_list : `list` of `str`
        List of filenames to concatenate
    outfile : `str`
        Output filename
    check_overlap : `bool`, optional
        Check that each file has a unique sparse map.  This may be slower.
    clobber : `bool`, optional
        Clobber existing outfile
    in_memory : `bool`, optional
        Do operations in-memory (required unless rustfits is available).
    nside_coverage_out : `int`, optional
        Output map with specific nside_coverage.  Default is nside_coverage
        of first map in file_list.
    or_overlap: `bool`, optional
        If True compute the `or` overlap of integer maps (including boolean
        and wide mask maps) when concatenating.

    """
    if os.path.isfile(outfile) and not clobber:
        raise RuntimeError("File %s already exists and clobber is False" % (outfile))

    if or_overlap and not check_overlap:
        check_overlap = True
        warnings.warn("or_overlap is True and check_overlap is False; will check overlap.")

    if not in_memory and not use_rustfits:
        raise RuntimeError("Spooling to disk (in_memory=False) requires rustfits.")

    # Get the combined coverage map and mapping from file to coverage pixels.
    cov_map, nside_coverages, cov_index_maps, cov_mask_summary, cov_bit_shifts = _combine_coverage_maps(
        file_list,
        nside_coverage_out,
    )
    cov_pixels, = np.nonzero(cov_map.coverage_mask)
    if nside_coverage_out is None:
        nside_coverage_out = cov_map.nside_coverage

    # Read in a pixel from the first map.
    map_temp = HealSparseMap.read(file_list[0], pixels=np.where(cov_index_maps[0] > 0)[0][0: 1])

    # Maybe this will work!
    # if map_temp.is_rec_array and not in_memory:
    #     raise RuntimeError("Spooling to disk (in_memory=False) is not supported with a recarray map.")

    if in_memory:
        # Create the empty map to fill.
        sparse_map = HealSparseMap.make_empty_like(
            map_temp,
            nside_coverage=cov_map.nside_coverage,
            cov_pixels=cov_pixels,
        )
    else:
        # Make an empty map.
        outfile_temp = outfile + ".incomplete"

        sparse_map_stub = HealSparseMap.make_empty_like(
            map_temp,
            nside_coverage=cov_map.nside_coverage,
        )

        # Hack the coverage map (do not try this at home).
        sparse_map_stub._cov_map = cov_map

        # Write out the stub (which includes the overflow data).
        sparse_map_stub.write(outfile_temp, clobber=True)

        # Open up a streaming fits object to append to.
        fits_stream = HealSparseFits(outfile_temp, mode="rw")

    # Work on a batch of output coverage pixels at a time, so that each input
    # file is opened as few times as possible.
    n_per_batch = max(1, CAT_CHUNK_SIZE // cov_map.nfine_per_cov)
    for start in range(0, len(cov_pixels), n_per_batch):
        batch = cov_pixels[start: start + n_per_batch]

        if not in_memory:
            # We need a holder for the data to stream.
            sparse_map = HealSparseMap.make_empty_like(
                sparse_map_stub,
                cov_pixels=batch,
            )

        # Which input files overlap these coverage pixels?
        for index in np.flatnonzero(np.any(cov_mask_summary[:, batch], axis=1)):
            file_pixels = batch[cov_mask_summary[index, batch]]

            if nside_coverages[index] <= nside_coverage_out:
                # The output coverage is matched or finer, so each output pixel
                # is contained in one input pixel.
                in_pixels = np.unique(np.right_shift(file_pixels, cov_bit_shifts[index]))
            else:
                # Output coverage is coarser, which means we need to know
                # the full range of coverage pixels to read.
                in_pixels = (
                    np.left_shift(file_pixels, cov_bit_shifts[index])[:, np.newaxis] +
                    np.arange(2**cov_bit_shifts[index], dtype=np.int64)
                ).ravel()

            in_map = HealSparseMap.read(file_list[index], pixels=in_pixels)

            if not _merge_map(in_map, sparse_map, file_pixels, check_overlap, or_overlap):
                raise RuntimeError(f"Map {file_list[index]} has pixels that were already set.")

        if not in_memory:
            # Stream coverage pixel data to disk.
            if sparse_map.is_wide_mask_map:
                fits_stream.append_extension(
                    "SPARSE",
                    sparse_map._sparse_map[cov_map.nfine_per_cov:, :].ravel(),
                )
            elif sparse_map.is_bit_packed_map:
                fits_stream.append_extension(
                    "SPARSE",
                    sparse_map._sparse_map.data_array[cov_map.nfine_per_cov // 8:],
                )
            elif sparse_map.dtype == np.bool_:
                # Boolean maps are stored as int16 maps in fits files.
                fits_stream.append_extension(
                    "SPARSE",
                    sparse_map._sparse_map[cov_map.nfine_per_cov:].astype(np.int16),
                )
            else:
                fits_stream.append_extension("SPARSE", sparse_map._sparse_map[cov_map.nfine_per_cov:])

    if in_memory:
        sparse_map.write(outfile, clobber=clobber)
    else:
        # Close the output fits file.
        fits_stream.close()

        # Rename the file
        if clobber and os.path.isfile(outfile):
            os.unlink(outfile)

        os.rename(outfile_temp, outfile)


def _merge_map(in_map, out_map, cov_pixels, check_overlap, or_overlap):
    """
    Copy the valid pixels from one map into another.

    Parameters
    ----------
    in_map : `HealSparseMap`
        Map to copy from.
    out_map : `HealSparseMap`
        Map to copy to; this is modified in place.
    cov_pixels : `np.ndarray`
        Coverage pixels of out_map to copy.  These must be covered by both maps.
    check_overlap : `bool`
        Check if any of the pixels were already set?
    or_overlap : `bool`
        Compute the ``or`` of any pixels that were already set?

    Returns
    -------
    success : `bool`
        False if there are overlapping pixels which cannot be combined.
    """
    is_wide = out_map.is_wide_mask_map

    if (in_map.dtype != out_map.dtype or in_map.is_wide_mask_map != is_wide or
            (is_wide and in_map.wide_mask_width != out_map.wide_mask_width)):
        raise ValueError("Data-type mismatch between maps to concatenate.")

    in_cov_map = in_map._cov_map
    out_cov_map = out_map._cov_map

    # Split the sparse maps into rows which match the finer of the two coverage
    # maps; each row is contiguous in both maps.
    n_per_row = min(in_cov_map.nfine_per_cov, out_cov_map.nfine_per_cov)
    if in_cov_map.nside_coverage <= out_cov_map.nside_coverage:
        row_pixels = cov_pixels
    else:
        row_pixels = in_cov_map._block_to_cov_index

    def _get_rows(sparse_map):
        nfine_per_cov = sparse_map._cov_map.nfine_per_cov
        n_sub = nfine_per_cov // n_per_row
        pixels, sub_row = np.divmod(row_pixels, n_sub)
        rows = (sparse_map._cov_map[pixels] + pixels*nfine_per_cov) // n_per_row + sub_row

        if sparse_map.is_bit_packed_map:
            data = sparse_map._sparse_map.data_array.reshape((-1, n_per_row // 8))
        elif is_wide:
            data = sparse_map._sparse_map.reshape((-1, n_per_row, sparse_map.wide_mask_width))
        else:
            data = sparse_map._sparse_map.reshape((-1, n_per_row))
        return data, rows

    def _unpack(sparse_map, values):
        if not sparse_map.is_bit_packed_map:
            return values
        return np.asarray(_PackedBoolArray(data_buffer=values.ravel())).reshape((-1, n_per_row))

    def _get_valid(sparse_map, values):
        if sparse_map.is_rec_array:
            return values[sparse_map.primary] != sparse_map.sentinel
        elif is_wide:
            valid = _wide_mask_any(values.reshape((-1, values.shape[-1])), sentinel=sparse_map.sentinel)
            return valid.reshape(values.shape[: -1])
        else:
            return values != sparse_map.sentinel

    in_data, in_rows = _get_rows(in_map)
    out_data, out_rows = _get_rows(out_map)

    both_packed = in_map.is_bit_packed_map and out_map.is_bit_packed_map

    n_rows = max(1, CAT_COPY_SIZE // n_per_row)
    for start in range(0, len(row_pixels), n_rows):
        if n_rows == 1:
            # Use slices to work on long rows in place.
            in_select = slice(in_rows[start], in_rows[start] + 1)
            out_select = slice(out_rows[start], out_rows[start] + 1)
        else:
            in_select = in_rows[start: start + n_rows]
            out_select = out_rows[start: start + n_rows]

        in_values = in_data[in_select]
        out_values = out_data[out_select]

        if both_packed:
            # All valid pixels are True, so we do not need to unpack the bits.
            if check_overlap and not or_overlap and np.any(in_values & out_values):
                return False
            out_data[out_select] = in_values | out_values
            continue

        in_values = _unpack(in_map, in_values)
        out_values = _unpack(out_map, out_values)

        to_copy = _get_valid(in_map, in_values)
        if check_overlap:
            overlap = to_copy & _get_valid(out_map, out_values)
            if np.any(overlap):
                if not or_overlap or not out_map.is_integer_map:
                    return False
                # Pixels that were not already set must be copied, because the
                # sentinel may have bits set.
                np.bitwise_or(in_values, out_values, out=out_values,
                              where=overlap[..., np.newaxis] if is_wide else overlap)
                to_copy &= ~overlap

        np.copyto(out_values, in_values, where=to_copy[..., np.newaxis] if is_wide else to_copy)

        if out_map.is_bit_packed_map:
            out_values = np.packbits(out_values, axis=-1, bitorder="little")
        out_data[out_select] = out_values

    return True


def _combine_coverage_maps(file_list, nside_coverage_out):
    """Combine coverage maps.

    Parameters
    ----------
    file_list : `list` [`str`]
    nside_coverage_out : `int`

    Returns
    -------
    cov_map : `healsparse.HealSparseCoverage`
        The combined coverage map.
    nside_coverage_maps : `list` [`int`]
        List of input coverage map nsides.
    cov_index_maps : `list` [`np.ndarray`]
        List of input boolean coverage masks.
    cov_mask_summary : `np.ndarray`
        Summary of input coverage masks, converted to output nside_coverage.
    bit_shift_covs : `list` [`int`]
        List of bit-shift values to convert to output coverage nside.
    """
    cov_mask_summary = None
    nside_sparse = None
    nside_coverage_maps = []
    bit_shift_covs = []
    cov_index_maps = []
    cov_map_nfine_per_covs = []

    for i, f in enumerate(file_list):
        cov_map = HealSparseCoverage.read(f)

        cov_index_map = cov_map[:] + np.arange(
            hpg.nside_to_npixel(cov_map.nside_coverage),
            dtype=np.int64,
        )*cov_map.nfine_per_cov
        cov_index_maps.append(cov_index_map)
        cov_map_nfine_per_covs.append(cov_map.nfine_per_cov)

        if cov_mask_summary is None:
            if nside_coverage_out is None:
                nside_coverage_out = cov_map.nside_coverage

            cov_mask_summary = np.zeros(
                (len(file_list), hpg.nside_to_npixel(nside_coverage_out)),
                dtype=np.bool_,
            )
            nside_sparse = cov_map.nside_sparse
        else:
            if cov_map.nside_sparse != nside_sparse:
                # This requirement cannot be relaxed
                raise RuntimeError("Map %s has a different nside_sparse (%d)" %
                                   (f, cov_map.nside_sparse))

        if cov_map.nside_coverage == nside_coverage_out:
            # Straight copy
            cov_mask_summary[i, :] = cov_map.coverage_mask
            bit_shift_cov = 0
        elif cov_map.nside_coverage < nside_coverage_out:
            # cov_map.nside_coverage < nside_coverage_out
            # Output coverage is finer
            bit_shift_cov = _compute_bitshift(cov_map.nside_coverage, nside_coverage_out)

            # We need to know the full map coverage to know which of the fine pixel
            # are actually covered.  So this necessitates reading in the map here
            # (in batches), even though we will read it again later.
            cov_mask_pixels, = np.where(cov_map.coverage_mask)
            n_per_batch = max(1, CAT_CHUNK_SIZE // cov_map.nfine_per_cov)
            n_sub = 2**bit_shift_cov
            for start in range(0, len(cov_mask_pixels), n_per_batch):
                m = HealSparseMap.read(f, pixels=cov_mask_pixels[start: start + n_per_batch])
                m_cov_pixels, _, n_valid = _n_valid_per_pix(m, nside_coverage_out, True)
                # Skip the overflow coverage pixel.
                row, sub_pixel = np.nonzero(n_valid.reshape((-1, n_sub))[1:, :])
                cov_mask_summary[i, m_cov_pixels[row]*n_sub + sub_pixel] = True
        else:
            # cov_map.nside_coverage > nside_coverage_out
            # Output coverage is coarser

            bit_shift_cov = _compute_bitshift(nside_coverage_out, cov_map.nside_coverage)
            cov_mask_pixels, = np.where(cov_map.coverage_mask)
            cov_mask_pixels_new = np.unique(np.right_shift(cov_mask_pixels, bit_shift_cov))
            cov_mask_summary[i, cov_mask_pixels_new] = True

        nside_coverage_maps.append(cov_map.nside_coverage)
        bit_shift_covs.append(bit_shift_cov)

    # Combine for an overall coverage map
    # Sum across axis=0 to know which coverage pixels are there
    cov_pix, = np.where(cov_mask_summary.sum(axis=0) > 0)

    # The cov_map will only work after the full map has been written out
    cov_map = HealSparseCoverage.make_from_pixels(nside_coverage_out, nside_sparse, cov_pix)

    return cov_map, nside_coverage_maps, cov_index_maps, cov_mask_summary, bit_shift_covs
