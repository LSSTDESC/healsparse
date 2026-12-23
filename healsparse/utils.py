import numpy as np
import hpgeom as hpg
import warnings
import numbers

WIDE_NBIT = 8
WIDE_MASK = np.uint8
# Minimum number of pixels for which to update pixel ranges directly instead of
# expanding them into pixels; this is much faster for bit-packed maps.
PIXEL_RANGE_THRESHOLD = 100_000
PIXEL_RANGE_THRESHOLD_BIT_PACKED = 3_000
# Maximum number of wide mask columns to check one at a time; above this
# it is faster to check them all together.
WIDE_MASK_COLUMN_THRESHOLD = 8
# Number of pixels to check for duplicates at a time.
DUPLICATES_CHUNK_SIZE = 2**20
# Maximum size of each group (in bytes) for which sorting is faster than
# np.nanmedian.
MEDIAN_SORT_THRESHOLD = 4096


def reduce_array(x, reduction='mean', axis=2, weights=None):
    """
    Auxiliary method to perform one of the following operations:
    nanmean, nanmax, nanmedian, nanmin, nanstd, and, or, wmean.

    Args:
    ----
    x: `ndarray`
        input array in which to perform the operation
    reduction: `str`
        reduction method. Valid options: mean, median, std, sum, prod,
        max, min, and, or, wmean
        (default: mean).
    axis: `int`
        axis in which to perform the operation (default: 2)
    weights: `ndarray`
        weights to compute the weighted mean.

    Returns:
    --------
    out: `ndarray`.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=RuntimeWarning)
        if reduction == 'mean':
            ret = np.nanmean(x, axis=axis).ravel()
        elif reduction == 'median':
            ret = _nanmedian(x, axis).ravel()
        elif reduction == 'std':
            ret = np.nanstd(x, axis=axis).ravel()
        elif reduction == 'max':
            ret = np.nanmax(x, axis=axis).ravel()
        elif reduction == 'min':
            ret = np.nanmin(x, axis=axis).ravel()
        elif reduction == 'sum':
            ret = np.nansum(x, axis=axis).ravel()
        elif reduction == 'prod':
            ret = np.nanprod(x, axis=axis).ravel()
        elif reduction == 'and':
            # ravel does not yield the same format as wide_mask
            ret = np.bitwise_and.reduce(x, axis=axis).ravel()
        elif reduction == 'or':
            ret = np.bitwise_or.reduce(x, axis=axis).ravel()
        elif reduction == 'wmean':
            if weights is None:
                ret = np.nanmean(x, axis=axis).ravel()
            else:
                if weights.shape != x.shape:
                    raise ValueError('Weights should have the same shape as x')
                else:
                    ret = (np.nansum(x*weights, axis=axis) /
                           np.nansum(weights, axis=axis)).ravel()
        else:
            raise ValueError('Reduction method %s not recognized.' % reduction)

        if reduction in ('sum', 'prod'):
            # The nansum/nanprod of all nans is 0/1, but no valid values
            # should yield nan, to match the other reductions.
            ret[np.all(np.isnan(x), axis=axis).ravel()] = np.nan

    return ret


def _nanmedian(x, axis):
    """
    Compute the median along an axis, ignoring nans.

    This is equivalent to np.nanmedian, but is much faster when there are
    many short groups of values.  Long groups use np.nanmedian directly.

    Parameters
    ----------
    x : `np.ndarray`
        Input array.
    axis : `int`
        Axis to compute the median over.

    Returns
    -------
    median : `np.ndarray`
        Median values; nan if there are no valid values.
    """
    if not np.issubdtype(x.dtype, np.inexact):
        x = x.astype(np.float64)

    if x.shape[axis]*x.itemsize > MEDIAN_SORT_THRESHOLD:
        return np.nanmedian(x, axis=axis)

    # Sorting puts any nans at the end of each row.
    x_sorted = np.sort(np.moveaxis(x, axis, -1), axis=-1)
    n = x_sorted.shape[-1]

    low = x_sorted[..., (n - 1) // 2]
    high = x_sorted[..., n // 2]
    # The two middle values are the same if there are an odd number.
    median = np.where(low == high, low, (low + high) / 2)

    # The middle has to be recomputed for any rows that contain nans.
    has_nan = np.isnan(x_sorted[..., -1])
    if np.any(has_nan):
        rows = x_sorted[has_nan]
        n_valid = n - np.count_nonzero(np.isnan(rows), axis=-1)
        # Rows with no valid values will use the first value, which is nan.
        low = np.take_along_axis(rows, np.maximum(n_valid - 1, 0)[:, np.newaxis] // 2, axis=-1)[:, 0]
        high = np.take_along_axis(rows, n_valid[:, np.newaxis] // 2, axis=-1)[:, 0]
        median[has_nan] = np.where(low == high, low, (low + high) / 2)

    return median


def _reduce_bitwise(x, reduction, sentinel):
    """
    Perform an and/or reduction on an array of integer or boolean map values.

    Pixels that are not valid are treated as having no bits set, unless none
    of the pixels are valid, in which case the output is the sentinel.

    Parameters
    ----------
    x : `np.ndarray` (1, N, M)
        Input array to reduce along the final axis.
    reduction : `str`
        Reduction method, ``and`` or ``or``.
    sentinel : `int` or `bool`
        Sentinel value of the map.

    Returns
    -------
    out : `np.ndarray` (N, )
    """
    if isinstance(sentinel, (bool, np.bool_)) or sentinel == 0:
        # The sentinel already has no bits set.
        return reduce_array(x, reduction=reduction)

    invalid = (x == sentinel)
    out = reduce_array(np.where(invalid, x.dtype.type(0), x), reduction=reduction)
    out[np.all(invalid, axis=2).ravel()] = sentinel

    return out


def check_sentinel(type, sentinel):
    """
    Check if the sentinel value works for the given dtype.

    Parameters
    ----------
    type: `type`
    sentinel: `int`, `float`, or None

    Returns
    -------
    Default sentinel if input is None.

    Raises
    ------
    ValueError if sentinel is of wrong type
    """

    if issubclass(type, np.floating):
        # If we don't have a sentinel, use hpg.UNSEEN
        if sentinel is None:
            return type(hpg.UNSEEN)
        # If input is a float, we're okay.  Otherwise, Raise.
        if isinstance(sentinel, numbers.Real) and not is_integer_value(sentinel):
            return type(sentinel)
        else:
            raise ValueError("Sentinel not of floating type")
    elif issubclass(type, np.integer):
        # If we don't have a sentinel, MININT
        if sentinel is None:
            return type(np.iinfo(type).min)
        if is_integer_value(sentinel):
            if (sentinel < np.iinfo(type).min or
                    sentinel > np.iinfo(type).max):
                raise ValueError("Sentinel out of range of type")
            return type(sentinel)
        else:
            raise ValueError("Sentinel not of integer type")
    elif issubclass(type, np.bool_):
        # If we don't have a sentinel, False
        if sentinel is None:
            return False
        if not isinstance(sentinel, (bool, np.bool_)):
            raise ValueError("Sentinel not a boolean")
        return bool(sentinel)


def is_integer_value(value):
    """
    Check if a value is an integer type

    Parameters
    ----------
    value : 'Object`
       A value of any type

    Returns
    -------
    is_integer : `bool`
       `True` if is a numpy or python integer.  False otherwise.
    """
    if isinstance(value, numbers.Integral):
        return True
    else:
        return False


def _get_field_and_bitval(bit):
    """
    Get the associated field and shifted bit value for a wide mask

    Parameters
    ----------
    bit : `int`
        Bit position

    Returns
    -------
    field : `int`
        Field index for the shifted bit
    bitval : `healsparse.WIDE_MASK`
        Shifted bit value in its field
    """

    field = bit // WIDE_NBIT
    bitval = WIDE_MASK(np.left_shift(1, bit - field*WIDE_NBIT))

    return field, bitval


def _bitvals_to_packed_array(bits, maxbits):
    """
    Convert a list/tuple/array of bitvals to a packed array.

    Parameters
    ----------
    bits : iterable
        Array of bit positions.
    maxbits : `int`
        Maximum number of bits (to fill).

    Returns
    -------
    packed_array : `np.ndarray` (N, )
        Packed bit array, where N is maxbits//8.
    """
    if maxbits % 8 != 0:
        raise ValueError("maxbits must be a multiple of 8.")

    arr = np.zeros(maxbits, dtype=np.bool_)
    arr[bits] = True
    return np.packbits(arr, bitorder="little")


def _compute_bitshift(nside_coarse, nside_fine):
    """
    Compute the nest bit shift between a coarse and fine map.

    Parameters
    ----------
    nside_coarse : `int`
       nside of the coarse map
    nside_fine : `int`
       nside of the fine map

    Returns
    -------
    bit_shift : `int`
       Number of bits to shift to convert nest pixels
    """
    return 2*int(np.round(np.log2(nside_fine / nside_coarse)))


def has_duplicates(pixels):
    """Optimized check for duplicate pixels.

    Parameters
    ----------
    pixels : `np.ndarray`
        Integer array of pixels.

    Returns
    -------
    has_duplicates : `bool`
    """
    mn = pixels.min()
    mx = pixels.max()
    span = mx - mn + 1
    if span < len(pixels):
        # If the span is less than the pixel length
        # then we know there are duplicates.
        return True
    # The following is faster than np.unique()
    seen = np.zeros(span, dtype=np.bool_)
    # This is done in chunks to conserve memory.
    for start in range(0, len(pixels), DUPLICATES_CHUNK_SIZE):
        seen[pixels[start: start + DUPLICATES_CHUNK_SIZE] - mn] = True
    return np.count_nonzero(seen) < len(pixels)


def fast_unique(pixels):
    """Optimized unique for integer pixels.

    Parameters
    ----------
    pixels : `np.ndarray`
        Integer array of pixels.

    Returns
    -------
    unique_values : `np.ndarray`
    """
    if len(pixels) == 0:
        return pixels

    mn = pixels.min()
    mx = pixels.max()
    span = mx - mn + 1
    if span > len(pixels) * 20:
        # If this is a sparse array, np.unique is faster.
        return np.unique(pixels)
    seen = np.zeros(span, dtype=np.bool_)
    seen[pixels - mn] = True
    return np.flatnonzero(seen) + mn


def complement_pixel_ranges(pixel_ranges, lo, hi):
    """Take pixel_ranges and return the complement (inverse).

    Parameters
    ----------
    pixel_ranges : `np.ndarray` (N, 2)
        Sorted pixel ranges.
    lo : `int`
        Lower limit for complement of pixel ranges.
    hi : `int`
        Higher limit for complement of pixel ranges.

    Returns
    -------
    pixel_ranges_comp : `np.ndarray` (N, 2)
    """
    pixel_ranges = pixel_ranges[(pixel_ranges[:, 1] > lo) & (pixel_ranges[:, 0] < hi)]
    starts = np.concatenate([[lo], np.clip(pixel_ranges[:, 1], lo, hi)])
    ends = np.concatenate([np.clip(pixel_ranges[:, 0], lo, hi), [hi]])
    keep = ends > starts
    return np.stack([starts[keep], ends[keep]], axis=1)


def _wide_mask_any(values, sentinel=0, bit_value=None):
    """
    Check which pixels in an array of wide mask values have any bits set.

    This is equivalent to ``np.any(values != sentinel, axis=1)`` or
    ``np.any((values & bit_value) != 0, axis=1)``, but numpy reductions over
    a short final axis are slow, so this works column-by-column when there
    are only a few columns to check.

    Parameters
    ----------
    values : `np.ndarray` (N, wide_mask_width)
        Array of wide mask values.
    sentinel : `int`, optional
        Sentinel value.  Not used if bit_value is set.
    bit_value : `np.ndarray` (wide_mask_width, ), optional
        Packed array of bits to check.  If not set, compare to the sentinel.

    Returns
    -------
    any_set : `np.ndarray` (N, )
        Boolean array.
    """
    if bit_value is None:
        columns = range(values.shape[1])
    else:
        # Only some of the columns may contain bits to check.
        columns = np.flatnonzero(bit_value)

    if len(columns) > WIDE_MASK_COLUMN_THRESHOLD:
        if bit_value is None:
            return np.any(values != sentinel, axis=1)
        else:
            return np.any((values & bit_value) != 0, axis=1)

    any_set = np.zeros(values.shape[0], dtype=np.bool_)
    for i in columns:
        if bit_value is None:
            any_set |= (values[:, i] != sentinel)
        else:
            any_set |= ((values[:, i] & bit_value[i]) != 0)

    return any_set


def _n_valid_per_pix(hspmap, nside, return_overflow):
    """
    Compute the number of valid pixels per pixel at (coarser) nside.

    Parameters
    ----------
    hspmap : `HealSparseMap`
        HealSparseMap to compute.
    nside : `int`
        nside for output.
    return_overflow : `bool`
        Return the (initial) overflow pixel in n_valid_arr?

    Returns
    -------
    coverage_pixels_ordered : `np.ndarray`
        Ordered list of coverage pixels in memory.
    nfine_per_nside : `int`
        Number of fine (sparse) valid pixels per nside pixel.
    n_valid_arr : `np.ndarray`
        Array of valid pixels (linked to coverage_pixels_ordered).
    """
    # We need the ordered list of coverage blocks in memory.
    coverage_pixels_ordered = hspmap._cov_map._block_to_cov_index
    npop_pix = len(coverage_pixels_ordered)

    bit_shift = _compute_bitshift(nside, hspmap.nside_sparse)
    nfine_per_nside = 2**bit_shift
    nfrac_per_cov = hspmap._cov_map.nfine_per_cov//nfine_per_nside

    if hspmap._is_wide_mask:
        shape_new = ((npop_pix + 1)*nfrac_per_cov, nfine_per_nside)
        valid_mask = _wide_mask_any(hspmap._sparse_map, sentinel=hspmap._sentinel)
        n_valid_arr = np.sum(valid_mask.reshape(shape_new), axis=1)
    elif hspmap._is_bit_packed:
        if nfine_per_nside == 1:
            # There is nothing to sum.
            n_valid_arr = np.asarray(hspmap._sparse_map).astype(np.int64)
        else:
            shape_new = ((npop_pix + 1)*nfrac_per_cov, nfine_per_nside)
            n_valid_arr = hspmap._sparse_map.sum(shape=shape_new, axis=1)
    else:
        shape_new = ((npop_pix + 1)*nfrac_per_cov,
                     nfine_per_nside)
        if hspmap._is_rec_array:
            sp_map_t = hspmap._sparse_map[hspmap._primary].reshape(shape_new)
        else:
            sp_map_t = hspmap._sparse_map.reshape(shape_new)
        n_valid_arr = np.sum(sp_map_t != hspmap._sentinel, axis=1)

    # Note that the n_valid_arr needs to remove the first entry which
    # is the overflow coverage pixel.

    if not return_overflow:
        n_valid_arr = n_valid_arr[1:]

    return coverage_pixels_ordered, nfine_per_nside, n_valid_arr


def _check_degrade_on_read(degrade_nside, nside_sparse, weightfile, reduction):
    """
    Check the degrade-on-read options, and whether to use the weightfile.

    Parameters
    ----------
    degrade_nside : `int` or `None`
        Nside to degrade to on read.
    nside_sparse : `int`
        Nside of the map to read.
    weightfile : `str` or `None`
        Name of the file with weights.
    reduction : `str`
        Reduction method.

    Returns
    -------
    use_weights : `bool`
        True if the weightfile should be used.
    """
    if degrade_nside is None:
        return False

    if degrade_nside >= nside_sparse:
        raise ValueError("Degrade nside (%d) is not smaller than sparse nside (%d)" %
                         (degrade_nside, nside_sparse))

    if weightfile is None:
        return False

    if reduction != "wmean":
        warnings.warn("Weightfile specified but wmean reduction mode is not set. "
                      "Ignoring weightfile.", UserWarning)
        return False

    return True
