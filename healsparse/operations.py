import numpy as np

from .healSparseMap import HealSparseMap
from .healSparseCoverage import HealSparseCoverage
from .packedBoolArray import _PackedBoolArray

# Maximum number of pixels to process at a time when combining maps.
_OPERATION_CHUNK_SIZE = 2**18


def sum_union(map_list):
    """
    Sum a list of HealSparseMaps as a union.  Empty values will be treated as
    0s in the summation, and the output map will have a union of all the input
    map pixels.

    Parameters
    ----------
    map_list : `list` of `HealSparseMap`
       Input list of maps to sum

    Returns
    -------
    result : `HealSparseMap`
       Summation of maps
    """

    return _apply_operation(map_list, np.add, 0, union=True)


def sum_intersection(map_list):
    """
    Sum a list of HealSparseMaps as an intersection.  Only pixels that are valid
    in all the input maps will have valid values in the output.

    Parameters
    ----------
    map_list : `list` of `HealSparseMap`
       Input list of maps to sum

    Returns
    -------
    result : `HealSparseMap`
       Summation of maps
    """

    return _apply_operation(map_list, np.add, 0, union=False)


def product_union(map_list):
    """
    Compute the product of a list of HealSparseMaps as a union.  Empty values
    will be treated as 1s in the product, and the output map will have a
    union of all the input map pixels.

    Parameters
    ----------
    map_list : `list` of `HealSparseMap`
       Input list of maps to take the product

    Returns
    -------
    result : `HealSparseMap`
       Product of maps
    """

    if map_list[0].is_integer_map:
        value = 1
    else:
        value = 1.0

    return _apply_operation(map_list, np.multiply, value, union=True)


def product_intersection(map_list):
    """
    Compute the product of a list of HealSparseMaps as an intersection.  Only
    pixels that are valid in all the input maps will have valid values in the
    output.

    Parameters
    ----------
    map_list : `list` of `HealSparseMap`
       Input list of maps to take the product

    Returns
    -------
    result : `HealSparseMap`
       Product of maps
    """

    if map_list[0].is_integer_map:
        value = 1
    else:
        value = 1.0

    return _apply_operation(map_list, np.multiply, value, union=False)


def divide_intersection(map_list, dtype_out=np.float64):
    """
    Divide HealSparseMaps as an intersection. The first map will be used as
    the starting values, and will be divided by the values in all subsequent
    maps. Only pixels that are valid in all the input maps will have valid
    values in the output.
    This function is equivalent to the python "/" operation.

    Parameters
    ----------
    map_list : `list` of `HealSparseMap`
        Input list of maps to take the product
    dtype_out : `np.dtype`, optional
        Datatype of output.

    Returns
    -------
    result : `HealSparseMap`
       map[0] / map[1] / ...
    """

    return _apply_operation(
        map_list,
        np.divide,
        0.0,
        union=False,
        fill_with_first_map=True,
        dtype_out=dtype_out,
    )


def floor_divide_intersection(map_list):
    """
    Floor divide HealSparseMaps as an intersection. The first map will be used as
    the starting values, and will be divided by the values in all subsequent
    maps. Only pixels that are valid in all the input maps will have valid
    values in the output.
    This function is equivalent to the python "//" operation.

    Parameters
    ----------
    map_list : `list` of `HealSparseMap`
        Input list of maps to take the product

    Returns
    -------
    result : `HealSparseMap`
       map[0] / map[1] / ...
    """

    return _apply_operation(
        map_list,
        np.floor_divide,
        0,
        union=False,
        fill_with_first_map=True,
        int_only=True,
    )


def or_union(map_list):
    """
    Bitwise or a list of HealSparseMaps as a union.  Empty values will be
    treated as 0s in the bitwise or, and the output map will have a union of all
    the input map pixels.  Only works in integer maps.

    Parameters
    ----------
    map_list : `list` of `HealSparseMap`
       Input list of maps to bitwise or

    Returns
    -------
    result : `HealSparseMap`
       Bitwise or of maps
    """

    return _apply_operation(map_list, np.bitwise_or, 0, union=True, int_only=True)


def or_intersection(map_list):
    """
    Bitwise or a list of HealSparseMaps as an intersection.  Only pixels that
    are valid in all the input maps will have valid values in the output.
    Only works on integer maps.

    Parameters
    ----------
    map_list : `list` of `HealSparseMap`
       Input list of maps to bitwise or

    Returns
    -------
    result : `HealSparseMap`
       Bitwise or of maps
    """

    return _apply_operation(map_list, np.bitwise_or, 0, union=False, int_only=True)


def and_union(map_list):
    """
    Bitwise and a list of HealSparseMaps as a union.  Empty values will be
    treated as 0s in the bitwise and, and the output map will have a union of all
    the input map pixels.  Only works in integer maps.

    Parameters
    ----------
    map_list : `list` of `HealSparseMap`
       Input list of maps to bitwise and

    Returns
    -------
    result : `HealSparseMap`
       Bitwise and of maps
    """
    t = map_list[0]._sparse_map.dtype.type
    if np.issubdtype(t, np.unsignedinteger):
        filler = np.iinfo(t).max
    else:
        filler = t(-1)

    return _apply_operation(map_list, np.bitwise_and, filler, union=True, int_only=True)


def and_intersection(map_list):
    """
    Bitwise or a list of HealSparseMaps as an intersection.  Only pixels that
    are valid in all the input maps will have valid values in the output.
    Only works on integer maps.

    Parameters
    ----------
    map_list : `list` of `HealSparseMap`
       Input list of maps to bitwise and

    Returns
    -------
    result : `HealSparseMap`
       Bitwise and of maps
    """
    t = map_list[0]._sparse_map.dtype.type
    if np.issubdtype(t, np.unsignedinteger):
        filler = np.iinfo(t).max
    else:
        filler = t(-1)

    return _apply_operation(map_list, np.bitwise_and, filler, union=False, int_only=True)


def xor_union(map_list):
    """
    Bitwise xor a list of HealSparseMaps as a union.  Empty values will be
    treated as 0s in the bitwise or, and the output map will have a union of all
    the input map pixels.  Only works in integer maps.

    Parameters
    ----------
    map_list : `list` of `HealSparseMap`
       Input list of maps to bitwise xor

    Returns
    -------
    result : `HealSparseMap`
       Bitwise xor of maps
    """

    return _apply_operation(map_list, np.bitwise_xor, 0, union=True, int_only=True)


def xor_intersection(map_list):
    """
    Bitwise xor a list of HealSparseMaps as an intersection.  Only pixels that
    are valid in all the input maps will have valid values in the output.
    Only works on integer maps.

    Parameters
    ----------
    map_list : `list` of `HealSparseMap`
       Input list of maps to bitwise xor

    Returns
    -------
    result : `HealSparseMap`
       Bitwise xor of maps
    """

    return _apply_operation(map_list, np.bitwise_xor, 0, union=False, int_only=True)


def max_intersection(map_list):
    """
    Element-wise maximum of the intersection of a list of the HealSparseMaps.

    Parameters
    ----------
    map_list : `list` of `HealSparseMap`
        Input list of maps to compute the maximum of

    Returns
    -------
    result : `HealSparseMap`
        Element-wise maximum of maps
    """

    filler = _get_min_max_filler(map_list, 'max')

    return _apply_operation(map_list, np.fmax, filler, union=False, int_only=False)


def min_intersection(map_list):
    """
    Element-wise minimum of the intersection of a list of HealSparseMaps.

    Parameters
    ----------
    map_list : `list` of `HealSparseMap`
        Input list of maps to compute the minimum of

    Returns
    -------
    result : `HealSparseMap`
        Element-wise minimum of maps
    """

    filler = _get_min_max_filler(map_list, 'min')

    return _apply_operation(map_list, np.fmin, filler, union=False, int_only=False)


def max_union(map_list):
    """
    Element-wise maximum of the union of a list of HealSparseMaps.

    Parameters
    ----------
    map_list : `list` of `HealSparseMap`
        Input list of maps to compute the maximum of

    Returns
    -------
    result : `HealSparseMap`
        Element-wise maximum of maps
    """

    filler = _get_min_max_filler(map_list, 'max')

    return _apply_operation(map_list, np.fmax, filler, union=True, int_only=False)


def min_union(map_list):
    """
    Element-wise minimum of the union of a list of HealSparseMaps.

    Parameters
    ----------
    map_list : `list` of `HealSparseMap`
        Input list of maps to compute the minimum of

    Returns
    -------
    result : `HealSparseMap`
        Element-wise minimum of maps
    """

    filler = _get_min_max_filler(map_list, 'min')

    return _apply_operation(map_list, np.fmin, filler, union=True, int_only=False)


def ufunc_intersection(map_list, func, filler_value=0):
    """
    Apply numpy ufunc to the intersection of a list of HealSparseMaps.

    Parameters
    ----------
    map_list : `list` of `HealSparseMap`
        Input list of maps where the operation is applied
    func : `np.ufunc`
        Numpy universal function to apply
    filler_value : `int` or `float`
        Starting value
    Returns
    -------
    result : `HealSparseMap`
        Resulting map
    """

    return _apply_operation(map_list, func, filler_value, union=False, int_only=False)


def ufunc_union(map_list, func, filler_value=0):
    """
    Apply numpy ufunc to the union of a list of HealSparseMaps.

    Parameters
    ----------
    map_list : `list` of `HealSparseMaps`
        Input list of maps where the operation is applied
    func : `np.ufunc`
        Numpy universal function to apply
    filler_value : `int` or `float`
        Starting value and filler for the union

    Returns
    -------
    result : `HealSparseMap`
        Resulting map
    """

    return _apply_operation(map_list, func, filler_value, union=True, int_only=False)


def _apply_operation(
        map_list,
        func,
        filler_value,
        union=False,
        int_only=False,
        fill_with_first_map=False,
        dtype_out=None,
):
    """
    Apply a generic arithmetic function.

    Cannot be used with recarray maps

    Parameters
    ----------
    map_list : `list` of `HealSparseMap`
        Input list of maps to perform the operation on.
    func : `np.ufunc`
        Numpy universal function to apply
    filler_value : `int` or `float`
        Starting value and filler when union is True
    union : `bool`, optional
        Use union mode instead of intersection.  Default is False.
    int_only : `bool`, optional
        Check that input maps are integer types.  Default is False.
    fill_with_first_map : `bool`, optional
        Fill values with the first map. Only valid in when union=False.
        In this case the filler_value is ignored.
    dtype_out : `np.dtype`, optional
        Datatype of output.

    Returns
    -------
    result : `HealSparseMap`
       Resulting map
    """

    name = func.__str__()

    if len(map_list) < 2:
        raise RuntimeError("Must supply at least 2 maps to apply %s" % (name))

    if fill_with_first_map:
        if union:
            raise RuntimeError("Can only use fill_with_first_map with union=False.")

    nside_coverage = None
    for m in map_list:
        if not isinstance(m, HealSparseMap):
            raise NotImplementedError("Can only apply %s to HealSparseMaps" % (name))
        if m.is_rec_array:
            raise NotImplementedError("Cannot apply %s to recarray maps" % (name))
        if int_only:
            if not m.is_integer_map:
                raise ValueError("Can only apply %s to integer maps" % (name))

        if nside_coverage is None:
            nside_coverage = m.nside_coverage
            nside_sparse = m._nside_sparse
            if dtype_out is None:
                dtype = m._sparse_map.dtype
            else:
                dtype = dtype_out
            sentinel = m._sentinel
            is_wide_mask = m._is_wide_mask
            wide_mask_width = m._wide_mask_width
        else:
            if (nside_coverage != m.nside_coverage or nside_sparse != m._nside_sparse):
                raise RuntimeError("Cannot apply %s to maps with different coverage or map nsides" % (name))
            if (is_wide_mask != m._is_wide_mask or wide_mask_width != m._wide_mask_width):
                raise RuntimeError("Can only apply %s to wide_mask maps with same width" % (name))

    if is_wide_mask and fill_with_first_map:
        raise RuntimeError("Cannot use wide_mask with fill_with_first_map")

    combined_cov_mask = map_list[0].coverage_mask

    if union:
        # Union mode
        for m in map_list[1:]:
            combined_cov_mask |= m.coverage_mask
    else:
        # Intersection mode
        for m in map_list[1:]:
            combined_cov_mask &= m.coverage_mask

    cov_pix, = np.where(combined_cov_mask)

    if cov_pix.size == 0:
        # No coverage ... the result is an empty map
        return HealSparseMap.make_empty_like(map_list[0])

    # Initialize the combined map, we know the size
    cov_map = HealSparseCoverage.make_from_pixels(nside_coverage,
                                                  nside_sparse,
                                                  cov_pix)
    nfine_per_cov = cov_map.nfine_per_cov

    # The filler value may change the datatype of the output.
    filler = np.zeros(1, dtype=dtype) + filler_value

    combined_shape = ((cov_pix.size + 1)*nfine_per_cov, )
    if is_wide_mask:
        combined_shape += (wide_mask_width, )
    combined_sparse_map = np.empty(combined_shape, dtype=filler.dtype)

    # Set the overflow bins to the sentinel
    combined_sparse_map[0: nfine_per_cov] = sentinel

    # The maps are combined in chunks of coverage pixels, to limit the
    # memory used by temporary arrays.  The coverage pixels of the
    # combined map are in the same order as cov_pix.
    n_cov_chunk = max(1, _OPERATION_CHUNK_SIZE // nfine_per_cov)

    for start in range(0, cov_pix.size, n_cov_chunk):
        cov_pix_chunk = cov_pix[start: start + n_cov_chunk]

        # This is a view, and is updated in place.
        combined = combined_sparse_map[(start + 1)*nfine_per_cov:
                                       (start + 1 + cov_pix_chunk.size)*nfine_per_cov]
        combined[:] = filler[0]

        # In union mode, these are the pixels valid in any of the maps;
        # in intersection mode these are the pixels valid in all of the
        # maps (so far).
        good = np.full(len(combined), not union, dtype=np.bool_)

        for m_index, m in enumerate(map_list):
            values = _get_coverage_pixel_values(m, cov_pix_chunk)

            if is_wide_mask:
                valid = (values[:, 0] != m._sentinel)
                for i in range(1, wide_mask_width):
                    valid |= (values[:, i] != m._sentinel)
            else:
                valid = (values != m._sentinel)

            if union:
                good |= valid
                use = valid
            else:
                good &= valid
                use = good

            if np.all(use):
                # No need to make copies of the selected pixels.
                use = slice(None)

            if is_wide_mask:
                for i in range(wide_mask_width):
                    combined[use, i] = func(combined[use, i], values[use, i])
            elif m_index == 0 and fill_with_first_map:
                combined[use] = values[use].astype(combined.dtype)
            else:
                combined[use] = func(combined[use], values[use])

        combined[~good] = sentinel

    return HealSparseMap(cov_map=cov_map, sparse_map=combined_sparse_map,
                         nside_sparse=nside_sparse, sentinel=sentinel)


def _get_min_max_filler(map_list, mode):
    """
    Get the filler (starting) value to use when computing a minimum/maximum.

    This value will never replace any value in the map, and does not
    change the datatype of the map.

    Parameters
    ----------
    map_list : `list` of `HealSparseMap`
        Input list of maps; the first sets the datatype.
    mode : `str`
        Either ``min`` or ``max``.

    Returns
    -------
    filler_value : `int` or `float` or `bool`
    """
    if len(map_list) > 0 and isinstance(map_list[0], HealSparseMap):
        dtype = map_list[0].dtype
        if np.issubdtype(dtype, np.floating):
            # The np.fmin and np.fmax functions ignore NaNs.
            return np.nan
        elif np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            return int(info.max) if mode == 'min' else int(info.min)
        elif dtype == np.bool_:
            return mode == 'min'

    # Unsupported inputs will raise when the operation is applied.
    return 0


def _get_coverage_pixel_values(m, cov_pixels):
    """
    Get all the sparse map values for a list of coverage pixels.

    Coverage pixels that are not in the map will be filled with the sentinel.

    Parameters
    ----------
    m : `HealSparseMap`
        Map to get values from.
    cov_pixels : `np.ndarray`
        Array of coverage pixels.

    Returns
    -------
    values : `np.ndarray`
        Copy of the values, with shape (len(cov_pixels)*nfine_per_cov, ) or
        (len(cov_pixels)*nfine_per_cov, wide_mask_width) for a wide mask.
    """
    nfine_per_cov = m._cov_map.nfine_per_cov

    # Coverage pixels that are not in the map point to block 0, which is
    # the overflow block and is filled with the sentinel.
    blocks = m._cov_map[cov_pixels] // nfine_per_cov + cov_pixels

    if m.is_bit_packed_map:
        # Bit-packed maps always have an integer number of bytes per
        # coverage pixel.
        packed = m._sparse_map.data_array.reshape((-1, nfine_per_cov // 8))[blocks]
        return np.asarray(_PackedBoolArray(data_buffer=packed.ravel()))
    elif m.is_wide_mask_map:
        width = m.wide_mask_width
        return m._sparse_map.reshape((-1, nfine_per_cov, width))[blocks].reshape((-1, width))
    else:
        return m._sparse_map.reshape((-1, nfine_per_cov))[blocks].ravel()
