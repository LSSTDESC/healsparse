import numpy as np
import hpgeom as hpg
import numbers

from .healSparseCoverage import HealSparseCoverage
from .utils import reduce_array, _reduce_bitwise, check_sentinel, _bitvals_to_packed_array
from .utils import WIDE_NBIT, WIDE_MASK, PIXEL_RANGE_THRESHOLD, PIXEL_RANGE_THRESHOLD_BIT_PACKED
from .utils import is_integer_value, _compute_bitshift, _n_valid_per_pix
from .utils import has_duplicates, fast_unique, complement_pixel_ranges, _wide_mask_any
from .io_map import _read_map, _write_map, _write_moc
from .packedBoolArray import _PackedBoolArray
from .geom import GeomBase
import warnings


class HealSparseMap(object):
    """
    Class to define a HealSparseMap
    """

    # Maximum number of input pixels to process at a time in degrade.
    _degrade_chunk_size = 2**22
    # Maximum number of sparse map elements to process at a time when
    # computing valid pixels.
    _valid_pixels_chunk_size = 2**22
    # Maximum number of valid pixels to keep from the first pass when
    # computing valid pixels.
    _valid_pixels_keep_size = 2**24

    # Number of pixels to look up or update at a time.
    _pixel_chunk_size = 2**20

    def __init__(self, cov_map=None, cov_index_map=None, sparse_map=None, nside_sparse=None,
                 healpix_map=None, nside_coverage=None, primary=None, sentinel=None,
                 nest=True, metadata=None, _is_view=False):
        """
        Instantiate a HealSparseMap.

        Can be created with cov_index_map, sparse_map, and nside_sparse; or with
        healpix_map, nside_coverage.  Also see `HealSparseMap.read()`,
        `HealSparseMap.make_empty()`, `HealSparseMap.make_empty_like()`.

        Parameters
        ----------
        cov_map : `HealSparseCoverage`, optional
           Coverage map object
        cov_index_map : `np.ndarray`, optional
           Coverage index map, will be deprecated
        sparse_map : `np.ndarray`, optional
           Sparse map
        nside_sparse : `int`, optional
           Healpix nside for sparse map
        healpix_map : `np.ndarray`, optional
           Input healpix map to convert to a sparse map
        nside_coverage : `int`, optional
           Healpix nside for coverage map
        primary : `str`, optional
           Primary key for recarray, required if dtype has fields.
        sentinel : `int` or `float`, optional
           Sentinel value.  Default is `UNSEEN` for floating-point types,
           minimum int for int types, and False for bool types.
        nest : `bool`, optional
           If input healpix map is in nest format.  Default is True.
        metadata : `dict`-like, optional
           Map metadata that can be stored in FITS header format.
        _is_view : `bool`, optional
           This healSparse map is a view into another healsparse map.
           Not all features will be available.  (Internal usage)

        Returns
        -------
        healSparseMap : `HealSparseMap`
        """
        if cov_index_map is not None and cov_map is not None:
            raise RuntimeError('Cannot specify both cov_index_map and cov_map')
        if cov_index_map is not None:
            warnings.warn("cov_index_map deprecated", DeprecationWarning, stacklevel=2)
            cov_map = HealSparseCoverage(cov_index_map, nside_sparse)

        if cov_map is not None and sparse_map is not None and nside_sparse is not None:
            # this is a sparse map input
            self._cov_map = cov_map
            self._sparse_map = sparse_map
        elif healpix_map is not None and nside_coverage is not None:
            # this is a healpix_map input
            if sentinel is None:
                sentinel = hpg.UNSEEN
            if is_integer_value(healpix_map[0]) and not is_integer_value(sentinel):
                raise ValueError("The sentinel must be set to an integer value with an integer healpix_map")
            elif not is_integer_value(healpix_map[0]) and is_integer_value(sentinel):
                raise ValueError("The sentinel must be set to an float value with an float healpix_map")

            self._cov_map, self._sparse_map = self.convert_healpix_map(healpix_map,
                                                                       nside_coverage=nside_coverage,
                                                                       nest=nest,
                                                                       sentinel=sentinel)
            nside_sparse = hpg.npixel_to_nside(healpix_map.size)
        else:
            raise RuntimeError("Must specify either cov_map/sparse_map or healpix_map/nside_coverage")

        self._nside_sparse = nside_sparse

        self._n_valid = None
        self._is_rec_array = False
        self._is_wide_mask = False
        self._is_bit_packed = False
        self._wide_mask_width = 0
        self._primary = primary
        self.metadata = metadata
        self._is_view = _is_view
        if self._sparse_map.dtype.fields is not None:
            self._is_rec_array = True
            if self._primary is None:
                raise RuntimeError("Must specify `primary` field when using a recarray for the sparse_map.")

            self._sentinel = check_sentinel(self._sparse_map[self._primary].dtype.type, sentinel)
        else:
            if ((self._sparse_map.dtype.type == WIDE_MASK) and len(self._sparse_map.shape) == 2):
                self._is_wide_mask = True
                self._wide_mask_width = self._sparse_map.shape[1]
                self._wide_mask_maxbits = WIDE_NBIT * self._wide_mask_width
            elif isinstance(self._sparse_map, _PackedBoolArray):
                self._is_bit_packed = True
                if sentinel is not False:
                    raise NotImplementedError("Can only use False sentinel for bit_packed maps.")
                if (self._cov_map.nfine_per_cov % 8) != 0:
                    raise ValueError("Can only create a bit_packed map at least two "
                                     "healpix levels between coverage and mask.")

            self._sentinel = check_sentinel(self._sparse_map.dtype.type, sentinel)

    @classmethod
    def read(cls, filename, nside_coverage=None, pixels=None, header=False,
             degrade_nside=None, weightfile=None, reduction='mean',
             use_threads=False, hdf5_group='map'):
        """
        Read in a HealSparseMap.

        Parameters
        ----------
        filename : `str`
           Name of the file to read.  May be either a regular HEALPIX
           map or a HealSparseMap
        nside_coverage : `int`, optional
           Nside of coverage map to generate if input file is healpix map.
        pixels : `list`, optional
           List of coverage map pixels to read.  Only used if input file
           is a HealSparseMap
        header : `bool`, optional
           Return the fits header metadata as well as map?  Default is False.
        degrade_nside : `int`, optional
           Degrade map to this nside on read.  None means leave as-is.
        weightfile : `str`, optional
           Floating-point map to supply weights for degrade wmean.  Must
           be a HealSparseMap (weighted degrade not supported for
           healpix degrade-on-read).
        reduction : `str`, optional
           Reduction method with degrade-on-read.
           (mean, median, std, max, min, and, or, sum, prod, wmean).
        use_threads : `bool`, optional
           Use multithreaded reading for parquet files.
        hdf5_group : `str`, optional
           If file format is ``hdf5``, read from this group, otherwise unused.

        Returns
        -------
        healSparseMap : `HealSparseMap`
           HealSparseMap from file, covered by pixels
        header : `fitsio.FITSHDR` or `astropy.io.fits` (if header=True)
           Fits header for the map file.
        """
        return _read_map(cls, filename, nside_coverage=nside_coverage, pixels=pixels,
                         header=header, degrade_nside=degrade_nside,
                         weightfile=weightfile, reduction=reduction, use_threads=use_threads,
                         hdf5_group=hdf5_group)

    @classmethod
    def make_empty(cls, nside_coverage, nside_sparse, dtype, primary=None, sentinel=None,
                   wide_mask_maxbits=None, metadata=None, cov_pixels=None, bit_packed=False):
        """
        Make an empty map with nothing in it.

        Parameters
        ----------
        nside_coverage : `int`
            Nside for the coverage map
        nside_sparse : `int`
            Nside for the sparse map
        dtype : `str` or `list` or `np.dtype`
            Datatype, any format accepted by numpy.
        primary : `str`, optional
            Primary key for recarray, required if dtype has fields.
        sentinel : `int` or `float`, optional
            Sentinel value.  Default is `UNSEEN` for floating-point types,
            and minimum int for int types.
        wide_mask_maxbits : `int`, optional
            Create a "wide bit mask" map, with this many bits.
        metadata : `dict`-like, optional
            Map metadata that can be stored in FITS header format.
        cov_pixels : `np.ndarray` or `list`
            List of integer coverage pixels to pre-allocate
        bit_packed : `bool`, optional
            Use bit-packed array for boolean mask?  (dtype must be boolean).

        Returns
        -------
        healSparseMap : `HealSparseMap`
           HealSparseMap filled with sentinel values.
        """
        test_arr = np.zeros(1, dtype=dtype)

        if wide_mask_maxbits is not None:
            if test_arr.dtype != WIDE_MASK:
                raise ValueError("Must use dtype=healsparse.WIDE_MASK to use a wide_mask")
            if sentinel is not None:
                if sentinel != 0:
                    raise ValueError("Sentinel must be 0 for wide_mask")
            nbitfields = (wide_mask_maxbits - 1) // WIDE_NBIT + 1
        if bit_packed:
            if dtype not in (np.bool_, bool):
                raise ValueError("Must use dtype=np.bool_ or bool to use bit_packed")

        if cov_pixels is None:
            cov_map = HealSparseCoverage.make_empty(nside_coverage, nside_sparse)
            # One pixel is the overflow pixel of a truly empty map
            npix = 1
        else:
            cov_pixels = np.atleast_1d(cov_pixels)
            cov_map = HealSparseCoverage.make_from_pixels(nside_coverage, nside_sparse,
                                                          cov_pixels)
            # We need to allocate the overflow pixel
            npix = cov_pixels.size + 1

        if wide_mask_maxbits is not None:
            # The sentinel is always zero
            _sentinel = 0
            sparse_map = np.zeros((cov_map.nfine_per_cov*npix, nbitfields), dtype=dtype)
        elif bit_packed:
            _sentinel = check_sentinel(test_arr.dtype.type, sentinel)
            if (cov_map.nfine_per_cov % 8) != 0:
                raise ValueError("Can only create a bit_packed mask at least two "
                                 "healpix levels between coverage and mask.")
            if _sentinel:
                raise NotImplementedError("Can only create a bit_packed map with False sentinel value.")
            sparse_map = _PackedBoolArray(size=cov_map.nfine_per_cov*npix)
        elif test_arr.dtype.fields is None:
            # Non-recarray
            _sentinel = check_sentinel(test_arr.dtype.type, sentinel)
            sparse_map = np.full(cov_map.nfine_per_cov*npix, _sentinel, dtype=dtype)
        else:
            # Recarray type
            if primary is None:
                raise RuntimeError("Must specify 'primary' field when using a recarray for the sparse_map.")

            primary_found = False
            for name in test_arr.dtype.names:
                if name == primary:
                    _sentinel = check_sentinel(test_arr[name].dtype.type, sentinel)
                    test_arr[name] = _sentinel
                    primary_found = True
                else:
                    test_arr[name] = check_sentinel(test_arr[name].dtype.type, None)

            if not primary_found:
                raise RuntimeError("Primary field not found in input dtype of recarray.")

            sparse_map = np.full(cov_map.nfine_per_cov*npix, test_arr, dtype=dtype)

        return cls(cov_map=cov_map, sparse_map=sparse_map,
                   nside_sparse=nside_sparse, primary=primary, sentinel=_sentinel,
                   metadata=metadata)

    @classmethod
    def make_empty_like(cls, sparsemap, nside_coverage=None, nside_sparse=None, dtype=None,
                        primary=None, sentinel=None, wide_mask_maxbits=None, metadata=None,
                        cov_pixels=None, bit_packed=None):
        """
        Make an empty map with the same parameters as an existing map.

        Parameters
        ----------
        sparsemap : `HealSparseMap`
           Sparse map to use as basis for new empty map.
        nside_coverage : `int`, optional
           Coverage nside, default to sparsemap.nside_coverage
        nside_sparse : `int`, optional
           Sparse map nside, default to sparsemap.nside_sparse
        dtype : `str` or `list` or `np.dtype`, optional
           Datatype, any format accepted by numpy.  Default is sparsemap.dtype
        primary : `str`, optional
           Primary key for recarray.  Default is sparsemap.primary
        sentinel : `int` or `float`, optional
           Sentinel value.  Default is sparsemap._sentinel
        wide_mask_maxbits : `int`, optional
           Create a "wide bit mask" map, with this many bits.
        metadata : `dict`-like, optional
           Map metadata that can be stored in FITS header format.
        cov_pixels : `np.ndarray` or `list`
           List of integer coverage pixels to pre-allocate
        bit_packed : `bool`, optional
            Use bit-packed array for boolean mask?  (dtype must be boolean).

        Returns
        -------
        healSparseMap : `HealSparseMap`
           HealSparseMap filled with sentinel values.
        """
        if nside_coverage is None:
            nside_coverage = sparsemap.nside_coverage
        if nside_sparse is None:
            nside_sparse = sparsemap.nside_sparse
        if dtype is None:
            dtype = sparsemap.dtype
        if primary is None:
            primary = sparsemap.primary
        if sentinel is None:
            sentinel = sparsemap._sentinel
        if wide_mask_maxbits is None:
            if sparsemap._is_wide_mask:
                wide_mask_maxbits = sparsemap._wide_mask_maxbits
        if bit_packed is None:
            bit_packed = sparsemap._is_bit_packed
        if metadata is None:
            metadata = sparsemap._metadata

        return cls.make_empty(nside_coverage, nside_sparse, dtype, primary=primary,
                              sentinel=sentinel, wide_mask_maxbits=wide_mask_maxbits,
                              metadata=metadata, cov_pixels=cov_pixels, bit_packed=bit_packed)

    @staticmethod
    def convert_healpix_map(healpix_map, nside_coverage, nest=True, sentinel=hpg.UNSEEN):
        """
        Convert a healpix map to a healsparsemap.

        Parameters
        ----------
        healpix_map : `np.ndarray`
           Numpy array that describes a healpix map.
        nside_coverage : `int`
           Nside for the coverage map to construct
        nest : `bool`, optional
           Is the input map in nest format?  Default is True.
        sentinel : `float`, optional
           Sentinel value for null values in the sparse_map.

        Returns
        -------
        cov_map : `HealSparseCoverage`
           Coverage map with pixel indices
        sparse_map : `np.ndarray`
           Sparse map of input values.
        """
        if not nest:
            healpix_map = hpg.reorder(healpix_map, ring_to_nest=True)

        # Compute the coverage map...
        # Note that this is coming from a standard healpix map so the sentinel
        # is always hpg.UNSEEN
        ipnest, = np.where(healpix_map > hpg.UNSEEN)

        nside_sparse = hpg.npixel_to_nside(healpix_map.size)
        cov_map = HealSparseCoverage.make_empty(nside_coverage, nside_sparse)

        ipnest_cov = cov_map.cov_pixels(ipnest)
        cov_pix = fast_unique(ipnest_cov)

        cov_map.initialize_pixels(cov_pix)

        sparse_map = np.full((cov_pix.size + 1)*cov_map.nfine_per_cov,
                             sentinel, dtype=healpix_map.dtype)
        sparse_map[ipnest + cov_map[ipnest_cov]] = healpix_map[ipnest]

        return cov_map, sparse_map

    def write(self, filename, clobber=False, nocompress=False, format='fits', nside_io=4, hdf5_group='map'):
        """
        Write a HealSparseMap to a file.  Use the `metadata` property from
        the map to persist additional information in the fits header.

        Parameters
        ----------
        filename : `str`
            Name of file to save
        clobber : `bool`, optional
            Clobber existing file?  Default is False.
        nocompress : `bool`, optional
            If this is False, then integer maps will be compressed losslessly.
            Note that `np.int64` maps cannot be compressed in the FITS standard.
            This option only applies if format=``fits``.
        nside_io : `int`, optional
            The healpix nside to partition the output map files in parquet.
            Must be less than or equal to nside_coverage, and not greater than 16.
            This option only applies if format=``parquet``.
        format : `str`, optional
            File format.  May be ``fits``, ``parquet``, ``hdf5`` or ``healpix``. Note that
            the ``healpix`` EXPLICIT format does not maintain all metadata and
            coverage information.
        hdf5_group: `str`, optional
            If file format is ``hdf5``, save to this group, otherwise unused.

        Raises
        ------
        NotImplementedError if file format is not supported.
        ValueError if nside_io is out of range.
        """
        _write_map(self, filename, clobber=clobber, nocompress=nocompress, format=format,
                   nside_io=nside_io, hdf5_group=hdf5_group)

    def write_moc(self, filename, clobber=False):
        """
        Write the valid pixels of a HealSparseMap to a multi-order component (MOC)
        file.  Note that values of the pixels are not persisted in MOC format.

        Parameters
        ----------
        filename : `str`
            Name of file to save
        clobber : `bool`, optional
            Clobber existing file?  Default is False.
        """
        _write_moc(self, filename, clobber=clobber)

    def _reserve_cov_pix(self, new_cov_pix):
        """
        Reserve new coverage pixels.  This routine does no checking, it should
        be done by the caller.

        Parameters
        ----------
        new_cov_pix : `np.ndarray`
           Integer array of new coverage pixels
        """

        new_cov_map = self._cov_map.append_pixels(len(self._sparse_map), new_cov_pix, check=False)
        self._cov_map = new_cov_map

        # Use resizing
        oldsize = len(self._sparse_map)
        newsize = oldsize + new_cov_pix.size*self._cov_map.nfine_per_cov

        if self._is_wide_mask:
            try:
                self._sparse_map.resize((newsize, self._wide_mask_width), refcheck=False)
            except ValueError:
                # In some cases after serialization this may not allow a
                # resize-in-place, in which case we need to copy the data.
                self._sparse_map = np.resize(self._sparse_map, (newsize, self._wide_mask_width))

            # Fill with blank value
            self._sparse_map[oldsize:, :] = 0
        else:
            try:
                self._sparse_map.resize(newsize, refcheck=False)
            except ValueError:
                self._sparse_map = np.resize(self._sparse_map, newsize)
                self._sparse_map[oldsize:] = 0

            # Fill with blank value
            self._sparse_map[oldsize:] = self._sparse_map[0]

    def update_values_pos(self, ra_or_theta, dec_or_phi, values,
                          lonlat=True, operation='replace', check_unique=True, n_threads=1):
        """
        Update the values in the sparsemap for a list of positions.

        Parameters
        ----------
        ra_or_theta : `float`, array-like
            Angular coordinates of points on a sphere.
        dec_or_phi : `float`, array-like
            Angular coordinates of points on a sphere.
        values : `np.ndarray` or `None`
            Value or Array of values.  Must be same type as sparse_map.
            If None, then the pixels will be set to the sentinel map value.
            If None is selected then no additional coverage pixels will be
            added as a result of the operation.
        lonlat : `bool`, optional
            If True, input angles are longitude and latitude in degrees.
            Otherwise, they are co-latitude and longitude in radians.
        operation : `str`, optional
            Operation to use to update values.  May be 'replace' (default);
            'add'; 'or', or 'and' (for bit masks).
        check_unique : `bool`, optional
            Check if input pixels are unique before 'replace' is used.
        n_threads : `int`, optional
            Number of threads to use for the conversion of the positions.

        Raises
        ------
        ValueError
            If positions do not resolve to unique positions and operation
            is 'replace', or if values is None and operation is not 'replace'.

        Notes
        -----
        During the 'add' operation, if the default sentinel map value is not
        equal to 0, then any default values will be set to 0 prior to addition.
        """
        return self.update_values_pix(
            hpg.angle_to_pixel(
                self._nside_sparse,
                ra_or_theta,
                dec_or_phi,
                lonlat=lonlat,
                n_threads=n_threads,
            ),
            values,
            operation=operation,
            check_unique=check_unique,
        )

    def update_values_pix(self, pixels, values, nest=True, operation='replace', check_unique=True):
        """
        Update the values in the sparsemap for a list of pixels.
        The list of pixels must be unique if the operation is 'replace'.

        Parameters
        ----------
        pixels : `np.ndarray` (M,) or (M, 2)
            Integer array of sparse_map pixel values.  If this is a 2D array
            of shape (M, 2), this is interpreted as pixel ranges where each
            row is [start, end).
        values : `np.ndarray` or `None`
            Value or Array of values.  Must be same type as sparse_map.
            If None, then the pixels will be set to the sentinel map value,
            thus removing them from from the map's ``valid_pixels``.
            If None is selected then no additional coverage pixels will be
            added as a result of the operation.
        operation : `str`, optional
            Operation to use to update values.  May be 'replace' (default);
            'add'; 'or', or 'and' (for bit masks).
        check_unique : `bool`, optional
            Check if input pixels are unique before 'replace' is used.

        Raises
        ------
        ValueError
            Raised if pixels are not unique and operation is 'replace', or if
            operation is not 'replace' on a recarray map, or if values is
            None and operation is not 'replace'.

        Notes
        -----
        During the 'add' operation, if the default sentinel map value is not
        equal to 0, then any default values will be set to 0 prior to addition.

        For boolean maps with the 'and' operation, if the values are all False
        then no additional coverage pixels will be added as a result of the
        operation.
        """
        # We invalidate the n_valid cache here.
        self._n_valid = None

        # Convert to an array, no-copy if possible.
        _pixels = np.atleast_1d(pixels)

        # When None is specified, we use the sentinel value.
        no_append = False
        if values is None:
            if operation != 'replace':
                raise ValueError("Can only use 'None' with 'replace' operation.")

            if self._is_wide_mask:
                values = np.full(self._wide_mask_width, self._sentinel)
            elif self._is_rec_array:
                values = np.zeros(1, dtype=self._sparse_map.dtype)
                values[self._primary] = self._sentinel
            else:
                values = self._sentinel
            no_append = True
        elif operation == 'and' and self.dtype == np.bool_ and not self._sentinel and not np.any(values):
            # Pixels outside the coverage map are already False.
            no_append = True

        if operation != 'replace':
            if self.dtype == np.bool_:
                if operation not in ['or', 'and']:
                    raise NotImplementedError("Booleam maps Can only use replace/and/or operations.")
            elif operation in ['or', 'and']:
                if not self.is_integer_map or self._sentinel != 0:
                    raise ValueError("Can only use and/or with integer map with 0 sentinel")
            elif operation == 'add':
                if self._is_rec_array:
                    raise ValueError("Cannot use 'add' operation with a recarray map.")
            else:
                raise ValueError("Only 'replace', 'add', 'or', and 'and' are supported operations")

        # If _not_ recarray, we can use a single int/float
        is_single_value = False
        _values = values
        if not self._is_rec_array:
            if self._is_wide_mask:
                # Special for wide_mask
                if not isinstance(values, np.ndarray):
                    raise ValueError("Wide mask must be set with a numpy ndarray")
                if len(values) == self._wide_mask_width and len(values.shape) == 1:
                    is_single_value = True
                    # Reshape so we can use the 0th entry below
                    _values = _values.reshape((1, self._wide_mask_width))
            else:
                # Non wide_mask
                if isinstance(values, numbers.Integral):
                    if not self.is_integer_map:
                        raise ValueError("Cannot set non-integer map with an integer")
                    is_single_value = True
                    _values = np.asarray([values], dtype=self.dtype)
                elif isinstance(values, numbers.Real):
                    if self.is_integer_map:
                        raise ValueError("Cannot set non-floating point map with a floating point.")
                    is_single_value = True
                    _values = np.asarray([values], dtype=self.dtype)
                elif isinstance(values, (bool, np.bool_)):
                    is_single_value = True
                    _values = np.asarray([values], dtype=bool)

        if isinstance(values, np.ndarray) and len(values) == 1:
            is_single_value = True

        # First, check if these are the same type
        if not is_single_value and not isinstance(_values, np.ndarray):
            raise ValueError("Values are not a numpy ndarray")

        if len(_pixels) == 0:
            if len(_values) > 1:
                warnings.warn("Shape mismatch: using a non-zero-length array of values "
                              "to set a zero-length list of pixels.",
                              UserWarning)
            # Nothing to do
            return

        # Check numpy data type for everything but wide_mask single value
        if not self._is_wide_mask or (self._is_wide_mask and not is_single_value):
            if self._is_rec_array:
                if self._sparse_map.dtype != _values.dtype:
                    raise ValueError("Data-type mismatch between sparse_map and values")
            elif self._sparse_map.dtype.type != _values.dtype.type:
                raise ValueError("Data-type mismatch between sparse_map and values")

        pixels_are_ranges = False
        if _pixels.ndim == 2 and _pixels.shape[1] == 2:
            pixels_are_ranges = True

        if operation == "replace" and check_unique and not pixels_are_ranges:
            if has_duplicates(_pixels):
                raise ValueError("List of pixels must be unique if operation='replace'")

        if pixels_are_ranges:
            if not is_single_value:
                raise ValueError("Can only use a single value with pixel ranges (N, 2) input.")
            if not nest:
                raise ValueError("Can only use pixel ranges with nest ordering.")

            # At the risk of premature optimization, we only call the special function
            # if the number of pixels is above some threshold.
            threshold = PIXEL_RANGE_THRESHOLD
            if self._is_bit_packed:
                threshold = min(threshold, PIXEL_RANGE_THRESHOLD_BIT_PACKED)
            pixels_to_set = np.sum(_pixels[:, 1] - _pixels[:, 0])
            if pixels_to_set > threshold:
                return self._update_values_pixel_ranges(_pixels, _values[0], operation, no_append)
            else:
                _pix = hpg.pixel_ranges_to_pixels(_pixels)
        elif not nest:
            _pix = hpg.ring_to_nest(self._nside_sparse, _pixels)
        else:
            _pix = _pixels

        # Check array lengths
        if not is_single_value and len(_values) != _pix.size:
            raise ValueError("Length of values must be same length as pixels (or length 1)")

        # The pixels are processed in chunks so that the index arrays do not
        # use a lot of memory.
        _pix = _pix.ravel()
        slices = [slice(start, start + self._pixel_chunk_size)
                  for start in range(0, _pix.size, self._pixel_chunk_size)]

        if self._is_view:
            # Check that we are not setting new pixels
            for s in slices:
                if np.any(self.get_values_pix(_pix[s]) == self._sentinel):
                    raise RuntimeError("This API cannot be used to set new pixels in the map.")

        # Check if any new coverage pixels are touched, and reserve memory for
        # all of them at once (if necessary).
        cov_mask = self.coverage_mask
        cov_touched = None
        for s in slices:
            ipnest_cov = self._cov_map.cov_pixels(_pix[s])
            if not np.all(cov_mask[ipnest_cov]):
                if cov_touched is None:
                    cov_touched = np.zeros(cov_mask.size, dtype=np.bool_)
                cov_touched[ipnest_cov] = True

        # If we are not appending, pixels outside the coverage are skipped.
        check_coverage = (cov_touched is not None and no_append)
        if cov_touched is not None and not no_append:
            self._reserve_cov_pix(np.flatnonzero(cov_touched & ~cov_mask))

        def _get_indices(s):
            # Get the sparse map indices and values for a slice of the pixels.
            pix_chunk = _pix[s]
            ipnest_cov = self._cov_map.cov_pixels(pix_chunk)
            values_chunk = _values[0] if is_single_value else _values[s]
            if check_coverage:
                in_cov = cov_mask[ipnest_cov]
                pix_chunk = pix_chunk[in_cov]
                ipnest_cov = ipnest_cov[in_cov]
                if not is_single_value:
                    values_chunk = values_chunk[in_cov]
            return pix_chunk + self._cov_map[ipnest_cov], values_chunk

        if operation == "add" and self._sentinel != 0:
            # Reset uncovered pixels to 0.  This must be done for all of the
            # pixels before adding, in case there are repeated pixels.
            for s in slices:
                indices, _ = _get_indices(s)
                self._sparse_map[indices[self._sparse_map[indices] == self._sentinel]] = 0

        for s in slices:
            indices, values_chunk = _get_indices(s)

            if operation == "replace":
                self._sparse_map[indices] = values_chunk
            elif operation == "add":
                np.add.at(self._sparse_map, indices, values_chunk)
            elif operation == "or":
                if self._is_bit_packed:
                    # Only True values can change the map.
                    self._sparse_map[indices[np.broadcast_to(values_chunk, indices.shape)]] = True
                else:
                    np.bitwise_or.at(self._sparse_map, indices, values_chunk)
            elif operation == "and":
                if self._is_bit_packed:
                    # Only False values can change the map.
                    self._sparse_map[indices[~np.broadcast_to(values_chunk, indices.shape)]] = False
                else:
                    np.bitwise_and.at(self._sparse_map, indices, values_chunk)

    def _update_values_pixel_ranges(self, pixel_ranges, value, operation, no_append):
        """
        Update a set of pixel ranges with a given (single) value.

        All inputs should be validated prior to calling this internal routine.

        Parameters
        ----------
        pixel_ranges : `np.ndarray` (M, 2)
            2D array of [start, stop) pixel ranges.
        value : `int` or `float` or `bool`
            Single value to set.
        operation : `str`
            Operation to apply.  Must be ``replace``, ``and``, ``or`` or ``add``.
        no_append : `bool`
            If True, no coverage pixels will be appended.
        """
        shift = self._cov_map.bit_shift

        # Empty ranges should not add any coverage pixels.
        pixel_ranges = pixel_ranges[pixel_ranges[:, 1] > pixel_ranges[:, 0]]
        if len(pixel_ranges) == 0:
            return

        # Split every range at coverage-block boundaries so each segment
        # lies within exactly one coverage pixel.
        start, stop = pixel_ranges[:, 0], pixel_ranges[:, 1]
        cov0 = np.right_shift(start, shift)
        cov1 = np.right_shift(stop - 1, shift)  # inclusive; no overrun at the top
        nseg = cov1 - cov0 + 1
        range_ = np.repeat(np.arange(len(start)), nseg)
        cov = cov0[range_] + (np.arange(nseg.sum()) - np.repeat(np.cumsum(nseg) - nseg, nseg))
        seg_start = np.maximum(start[range_], np.left_shift(cov, shift))
        seg_stop = np.minimum(stop[range_], np.left_shift(cov + 1, shift))

        # Coverage handling.
        if no_append:
            keep = self.coverage_mask[cov]
            cov, seg_start, seg_stop = cov[keep], seg_start[keep], seg_stop[keep]
        else:
            new_cov_pixels = fast_unique(cov[~self.coverage_mask[cov]])
            if len(new_cov_pixels) > 0:
                self._reserve_cov_pix(new_cov_pixels)

        # Translate to sparse-map indices.
        offset = self._cov_map[cov]
        sparse_start = seg_start + offset
        sparse_stop = seg_stop + offset

        if self._is_bit_packed:
            # All of the supported operations with a single boolean value
            # will either set that value or do nothing.
            if (operation == "or" and not value) or (operation == "and" and value):
                return
            self._sparse_map.set_ranges(sparse_start, sparse_stop, value)
            return

        for a, b in zip(sparse_start, sparse_stop):
            # Segments never overlap, so plain slicing is safe.
            if operation == "replace":
                self._sparse_map[a: b] = value
            elif operation == "add":
                if self._sentinel != 0:
                    sl = self._sparse_map[a: b]
                    sl[sl == self._sentinel] = 0
                self._sparse_map[a: b] += value
            elif operation == "or":
                self._sparse_map[a: b] |= value
            elif operation == "and":
                self._sparse_map[a: b] &= value

    def set_bits_pix(self, pixels, bits, nest=True):
        """
        Set bits of a wide_mask map.

        Parameters
        ----------
        pixels : `np.ndarray`
           Integer array of sparse_map pixel values
        bits : `list`
           List of bits to set
        """
        if not self._is_wide_mask:
            raise NotImplementedError("Can only use set_bits_pix on wide_mask map")

        if np.max(bits) >= self._wide_mask_maxbits:
            raise ValueError("Bit position %d too large (>= %d)" % (np.max(bits),
                                                                    self._wide_mask_maxbits))

        value = _bitvals_to_packed_array(bits, self._wide_mask_maxbits)

        self.update_values_pix(pixels, value, nest=nest, operation='or')

    def clear_bits_pix(self, pixels, bits, nest=True):
        """
        Clear bits of a wide_mask map.

        Parameters
        ----------
        pixels : `np.ndarray`
           Integer array of sparse_map pixel values
        bits : `list`
           List of bits to clear
        """
        if not self._is_wide_mask:
            raise NotImplementedError("Can only use set_bits_pix on wide_mask map")

        if np.max(bits) >= self._wide_mask_maxbits:
            raise ValueError("Bit position %d too large (>= %d)" % (np.max(bits),
                                                                    self._wide_mask_maxbits))

        value = _bitvals_to_packed_array(bits, self._wide_mask_maxbits)

        # A bit reset is performed with &= ~(bit1 | bit2)
        self.update_values_pix(pixels, ~value, nest=nest, operation='and')

    def get_values_pos(self, ra_or_theta, dec_or_phi, lonlat=True, valid_mask=False, n_threads=1):
        """
        Get the map value for the position.  Positions may be theta/phi
        co-latitude and longitude in radians, or longitude and latitude in
        degrees.

        Parameters
        ----------
        ra_or_theta : `float`, array-like
           Angular coordinates of points on a sphere.
        dec_or_phi : `float`, array-like
           Angular coordinates of points on a sphere.
        lonlat : `bool`, optional
           If True, input angles are longitude and latitude in degrees.
           Otherwise, they are co-latitude and longitude in radians.
        valid_mask : `bool`, optional
           Return mask of True/False instead of values
        n_threads : `int`, optional
           Number of threads to use for the conversion of the positions.

        Returns
        -------
        values : `np.ndarray`
           Array of values/validity from the map.
        """
        return self.get_values_pix(hpg.angle_to_pixel(self._nside_sparse,
                                                      ra_or_theta,
                                                      dec_or_phi,
                                                      lonlat=lonlat,
                                                      n_threads=n_threads),
                                   valid_mask=valid_mask)

    def get_values_pix(self, pixels, nest=True, valid_mask=False, nside=None):
        """
        Get the map value for a set of pixels.

        This routine will optionally convert from a higher resolution nside
        to the nside of the sparse map.

        Parameters
        ----------
        pixel : `np.ndarray`
            Integer array of healpix pixels.
        nest : `bool`, optional
            Are the pixels in nest scheme?  Default is True.
        valid_mask : `bool`, optional
            Return mask of True/False instead of values
        nside : `int`, optional
            nside of pixels, if different from native.
            Must be greater than the native nside.

        Returns
        -------
        values : `np.ndarray`
            Array of values/validity from the map.
        """
        if hasattr(pixels, "__len__") and len(pixels) == 0:
            if self._is_wide_mask:
                return np.zeros((0, self._wide_mask_width), dtype=self.dtype)
            else:
                return np.asarray([], dtype=self.dtype)

        if nside is not None and nside < self._nside_sparse:
            raise ValueError("nside must be higher resolution than the sparse map.")

        if isinstance(pixels, np.ndarray) and pixels.size > self._pixel_chunk_size:
            # Process the pixels in chunks so that the index arrays do not
            # use a lot of memory.
            _pixels = pixels.ravel()
            shape = (_pixels.size, )
            shape_out = pixels.shape
            if self._is_wide_mask and not valid_mask:
                shape += (self._wide_mask_width, )
                shape_out += (self._wide_mask_width, )
            values = np.empty(shape, dtype=np.bool_ if valid_mask else self._sparse_map.dtype)
            for start in range(0, _pixels.size, self._pixel_chunk_size):
                s = slice(start, start + self._pixel_chunk_size)
                values[s] = self.get_values_pix(_pixels[s], nest=nest, valid_mask=valid_mask, nside=nside)
            return values.reshape(shape_out)

        if not nest:
            _pix = hpg.ring_to_nest(self._nside_sparse if nside is None else nside, pixels)
        else:
            _pix = pixels

        if nside is not None:
            # Convert pixels to sparse map resolution
            bit_shift = _compute_bitshift(self._nside_sparse, nside)
            _pix = np.right_shift(_pix, np.abs(bit_shift))

        ipnest_cov = self._cov_map.cov_pixels(_pix)

        if self._is_wide_mask:
            values = self._sparse_map[_pix + self._cov_map[ipnest_cov], :]
        else:
            values = self._sparse_map[_pix + self._cov_map[ipnest_cov]]

        if valid_mask:
            if self._is_rec_array:
                return (values[self._primary] != self._sentinel)
            elif self._is_wide_mask:
                return _wide_mask_any(values)
            else:
                return (values != self._sentinel)
        else:
            # Just return the values
            return values

    def check_bits_pos(self, ra_or_theta, dec_or_phi, bits, lonlat=True, n_threads=1):
        """
        Check the bits at the map for an array of positions.  Positions may be
        theta/phi co-latitude and longitude in radians, or longitude and
        latitude in degrees.

        Parameters
        ----------
        ra_or_theta : `float`, array-like
           Angular coordinates of points on a sphere.
        dec_or_phi : `float`, array-like
           Angular coordinates of points on a sphere.
        lonlat : `bool`, optional
           If True, input angles are longitude and latitude in degrees.
           Otherwise, they are co-latitude and longitude in radians.
        bits : `list`
           List of bits to check
        n_threads : `int`, optional
           Number of threads to use for the conversion of the positions.

        Returns
        -------
        bit_flags : `np.ndarray`
           Array of `np.bool_` flags on whether any of the input bits were
           set
        """
        return self.check_bits_pix(hpg.angle_to_pixel(self._nside_sparse,
                                                      ra_or_theta,
                                                      dec_or_phi,
                                                      lonlat=lonlat,
                                                      n_threads=n_threads),
                                   bits)

    def check_bits_pix(self, pixels, bits, nest=True):
        """
        Check the bits at the map for a set of pixels.

        Parameters
        ----------
        pixels : `np.ndarray`
           Integer array of healpix pixels.
        nest : `bool`, optional
           Are the pixels in nest scheme?  Default is True.
        bits : `list`
           List of bits to check

        Returns
        -------
        bit_flags : `np.ndarray`
           Array of `np.bool_` flags on whether any of the input bits were
           set
        """
        values = self.get_values_pix(np.atleast_1d(pixels), nest=nest)

        bit_value = _bitvals_to_packed_array(bits, self._wide_mask_maxbits)
        return _wide_mask_any(values, bit_value=bit_value)

    @property
    def sentinel(self):
        """
        Get the sentinel of the map.
        """
        return self._sentinel

    @property
    def dtype(self):
        """
        get the dtype of the map
        """
        return self._sparse_map.dtype

    @property
    def coverage_map(self):
        """
        Get the fractional area covered by the sparse map
        in the resolution of the coverage map

        Returns
        -------
        cov_map : `np.ndarray`
           Float array of fractional coverage of each pixel
        """

        fracdet = self.fracdet_map(self.nside_coverage)

        return fracdet[:]

    @property
    def coverage_mask(self):
        """
        Get the boolean mask of the coverage map.

        Returns
        -------
        cov_mask : `np.ndarray`
           Boolean array of coverage mask.
        """
        return self._cov_map.coverage_mask

    def fracdet_map(self, nside):
        """
        Get the fractional area covered by the sparse map at an arbitrary resolution.
        This output fracdet_map counts the fraction of "valid" sub-pixels (those that
        are not equal to the sentinel value) at the desired nside resolution.

        Note: You should not compute the fracdet_map of an existing fracdet_map.  To
        get a fracdet_map at a lower resolution, use the degrade method with the
        default "mean" reduction.

        Parameters
        ----------
        nside : `int`
           Healpix nside for fracdet map.  Must not be greater than sparse
           resolution or less than coverage resolution.

        Returns
        -------
        fracdet_map : `HealSparseMap`
           Fractional coverage map.
        """
        if nside > self.nside_sparse:
            raise ValueError("Cannot return fracdet_map at higher resolution than "
                             "the sparse map (nside=%d)." % (self.nside_sparse))
        if nside < self.nside_coverage:
            raise ValueError("Cannot return fractdet_map at lower resolution than "
                             "the coverage map (nside=%d)." % (self.nside_coverage))

        # This code is essentially a unification of coverage_map() and degrade()
        # to get the fracdet_coverage in a single step
        coverage_pixels_ordered, nfine_per_nside, n_valid_arr = _n_valid_per_pix(self, nside, True)

        fracdet = n_valid_arr.astype(np.float64) / nfine_per_nside

        fracdet_cov_map = HealSparseCoverage.make_from_pixels(
            self.nside_coverage,
            nside,
            coverage_pixels_ordered,
        )

        # The sentinel for a fracdet_map is 0.0, no coverage.
        return HealSparseMap(cov_map=fracdet_cov_map, sparse_map=fracdet,
                             nside_sparse=nside, primary=self._primary,
                             sentinel=0.0)

    @property
    def nside_coverage(self):
        """
        Get the nside of the coverage map

        Returns
        -------
        nside_coverage : `int`
        """
        return self._cov_map.nside_coverage

    @property
    def nside_sparse(self):
        """
        Get the nside of the sparse map

        Returns
        -------
        nside_sparse : `int`
        """

        return self._nside_sparse

    @property
    def primary(self):
        """
        Get the primary field

        Returns
        -------
        primary : `str`
        """

        return self._primary

    @property
    def is_integer_map(self):
        """
        Check that the map is an integer map.

        Note that boolean maps (including bit-packed maps) are considered
        integer maps; use ``dtype == np.bool_`` to distinguish them.

        Returns
        -------
        is_integer_map : `bool`
        """

        if self._is_rec_array:
            return False

        return issubclass(self._sparse_map.dtype.type, (np.integer, np.bool_))

    @property
    def is_unsigned_map(self):
        """
        Check that the map is an unsigned integer map

        Returns
        -------
        is_unsigned_map : `bool`
        """

        if self._is_rec_array:
            return False

        return issubclass(self._sparse_map.dtype.type, np.unsignedinteger)

    @property
    def is_wide_mask_map(self):
        """
        Check that the map is a wide mask

        Returns
        -------
        is_wide_mask_map : `bool`
        """
        return self._is_wide_mask

    @property
    def is_bit_packed_map(self):
        """
        Check that the map is a bit-packed mask.

        Returns
        -------
        is_bit_packed_map : `bool`
        """
        return self._is_bit_packed

    @property
    def wide_mask_width(self):
        """
        Get the width of the wide mask

        Returns
        -------
        wide_mask_width : `int`
           Width of wide mask array.  0 if not wide mask.
        """
        return self._wide_mask_width

    @property
    def wide_mask_maxbits(self):
        """
        Get the maximum number of bits stored in the wide mask.

        Returns
        -------
        wide_mask_maxbits : `int`
           Maximum number of bits.  0 if not wide mask.
        """
        if self._is_wide_mask:
            return self._wide_mask_maxbits
        else:
            return 0

    @property
    def is_rec_array(self):
        """
        Check that the map is a recArray map.

        Returns
        -------
        is_rec_array : `bool`
        """

        return self._is_rec_array

    @property
    def metadata(self):
        """
        Return the metadata dict.

        Returns
        -------
        metadata : `dict`
        """
        return self._metadata

    @metadata.setter
    def metadata(self, metadata):
        """
        Set the metadata dict.

        This ensures that the keys conform to FITS standard (<=8 char string,
        all caps.)

        Parameters
        ----------
        metadata : `dict`
        """
        if metadata is None:
            self._metadata = metadata
        else:
            if not isinstance(metadata, dict):
                try:
                    metadata = dict(metadata)
                except ValueError:
                    raise ValueError("Could not convert metadata to dict")
            for key in metadata:
                if not isinstance(key, str):
                    raise ValueError("metadata key %s must be a string" % (str(key)))
                if not key.isupper():
                    raise ValueError("metadata key %s must be all upper case" % (key))

            self._metadata = metadata

    def generate_healpix_map(self, nside=None, reduction='mean', key=None, nest=True):
        """
        Generate the associated healpix map

        if nside is specified, then reduce to that nside

        Parameters
        ----------
        nside : `int`
            Output nside resolution parameter (should be a multiple of 2). If
            not specified the output resolution will be equal to the parent's
            sparsemap nside_sparse
        reduction : `str`
            If a change in resolution is requested, this controls the method to
            reduce the map computing the "mean", "median", "std", "max", "min",
            "sum" or "prod" (product)  of the neighboring pixels to compute the
            "degraded" map.
        key : `str`
            If the parent HealSparseMap contains recarrays, key selects the
            field that will be transformed into a HEALPix map.
        nest : `bool`, optional
            Output healpix map should be in nest format?

        Returns
        -------
        hp_map : `np.ndarray`
            Output HEALPix map with the requested resolution.
        """
        # If no nside is passed, we generate a map with the same resolution as the original
        if nside is None:
            nside = self._nside_sparse

        if self._is_rec_array:
            if key is None:
                raise ValueError('key should be specified for HealSparseMaps including `recarray`')
            else:
                # We only need a copy if we are degrading, so that pixels
                # that are not valid are set to the sentinel.
                single_map = self.get_single(key, copy=(nside < self._nside_sparse))
        elif self._is_wide_mask:
            raise NotImplementedError("Cannot make healpix map out of wide_mask")
        else:
            single_map = self

        # If we're degrading, let that code do the datatyping
        if nside < self._nside_sparse:
            # degrade to new resolution
            single_map = single_map.degrade(nside, reduction=reduction)
        elif nside > self._nside_sparse:
            raise ValueError("Cannot generate HEALPix map with higher resolution than the original.")

        # Check to see if we have an integer or boolean map.
        if issubclass(single_map._sparse_map.dtype.type, (np.integer, np.bool_, bool)):
            dtypeOut = np.float64
        else:
            dtypeOut = single_map._sparse_map.dtype

        # Create an empty HEALPix map, filled with UNSEEN values
        hp_map = np.full(hpg.nside_to_npixel(nside), hpg.UNSEEN, dtype=dtypeOut)

        nfine_per_cov = single_map._cov_map.nfine_per_cov

        # Converting to ring uses several index arrays, so use smaller chunks.
        chunk_size = self._valid_pixels_chunk_size if nest else self._pixel_chunk_size

        for s, cov_pixels in single_map._iter_valid_chunks(chunk_size=chunk_size):
            values = np.asarray(single_map._sparse_map[s])
            valid_mask = single_map._valid_mask_slice(s)
            if single_map._is_view:
                # The valid pixels are also determined by the primary key.
                valid_mask &= self._valid_mask_slice(s)

            if not nest:
                pixels = single_map._valid_pixels_slice(s, cov_pixels, valid_mask=valid_mask)
                hp_map[hpg.nest_to_ring(nside, pixels)] = values[valid_mask]
            elif len(cov_pixels) == 1:
                # This may be part of a coverage pixel.
                start = cov_pixels[0]*nfine_per_cov + (s.start % nfine_per_cov)
                np.copyto(hp_map[start: start + len(values)], values, where=valid_mask)
            else:
                # Copy a set of full coverage pixels.
                values = values.astype(dtypeOut)
                values[~valid_mask] = hpg.UNSEEN
                hp_map.reshape((-1, nfine_per_cov))[cov_pixels] = values.reshape((-1, nfine_per_cov))

        return hp_map

    @property
    def valid_pixels(self):
        """
        Get an array of valid pixels in the sparse map.

        Returns
        -------
        valid_pixels : `np.ndarray`
        """
        # First pass: count the valid pixels in each chunk so that the
        # output may be allocated once.  We do not use the n_valid cache
        # here because there are ways to modify a map without resetting it.
        # The pixels from the first chunks are kept (up to a limit) so that
        # sparsely populated maps only need a single pass.
        counts = []
        kept_pixels = []
        n_kept = 0
        for s, cov_pixels in self._iter_valid_chunks():
            if self._is_bit_packed and not self._sentinel:
                # Counting does not require unpacking the bits.
                valid_mask = None
                count = int(self._sparse_map[s].sum())
            else:
                valid_mask = self._valid_mask_slice(s)
                count = int(np.count_nonzero(valid_mask))
            counts.append(count)
            if count > 0 and (n_kept + count) <= self._valid_pixels_keep_size:
                kept_pixels.append(self._valid_pixels_slice(s, cov_pixels, valid_mask=valid_mask))
                n_kept += count
            else:
                kept_pixels.append(None)

        self._n_valid = int(np.sum(counts, dtype=np.int64))

        valid_pixels = np.zeros(self._n_valid, dtype=np.int64)
        if self._n_valid == 0:
            return valid_pixels

        # Second pass: fill the output, recomputing pixels that were not kept.
        ctr = 0
        for count, kept, (s, cov_pixels) in zip(counts, kept_pixels, self._iter_valid_chunks()):
            if count == 0:
                continue
            if kept is None:
                kept = self._valid_pixels_slice(s, cov_pixels)
            valid_pixels[ctr: ctr + count] = kept
            ctr += count

        return valid_pixels

    def _valid_pixels_slice(self, s, cov_pixels, valid_mask=None):
        """
        Get the valid pixels in a slice of the sparse map.

        Parameters
        ----------
        s : `slice`
            Slice of the sparse map, from `_iter_valid_chunks`.
        cov_pixels : `np.ndarray`
            Coverage pixels in the slice, from `_iter_valid_chunks`.
        valid_mask : `np.ndarray`, optional
            Pre-computed valid mask for the slice.

        Returns
        -------
        valid_pixels : `np.ndarray`
        """
        nfine_per_cov = self._cov_map.nfine_per_cov

        if valid_mask is None:
            valid_mask = self._valid_mask_slice(s)
        inds = np.flatnonzero(valid_mask)
        # Convert from index in the chunk to pixel number.  Chunks either
        # contain an integer number of coverage pixels, or are within
        # a single coverage pixel.
        block_offset = (s.start % nfine_per_cov) if len(cov_pixels) == 1 else 0
        block = inds // nfine_per_cov

        return cov_pixels[block]*nfine_per_cov + (inds - block*nfine_per_cov) + block_offset

    def _iter_valid_chunks(self, chunk_size=None):
        """
        Iterate over chunks of the sparse map (excluding the overflow
        coverage pixel), in memory order.

        Parameters
        ----------
        chunk_size : `int`, optional
            Number of pixels per chunk.  Default is `_valid_pixels_chunk_size`.

        Yields
        ------
        s : `slice`
            Slice of the sparse map.
        cov_pixels : `np.ndarray`
            Coverage pixels contained in the slice.
        """
        nfine_per_cov = self._cov_map.nfine_per_cov
        block_to_cov_index = self._cov_map._block_to_cov_index
        if chunk_size is None:
            chunk_size = self._valid_pixels_chunk_size

        if nfine_per_cov <= chunk_size:
            # Each chunk is an integer number of coverage pixels.
            blocks_per_chunk = chunk_size // nfine_per_cov
            for block_start in range(0, len(block_to_cov_index), blocks_per_chunk):
                cov_pixels = block_to_cov_index[block_start: block_start + blocks_per_chunk]
                start = (block_start + 1)*nfine_per_cov
                yield slice(start, start + len(cov_pixels)*nfine_per_cov), cov_pixels
        else:
            # Each chunk is within a single coverage pixel.
            for block, cov_pix in enumerate(block_to_cov_index):
                block_stop = (block + 2)*nfine_per_cov
                for offset in range(0, nfine_per_cov, chunk_size):
                    start = (block + 1)*nfine_per_cov + offset
                    yield (slice(start, min(start + chunk_size, block_stop)),
                           block_to_cov_index[block: block + 1])

    def _valid_mask_slice(self, s):
        """
        Get a boolean mask of valid elements for a slice of the sparse map.

        Parameters
        ----------
        s : `slice`
            Slice of the sparse map.

        Returns
        -------
        valid_mask : `np.ndarray`
        """
        if self._is_rec_array:
            return (self._sparse_map[self._primary][s] != self._sentinel)
        elif self._is_wide_mask:
            return _wide_mask_any(self._sparse_map[s, :], sentinel=self._sentinel)
        elif self._is_bit_packed:
            return (np.asarray(self._sparse_map[s]) != self._sentinel)
        else:
            return (self._sparse_map[s] != self._sentinel)

    def _count_valid_slice(self, s):
        """
        Count the number of valid elements in a slice of the sparse map.

        Parameters
        ----------
        s : `slice`
            Slice of the sparse map.

        Returns
        -------
        n_valid : `int`
        """
        if self._is_bit_packed and not self._sentinel:
            # This does not require unpacking the bits.
            return int(self._sparse_map[s].sum())
        else:
            return int(np.count_nonzero(self._valid_mask_slice(s)))

    def valid_pixels_pos(self, lonlat=True, return_pixels=False, n_threads=1):
        """
        Get an array with the position of valid pixels in the sparse map.

        Parameters
        ----------
        lonlat: `bool`, optional
            If True, input angles are longitude and latitude in degrees.
            Otherwise, they are co-latitude and longitude in radians.
        return_pixels: `bool`, optional
            If true, return valid_pixels / co-lat / co-lon or
            valid_pixels / lat / lon instead of lat / lon
        n_threads : `int`, optional
            Number of threads to use for the conversion to positions.

        Returns
        -------
        positions : `tuple`
            By default it will return a tuple of the form (`theta`, `phi`) in radians
            unless `lonlat = True`, for which it will return (`ra`, `dec`) in degrees.
            If `return_pixels = True`, valid_pixels will be returned as first element
            in tuple.
        """
        valid_pixels = self.valid_pixels
        lon, lat = hpg.pixel_to_angle(self.nside_sparse, valid_pixels, lonlat=lonlat, n_threads=n_threads)

        if return_pixels:
            return (valid_pixels, lon, lat)
        else:
            return (lon, lat)

    @property
    def n_valid(self):
        """
        Get the number of valid pixels in the map.

        Returns
        -------
        n_valid : `int`
        """
        if self._n_valid is not None:
            # This has been cached.
            return self._n_valid

        if self._is_bit_packed:
            # TODO: This will need to be updated if we allow True sentinel.
            n_valid = self._sparse_map.sum()
        else:
            # This is computed in chunks to limit the memory used by
            # temporary arrays.
            n_valid = sum(self._count_valid_slice(s) for s, _ in self._iter_valid_chunks())

        self._n_valid = n_valid
        return n_valid

    def iter_valid_pixels_by_covpix(self):
        """
        Generator to get valid_pixels associated with each coverage pixel,
        yielded one coverage pixel at a time.

        Yields
        ------
        single_pixel_valid_pixels : `np.ndarray`

        Examples
        --------
        >>> for valid_pixels in m.iter_valid_pixels_by_covpix():
        ...     print(valid_pixels)
        """
        cov_pixels, = np.where(self._cov_map.coverage_mask)

        for cov_pix in cov_pixels:
            yield self.valid_pixels_single_covpix(cov_pix)

    def valid_pixels_single_covpix(self, cov_pix):
        """Get an array with the valid pixels in a single coverage pixel.

        This uses much less memory than a full valid_pixels list for large
        maps.

        Parameters
        ----------
        cov_pix : `int`
            Coverage pixel to get valid pixels.

        Returns
        -------
        valid_pixels : `np.ndarray`
            Array of valid pixels in the given coverage pixel.
        """
        # Check if this is in the coverage mask.
        if not self.coverage_mask[cov_pix]:
            return np.asarray([], dtype=np.int64)

        # This is the start of the coverage pixel slice.
        start = (self._cov_map[cov_pix] +
                 self._cov_map.nfine_per_cov*cov_pix)
        s = slice(start, start + self._cov_map.nfine_per_cov)

        valid_pixel_inds = np.flatnonzero(self._valid_mask_slice(s))

        # We need to get the correct offsets for our valid pixel subset.
        return (valid_pixel_inds -
                self._cov_map[self._cov_map.cov_pixels_from_index(start)] +
                start)

    def get_valid_area(self, degrees=True):
        """
        Get the area covered by valid pixels

        Parameters
        ----------
        degrees : `bool` If True (default) returns the area in square degrees,
        if False it returns the area in steradians

        Returns
        -------
        valid_area : `float`
        """
        return self.n_valid*hpg.nside_to_pixel_area(self._nside_sparse, degrees=degrees)

    def _degrade(self, nside_out, reduction='mean', weights=None):
        """
        Auxiliary method to reduce the resolution, i.e., increase the pixel size
        of a given sparse map (which is called by `degrade`).

        Parameters
        ----------
        nside_out : `int`
           Output Nside resolution parameter.
        reduction : `str`
           Reduction method (mean, median, std, max, min, and, or, sum, prod, wmean).
        weights : `healSparseMap`
           If the reduction is `wmean` this is the map with the weights to use.
           It should have the same characteristics as the original map.

        Returns
        -------
        healSparseMap : `HealSparseMap`
           New map, at the desired resolution.
        """
        if self._nside_sparse < nside_out:
            raise ValueError('nside_out should be smaller than nside for the sparse_map.')
        # Count the number of filled pixels in the coverage mask
        npop_pix = np.count_nonzero(self.coverage_mask)
        # Number of output pixels per coverage pixel.
        nout_per_cov = 2**_compute_bitshift(self.nside_coverage, nside_out)
        # Number of input pixels per output pixel.
        nsub = 2**_compute_bitshift(nside_out, self._nside_sparse)

        # Check weights and add guards
        weight_sparse_map = None
        if weights is not None:
            if reduction != 'wmean':
                warnings.warn('Weights only used with wmean reduction.  Ignoring weights.',
                              UserWarning)
            else:
                # Check format/size of weight-map here.
                if not isinstance(weights, HealSparseMap):
                    raise ValueError("weights must be a HealSparseMap.")
                if weights.is_rec_array or weights.is_wide_mask_map or weights.is_integer_map:
                    raise ValueError("weights must be a floating-point map.")
                # The weights must have the same memory layout as this map;
                # the valid pixels are compared chunk-by-chunk below.
                bad_map = ((weights.nside_sparse != self.nside_sparse) or
                           (weights.nside_coverage != self.nside_coverage) or
                           (len(weights._sparse_map) != len(self._sparse_map)) or
                           (not np.array_equal(weights._cov_map[:], self._cov_map[:])))
                if bad_map:
                    raise ValueError('weights dimensions must be the same as this map.')

                weight_sparse_map = weights._sparse_map
        elif reduction == 'wmean':
            raise ValueError('Must specify weights when using wmean reduction.')
        # At this point, the weight map has been checked and will only be used if
        # the reduction is set to wmean.

        # Set up the output type for each kind of map.
        sparse_map_out = None
        nout_total = (npop_pix + 1)*nout_per_cov

        if self._is_wide_mask:
            if reduction not in ['and', 'or']:
                raise NotImplementedError('Cannot degrade a wide_mask map with this \
                reduction operation, try and/or.')
            nbits = self._sparse_map.shape[1]
            sentinel_out = self._sentinel
            mode = 'wide'
        elif self._is_rec_array:
            dtype = []
            sentinel_out = hpg.UNSEEN
            # We should avoid integers
            for key, value in self._sparse_map.dtype.fields.items():
                if issubclass(self._sparse_map[key].dtype.type, np.integer):
                    dtype.append((key, np.float64))
                else:
                    dtype.append((key, value[0]))
            # Allocate new map
            sparse_map_out = np.zeros(nout_total, dtype=dtype)
            mode = 'recarray'
        elif self.is_integer_map and (reduction in ['and', 'or']):
            # This includes boolean maps.
            sentinel_out = self._sentinel
            mode = 'bitwise'
        else:
            if issubclass(self._sparse_map.dtype.type, (np.integer, np.bool_)):
                aux_dtype = np.float64
            else:
                aux_dtype = self._sparse_map.dtype
            sentinel_out = hpg.UNSEEN
            mode = 'numeric'

        # Each output pixel corresponds to a contiguous run of nsub input
        # pixels, so we can process any contiguous run of output pixels
        # independently.
        nout_chunk = max(1, self._degrade_chunk_size // nsub)

        for out_start in range(0, nout_total, nout_chunk):
            out_stop = min(out_start + nout_chunk, nout_total)
            n_out = out_stop - out_start
            in_slice = slice(out_start*nsub, out_stop*nsub)

            if weight_sparse_map is not None:
                # Set to zero weight those pixels that are not observed.
                # This is a copy so the weights map is not modified.
                weight_values = weight_sparse_map[in_slice].copy()
                weight_invalid = (weight_values == weights._sentinel)
                if self._is_rec_array:
                    self_invalid = (self._sparse_map[self._primary][in_slice] == self._sentinel)
                else:
                    self_invalid = (self._sparse_map[in_slice] == self._sentinel)
                if not np.array_equal(weight_invalid, self_invalid):
                    raise ValueError('weights dimensions must be the same as this map.')
                weight_values[weight_invalid] = 0.0
                weight_values = weight_values.reshape((1, n_out, nsub))
            else:
                weight_values = None

            if mode == 'wide':
                aux = self._sparse_map[in_slice, :].reshape((1, n_out, nsub, nbits))
                chunk_out = reduce_array(aux, reduction=reduction, axis=2).reshape((-1, nbits))
            elif mode == 'recarray':
                # Work with RecArray (we have to change the resolution to all maps...)
                bad = (self._sparse_map[self._primary][in_slice] == self._sentinel)
                for key in sparse_map_out.dtype.names:
                    aux = self._sparse_map[key][in_slice].astype(np.float64)
                    aux[bad] = np.nan
                    aux = aux.reshape((1, n_out, nsub))
                    # Perform the reduction operation (check utils.reduce_array)
                    aux = reduce_array(aux, reduction=reduction, weights=weight_values)
                    # Transform back to sentinel value
                    aux[np.isnan(aux)] = sentinel_out
                    sparse_map_out[key][out_start: out_stop] = aux
                continue
            elif mode == 'bitwise':
                aux = self._sparse_map[in_slice].reshape((1, n_out, nsub))
                chunk_out = _reduce_bitwise(aux, reduction, self._sentinel)
            else:
                chunk = self._sparse_map[in_slice]
                aux = chunk.astype(aux_dtype)
                aux[chunk == self._sentinel] = np.nan
                aux = aux.reshape((1, n_out, nsub))
                aux = reduce_array(aux, reduction=reduction, weights=weight_values)
                # NaN are converted to UNSEEN
                aux[np.isnan(aux)] = sentinel_out
                chunk_out = aux

            if sparse_map_out is None:
                # The output datatype depends on the reduction (and weights),
                # so we allocate based on the first chunk.
                if mode == 'wide':
                    sparse_map_out = np.zeros((nout_total, nbits), dtype=chunk_out.dtype)
                else:
                    sparse_map_out = np.zeros(nout_total, dtype=chunk_out.dtype)

            sparse_map_out[out_start: out_stop] = chunk_out

        # The coverage index map is now offset, we have to build a new one
        # Note that we need to keep the same order of the coverage map
        new_cov_map = HealSparseCoverage.make_from_pixels(self.nside_coverage,
                                                          nside_out,
                                                          self._cov_map._block_to_cov_index)
        return HealSparseMap(cov_map=new_cov_map, sparse_map=sparse_map_out,
                             nside_sparse=nside_out, primary=self._primary, sentinel=sentinel_out)

    def _degrade_bit_packed(self, nside_out, reduction='mean'):
        """
        Auxiliary method to reduce the resolution of a bit-packed map (which
        is called by `degrade`).

        All the valid pixels in a bit-packed map are `True`, so every
        reduction can be computed from the number of valid pixels in each
        output pixel, without unpacking the map.

        Parameters
        ----------
        nside_out : `int`
           Output Nside resolution parameter. Must be at least nside_coverage.
        reduction : `str`
           Reduction method (mean, median, std, max, min, and, or, sum, prod).

        Returns
        -------
        healSparseMap : `HealSparseMap`
           New map, at the desired resolution.  This is a boolean map (not
           bit-packed) for the and/or reductions, and a floating-point map
           otherwise.
        """
        dtype_out = np.float64
        sentinel_out = hpg.UNSEEN
        # The value of any output pixel with at least one valid pixel; this is
        # None if the value depends on the number of valid pixels.
        valid_value = None
        if reduction in ('mean', 'median', 'max', 'min', 'prod'):
            valid_value = 1.0
        elif reduction == 'std':
            valid_value = 0.0
        elif reduction == 'sum':
            pass
        elif reduction in ('and', 'or'):
            dtype_out = np.bool_
            sentinel_out = False
        elif reduction == 'wmean':
            raise ValueError('Must specify weights when using wmean reduction.')
        else:
            raise ValueError('Reduction method %s not recognized.' % reduction)

        nfine_per_cov = self._cov_map.nfine_per_cov
        # Number of output pixels per coverage pixel.
        nout_per_cov = 2**_compute_bitshift(self.nside_coverage, nside_out)
        # Number of input pixels per output pixel.
        nsub = nfine_per_cov // nout_per_cov

        # Each row is one coverage pixel; the first is the overflow.
        packed_blocks = self._sparse_map.data_array.reshape((-1, nfine_per_cov // 8))

        # The output coverage pixels are in healpix order.
        block_to_cov_index = self._cov_map._block_to_cov_index
        blocks = np.argsort(block_to_cov_index) + 1
        # Coverage pixels with no valid pixels are not in the output.
        blocks = blocks[np.any(packed_blocks, axis=1)[blocks]]

        cov_map_out = HealSparseCoverage.make_from_pixels(self.nside_coverage,
                                                          nside_out,
                                                          block_to_cov_index[blocks - 1])
        sparse_map_out = np.empty((blocks.size + 1)*nout_per_cov, dtype=dtype_out)
        # Set the overflow pixels.
        sparse_map_out[: nout_per_cov] = sentinel_out

        nblock_chunk = max(1, self._degrade_chunk_size // nfine_per_cov)

        for start in range(0, blocks.size, nblock_chunk):
            blocks_chunk = blocks[start: start + nblock_chunk]
            packed = _PackedBoolArray(data_buffer=packed_blocks[blocks_chunk].ravel())
            counts = packed.sum(shape=(blocks_chunk.size*nout_per_cov, nsub), axis=1)

            out = sparse_map_out[(start + 1)*nout_per_cov: (start + 1 + blocks_chunk.size)*nout_per_cov]
            if reduction == 'or':
                out[:] = (counts > 0)
            elif reduction == 'and':
                out[:] = (counts == nsub)
            else:
                out[:] = counts if reduction == 'sum' else valid_value
                out[counts == 0] = sentinel_out

        return HealSparseMap(cov_map=cov_map_out, sparse_map=sparse_map_out,
                             nside_sparse=nside_out, sentinel=sentinel_out)

    def degrade(self, nside_out, reduction='mean', weights=None):
        """
        Decrease the resolution of the map, i.e., increase the pixel size.

        Parameters
        ----------
        nside_out : `int`
            Output nside resolution parameter.
        reduction : `str`, optional
            Reduction method (mean, median, std, max, min, and, or, sum, prod, wmean).
            For boolean maps (including bit-packed), and/or will return a
            boolean map. All pixels must be `True` for the ``and`` reduction,
            so any pixels that are not valid will yield `False`.
            Similarly, for integer maps any pixels that are not valid are
            treated as having no bits set for the and/or reductions; if none
            of the pixels are valid the output is set to the sentinel.
            For all other reductions, output pixels that do not contain any
            valid pixels are set to `UNSEEN`.
        weights : `HealSparseMap`, optional
            If the reduction is `wmean` this is the map with the weights to use.
            It should have the same characteristics as the original map.

        Returns
        -------
        healSparseMap : `HealSparseMap`
           New map, at the desired resolution.
        """
        if nside_out > self._nside_sparse:
            raise ValueError("To increase the resolution of the map, use ``upgrade``.")
        elif nside_out == self._nside_sparse:
            # This is a no-op.
            return self

        if self._is_bit_packed:
            if weights is not None:
                raise NotImplementedError("Map degrading with weights is not supported for bit_packed maps.")
            elif nside_out < self.nside_coverage:
                raise NotImplementedError(
                    "Map degrading below nside_coverage is not supported for bit_packed maps.",
                )

            return self._degrade_bit_packed(nside_out, reduction=reduction)

        if nside_out < self.nside_coverage:
            # The way we do the reduction requires nside_out to be >= nside_coverage
            # we allocate a new map with the required nside_out
            # CAUTION: This may require a lot of memory!!
            warnings.warn("`nside_out` < `nside_coverage`. \
                            Allocating new map with nside_coverage=nside_out",
                          ResourceWarning)
            sparse_map_out = HealSparseMap.make_empty_like(self,
                                                           nside_coverage=nside_out)
            if weights is not None:
                wgt_valid = weights.valid_pixels
                _weights = HealSparseMap.make_empty_like(weights, nside_coverage=nside_out)
                _weights[wgt_valid] = weights[wgt_valid]
                weights = _weights
            valid_pixels = self.valid_pixels
            sparse_map_out[valid_pixels] = self[valid_pixels]
            sparse_map_out = sparse_map_out._degrade(nside_out, reduction=reduction, weights=weights)
        else:
            # Regular degrade
            sparse_map_out = self._degrade(nside_out,
                                           reduction=reduction,
                                           weights=weights)

        return sparse_map_out

    def upgrade(self, nside_out):
        """
        Increase the resolution of the map, i.e., decrease the pixel size.

        All covering pixels will be duplicated at the higher resolution.

        Parameters
        ----------
        nside_out : `int`
            Output nside resolution parameter.

        Returns
        -------
        healSparseMap : `HealSparseMap`
            New map, at the desired resolution.
        """
        if self._nside_sparse >= nside_out:
            raise ValueError("To decrease the resolution of the map, use ``degrade``.")

        if self._is_wide_mask:
            raise NotImplementedError("Upgrading wide masks is not supported.")
        elif self._is_bit_packed:
            raise NotImplementedError("Upgrading bit_packed maps is not yet supported.")

        # Make an order preserving coverage map.
        new_cov_map = HealSparseCoverage.make_from_pixels(self.nside_coverage,
                                                          nside_out,
                                                          self._cov_map._block_to_cov_index)
        # And a new sparse map
        bit_shift = _compute_bitshift(self._nside_sparse, nside_out)
        nout_per_self = 2**bit_shift
        # Nest maps at higher resolution are just repeats of the same values
        new_sparse_map = np.repeat(self._sparse_map, nout_per_self)

        return HealSparseMap(cov_map=new_cov_map, sparse_map=new_sparse_map,
                             nside_sparse=nside_out, primary=self._primary,
                             sentinel=self._sentinel)

    def apply_mask(self, mask_map, mask_bits=None, mask_bit_arr=None, invert=False, in_place=True):
        """
        Apply an integer or boolean mask to the map.

        For an integer mask, all pixels in the mask that have any bits in
        ``mask_bits`` set (or any positive value if ``mask_bits`` is None)
        will be set to the sentinel value in the output map.

        For a boolean mask (bit-packed or not), by default pixels where
        the mask is `True` are kept, and pixels where the mask is `False`
        are set to the sentinel value in the output map.  Note that this
        means that all pixels outside the coverage of the boolean mask
        will be cleared.  If ``invert`` is True, then pixels where the
        mask is `True` are set to the sentinel value, and all other pixels
        (including those outside the coverage of the boolean mask)
        are kept.  In general, pixels outside the coverage of a mask are
        treated as having the sentinel value of the mask.

        Parameters
        ----------
        mask_map : `HealSparseMap`
           Integer or boolean mask to apply to the map.  The nside of
           the mask must be less than or equal to the nside of the map.
        mask_bits : `int`, optional
           Bits to be treated as bad in the mask_map.
           Default is None (all positive pixels are masked).
           Not allowed for boolean or wide masks.
        mask_bit_arr : `list` or `np.ndarray`, optional
           Array of bit values, used if mask_map is a wide_mask_map.
        invert : `bool`, optional
           Only for boolean masks: clear the pixels where the mask is
           `True` instead of where it is `False`.  With the default
           `False` sentinel, pixels outside the coverage of the mask are
           not cleared.  Default is False.
        in_place : `bool`, optional
           Apply operation in place.  Default is True

        Returns
        -------
        masked_map : `HealSparseMap`
           self if in_place is True, a new copy otherwise
        """
        is_bool_mask = (mask_map.dtype == np.bool_)

        if not is_bool_mask and not mask_map.is_integer_map:
            raise RuntimeError("Can only apply a mask_map that is an integer or boolean map.")
        if is_bool_mask and (mask_bits is not None or mask_bit_arr is not None):
            raise RuntimeError("Cannot use mask_bits or mask_bit_arr with a boolean mask_map.")
        if invert and not is_bool_mask:
            raise RuntimeError("Can only use invert with a boolean mask_map.")
        if mask_bits is not None and mask_map.is_wide_mask_map:
            raise RuntimeError("Cannot use mask_bits with wide_mask_map.")
        if mask_map.nside_sparse > self._nside_sparse:
            raise ValueError("The nside of mask_map must be less than or equal to the nside "
                             "of the map; please degrade the mask_map first.")

        if mask_map.is_wide_mask_map and mask_bit_arr is not None:
            bit_value = _bitvals_to_packed_array(mask_bit_arr, mask_map._wide_mask_maxbits)
        else:
            bit_value = None

        def _bad_from_mask_values(values):
            # Return a boolean array of pixels to be cleared, given an
            # array of mask values.
            if is_bool_mask:
                if invert:
                    return np.asarray(values)
                else:
                    return ~np.asarray(values)
            elif mask_map.is_wide_mask_map:
                return _wide_mask_any(values, bit_value=bit_value)
            elif mask_bits is None:
                return values > 0
            else:
                return (values & mask_bits) > 0

        # Determine if pixels outside the coverage of the mask are bad
        # (e.g. a boolean mask with a False sentinel).
        if mask_map.is_wide_mask_map:
            sentinel_values = np.zeros((1, mask_map._wide_mask_width), dtype=mask_map.dtype)
            sentinel_values[:] = mask_map._sentinel
        else:
            sentinel_values = np.asarray([mask_map._sentinel], dtype=mask_map.dtype)
        uncovered_is_bad = bool(_bad_from_mask_values(sentinel_values)[0])

        if in_place:
            new_map = self
        else:
            new_map = self.__copy__()

        # Invalidate the n_valid cache.
        new_map._n_valid = None

        sparse_map = new_map._sparse_map
        new_value = sparse_map[0]

        # Number of map pixels per mask pixel is 2**bit_shift_mask.
        bit_shift_mask = _compute_bitshift(mask_map.nside_sparse, self._nside_sparse)
        mask_cov_map = mask_map._cov_map
        mask_cov_mask = mask_cov_map.coverage_mask
        mask_sparse_map = mask_map._sparse_map

        # The chunk size is a power of 2 (as is nfine_per_cov), so the
        # chunks will always be aligned with the coverage pixels.
        nfine_per_cov = self._cov_map.nfine_per_cov
        chunk_size = min(nfine_per_cov, 2**22)

        cov_pixels, = np.where(self._cov_map.coverage_mask)

        for cov_pix in cov_pixels:
            block_start = nfine_per_cov*cov_pix
            index_offset = self._cov_map[cov_pix]

            for pix_start in range(block_start, block_start + nfine_per_cov, chunk_size):
                pix_stop = pix_start + chunk_size

                # These are the mask pixels that overlap this chunk.
                mask_pix_start = pix_start >> bit_shift_mask
                mask_pix_stop = ((pix_stop - 1) >> bit_shift_mask) + 1

                mask_cov_start = mask_pix_start >> mask_cov_map.bit_shift
                mask_cov_stop = ((mask_pix_stop - 1) >> mask_cov_map.bit_shift) + 1

                if not np.any(mask_cov_mask[mask_cov_start: mask_cov_stop]):
                    # Mask has no coverage here.
                    bad = uncovered_is_bad
                else:
                    if mask_cov_stop == mask_cov_start + 1:
                        # This chunk is within one mask coverage pixel and
                        # is contiguous in the mask sparse map.
                        mask_index_start = mask_pix_start + mask_cov_map[mask_cov_start]
                        mask_slice = slice(mask_index_start,
                                           mask_index_start + mask_pix_stop - mask_pix_start)
                        if mask_map.is_wide_mask_map:
                            mask_values = mask_sparse_map[mask_slice, :]
                        else:
                            mask_values = mask_sparse_map[mask_slice]
                    else:
                        # This chunk spans multiple mask coverage pixels.
                        mask_values = mask_map.get_values_pix(
                            np.arange(mask_pix_start, mask_pix_stop),
                        )

                    bad = _bad_from_mask_values(mask_values)

                    if bad.size == 1:
                        # The full chunk is in one mask pixel.
                        bad = bool(bad[0])
                    elif bit_shift_mask > 0:
                        # Each mask pixel covers multiple map pixels; because
                        # the chunk is aligned and larger than a mask pixel
                        # this is an exact expansion.
                        bad = np.repeat(bad, 2**bit_shift_mask)

                index_slice = slice(pix_start + index_offset, pix_stop + index_offset)

                if isinstance(bad, bool):
                    if bad:
                        sparse_map[index_slice] = new_value
                elif new_map._is_bit_packed:
                    if np.any(bad):
                        # The bit-packed sentinel is always False.
                        sparse_map[index_slice] = np.asarray(sparse_map[index_slice]) & ~bad
                else:
                    # This is a view into the sparse map, and will be set
                    # in place.
                    sparse_map[index_slice][bad] = new_value

        return new_map

    def interpolate_pos(self, ra_or_theta, dec_or_phi, lonlat=True, allow_partial=False, n_threads=1):
        """
        Return the bilinear interpolation of the map using 4 nearest neighbors.

        Parameters
        ----------
        ra_or_theta : `float`, array-like
            Angular coordinates of points on a sphere.
        dec_or_phi : `float`, array-like
            Angular coordinates of points on a sphere.
        lonlat : `bool`, optional
            If True, input angles are longitude and latitude in degrees.
            Otherwise, they are co-latitude and longitude in radians.
        allow_partial : `bool`, optional
            If this is True, then unseen (not validvalid) neighbors will be
            ignored and the output value will be the weighted average of the
            valid neighbors. Otherwise, if any neighbor is not valid then
            the interpolated value will be set to UNSEEN.
        n_threads : `int`, optional
            Number of threads to use for the computation of the interpolation weights.

        Returns
        -------
        values : `np.ndarray`
            Array of interpolated values corresponding to input positions.
            The return array will always be 64-bit floats.

        Notes
        -----
        The interpolation routing works only on numeric data, and not on wide
        mask maps, recarray maps, or boolean maps.
        """
        if self._is_wide_mask:
            raise NotImplementedError("Interpolation does not run on a wide mask map.")
        elif self._is_rec_array:
            raise NotImplementedError("Interpolation does not run on a recarray map.")
        elif isinstance(self._sentinel, bool):
            raise NotImplementedError("Interpolation does not run on a boolean map.")

        a, b = np.broadcast_arrays(np.atleast_1d(ra_or_theta), np.atleast_1d(dec_or_phi))

        values = np.zeros(len(a), dtype=np.float64)

        # There are 4 neighbor pixels to look up for each position.
        chunk_size = max(1, self._pixel_chunk_size // 4)
        for start in range(0, len(a), chunk_size):
            s = slice(start, start + chunk_size)
            values[s] = self._interpolate_pos_chunk(a[s], b[s], lonlat, allow_partial, n_threads)

        return values

    def _interpolate_pos_chunk(self, a, b, lonlat, allow_partial, n_threads):
        """
        Interpolate the map for one chunk of positions.

        Parameters
        ----------
        a, b : `np.ndarray`
            Positions; see `interpolate_pos`.
        lonlat : `bool`
            Are the positions longitude/latitude?
        allow_partial : `bool`
            Ignore neighbors that are not valid?
        n_threads : `int`
            Number of threads to use for the interpolation weights.

        Returns
        -------
        values : `np.ndarray`
        """
        def _sum_neighbors(x):
            # This is faster than np.sum() along a short axis.
            return x[:, 0] + x[:, 1] + x[:, 2] + x[:, 3]

        interp_pix, interp_wgt = hpg.get_interpolation_weights(
            self.nside_sparse,
            a,
            b,
            lonlat=lonlat,
            n_threads=n_threads,
        )
        aux = self.get_values_pix(interp_pix)
        out_of_bounds = (aux == self._sentinel)
        if allow_partial:
            # Use only the neighbor pixels that are valid.
            interp_wgt[out_of_bounds] = 0.0

        weighted = aux.astype(np.float64)
        weighted *= interp_wgt
        # Any nans in the map do not contribute to the sum.
        weighted[out_of_bounds | np.isnan(weighted)] = 0.0

        values = _sum_neighbors(weighted)
        wgt_sum = _sum_neighbors(interp_wgt)

        if allow_partial:
            # Any pixel that has all bad neighbors will be UNSEEN.
            bad = (wgt_sum == 0.0)
        else:
            # Any pixel that has an out-of-bounds neighbor will be set to UNSEEN.
            bad = (out_of_bounds[:, 0] | out_of_bounds[:, 1] | out_of_bounds[:, 2] | out_of_bounds[:, 3])

        np.divide(values, wgt_sum, out=values, where=~bad)
        values[bad] = hpg.UNSEEN

        return values

    def __getitem__(self, key):
        """
        Get part of a healpix map.
        """
        if isinstance(key, str):
            if not self._is_rec_array:
                raise IndexError("HealSparseMap is not a recarray map, cannot use string index.")
            return self.get_single(key, sentinel=None)
        elif isinstance(key, numbers.Integral):
            # Get a single pixel
            # Return a single (non-array) value
            return self.get_values_pix(np.asarray([key]))[0]
        elif isinstance(key, slice):
            # Get a slice of pixels
            start = key.start if key.start is not None else 0
            stop = key.stop if key.stop is not None else hpg.nside_to_npixel(self._nside_sparse)
            step = key.step if key.step is not None else 1
            return self.get_values_pix(np.arange(start, stop, step))
        elif isinstance(key, np.ndarray):
            # Make sure that it's integers
            test_value = np.zeros(1, key.dtype)[0]
            if not is_integer_value(test_value):
                raise IndexError("Numpy array indices must be integers for __getitem__")
            return self.get_values_pix(key)
        elif isinstance(key, list):
            # Make sure that it's integers
            arr = np.atleast_1d(key)
            if len(arr) > 0:
                if not is_integer_value(arr[0]):
                    raise IndexError("List array indices must be integers for __getitem__")
            return self.get_values_pix(arr)
        else:
            raise IndexError("Illegal index type (%s) for __getitem__ in HealSparseMap." %
                             (key.__class__))

    def __setitem__(self, key, value):
        """
        Set part of a healpix map
        """
        if isinstance(key, numbers.Integral):
            # Set a single pixel
            return self.update_values_pix(np.asarray([key]), value)
        elif isinstance(key, slice):
            # Set a slice of pixels
            start = key.start if key.start is not None else 0
            stop = key.stop if key.stop is not None else hpg.nside_to_npixel(self._nside_sparse)
            step = key.step if key.step is not None else 1
            return self.update_values_pix(np.arange(start, stop, step),
                                          value)
        elif isinstance(key, np.ndarray):
            test_value = np.zeros(1, key.dtype)[0]
            if not is_integer_value(test_value):
                raise IndexError("Numpy array indices must be integers for __setitem__")
            return self.update_values_pix(key, value)
        elif isinstance(key, list):
            arr = np.atleast_1d(key)
            if len(arr) > 0 and not is_integer_value(arr[0]):
                raise IndexError("List/Tuple array indices must be integers for __setitem__")
            return self.update_values_pix(arr, value)
        elif isinstance(key, GeomBase):
            return self.update_values_pix(
                key.get_pixel_ranges(nside=self.nside_sparse),
                value,
                operation="replace",
            )
        else:
            raise IndexError("Illegal index type (%s) for __setitem__ in HealSparseMap." %
                             (key.__class__))

    def clear_pixels(self, key):
        """Clear part of a healsparse map.

        This routine will set all the pixels referenced to the sentinel value.
        This will remove them all from the map's ``valid_pixels``. Running
        ``clear_pixels`` will not expand the coverage map. This routine will
        not free any memory; for that you must run ``defragment()`` on the map.

        Calling ``clear_pixels`` is equivalent to running ``m[key] = None``.

        Parameters
        ----------
        key : `int`, `slice`, `ndarray`, `list`, or `healsparse.GeomBase`
            Key for pixels to clear.
        """
        return self.__setitem__(key, None)

    def crop(self, geom, in_place=False, defragment=True):
        """Crop a map to a geometric object.

        Parameters
        ----------
        geom : `healsparse.GeomBase`
            Instance of a healsparse geometry object.
        in_place : `bool`, optional
            If False, a cropped copy will be made. Otherwise, the map will be
            altered in place.
        defragment : `bool`, optional
            If True then the cropped map will be defragmented / compressed
            to remove empty coverage pixels.

        Returns
        -------
        cropped_map : `healsparse.HealSparseMap`
        """
        if not isinstance(geom, GeomBase):
            raise ValueError("geom must be an instance of a subclass of GeomBase.")

        if in_place:
            cropped = self
        else:
            cropped = self.copy()

        pixel_ranges = geom.get_pixel_ranges(nside=self.nside_sparse)
        cropped.clear_pixels(complement_pixel_ranges(pixel_ranges, 0, hpg.nside_to_npixel(self.nside_sparse)))

        if defragment:
            cropped.defragment(in_place=True)

        return cropped

    def get_single(self, key, sentinel=None, copy=False):
        """
        Get a single healsparse map out of a recarray map, with the ability to
        override a sentinel value.

        Parameters
        ----------
        key : `str`
           Field for the recarray
        sentinel : `int` or `float` or None, optional
           Override the default sentinel value.  Default is None (use default)

        Returns
        -------
        single_map : `HealSparseMap`
        """
        if not self._is_rec_array:
            raise TypeError("HealSparseMap is not a recarray map")

        # If we are the primary key, use the sentinel as set.  Otherwise,
        # use the default sentinel unless otherwise overridden.
        if key == self._primary:
            _sentinel = check_sentinel(self._sparse_map[key].dtype.type, self._sentinel)
        else:
            _sentinel = check_sentinel(self._sparse_map[key].dtype.type, sentinel)

        if not copy:
            # This will not copy memory which allows in-recarray assignment.
            # Problems can potentially happen with mixed type recarrays depending
            # on how they were constructed (though using make_empty should be safe).
            # However, these linked maps cannot be used to add new pixels which
            # is why there is the _is_view flag.
            return HealSparseMap(cov_map=self._cov_map,
                                 sparse_map=self._sparse_map[key],
                                 nside_sparse=self._nside_sparse, sentinel=_sentinel,
                                 _is_view=True)

        new_sparse_map = np.full_like(self._sparse_map[key], _sentinel)

        valid_indices = (self._sparse_map[self._primary] != self._sentinel)
        new_sparse_map[valid_indices] = self._sparse_map[key][valid_indices]

        return HealSparseMap(cov_map=self._cov_map, sparse_map=new_sparse_map,
                             nside_sparse=self._nside_sparse, sentinel=_sentinel)

    def get_single_covpix_map(self, covpix):
        """
        Get a healsparse map for a single coverage pixel.

        Note that this makes a copy of the data.

        Parameters
        ----------
        covpix : `int`
            Coverage pixel to copy

        Returns
        -------
        single_pixel_map : `HealSparseMap`
            Copy of map with a single coverage pixel.
        """
        nfine_per_cov = self._cov_map._nfine_per_cov

        if self._cov_map[covpix] + covpix*nfine_per_cov < nfine_per_cov:
            # Pixel is not in the coverage map; return an empty map
            return HealSparseMap.make_empty_like(self)

        new_cov_map = HealSparseCoverage.make_from_pixels(self.nside_coverage,
                                                          self._nside_sparse,
                                                          [covpix])
        if self._is_wide_mask:
            new_sparse_map = np.zeros((2*nfine_per_cov, self._wide_mask_width), dtype=self.dtype)
            # Copy overflow bin
            new_sparse_map[0: nfine_per_cov, :] = self._sparse_map[0: nfine_per_cov, :]
            # Copy the pixel
            new_sparse_map[nfine_per_cov: 2*nfine_per_cov, :] = self._sparse_map[
                self._cov_map[covpix] + covpix*nfine_per_cov:
                self._cov_map[covpix] + covpix*nfine_per_cov + nfine_per_cov, :]
        elif self._is_bit_packed:
            new_sparse_map = _PackedBoolArray(size=nfine_per_cov*2)
            new_sparse_map[nfine_per_cov: 2*nfine_per_cov] = self._sparse_map[
                self._cov_map[covpix] + covpix*nfine_per_cov:
                self._cov_map[covpix] + covpix*nfine_per_cov + nfine_per_cov]
        else:
            new_sparse_map = np.zeros(2*nfine_per_cov, dtype=self.dtype)
            # Copy overflow bin
            new_sparse_map[0: nfine_per_cov] = self._sparse_map[0: nfine_per_cov]
            # Copy the pixel
            new_sparse_map[nfine_per_cov: 2*nfine_per_cov] = self._sparse_map[
                self._cov_map[covpix] + covpix*nfine_per_cov:
                self._cov_map[covpix] + covpix*nfine_per_cov + nfine_per_cov]

        return HealSparseMap(cov_map=new_cov_map, sparse_map=new_sparse_map,
                             nside_sparse=self._nside_sparse, primary=self._primary,
                             sentinel=self._sentinel)

    def get_covpix_maps(self):
        """
        Generator to get individual maps associated with each coverage pixel,
        yielded one coverage pixel at a time.

        This routine makes a copy of the data for each individual coverage
        pixel map.

        Yields
        ------
        single_pixel_map : `HealSparseMap`

        Examples
        --------
        >>> for covpix_map in m.get_covpix_maps():
        ...     print(covpix_map.valid_pixels)
        """
        cov_pixels, = np.where(self._cov_map.coverage_mask)

        for cov_pix in cov_pixels:
            yield self.get_single_covpix_map(cov_pix)

    def astype(self, dtype, sentinel=None):
        """
        Convert sparse map to a different numpy datatype, including sentinel
        values.  If sentinel is not specified the default for the converted
        datatype is used (`UNSEEN` for float, and -MAXINT for ints).

        Parameters
        ----------
        dtype : `numpy.dtype`
            Valid numpy dtype for a single array.
        sentinel : `int` or `float`, optional
            Converted map sentinel value.

        Returns
        -------
        sparse_map : `HealSparseMap`
            New map with new data type.
        """
        if self._is_rec_array:
            raise RuntimeError("Cannot convert datatype of a recarray map.")
        elif self._is_wide_mask:
            raise RuntimeError("Cannot convert datatype of a wide mask.")

        if self._is_bit_packed:
            if dtype not in (np.bool_, bool):
                raise ValueError("Can only convert a bit-packed map to boolean map.")

            new_sparse_map = np.asarray(self._sparse_map)
            _sentinel = False
        else:
            new_sparse_map = np.zeros(self._sparse_map.shape, dtype=dtype)

            valid_pix = (self._sparse_map != self._sentinel)
            new_sparse_map[valid_pix] = self._sparse_map[valid_pix].astype(dtype)

            _sentinel = check_sentinel(new_sparse_map.dtype.type, sentinel)
            new_sparse_map[~valid_pix] = _sentinel

        return HealSparseMap(cov_map=self._cov_map, sparse_map=new_sparse_map,
                             nside_sparse=self.nside_sparse, sentinel=_sentinel)

    def as_bit_packed_map(self):
        """
        Convert map to a bit-packed mask map.

        This only maintains information on valid pixels, which will be True in
        the bit array mask.

        Returns
        -------
        bit_packed_map : `HealSparseMap`
        """
        if self._is_bit_packed:
            return self.copy()

        if (self._cov_map.nfine_per_cov % 8) != 0:
            raise ValueError("Can only create a bit_packed mask map at least two "
                             "healpix levels between coverage and mask.")

        # Need to go through coverage pixels, and copy the data into the new thing.
        # There is some fancy indexing that has to happen here.
        # The size will be the number of coverage pixels + 1 times nside
        coverage_pixels, = np.where(self.coverage_mask)
        n_cov = len(coverage_pixels)

        bitmask_map = _PackedBoolArray(size=(n_cov + 1)*self._cov_map.nfine_per_cov)

        # This is the map without the offset.
        cov_index_map_temp = self._cov_map[:] + np.arange(hpg.nside_to_npixel(self._cov_map.nside_coverage),
                                                          dtype=np.int64)*self._cov_map.nfine_per_cov

        for cov_pix in coverage_pixels:
            s = slice(cov_index_map_temp[cov_pix], cov_index_map_temp[cov_pix] + self._cov_map.nfine_per_cov)
            if self._is_rec_array:
                bool_data = (self._sparse_map[self._primary][s] != self._sentinel)
            elif self._is_wide_mask:
                bool_data = _wide_mask_any(self._sparse_map[s], sentinel=self._sentinel)
            else:
                bool_data = (self._sparse_map[s] != self._sentinel)

            # This is a bulk setter for aligned data.
            bitmask_map[s] = bool_data

        return HealSparseMap(
            cov_map=self._cov_map,
            sparse_map=bitmask_map,
            nside_sparse=self.nside_sparse,
            sentinel=False,
            metadata=self.metadata,
        )

    @property
    def is_fragmented(self):
        """
        Return True if the map has any empty coverage pixels or
        the coverage pixels are not in healpix order. If the map
        is fragmented then the defragmented_map may use less
        memory.

        Returns
        -------
        is_fragmented : `bool`
        """
        coverage_pixels_ordered, _, n_valid_arr = _n_valid_per_pix(self, self.nside_coverage, False)

        if np.any(n_valid_arr == 0):
            return True

        if np.all(coverage_pixels_ordered[:-1] <= coverage_pixels_ordered[1:]):
            return False
        else:
            return True

    def defragment(self, in_place=True):
        """
        ``Defragment`` the map and return a new map.

        HealSparse maps can be constructed in any order, and regions can be
        masked out. This routine will reorder the coverage pixels in healpix
        order, as well as removing any unused coverage pixels. This is not
        a necessary operation, nor should it be common. If the map is
        fragmented, the defragmented map may use less memory.

        Parameters
        ----------
        in_place : `bool`, optional
            Defragment in place?  If False, returns a new map.

        Returns
        -------
        defragmented_map : `HealSparseMap`
        """
        coverage_pixels_ordered, nfine_per_cov, n_valid_arr = _n_valid_per_pix(
            self,
            self.nside_coverage,
            False,
        )
        coverage_pixels_use, = np.where(n_valid_arr > 0)
        defrag_n_cov = len(coverage_pixels_use)

        st = np.argsort(coverage_pixels_ordered[coverage_pixels_use])

        defrag_cov_map = HealSparseCoverage.make_from_pixels(
            self.nside_coverage,
            self.nside_sparse,
            coverage_pixels_ordered[coverage_pixels_use][st],
        )

        sparse_map_size = (defrag_n_cov + 1) * nfine_per_cov

        if self.is_bit_packed_map:
            defrag_sparse_map = _PackedBoolArray(size=sparse_map_size)
        else:
            if self._is_wide_mask:
                defrag_sparse_map = np.zeros_like(
                    self._sparse_map,
                    shape=(sparse_map_size, self._sparse_map.shape[1]),
                )
            else:
                defrag_sparse_map = np.zeros_like(self._sparse_map, shape=sparse_map_size)

        # Fill the overflow coverage pixel.
        defrag_sparse_map[0: nfine_per_cov] = self._sparse_map[0: nfine_per_cov]

        # Fill the rest of the pixels.
        for i, cov_pix in enumerate(coverage_pixels_ordered[coverage_pixels_use][st]):
            start_source = self._cov_map[cov_pix] + nfine_per_cov*cov_pix
            s_source = slice(start_source, start_source + nfine_per_cov)
            start_dest = defrag_cov_map[cov_pix] + nfine_per_cov*cov_pix
            s_dest = slice(start_dest, start_dest + nfine_per_cov)
            defrag_sparse_map[s_dest] = self._sparse_map[s_source]

        if in_place:
            self._cov_map = defrag_cov_map
            self._sparse_map = defrag_sparse_map

            return self
        else:
            return HealSparseMap(
                cov_map=defrag_cov_map,
                sparse_map=defrag_sparse_map,
                nside_sparse=self.nside_sparse,
                primary=self.primary,
                sentinel=self.sentinel,
                metadata=self.metadata,
            )

    def __add__(self, other):
        """
        Add a constant.

        Cannot be used with recarray maps.
        """
        if issubclass(type(other), GeomBase):
            new_map = self.copy()
            new_map.update_values_pix(
                other.get_pixel_ranges(nside=self.nside_sparse),
                other.value,
                operation="add",
            )
            return new_map
        else:
            return self._apply_operation(other, np.add)

    def __iadd__(self, other):
        """
        Add a constant, in place.

        Cannot be used with recarray maps.
        """
        if issubclass(type(other), GeomBase):
            self.update_values_pix(
                other.get_pixel_ranges(nside=self.nside_sparse),
                other.value,
                operation="add",
            )
            return self
        else:
            return self._apply_operation(other, np.add, in_place=True)

    def __sub__(self, other):
        """
        Subtract a constant.

        Cannot be used with recarray maps.
        """

        return self._apply_operation(other, np.subtract)

    def __isub__(self, other):
        """
        Subtract a constant, in place.

        Cannot be used with recarray maps.
        """

        return self._apply_operation(other, np.subtract, in_place=True)

    def __mul__(self, other):
        """
        Multiply a constant.

        Cannot be used with recarray maps.
        """

        return self._apply_operation(other, np.multiply)

    def __imul__(self, other):
        """
        Multiply a constant, in place.

        Cannot be used with recarray maps.
        """

        return self._apply_operation(other, np.multiply, in_place=True)

    def __truediv__(self, other):
        """
        Divide a constant.

        Cannot be used with recarray maps.
        """

        return self._apply_operation(other, np.divide)

    def __itruediv__(self, other):
        """
        Divide a constant, in place.

        Cannot be used with recarray maps.
        """

        return self._apply_operation(other, np.divide, in_place=True)

    def __pow__(self, other):
        """
        Raise the map to a power.

        Cannot be used with recarray maps.
        """

        return self._apply_operation(other, np.power)

    def __ipow__(self, other):
        """
        Divide a constant, in place.

        Cannot be used with recarray maps.
        """

        return self._apply_operation(other, np.power, in_place=True)

    def __lt__(self, other):
        """
        Apply less than operator to a map with a constant

        Returns boolean map
        """

        return self._apply_operation(other, np.less, sentinel=False)

    def __le__(self, other):
        """
        Apply less than or equal to operator to a map with a constant

        Returns boolean map
        """

        return self._apply_operation(other, np.less_equal, sentinel=False)

    def __gt__(self, other):
        """
        Apply greater than operator to a map with a constant

        Returns boolean map
        """

        return self._apply_operation(other, np.greater, sentinel=False)

    def __ge__(self, other):
        """
        Apply greater than or equal to operator to a map with a constant

        Returns boolean map
        """

        return self._apply_operation(other, np.greater_equal, sentinel=False)

    def __eq__(self, other):
        """
        Apply equal to operator to a map

        If other is a HealSparseMap, return True if the maps are equal.

        Otherwise apply equality against a constant and return a boolean map.
        """
        if isinstance(other, HealSparseMap):
            if self._nside_sparse != other._nside_sparse:
                return False
            if self._cov_map.nside_coverage != other._cov_map.nside_coverage:
                return False
            if self._sentinel != other._sentinel:
                return False
            if not np.array_equal(self._cov_map.coverage_mask, other._cov_map.coverage_mask):
                return False
            if not np.array_equal(self._sparse_map, other._sparse_map):
                return False
            return True

        return self._apply_operation(other, np.equal, sentinel=False)

    def __ne__(self, other):
        """
        Apply not equal to operator to a map

        If other is a HealSparseMap, return True if the maps are not equal.

        Otherwise apply inequality against a constant and return a boolean map.
        """
        if isinstance(other, HealSparseMap):
            return not self.__eq__(other)

        return self._apply_operation(other, np.not_equal, sentinel=False)

    def __and__(self, other):
        """
        Perform a bitwise and with a constant, shape, or boolean map.

        For boolean maps, this may also be used with another boolean map.
        The operation is only applied over the coverage mask of the other
        map; any coverage pixels that are only in this map are not changed.
        Therefore this is not commutative: ``a & b`` is not necessarily the
        same as ``b & a``.  This is intended, so that small maps may be used to
        modify part of a large map.  To keep only the pixels that are `True`
        in both maps, use `healsparse.operations.and_intersection` or
        `apply_mask`.

        Cannot be used with recarray maps.
        """
        if issubclass(type(other), GeomBase):
            new_map = self.copy()
            if self._is_wide_mask:
                value = _bitvals_to_packed_array(other.value, self._wide_mask_maxbits)
            else:
                value = other.value
            new_map.update_values_pix(
                other.get_pixel_ranges(nside=self.nside_sparse),
                value,
                operation="and",
            )
            return new_map
        elif self.dtype == np.bool_:
            return self._apply_boolean_map_operation(other, "and")
        else:
            return self._apply_operation(other, np.bitwise_and, int_only=True)

    def __iand__(self, other):
        """
        Perform a bitwise and with a constant, shape, or boolean map, in place.

        For boolean maps, this may also be used with another boolean map.
        The operation is only applied over the coverage mask of the other
        map; any coverage pixels that are only in this map are not changed.
        Therefore this is not commutative: ``a & b`` is not necessarily the
        same as ``b & a``.  This is intended, so that small maps may be used to
        modify part of a large map.  To keep only the pixels that are `True`
        in both maps, use `healsparse.operations.and_intersection` or
        `apply_mask`.

        Cannot be used with recarray maps.
        """
        if issubclass(type(other), GeomBase):
            if self._is_wide_mask:
                value = _bitvals_to_packed_array(other.value, self._wide_mask_maxbits)
            else:
                value = other.value
            self.update_values_pix(
                other.get_pixel_ranges(nside=self.nside_sparse),
                value,
                operation="and",
            )
            return self
        elif self.dtype == np.bool_:
            return self._apply_boolean_map_operation(other, "and", in_place=True)
        else:
            return self._apply_operation(other, np.bitwise_and, int_only=True, in_place=True)

    def __xor__(self, other):
        """
        Perform a bitwise xor with a constant.

        Cannot be used with recarray maps.
        """
        if self.dtype == np.bool_:
            return self._apply_boolean_map_operation(other, "xor")
        else:
            return self._apply_operation(other, np.bitwise_xor, int_only=True)

    def __ixor__(self, other):
        """
        Perform a bitwise xor with a constant, in place.

        Cannot be used with recarray maps.
        """
        if self.dtype == np.bool_:
            return self._apply_boolean_map_operation(other, "xor", in_place=True)
        else:
            return self._apply_operation(other, np.bitwise_xor, int_only=True, in_place=True)

    def __or__(self, other):
        """
        Perform a bitwise or with a constant.

        Cannot be used with recarray maps.
        """
        if issubclass(type(other), GeomBase):
            new_map = self.copy()
            if self._is_wide_mask:
                value = _bitvals_to_packed_array(other.value, self._wide_mask_maxbits)
            else:
                value = other.value
            new_map.update_values_pix(
                other.get_pixel_ranges(nside=self.nside_sparse),
                value,
                operation="or",
            )
            return new_map
        elif self.dtype == np.bool_:
            return self._apply_boolean_map_operation(other, "or")
        else:
            return self._apply_operation(other, np.bitwise_or, int_only=True)

    def __ior__(self, other):
        """
        Perform a bitwise or with a constant, in place.

        Cannot be used with recarray maps.
        """
        if issubclass(type(other), GeomBase):
            if self._is_wide_mask:
                value = _bitvals_to_packed_array(other.value, self._wide_mask_maxbits)
            else:
                value = other.value
            self.update_values_pix(
                other.get_pixel_ranges(nside=self.nside_sparse),
                value,
                operation="or",
            )
            return self
        elif self.dtype == np.bool_:
            return self._apply_boolean_map_operation(other, "or", in_place=True)
        else:
            return self._apply_operation(other, np.bitwise_or, int_only=True, in_place=True)

    def invert(self):
        """Perform a bitwise inversion, over the coverage pixels, in place.
        """
        if self.dtype != np.bool_:
            raise NotImplementedError("Can only use invert(~) on boolean maps.")

        # We invalidate the n_valid cache here.
        self._n_valid = None

        temp = self._sparse_map[self._cov_map.nfine_per_cov:]

        if self._is_bit_packed:
            temp.invert()
        else:
            np.invert(temp, out=temp)

        return self

    def __invert__(self):
        """
        Perform a bit inversion, over the coverage pixels.

        Only available on boolean maps.
        """
        if self.dtype != np.bool_:
            raise NotImplementedError("Can only use invert(~) on boolean maps.")

        sparse_map_temp = self._sparse_map.copy()

        temp = sparse_map_temp[self._cov_map.nfine_per_cov:]
        if self._is_bit_packed:
            temp.invert()
        else:
            np.invert(temp, out=temp)

        return HealSparseMap(
            cov_map=self._cov_map.copy(),
            sparse_map=sparse_map_temp,
            nside_sparse=self._nside_sparse,
            sentinel=self._sentinel,
        )

    def _apply_operation(self, other, func, int_only=False, in_place=False, sentinel=None):
        """
        Apply a generic arithmetic function.

        Cannot be used with recarray maps.

        Parameters
        ----------
        other : `int` or `float` (or numpy equivalents)
            The other item to perform the operator on.
        func : `np.ufunc`
            The numpy universal function to apply.
        int_only : `bool`, optional
            Only accept integer types.
        in_place : `bool`, optional
            Perform operation in-place.
        sentinel : None, `int`, `float` or `bool`
            sentinel value for the output map, if None will use the same value as self
            must be None if in_place is True

        Returns
        -------
        result : `HealSparseMap`
            Resulting map
        """
        name = func.__str__()

        if self._is_rec_array:
            raise NotImplementedError("Cannot use %s with recarray maps" % (name))
        if self.dtype == np.bool_:
            raise NotImplementedError("Cannot ue %s with boolean maps" % (name))
        if int_only:
            if not self.is_integer_map:
                raise NotImplementedError("Can only apply %s to integer maps" % (name))
        else:
            # If not int_only then it can't be used with a wide mask.
            if self._is_wide_mask:
                raise NotImplementedError("Cannot use %s with wide mask maps" % (name))

        if in_place:
            # We invalidate the n_valid cache here.
            self._n_valid = None

        other_int = False
        other_float = False
        other_bits = False

        if isinstance(other, numbers.Integral):
            other_int = True
        elif isinstance(other, numbers.Real):
            other_float = True
        elif isinstance(other, (tuple, list)):
            if not self._is_wide_mask:
                raise NotImplementedError("Must use a wide mask to operate with a bit list")
            other_bits = True
            for elt in other:
                if not isinstance(elt, numbers.Integral):
                    raise NotImplementedError("Can only use an integer list of bits "
                                              "with %s operation" % (name))
            if np.max(other) >= self._wide_mask_maxbits:
                raise ValueError("Bit position %d too large (>= %d)" % (np.max(other),
                                                                        self._wide_mask_maxbits))

        if self._is_wide_mask:
            if not other_bits:
                raise NotImplementedError("Must use a bit list with the %s operation with "
                                          "a wide mask" % (name))
        else:
            if not other_int and not other_float:
                raise NotImplementedError("Can only use a constant with the %s operation" % (name))
            if not other_int and int_only:
                raise NotImplementedError("Can only use an integer constant with the %s operation" % (name))

        if self._is_wide_mask:
            valid_sparse_pixels = _wide_mask_any(self._sparse_map, sentinel=self._sentinel)

            other_value = _bitvals_to_packed_array(other, self._wide_mask_maxbits)
        else:
            valid_sparse_pixels = (self._sparse_map != self._sentinel)

        if in_place:
            assert sentinel is None
            if self._is_wide_mask:
                for i in range(self._wide_mask_width):
                    col = self._sparse_map[:, i]
                    func(col, other_value[i], out=col, where=valid_sparse_pixels)
            else:
                func(self._sparse_map, other, out=self._sparse_map, where=valid_sparse_pixels)
            return self
        else:
            output_sentinel = self._sentinel if sentinel is None else sentinel
            if sentinel is None:
                # Compute func in-place
                combinedSparseMap = self._sparse_map.copy()
                if self._is_wide_mask:
                    for i in range(self._wide_mask_width):
                        col = combinedSparseMap[:, i]
                        func(col, other_value[i], out=col, where=valid_sparse_pixels)
                else:
                    func(combinedSparseMap, other, out=combinedSparseMap, where=valid_sparse_pixels)
            else:
                # Make empty combinedSparseMap with sentinel dtype and fill
                combinedSparseMap = np.full_like(self._sparse_map, fill_value=sentinel, dtype=type(sentinel))
                if self._is_wide_mask:
                    for i in range(self._wide_mask_width):
                        in_col = self._sparse_map[:, i]
                        out_col = combinedSparseMap[:, i]
                        func(in_col, other_value[i], out=out_col, where=valid_sparse_pixels)
                else:
                    func(self._sparse_map, other, out=combinedSparseMap, where=valid_sparse_pixels)
            return HealSparseMap(cov_map=self._cov_map, sparse_map=combinedSparseMap,
                                 nside_sparse=self._nside_sparse, sentinel=output_sentinel)

    def _apply_boolean_map_operation(self, other, name, in_place=False):
        """Apply an operation to a boolean mask map.

        If the other item is a map, the operation is only applied over the
        coverage mask of that map.  This means that the ``and`` operation is
        (intentionally) not commutative.

        Parameters
        ----------
        other : `bool` or `HealSparseMap`
            The other item to perform the operator on.
        name : `str`
            The name of the operation: ``and``, ``or``, or ``xor``.
        in_place : `bool`, optional
            Perform operation in-place.

        Returns
        -------
        result : `HealSparseMap`
            Resulting map
        """
        if name not in ("and", "or", "xor"):
            raise NotImplementedError("_apply_boolean_map_operation does not support %s" % (name))

        if in_place:
            # We invalidate the n_valid cache here.
            self._n_valid = None

        start = self._cov_map.nfine_per_cov
        if in_place:
            sparse_map_temp = self._sparse_map
        else:
            sparse_map_temp = self._sparse_map.copy()

        cov_map_temp = self._cov_map

        if isinstance(other, (bool, np.bool_)):
            # Do a straight bit operation on all pixels outside the overflow
            # pixel.
            start = self._cov_map.nfine_per_cov
            if name == "and":
                sparse_map_temp[start:] &= other
            elif name == "or":
                sparse_map_temp[start:] |= other
            elif name == "xor":
                sparse_map_temp[start:] ^= other
        elif isinstance(other, HealSparseMap):
            # Do an operation if these are allowed
            if not other.dtype == np.bool_:
                raise NotImplementedError("Can only combine a boolean map with another boolean map.")
            if self.nside_sparse != other.nside_sparse:
                raise NotImplementedError("Boolean map operations only supported between maps with the "
                                          "same nside_sparse.")
            if self.nside_coverage != other.nside_coverage:
                raise NotImplementedError("Boolean map operations only supported between maps with the "
                                          "same nside_coverage.")
            if self.sentinel or other.sentinel:
                raise NotImplementedError("Boolean map operations only supported for maps with "
                                          "False sentinel.")

            # This routine will combine the coverage maps of the two masks.
            # We then loop over coverage pixels in the other map to do the
            # operation.

            coverage_mask = self.coverage_mask | other.coverage_mask
            cov_pixels_combined, = coverage_mask.nonzero()
            cov_pixels_run, = other.coverage_mask.nonzero()

            new_cov_pix, = (coverage_mask & ~self.coverage_mask).nonzero()
            if in_place:
                self._reserve_cov_pix(new_cov_pix)
                cov_map_temp = self._cov_map
                sparse_map_temp = self._sparse_map
            else:
                # Extend the coverage pixel map and copy data into new buffer.
                cov_map_temp = self._cov_map.append_pixels(len(self._sparse_map), new_cov_pix, check=False)
                nsparse = (cov_pixels_combined.size + 1)*cov_map_temp.nfine_per_cov
                if self._is_bit_packed:
                    sparse_map_temp = _PackedBoolArray(size=nsparse)
                else:
                    sparse_map_temp = np.zeros(nsparse, dtype=np.bool_)

                sparse_map_temp[0: len(self._sparse_map)] = self._sparse_map[0: len(self._sparse_map)]

            for cov_pixel in cov_pixels_run:
                start_self = self._cov_map[cov_pixel] + cov_pixel*cov_map_temp.nfine_per_cov
                end_self = start_self + cov_map_temp.nfine_per_cov
                start_other = other._cov_map[cov_pixel] + cov_pixel*cov_map_temp.nfine_per_cov
                end_other = start_other + cov_map_temp.nfine_per_cov
                start_temp = cov_map_temp[cov_pixel] + cov_pixel*cov_map_temp.nfine_per_cov
                end_temp = start_temp + cov_map_temp.nfine_per_cov

                # The LHS will be guaranteed to have coverage (from above),
                # and the RHS may point to the overflow bin or data.

                if not in_place:
                    # Need to copy data.
                    sparse_map_temp[start_temp: end_temp] = self._sparse_map[start_self: end_self]

                lhs = sparse_map_temp[start_temp: end_temp]
                if self._is_bit_packed == other._is_bit_packed:
                    # These match, no conversions necessary.
                    rhs = other._sparse_map[start_other: end_other]
                elif self._is_bit_packed and not other._is_bit_packed:
                    # Convert the RHS to a _PackedBoolArray.
                    rhs = _PackedBoolArray.from_boolean_array(other._sparse_map[start_other: end_other])
                elif not self._is_bit_packed and other._is_bit_packed:
                    # Expand the RHS to a regular boolean array.
                    rhs = np.asarray(other._sparse_map[start_other: end_other])

                if name == "and":
                    lhs &= rhs
                elif name == "or":
                    lhs |= rhs
                elif name == "xor":
                    lhs ^= rhs
        else:
            raise NotImplementedError("Can only use a boolean or a boolean map with operation %s" % (name))

        if in_place:
            return self
        else:
            return HealSparseMap(cov_map=cov_map_temp, sparse_map=sparse_map_temp,
                                 nside_sparse=self._nside_sparse, sentinel=self._sentinel)

    def __copy__(self):
        return HealSparseMap(cov_map=self._cov_map.copy(),
                             sparse_map=self._sparse_map.copy(), nside_sparse=self._nside_sparse,
                             sentinel=self._sentinel, primary=self._primary)

    def copy(self):
        return self.__copy__()

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        descr = 'HealSparseMap: nside_coverage = %d, nside_sparse = %d' % (self.nside_coverage,
                                                                           self._nside_sparse)
        if self._is_rec_array:
            descr += ', record array type.\n'
            descr += self._sparse_map.dtype.descr.__str__()
        elif self._is_wide_mask:
            descr += ', %d bit wide mask' % (self._wide_mask_maxbits)
        elif self._is_bit_packed:
            descr += ', boolean bit-packed mask'
        else:
            descr += ', ' + self._sparse_map.dtype.name

        add_n_valid = True
        if self._is_bit_packed and self._n_valid is None:
            # Only plot the number of valid pixels if we have
            # previously computed it. This is to keep the memory
            # from blowing up until we optimize this operation.
            add_n_valid = False

        if add_n_valid:
            descr += ', %d valid pixels' % (self.n_valid)

        return descr
