import unittest
import unittest.mock
import numpy.testing as testing
import numpy as np
import hpgeom as hpg
from numpy import random

import healsparse


class OperationsTestCase(unittest.TestCase):
    def test_sum(self):
        """
        Test map addition.
        """
        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        sparse_map_empty = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)

        # Test adding two or three maps

        sparse_map1 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel1 = np.arange(4000, 20000)
        pixel1 = np.delete(pixel1, 15000)
        values1 = np.random.random(size=pixel1.size)
        sparse_map1.update_values_pix(pixel1, values1)
        hpmap1 = sparse_map1.generate_healpix_map()

        sparse_map2 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel2 = np.arange(15000, 25000)
        values2 = np.random.random(size=pixel2.size)
        sparse_map2.update_values_pix(pixel2, values2)
        hpmap2 = sparse_map2.generate_healpix_map()

        sparse_map3 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel3 = np.arange(16000, 25000)
        values3 = np.random.random(size=pixel3.size)
        sparse_map3.update_values_pix(pixel3, values3)
        hpmap3 = sparse_map3.generate_healpix_map()

        # Intersection addition

        # sum 2
        added_map_intersection = healsparse.sum_intersection([sparse_map1, sparse_map2])

        gd, = np.where((hpmap1 > hpg.UNSEEN) & (hpmap2 > hpg.UNSEEN))
        hpmap_sum_intersection = np.zeros_like(hpmap1) + hpg.UNSEEN
        hpmap_sum_intersection[gd] = hpmap1[gd] + hpmap2[gd]

        testing.assert_almost_equal(hpmap_sum_intersection, added_map_intersection.generate_healpix_map())

        # sum 3
        added_map_intersection = healsparse.sum_intersection([sparse_map1, sparse_map2, sparse_map3])

        gd, = np.where((hpmap1 > hpg.UNSEEN) & (hpmap2 > hpg.UNSEEN) & (hpmap3 > hpg.UNSEEN))
        hpmap_sum_intersection = np.zeros_like(hpmap1) + hpg.UNSEEN
        hpmap_sum_intersection[gd] = hpmap1[gd] + hpmap2[gd] + hpmap3[gd]

        testing.assert_almost_equal(hpmap_sum_intersection, added_map_intersection.generate_healpix_map())

        # Union addition

        # sum 2
        added_map_union = healsparse.sum_union(
            [
                sparse_map_empty,
                sparse_map1,
                sparse_map2,
                sparse_map_empty
            ]
        )

        gd, = np.where((hpmap1 > hpg.UNSEEN) | (hpmap2 > hpg.UNSEEN))
        hpmap_sum_union = np.zeros_like(hpmap1) + hpg.UNSEEN
        # This hack works because we don't have summands going below zero...
        hpmap_sum_union[gd] = np.clip(hpmap1[gd], 0.0, None) + np.clip(hpmap2[gd], 0.0, None)

        testing.assert_almost_equal(hpmap_sum_union, added_map_union.generate_healpix_map())

        # sum 3
        added_map_union = healsparse.sum_union([sparse_map1, sparse_map2, sparse_map3])

        gd, = np.where((hpmap1 > hpg.UNSEEN) | (hpmap2 > hpg.UNSEEN) | (hpmap3 > hpg.UNSEEN))
        hpmap_sum_union = np.zeros_like(hpmap1) + hpg.UNSEEN
        # This hack works because we don't have summands going below zero...
        hpmap_sum_union[gd] = (np.clip(hpmap1[gd], 0.0, None) +
                               np.clip(hpmap2[gd], 0.0, None) +
                               np.clip(hpmap3[gd], 0.0, None))

        testing.assert_almost_equal(hpmap_sum_union, added_map_union.generate_healpix_map())

        # Test adding an int constant to a map

        added_map = sparse_map1 + 2

        hpmapAdd2 = np.zeros_like(hpmap1) + hpg.UNSEEN
        gd, = np.where(hpmap1 > hpg.UNSEEN)
        hpmapAdd2[gd] = hpmap1[gd] + 2

        testing.assert_almost_equal(hpmapAdd2, added_map.generate_healpix_map())

        # Test adding a float constant to a map

        added_map = sparse_map1 + 2.0

        hpmapAdd2 = np.zeros_like(hpmap1) + hpg.UNSEEN
        gd, = np.where(hpmap1 > hpg.UNSEEN)
        hpmapAdd2[gd] = hpmap1[gd] + 2.0

        testing.assert_almost_equal(hpmapAdd2, added_map.generate_healpix_map())

        # Test adding a float constant to a map, in place

        sparse_map1 += 2.0

        testing.assert_almost_equal(hpmapAdd2, sparse_map1.generate_healpix_map())

    def test_product(self):
        """
        Test map products.
        """

        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        # Test product of two or three maps

        sparse_map1 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel1 = np.arange(4000, 20000)
        pixel1 = np.delete(pixel1, 15000)
        values1 = np.random.random(size=pixel1.size)
        sparse_map1.update_values_pix(pixel1, values1)
        hpmap1 = sparse_map1.generate_healpix_map()

        sparse_map2 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel2 = np.arange(15000, 25000)
        values2 = np.random.random(size=pixel2.size)
        sparse_map2.update_values_pix(pixel2, values2)
        hpmap2 = sparse_map2.generate_healpix_map()

        sparse_map3 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel3 = np.arange(16000, 25000)
        values3 = np.random.random(size=pixel3.size)
        sparse_map3.update_values_pix(pixel3, values3)
        hpmap3 = sparse_map3.generate_healpix_map()

        # _intersection product

        # product of 2
        product_map_intersection = healsparse.product_intersection([sparse_map1, sparse_map2])

        gd, = np.where((hpmap1 > hpg.UNSEEN) & (hpmap2 > hpg.UNSEEN))
        hpmap_product_intersection = np.zeros_like(hpmap1) + hpg.UNSEEN
        hpmap_product_intersection[gd] = hpmap1[gd] * hpmap2[gd]

        testing.assert_almost_equal(hpmap_product_intersection,
                                    product_map_intersection.generate_healpix_map())

        # product of 3
        product_map_intersection = healsparse.product_intersection([sparse_map1, sparse_map2, sparse_map3])

        gd, = np.where((hpmap1 > hpg.UNSEEN) & (hpmap2 > hpg.UNSEEN) & (hpmap3 > hpg.UNSEEN))
        hpmap_product_intersection = np.zeros_like(hpmap1) + hpg.UNSEEN
        hpmap_product_intersection[gd] = hpmap1[gd] * hpmap2[gd] * hpmap3[gd]

        testing.assert_almost_equal(hpmap_product_intersection,
                                    product_map_intersection.generate_healpix_map())

        # Union product

        # product of 2
        product_map_union = healsparse.product_union([sparse_map1, sparse_map2])

        gd, = np.where((hpmap1 > hpg.UNSEEN) | (hpmap2 > hpg.UNSEEN))
        hpmap_product_union = np.zeros_like(hpmap1) + hpg.UNSEEN

        hpmap_product_union[gd] = 1.0
        gd1, = np.where(hpmap1[gd] > hpg.UNSEEN)
        hpmap_product_union[gd[gd1]] *= hpmap1[gd[gd1]]
        gd2, = np.where(hpmap2[gd] > hpg.UNSEEN)
        hpmap_product_union[gd[gd2]] *= hpmap2[gd[gd2]]

        testing.assert_almost_equal(hpmap_product_union, product_map_union.generate_healpix_map())

        # product 3
        product_map_union = healsparse.product_union([sparse_map1, sparse_map2, sparse_map3])

        gd, = np.where((hpmap1 > hpg.UNSEEN) | (hpmap2 > hpg.UNSEEN) | (hpmap3 > hpg.UNSEEN))
        hpmap_product_union = np.zeros_like(hpmap1) + hpg.UNSEEN

        hpmap_product_union[gd] = 1.0
        gd1, = np.where(hpmap1[gd] > hpg.UNSEEN)
        hpmap_product_union[gd[gd1]] *= hpmap1[gd[gd1]]
        gd2, = np.where(hpmap2[gd] > hpg.UNSEEN)
        hpmap_product_union[gd[gd2]] *= hpmap2[gd[gd2]]
        gd3, = np.where(hpmap3[gd] > hpg.UNSEEN)
        hpmap_product_union[gd[gd3]] *= hpmap3[gd[gd3]]

        testing.assert_almost_equal(hpmap_product_union, product_map_union.generate_healpix_map())

        # Test multiplying an int constant to a map

        mult_map = sparse_map1 * 2

        hpmap_product2 = np.zeros_like(hpmap1) + hpg.UNSEEN
        gd, = np.where(hpmap1 > hpg.UNSEEN)
        hpmap_product2[gd] = hpmap1[gd] * 2

        testing.assert_almost_equal(hpmap_product2, mult_map.generate_healpix_map())

        # Test multiplying a float constant to a map

        mult_map = sparse_map1 * 2.0

        hpmap_product2 = np.zeros_like(hpmap1) + hpg.UNSEEN
        gd, = np.where(hpmap1 > hpg.UNSEEN)
        hpmap_product2[gd] = hpmap1[gd] * 2.0

        testing.assert_almost_equal(hpmap_product2, mult_map.generate_healpix_map())

        # Test adding a float constant to a map, in place

        sparse_map1 *= 2.0

        testing.assert_almost_equal(hpmap_product2, sparse_map1.generate_healpix_map())

    def test_divide(self):
        """
        Test map division.
        """

        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        # Test division of 2 or 3 maps

        sparse_map1 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel1 = np.arange(4000, 20000)
        pixel1 = np.delete(pixel1, 15000)
        values1 = np.random.random(size=pixel1.size)
        sparse_map1.update_values_pix(pixel1, values1)
        hpmap1 = sparse_map1.generate_healpix_map()

        sparse_map2 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel2 = np.arange(15000, 25000)
        values2 = np.random.random(size=pixel2.size)
        sparse_map2.update_values_pix(pixel2, values2)
        hpmap2 = sparse_map2.generate_healpix_map()

        sparse_map3 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.int32)
        pixel3 = np.arange(16000, 25000)
        values3 = np.random.uniform(low=10, high=20, size=pixel3.size).astype(np.int32)
        sparse_map3.update_values_pix(pixel3, values3)
        hpmap3 = sparse_map3.generate_healpix_map()

        # Intersection division
        division_map_intersection = healsparse.divide_intersection([sparse_map1, sparse_map2])

        gd, = np.where((hpmap1 > hpg.UNSEEN) & (hpmap2 > hpg.UNSEEN))
        hpmap_division_intersection = np.zeros_like(hpmap1) + hpg.UNSEEN
        hpmap_division_intersection[gd] = hpmap1[gd] / hpmap2[gd]

        testing.assert_almost_equal(hpmap_division_intersection,
                                    division_map_intersection.generate_healpix_map())

        division_map_intersection = healsparse.divide_intersection([sparse_map1, sparse_map2, sparse_map3])

        gd, = np.where((hpmap1 > hpg.UNSEEN) & (hpmap2 > hpg.UNSEEN) & (hpmap3 > hpg.UNSEEN))
        hpmap_division_intersection = np.zeros_like(hpmap1) + hpg.UNSEEN
        hpmap_division_intersection[gd] = hpmap1[gd] / hpmap2[gd] / hpmap3[gd]

        testing.assert_almost_equal(hpmap_division_intersection,
                                    division_map_intersection.generate_healpix_map())

    def test_floor_divide(self):
        """
        Test map floor division.
        """

        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64
        sentinel = 0
        maxval = 100

        sparse_map1 = healsparse.HealSparseMap.make_empty(
            nside_coverage,
            nside_map,
            np.int64,
            sentinel=sentinel,
        )
        pixel1 = np.arange(4000, 20000)
        pixel1 = np.delete(pixel1, 15000)
        values1 = random.randint(low=1, high=maxval, size=pixel1.size)
        sparse_map1.update_values_pix(pixel1, values1)

        hpmap1 = np.zeros(hpg.nside_to_npixel(nside_map), dtype=np.int64)
        vpix = sparse_map1.valid_pixels
        hpmap1[vpix] = sparse_map1.get_values_pix(vpix)

        sparse_map2 = healsparse.HealSparseMap.make_empty(
            nside_coverage,
            nside_map,
            np.int64,
            sentinel=sentinel,
        )
        pixel2 = np.arange(15000, 25000)
        values2 = random.randint(low=1, high=maxval, size=pixel2.size)
        sparse_map2.update_values_pix(pixel2, values2)

        hpmap2 = np.zeros(hpg.nside_to_npixel(nside_map), dtype=np.int64)
        vpix = sparse_map2.valid_pixels
        hpmap2[vpix] = sparse_map2.get_values_pix(vpix)

        sparse_map3 = healsparse.HealSparseMap.make_empty(
            nside_coverage,
            nside_map,
            np.int64,
            sentinel=sentinel,
        )
        pixel3 = np.arange(16000, 25000)
        values3 = random.randint(low=1, high=maxval, size=pixel3.size)
        sparse_map3.update_values_pix(pixel3, values3)

        hpmap3 = np.zeros(hpg.nside_to_npixel(nside_map), dtype=np.int64)
        vpix = sparse_map3.valid_pixels
        hpmap3[vpix] = sparse_map3.get_values_pix(vpix)

        floor_divide_map_intersection = healsparse.floor_divide_intersection([sparse_map1, sparse_map2])

        gd, = np.where((hpmap1 > sentinel) & (hpmap2 > sentinel))
        hpmap_floor_divide_intersection = np.zeros_like(hpmap1)
        hpmap_floor_divide_intersection[gd] = hpmap1[gd] // hpmap2[gd]

        pmap = np.zeros(hpg.nside_to_npixel(nside_map), dtype=np.int64)
        vpix = floor_divide_map_intersection.valid_pixels
        pmap[vpix] = floor_divide_map_intersection.get_values_pix(vpix)

        testing.assert_equal(hpmap_floor_divide_intersection, pmap)

        floor_divide_map_intersection = healsparse.floor_divide_intersection(
            [sparse_map1, sparse_map2, sparse_map3]
        )

        gd, = np.where((hpmap1 > sentinel) & (hpmap2 > sentinel) & (hpmap3 > sentinel))
        hpmap_floor_divide_intersection = np.zeros_like(hpmap1)
        hpmap_floor_divide_intersection[gd] = hpmap1[gd] // hpmap2[gd] // hpmap3[gd]

        pmap = np.zeros(hpg.nside_to_npixel(nside_map), dtype=np.int64)
        vpix = floor_divide_map_intersection.valid_pixels
        pmap[vpix] = floor_divide_map_intersection.get_values_pix(vpix)

        testing.assert_equal(hpmap_floor_divide_intersection, pmap)

    def test_product_integer(self):
        """
        Test map products.
        """

        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64
        sentinel = 0
        maxval = 100

        # Test adding two or three maps

        sparse_map1 = healsparse.HealSparseMap.make_empty(
            nside_coverage,
            nside_map,
            np.int64,
            sentinel=sentinel,
        )
        pixel1 = np.arange(4000, 20000)
        pixel1 = np.delete(pixel1, 15000)
        values1 = random.randint(low=1, high=maxval, size=pixel1.size)
        sparse_map1.update_values_pix(pixel1, values1)

        hpmap1 = np.zeros(hpg.nside_to_npixel(nside_map), dtype=np.int64)
        vpix = sparse_map1.valid_pixels
        hpmap1[vpix] = sparse_map1.get_values_pix(vpix)

        sparse_map2 = healsparse.HealSparseMap.make_empty(
            nside_coverage,
            nside_map,
            np.int64,
            sentinel=sentinel,
        )
        pixel2 = np.arange(15000, 25000)
        values2 = random.randint(low=1, high=maxval, size=pixel2.size)
        sparse_map2.update_values_pix(pixel2, values2)

        hpmap2 = np.zeros(hpg.nside_to_npixel(nside_map), dtype=np.int64)
        vpix = sparse_map2.valid_pixels
        hpmap2[vpix] = sparse_map2.get_values_pix(vpix)

        sparse_map3 = healsparse.HealSparseMap.make_empty(
            nside_coverage,
            nside_map,
            np.int64,
            sentinel=sentinel,
        )
        pixel3 = np.arange(16000, 25000)
        values3 = random.randint(low=1, high=maxval, size=pixel3.size)
        sparse_map3.update_values_pix(pixel3, values3)

        hpmap3 = np.zeros(hpg.nside_to_npixel(nside_map), dtype=np.int64)
        vpix = sparse_map3.valid_pixels
        hpmap3[vpix] = sparse_map3.get_values_pix(vpix)

        # _intersection product

        # product of 2
        product_map_intersection = healsparse.product_intersection([sparse_map1, sparse_map2])

        gd, = np.where((hpmap1 > sentinel) & (hpmap2 > sentinel))
        hpmap_product_intersection = np.zeros_like(hpmap1)
        hpmap_product_intersection[gd] = hpmap1[gd] * hpmap2[gd]

        pmap = np.zeros(hpg.nside_to_npixel(nside_map), dtype=np.int64)
        vpix = product_map_intersection.valid_pixels
        pmap[vpix] = product_map_intersection.get_values_pix(vpix)

        testing.assert_equal(hpmap_product_intersection, pmap)

        # product of 3
        product_map_intersection = healsparse.product_intersection([sparse_map1, sparse_map2, sparse_map3])

        gd, = np.where((hpmap1 > sentinel) & (hpmap2 > sentinel) & (hpmap3 > sentinel))
        hpmap_product_intersection = np.zeros_like(hpmap1)
        hpmap_product_intersection[gd] = hpmap1[gd] * hpmap2[gd] * hpmap3[gd]

        pmap = np.zeros(hpg.nside_to_npixel(nside_map), dtype=np.int64)
        vpix = product_map_intersection.valid_pixels
        pmap[vpix] = product_map_intersection.get_values_pix(vpix)

        testing.assert_equal(hpmap_product_intersection, pmap)

        # _union product

        # product of 2
        product_map_union = healsparse.product_union([sparse_map1, sparse_map2])

        gd, = np.where((hpmap1 > sentinel) | (hpmap2 > sentinel))
        hpmap_product_union = np.zeros_like(hpmap1)

        hpmap_product_union[gd] = 1
        gd1, = np.where(hpmap1[gd] > sentinel)
        hpmap_product_union[gd[gd1]] *= hpmap1[gd[gd1]]
        gd2, = np.where(hpmap2[gd] > sentinel)
        hpmap_product_union[gd[gd2]] *= hpmap2[gd[gd2]]

        pmap = np.zeros(hpg.nside_to_npixel(nside_map), dtype=np.int64)
        vpix = product_map_union.valid_pixels
        pmap[vpix] = product_map_union.get_values_pix(vpix)

        testing.assert_equal(hpmap_product_union, pmap)

        # product 3
        product_map_union = healsparse.product_union([sparse_map1, sparse_map2, sparse_map3])

        gd, = np.where((hpmap1 > sentinel) | (hpmap2 > sentinel) | (hpmap3 > sentinel))
        hpmap_product_union = np.zeros_like(hpmap1)

        hpmap_product_union[gd] = 1
        gd1, = np.where(hpmap1[gd] > sentinel)
        hpmap_product_union[gd[gd1]] *= hpmap1[gd[gd1]]
        gd2, = np.where(hpmap2[gd] > sentinel)
        hpmap_product_union[gd[gd2]] *= hpmap2[gd[gd2]]
        gd3, = np.where(hpmap3[gd] > sentinel)
        hpmap_product_union[gd[gd3]] *= hpmap3[gd[gd3]]

        pmap = np.zeros(hpg.nside_to_npixel(nside_map), dtype=np.int64)
        vpix = product_map_union.valid_pixels
        pmap[vpix] = product_map_union.get_values_pix(vpix)

        testing.assert_equal(hpmap_product_union, pmap)

        # Test multiplying an int constant to a map

        mult_map = sparse_map1 * 2

        hpmap_product2 = np.zeros_like(hpmap1)
        gd, = np.where(hpmap1 > sentinel)
        hpmap_product2[gd] = hpmap1[gd] * 2

        pmap = np.zeros(hpg.nside_to_npixel(nside_map), dtype=np.int64)
        vpix = mult_map.valid_pixels
        pmap[vpix] = mult_map.get_values_pix(vpix)

        testing.assert_equal(hpmap_product2, pmap)

    def test_or(self):
        """
        Test map bitwise or.
        """

        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        for dtype in [np.int64, np.uint64]:
            sparse_map1 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype)
            pixel1 = np.arange(4000, 20000)
            pixel1 = np.delete(pixel1, 15000)
            # Get a random list of integers
            values1 = np.random.poisson(size=pixel1.size, lam=2).astype(dtype)
            sparse_map1.update_values_pix(pixel1, values1)
            hpmap1 = sparse_map1.generate_healpix_map()

            sparse_map2 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype)
            pixel2 = np.arange(15000, 25000)
            values2 = np.random.poisson(size=pixel2.size, lam=2).astype(dtype)
            sparse_map2.update_values_pix(pixel2, values2)
            hpmap2 = sparse_map2.generate_healpix_map()

            sparse_map3 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype)
            pixel3 = np.arange(16000, 25000)
            values3 = np.random.poisson(size=pixel3.size, lam=2).astype(dtype)
            sparse_map3.update_values_pix(pixel3, values3)
            hpmap3 = sparse_map3.generate_healpix_map()

            # _intersection or

            # or 2
            or_map_intersection = healsparse.or_intersection([sparse_map1, sparse_map2])

            gd, = np.where((hpmap1 > hpg.UNSEEN) & (hpmap2 > hpg.UNSEEN))
            hpmap_or_intersection = np.zeros_like(hpmap1) + hpg.UNSEEN
            hpmap_or_intersection[gd] = hpmap1[gd].astype(dtype) | hpmap2[gd].astype(dtype)

            testing.assert_almost_equal(hpmap_or_intersection, or_map_intersection.generate_healpix_map())

            # or 3
            or_map_intersection = healsparse.or_intersection([sparse_map1, sparse_map2, sparse_map3])

            gd, = np.where((hpmap1 > hpg.UNSEEN) & (hpmap2 > hpg.UNSEEN) & (hpmap3 > hpg.UNSEEN))
            hpmap_or_intersection = np.zeros_like(hpmap1) + hpg.UNSEEN
            hpmap_or_intersection[gd] = (hpmap1[gd].astype(dtype) |
                                         hpmap2[gd].astype(dtype) |
                                         hpmap3[gd].astype(dtype))

            testing.assert_almost_equal(hpmap_or_intersection, or_map_intersection.generate_healpix_map())

            # Union or

            # or 2
            or_map_union = healsparse.or_union([sparse_map1, sparse_map2])

            gd, = np.where((hpmap1 > hpg.UNSEEN) | (hpmap2 > hpg.UNSEEN))
            hpmap_or_union = np.zeros_like(hpmap1) + hpg.UNSEEN
            hpmap_or_union[gd] = (np.clip(hpmap1[gd], 0.0, None).astype(dtype) |
                                  np.clip(hpmap2[gd], 0.0, None).astype(dtype))

            testing.assert_almost_equal(hpmap_or_union, or_map_union.generate_healpix_map())

            # or 3
            or_map_union = healsparse.or_union([sparse_map1, sparse_map2, sparse_map3])

            gd, = np.where((hpmap1 > hpg.UNSEEN) | (hpmap2 > hpg.UNSEEN) | (hpmap3 > hpg.UNSEEN))
            hpmap_or_union = np.zeros_like(hpmap1) + hpg.UNSEEN
            hpmap_or_union[gd] = (np.clip(hpmap1[gd], 0.0, None).astype(dtype) |
                                  np.clip(hpmap2[gd], 0.0, None).astype(dtype) |
                                  np.clip(hpmap3[gd], 0.0, None).astype(dtype))

            testing.assert_almost_equal(hpmap_or_union, or_map_union.generate_healpix_map())

            # Test orring an int constant to a map

            or_map = sparse_map1 | 2

            hpmap_or2 = np.zeros_like(hpmap1) + hpg.UNSEEN
            gd, = np.where(hpmap1 > hpg.UNSEEN)
            hpmap_or2[gd] = hpmap1[gd].astype(dtype) | 2
            testing.assert_almost_equal(hpmap_or2, or_map.generate_healpix_map())

            # Test orring an int constant to a map, in place

            sparse_map1 |= 2

            testing.assert_almost_equal(hpmap_or2, sparse_map1.generate_healpix_map())

    def test_and(self):
        """
        Test map bitwise and.
        """

        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        for dtype in [np.int64, np.uint64]:
            sparse_map1 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype)
            pixel1 = np.arange(4000, 20000)
            pixel1 = np.delete(pixel1, 15000)
            # Get a random list of integers
            values1 = np.random.poisson(size=pixel1.size, lam=2).astype(dtype)
            sparse_map1.update_values_pix(pixel1, values1)
            hpmap1 = sparse_map1.generate_healpix_map()

            sparse_map2 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype)
            pixel2 = np.arange(15000, 25000)
            values2 = np.random.poisson(size=pixel2.size, lam=2).astype(dtype)
            sparse_map2.update_values_pix(pixel2, values2)
            hpmap2 = sparse_map2.generate_healpix_map()

            sparse_map3 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype)
            pixel3 = np.arange(16000, 25000)
            values3 = np.random.poisson(size=pixel3.size, lam=2).astype(dtype)
            sparse_map3.update_values_pix(pixel3, values3)
            hpmap3 = sparse_map3.generate_healpix_map()

            # _intersection and

            # and 2
            and_map_intersection = healsparse.and_intersection([sparse_map1, sparse_map2])

            gd, = np.where((hpmap1 > hpg.UNSEEN) & (hpmap2 > hpg.UNSEEN))
            hpmap_and_intersection = np.zeros_like(hpmap1) + hpg.UNSEEN
            hpmap_and_intersection[gd] = hpmap1[gd].astype(dtype) & hpmap2[gd].astype(dtype)
            if dtype == np.uint64:
                # For uint, we cannot tell the difference between 0 and UNSEEN
                bd, = np.where(hpmap_and_intersection == 0)
                hpmap_and_intersection[bd] = hpg.UNSEEN

            testing.assert_almost_equal(hpmap_and_intersection, and_map_intersection.generate_healpix_map())

            # and 3
            and_map_intersection = healsparse.and_intersection([sparse_map1, sparse_map2, sparse_map3])

            gd, = np.where((hpmap1 > hpg.UNSEEN) & (hpmap2 > hpg.UNSEEN) & (hpmap3 > hpg.UNSEEN))
            hpmap_and_intersection = np.zeros_like(hpmap1) + hpg.UNSEEN
            hpmap_and_intersection[gd] = (hpmap1[gd].astype(dtype) &
                                          hpmap2[gd].astype(dtype) &
                                          hpmap3[gd].astype(dtype))
            if dtype == np.uint64:
                # For uint, we cannot tell the difference between 0 and UNSEEN
                bd, = np.where(hpmap_and_intersection == 0)
                hpmap_and_intersection[bd] = hpg.UNSEEN

            testing.assert_almost_equal(hpmap_and_intersection, and_map_intersection.generate_healpix_map())

            # Union and

            # and 2
            and_map_union = healsparse.and_union([sparse_map1, sparse_map2])

            gd, = np.where((hpmap1 > hpg.UNSEEN) | (hpmap2 > hpg.UNSEEN))
            hpmap_and_union = np.zeros_like(hpmap1) + hpg.UNSEEN

            hpmap_and_union[gd] = -1.0
            gd1, = np.where(hpmap1[gd] > hpg.UNSEEN)
            hpmap_and_union[gd[gd1]] = (hpmap_and_union[gd[gd1]].astype(np.int64) &
                                        hpmap1[gd[gd1]].astype(np.int64))
            gd2, = np.where(hpmap2[gd] > hpg.UNSEEN)
            hpmap_and_union[gd[gd2]] = (hpmap_and_union[gd[gd2]].astype(np.int64) &
                                        hpmap2[gd[gd2]].astype(np.int64))
            if dtype == np.uint64:
                # For uint, we cannot tell the difference between 0 and UNSEEN
                bd, = np.where(hpmap_and_union == 0)
                hpmap_and_union[bd] = hpg.UNSEEN

            testing.assert_almost_equal(hpmap_and_union, and_map_union.generate_healpix_map())

            # and 3
            and_map_union = healsparse.and_union([sparse_map1, sparse_map2, sparse_map3])

            gd, = np.where((hpmap1 > hpg.UNSEEN) | (hpmap2 > hpg.UNSEEN) | (hpmap3 > hpg.UNSEEN))
            hpmap_and_union = np.zeros_like(hpmap1) + hpg.UNSEEN

            hpmap_and_union[gd] = -1.0
            gd1, = np.where(hpmap1[gd] > hpg.UNSEEN)
            hpmap_and_union[gd[gd1]] = (hpmap_and_union[gd[gd1]].astype(np.int64) &
                                        hpmap1[gd[gd1]].astype(np.int64))
            gd2, = np.where(hpmap2[gd] > hpg.UNSEEN)
            hpmap_and_union[gd[gd2]] = (hpmap_and_union[gd[gd2]].astype(np.int64) &
                                        hpmap2[gd[gd2]].astype(np.int64))
            gd3, = np.where(hpmap3[gd] > hpg.UNSEEN)
            hpmap_and_union[gd[gd3]] = (hpmap_and_union[gd[gd3]].astype(np.int64) &
                                        hpmap3[gd[gd3]].astype(np.int64))
            if dtype == np.uint64:
                # For uint, we cannot tell the difference between 0 and UNSEEN
                bd, = np.where(hpmap_and_union == 0)
                hpmap_and_union[bd] = hpg.UNSEEN

            testing.assert_almost_equal(hpmap_and_union, and_map_union.generate_healpix_map())

            # Test anding an int constant to a map

            and_map = sparse_map1 & 2

            hpmap_and2 = np.zeros_like(hpmap1) + hpg.UNSEEN
            gd, = np.where(hpmap1 > hpg.UNSEEN)
            hpmap_and2[gd] = hpmap1[gd].astype(dtype) & 2
            if dtype == np.uint64:
                # For uint, we cannot tell the difference between 0 and UNSEEN
                bd, = np.where(hpmap_and2 == 0)
                hpmap_and2[bd] = hpg.UNSEEN

            testing.assert_almost_equal(hpmap_and2, and_map.generate_healpix_map())

            # Test anding an int constant to a map, in place

            sparse_map1 &= 2

            testing.assert_almost_equal(hpmap_and2, sparse_map1.generate_healpix_map())

    def test_xor(self):
        """
        Test map bitwise xor.
        """
        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        for dtype in [np.int64, np.uint64]:
            sparse_map1 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.int64)
            pixel1 = np.arange(4000, 20000)
            pixel1 = np.delete(pixel1, 15000)
            # Get a random list of integers
            values1 = np.random.poisson(size=pixel1.size, lam=2)
            sparse_map1.update_values_pix(pixel1, values1)
            hpmap1 = sparse_map1.generate_healpix_map()

            sparse_map2 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.int64)
            pixel2 = np.arange(15000, 25000)
            values2 = np.random.poisson(size=pixel2.size, lam=2)
            sparse_map2.update_values_pix(pixel2, values2)
            hpmap2 = sparse_map2.generate_healpix_map()

            sparse_map3 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.int64)
            pixel3 = np.arange(16000, 25000)
            values3 = np.random.poisson(size=pixel3.size, lam=2)
            sparse_map3.update_values_pix(pixel3, values3)
            hpmap3 = sparse_map3.generate_healpix_map()

            # _intersection xor

            # xor 2
            xor_map_intersection = healsparse.xor_intersection([sparse_map1, sparse_map2])

            gd, = np.where((hpmap1 > hpg.UNSEEN) & (hpmap2 > hpg.UNSEEN))
            hpmap_xor_intersection = np.zeros_like(hpmap1) + hpg.UNSEEN
            hpmap_xor_intersection[gd] = hpmap1[gd].astype(np.int64) ^ hpmap2[gd].astype(np.int64)

            testing.assert_almost_equal(hpmap_xor_intersection, xor_map_intersection.generate_healpix_map())

            # xor 3
            xor_map_intersection = healsparse.xor_intersection([sparse_map1, sparse_map2, sparse_map3])

            gd, = np.where((hpmap1 > hpg.UNSEEN) & (hpmap2 > hpg.UNSEEN) & (hpmap3 > hpg.UNSEEN))
            hpmap_xor_intersection = np.zeros_like(hpmap1) + hpg.UNSEEN
            hpmap_xor_intersection[gd] = (hpmap1[gd].astype(np.int64) ^
                                          hpmap2[gd].astype(np.int64) ^
                                          hpmap3[gd].astype(np.int64))

            testing.assert_almost_equal(hpmap_xor_intersection, xor_map_intersection.generate_healpix_map())

            # Union xor

            # xor 2
            xor_map_union = healsparse.xor_union([sparse_map1, sparse_map2])

            gd, = np.where((hpmap1 > hpg.UNSEEN) | (hpmap2 > hpg.UNSEEN))
            hpmap_xor_union = np.zeros_like(hpmap1) + hpg.UNSEEN

            hpmap_xor_union[gd] = 0.0
            gd1, = np.where(hpmap1[gd] > hpg.UNSEEN)
            hpmap_xor_union[gd[gd1]] = (hpmap_xor_union[gd[gd1]].astype(np.int64) ^
                                        hpmap1[gd[gd1]].astype(np.int64))
            gd2, = np.where(hpmap2[gd] > hpg.UNSEEN)
            hpmap_xor_union[gd[gd2]] = (hpmap_xor_union[gd[gd2]].astype(np.int64) ^
                                        hpmap2[gd[gd2]].astype(np.int64))

            testing.assert_almost_equal(hpmap_xor_union, xor_map_union.generate_healpix_map())

            # xor 3
            xor_map_union = healsparse.xor_union([sparse_map1, sparse_map2, sparse_map3])

            gd, = np.where((hpmap1 > hpg.UNSEEN) | (hpmap2 > hpg.UNSEEN) | (hpmap3 > hpg.UNSEEN))
            hpmap_xor_union = np.zeros_like(hpmap1) + hpg.UNSEEN

            hpmap_xor_union[gd] = 0.0
            gd1, = np.where(hpmap1[gd] > hpg.UNSEEN)
            hpmap_xor_union[gd[gd1]] = (hpmap_xor_union[gd[gd1]].astype(np.int64) ^
                                        hpmap1[gd[gd1]].astype(np.int64))
            gd2, = np.where(hpmap2[gd] > hpg.UNSEEN)
            hpmap_xor_union[gd[gd2]] = (hpmap_xor_union[gd[gd2]].astype(np.int64) ^
                                        hpmap2[gd[gd2]].astype(np.int64))
            gd3, = np.where(hpmap3[gd] > hpg.UNSEEN)
            hpmap_xor_union[gd[gd3]] = (hpmap_xor_union[gd[gd3]].astype(np.int64) ^
                                        hpmap3[gd[gd3]].astype(np.int64))

            testing.assert_almost_equal(hpmap_xor_union, xor_map_union.generate_healpix_map())

            # Test xorring an int constant to a map

            xor_map = sparse_map1 ^ 2

            hpmap_xor2 = np.zeros_like(hpmap1) + hpg.UNSEEN
            gd, = np.where(hpmap1 > hpg.UNSEEN)
            hpmap_xor2[gd] = hpmap1[gd].astype(np.int64) ^ 2
            testing.assert_almost_equal(hpmap_xor2, xor_map.generate_healpix_map())

            # Test xorring an int constant to a map, in place

            sparse_map1 ^= 2

            testing.assert_almost_equal(hpmap_xor2, sparse_map1.generate_healpix_map())

    def test_miscellaneous_operations(self):
        """
        Test miscellaneous constant operations.
        """
        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        sparse_map1 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel1 = np.arange(4000, 20000)
        pixel1 = np.delete(pixel1, 15000)
        values1 = np.random.random(size=pixel1.size)
        sparse_map1.update_values_pix(pixel1, values1)
        hpmap1 = sparse_map1.generate_healpix_map()

        # subtraction
        test_map = sparse_map1 - 2.0

        hpmap_test = np.zeros_like(hpmap1) + hpg.UNSEEN
        gd, = np.where(hpmap1 > hpg.UNSEEN)
        hpmap_test[gd] = hpmap1[gd] - 2.0

        testing.assert_almost_equal(hpmap_test, test_map.generate_healpix_map())

        test_map = sparse_map1.copy()
        test_map -= 2.0
        testing.assert_almost_equal(hpmap_test, test_map.generate_healpix_map())

        # division
        test_map = sparse_map1 / 2.0

        hpmap_test = np.zeros_like(hpmap1) + hpg.UNSEEN
        gd, = np.where(hpmap1 > hpg.UNSEEN)
        hpmap_test[gd] = hpmap1[gd] / 2.0

        testing.assert_almost_equal(hpmap_test, test_map.generate_healpix_map())

        test_map = sparse_map1.copy()
        test_map /= 2.0
        testing.assert_almost_equal(hpmap_test, test_map.generate_healpix_map())

        # power
        test_map = sparse_map1 ** 2.0

        hpmap_test = np.zeros_like(hpmap1) + hpg.UNSEEN
        gd, = np.where(hpmap1 > hpg.UNSEEN)
        hpmap_test[gd] = hpmap1[gd] ** 2.0

        testing.assert_almost_equal(hpmap_test, test_map.generate_healpix_map())

        test_map = sparse_map1.copy()
        test_map **= 2.0
        testing.assert_almost_equal(hpmap_test, test_map.generate_healpix_map())

    def test_max_intersection(self):
        """
        Test map maximum of the intersection.
        """

        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        # Test the maximum of two or three maps

        sparse_map1 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel1 = np.arange(4000, 20000)
        pixel1 = np.delete(pixel1, 15000)
        values1 = np.random.random(size=pixel1.size)
        sparse_map1.update_values_pix(pixel1, values1)
        hpmap1 = sparse_map1.generate_healpix_map()

        sparse_map2 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel2 = np.arange(15000, 25000)
        values2 = np.random.random(size=pixel2.size)
        sparse_map2.update_values_pix(pixel2, values2)
        hpmap2 = sparse_map2.generate_healpix_map()

        sparse_map3 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel3 = np.arange(16000, 25000)
        values3 = np.random.random(size=pixel3.size)
        sparse_map3.update_values_pix(pixel3, values3)
        hpmap3 = sparse_map3.generate_healpix_map()

        # Maximum of 2
        max_map = healsparse.max_intersection([sparse_map1, sparse_map2])

        gd, = np.where((hpmap1 > hpg.UNSEEN) & (hpmap2 > hpg.UNSEEN))
        hpmap_max = np.zeros_like(hpmap1) + hpg.UNSEEN
        hpmap_max[gd] = np.fmax(hpmap1[gd], hpmap2[gd])

        testing.assert_almost_equal(hpmap_max, max_map.generate_healpix_map())

        # Maximum of 3
        max_map = healsparse.max_intersection([sparse_map1, sparse_map2, sparse_map3])
        gd, = np.where((hpmap1 > hpg.UNSEEN) & (hpmap2 > hpg.UNSEEN) & (hpmap3 > hpg.UNSEEN))
        hpmap_max = np.zeros_like(hpmap1) + hpg.UNSEEN
        hpmap_max[gd] = np.fmax(hpmap1[gd], hpmap2[gd])
        hpmap_max[gd] = np.fmax(hpmap_max[gd], hpmap3[gd])

        testing.assert_almost_equal(hpmap_max, max_map.generate_healpix_map())

    def test_min_intersection(self):
        """
        Test map minimum of the intersection.
        """

        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        # Test the minimum of two or three maps

        sparse_map1 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel1 = np.arange(4000, 20000)
        pixel1 = np.delete(pixel1, 15000)
        values1 = np.random.random(size=pixel1.size)
        sparse_map1.update_values_pix(pixel1, values1)
        hpmap1 = sparse_map1.generate_healpix_map()

        sparse_map2 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel2 = np.arange(15000, 25000)
        values2 = np.random.random(size=pixel2.size)
        sparse_map2.update_values_pix(pixel2, values2)
        hpmap2 = sparse_map2.generate_healpix_map()

        sparse_map3 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel3 = np.arange(16000, 25000)
        values3 = np.random.random(size=pixel3.size)
        sparse_map3.update_values_pix(pixel3, values3)
        hpmap3 = sparse_map3.generate_healpix_map()

        # Minimum of 2
        min_map = healsparse.min_intersection([sparse_map1, sparse_map2])

        gd, = np.where((hpmap1 > hpg.UNSEEN) & (hpmap2 > hpg.UNSEEN))
        hpmap_min = np.zeros_like(hpmap1) + hpg.UNSEEN
        hpmap_min[gd] = np.fmin(hpmap1[gd], hpmap2[gd])

        testing.assert_almost_equal(hpmap_min, min_map.generate_healpix_map())

        # Minimum of 3 intersection
        min_map = healsparse.min_intersection([sparse_map1, sparse_map2, sparse_map3])
        gd, = np.where((hpmap1 > hpg.UNSEEN) & (hpmap2 > hpg.UNSEEN) & (hpmap3 > hpg.UNSEEN))
        hpmap_min = np.zeros_like(hpmap1) + hpg.UNSEEN
        hpmap_min[gd] = np.fmin(hpmap1[gd], hpmap2[gd])
        hpmap_min[gd] = np.fmin(hpmap_min[gd], hpmap3[gd])
        testing.assert_almost_equal(hpmap_min, min_map.generate_healpix_map())

    def test_max_union(self):
        """
        Test map maximum of the union.
        """

        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        # Test the maximum of two or three maps

        sparse_map1 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel1 = np.arange(4000, 20000)
        pixel1 = np.delete(pixel1, 15000)
        values1 = np.random.random(size=pixel1.size)
        sparse_map1.update_values_pix(pixel1, values1)
        hpmap1 = sparse_map1.generate_healpix_map()

        sparse_map2 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel2 = np.arange(15000, 25000)
        values2 = np.random.random(size=pixel2.size)
        sparse_map2.update_values_pix(pixel2, values2)
        hpmap2 = sparse_map2.generate_healpix_map()

        sparse_map3 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel3 = np.arange(16000, 25000)
        values3 = np.random.random(size=pixel3.size)
        sparse_map3.update_values_pix(pixel3, values3)
        hpmap3 = sparse_map3.generate_healpix_map()

        # Maximum of 2 map union
        max_map = healsparse.max_union([sparse_map1, sparse_map2])

        gd, = np.where((hpmap1 > hpg.UNSEEN) | (hpmap2 > hpg.UNSEEN))
        hpmap_max = np.zeros_like(hpmap1) + hpg.UNSEEN
        hpmap_max[gd] = np.fmax(hpmap1[gd], hpmap2[gd])

        testing.assert_almost_equal(hpmap_max, max_map.generate_healpix_map())

        # Maximum of 3 map union
        max_map = healsparse.max_union([sparse_map1, sparse_map2, sparse_map3])
        gd, = np.where((hpmap1 > hpg.UNSEEN) | (hpmap2 > hpg.UNSEEN) | (hpmap3 > hpg.UNSEEN))
        hpmap_max = np.zeros_like(hpmap1) + hpg.UNSEEN
        hpmap_max[gd] = np.fmax(hpmap1[gd], hpmap2[gd])
        hpmap_max[gd] = np.fmax(hpmap_max[gd], hpmap3[gd])

        testing.assert_almost_equal(hpmap_max, max_map.generate_healpix_map())

    def test_min_union(self):
        """
        Test map minimum of the union.
        """

        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        # Test the minimum of two or three maps

        sparse_map1 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel1 = np.arange(4000, 20000)
        pixel1 = np.delete(pixel1, 15000)
        values1 = np.random.random(size=pixel1.size)
        sparse_map1.update_values_pix(pixel1, values1)
        hpmap1 = sparse_map1.generate_healpix_map()

        sparse_map2 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel2 = np.arange(15000, 25000)
        values2 = np.random.random(size=pixel2.size)
        sparse_map2.update_values_pix(pixel2, values2)
        hpmap2 = sparse_map2.generate_healpix_map()

        sparse_map3 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel3 = np.arange(16000, 25000)
        values3 = np.random.random(size=pixel3.size)
        sparse_map3.update_values_pix(pixel3, values3)
        hpmap3 = sparse_map3.generate_healpix_map()

        # Minimum of the union 2
        min_map = healsparse.min_union([sparse_map1, sparse_map2])
        # This is tricky because UNSEEN it's a float
        hpmap1[hpmap1 == hpg.UNSEEN] = -hpg.UNSEEN
        hpmap2[hpmap2 == hpg.UNSEEN] = -hpg.UNSEEN
        gd, = np.where((hpmap1 < -hpg.UNSEEN) | (hpmap2 < -hpg.UNSEEN))
        hpmap_min = np.zeros_like(hpmap1) + hpg.UNSEEN
        hpmap_min[gd] = np.fmin(hpmap1[gd], hpmap2[gd])  # This would be the intersection

        testing.assert_almost_equal(hpmap_min, min_map.generate_healpix_map())

        # Maximum of 3
        min_map = healsparse.min_union([sparse_map1, sparse_map2, sparse_map3])
        hpmap1[hpmap1 == hpg.UNSEEN] = -hpg.UNSEEN
        hpmap2[hpmap2 == hpg.UNSEEN] = -hpg.UNSEEN
        hpmap3[hpmap3 == hpg.UNSEEN] = -hpg.UNSEEN
        gd, = np.where((hpmap1 < -hpg.UNSEEN) | (hpmap2 < -hpg.UNSEEN) | (hpmap3 < -hpg.UNSEEN))
        hpmap_min = np.zeros_like(hpmap1) + hpg.UNSEEN
        hpmap_min[gd] = np.fmin(hpmap1[gd], hpmap2[gd])
        hpmap_min[gd] = np.fmin(hpmap_min[gd], hpmap3[gd])

        testing.assert_almost_equal(hpmap_min, min_map.generate_healpix_map())

    def test_ufunc_intersection(self):
        """
        Test numpy's ufunc on the intersection of HealSparseMaps
        """

        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        # Test the minimum of two or three maps

        sparse_map1 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel1 = np.arange(4000, 20000)
        pixel1 = np.delete(pixel1, 15000)
        values1 = np.random.random(size=pixel1.size)
        sparse_map1.update_values_pix(pixel1, values1)
        hpmap1 = sparse_map1.generate_healpix_map()

        sparse_map2 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel2 = np.arange(15000, 25000)
        values2 = np.random.random(size=pixel2.size)
        sparse_map2.update_values_pix(pixel2, values2)
        hpmap2 = sparse_map2.generate_healpix_map()

        sparse_map3 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel3 = np.arange(16000, 25000)
        values3 = np.random.random(size=pixel3.size)
        sparse_map3.update_values_pix(pixel3, values3)
        hpmap3 = sparse_map3.generate_healpix_map()

        # Test an example ufunc (np.add) with 2 maps

        add_map = healsparse.ufunc_intersection([sparse_map1, sparse_map2], np.add)
        gd, = np.where((hpmap1 > hpg.UNSEEN) & (hpmap2 > hpg.UNSEEN))
        hpmap_add = np.zeros_like(hpmap1) + hpg.UNSEEN
        hpmap_add[gd] = np.add(hpmap1[gd], hpmap2[gd])

        testing.assert_almost_equal(hpmap_add, add_map.generate_healpix_map())

        # Test an example ufunc (np.add) with 3 maps

        add_map = healsparse.ufunc_intersection([sparse_map1, sparse_map2, sparse_map3], np.add)
        gd, = np.where((hpmap1 > hpg.UNSEEN) & (hpmap2 > hpg.UNSEEN) & (hpmap3 > hpg.UNSEEN))
        hpmap_add = np.zeros_like(hpmap1) + hpg.UNSEEN
        hpmap_add[gd] = np.add(hpmap1[gd], hpmap2[gd])
        hpmap_add[gd] = np.add(hpmap_add[gd], hpmap3[gd])
        testing.assert_almost_equal(hpmap_add, add_map.generate_healpix_map())

    def test_ufunc_union(self):
        """
        Test numpy's ufunc on the intersection of HealSparseMaps
        """

        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        # Test the minimum of two or three maps

        sparse_map1 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel1 = np.arange(4000, 20000)
        pixel1 = np.delete(pixel1, 15000)
        values1 = np.random.random(size=pixel1.size)
        sparse_map1.update_values_pix(pixel1, values1)
        hpmap1 = sparse_map1.generate_healpix_map()

        sparse_map2 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel2 = np.arange(15000, 25000)
        values2 = np.random.random(size=pixel2.size)
        sparse_map2.update_values_pix(pixel2, values2)
        hpmap2 = sparse_map2.generate_healpix_map()

        sparse_map3 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.float64)
        pixel3 = np.arange(16000, 25000)
        values3 = np.random.random(size=pixel3.size)
        sparse_map3.update_values_pix(pixel3, values3)
        hpmap3 = sparse_map3.generate_healpix_map()

        # Test an example ufunc (np.add) with 2 maps

        add_map = healsparse.ufunc_union([sparse_map1, sparse_map2], np.add)
        # This is tricky again because hpg.UNSEEN is a float
        mask = (hpmap1 == hpg.UNSEEN) & (hpmap2 == hpg.UNSEEN)
        hpmap1[hpmap1 == hpg.UNSEEN] = 0
        hpmap2[hpmap2 == hpg.UNSEEN] = 0
        hpmap_add = np.add(hpmap1, hpmap2)
        hpmap_add[mask] = hpg.UNSEEN
        testing.assert_almost_equal(hpmap_add, add_map.generate_healpix_map())

        # Test an example ufunc (np.add) with 3 maps
        hpmap_add[mask] = 0
        add_map = healsparse.ufunc_union([sparse_map1, sparse_map2, sparse_map3], np.add)
        mask2 = (mask) & (hpmap3 == hpg.UNSEEN)
        hpmap3[hpmap3 == hpg.UNSEEN] = 0
        hpmap_add = np.add(hpmap_add, hpmap3)
        hpmap_add[mask2] = hpg.UNSEEN
        testing.assert_almost_equal(hpmap_add, add_map.generate_healpix_map())

    def test_comparison_operators(self):
        """
        Test comparison operators with constants and map equality.
        """
        random.seed(seed=12345)

        nside_coverage = 32
        nside_map = 64

        sparse_map1 = healsparse.HealSparseMap.make_empty(
            nside_coverage,
            nside_map,
            np.float64
        )

        pixel1 = np.arange(4000, 20000)
        pixel1 = np.delete(pixel1, 15000)
        values1 = np.random.random(size=pixel1.size)
        sparse_map1.update_values_pix(pixel1, values1)
        hpmap1 = sparse_map1.generate_healpix_map()
        npix = hpg.nside_to_npixel(sparse_map1.nside_sparse)

        # >

        test_map = sparse_map1 > 0.5
        hpmap_test = np.zeros_like(hpmap1, dtype=np.bool_)
        gd, = np.where(hpmap1 > hpg.UNSEEN)
        hpmap_test[gd] = hpmap1[gd] > 0.5
        testing.assert_equal(hpmap_test,
                             test_map.get_values_pix(np.arange(npix)))

        # >=

        test_map = sparse_map1 >= 0.5
        hpmap_test = np.zeros_like(hpmap1, dtype=np.bool_)
        gd, = np.where(hpmap1 > hpg.UNSEEN)
        hpmap_test[gd] = hpmap1[gd] >= 0.5
        testing.assert_equal(hpmap_test,
                             test_map.get_values_pix(np.arange(npix)))

        # <

        test_map = sparse_map1 < 0.5
        hpmap_test = np.zeros_like(hpmap1, dtype=np.bool_)
        gd, = np.where(hpmap1 > hpg.UNSEEN)
        hpmap_test[gd] = hpmap1[gd] < 0.5
        testing.assert_equal(hpmap_test,
                             test_map.get_values_pix(np.arange(npix)))

        # <=

        test_map = sparse_map1 <= 0.5
        hpmap_test = np.zeros_like(hpmap1, dtype=np.bool_)
        gd, = np.where(hpmap1 > hpg.UNSEEN)
        hpmap_test[gd] = hpmap1[gd] <= 0.5
        testing.assert_equal(hpmap_test,
                             test_map.get_values_pix(np.arange(npix)))

        # == with constant

        compare_value = values1[100]
        test_map = sparse_map1 == compare_value
        hpmap_test = np.zeros_like(hpmap1, dtype=np.bool_)
        gd, = np.where(hpmap1 > hpg.UNSEEN)
        hpmap_test[gd] = hpmap1[gd] == compare_value
        testing.assert_equal(hpmap_test,
                             test_map.get_values_pix(np.arange(npix)))

        # != with constant

        test_map = sparse_map1 != compare_value
        hpmap_test = np.zeros_like(hpmap1, dtype=np.bool_)
        gd, = np.where(hpmap1 > hpg.UNSEEN)
        hpmap_test[gd] = hpmap1[gd] != compare_value
        testing.assert_equal(hpmap_test,
                             test_map.get_values_pix(np.arange(npix)))

        # == map-map equality

        sparse_map2 = sparse_map1.copy()

        self.assertTrue(sparse_map1 == sparse_map2)
        self.assertFalse(sparse_map1 != sparse_map2)

        # != map-map inequality
        sparse_map2.update_values_pix(
            np.array([pixel1[0]]),
            np.array([values1[0] + 1.0])
        )
        self.assertFalse(sparse_map1 == sparse_map2)
        self.assertTrue(sparse_map1 != sparse_map2)

        # unequal metadata

        sparse_map3 = healsparse.HealSparseMap.make_empty(
            nside_coverage,
            nside_map * 2,
            np.float64
        )

        self.assertFalse(sparse_map1 == sparse_map3)
        self.assertTrue(sparse_map1 != sparse_map3)

    def test_max_negative(self):
        """
        Test max_union and max_intersection with negative values.
        """
        nside_coverage = 32
        nside_map = 64

        for dtype in [np.float32, np.float64, np.int16, np.int64]:
            with self.subTest(dtype=dtype.__name__):
                map1 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype)
                map2 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype)
                # Pixels 0, 1 are only in map1; pixels 5, 6 are only in map2.
                map1[np.arange(0, 5)] = np.array([-5, 3, -5, -1, -7], dtype=dtype)
                map2[np.arange(2, 7)] = np.array([-2, -4, 6, -8, 9], dtype=dtype)

                max_union = healsparse.max_union([map1, map2])
                self.assertEqual(max_union.dtype, np.dtype(dtype))
                testing.assert_array_equal(max_union.valid_pixels, np.arange(7))
                testing.assert_array_equal(max_union[np.arange(7)], [-5, 3, -2, -1, 6, -8, 9])

                max_intersection = healsparse.max_intersection([map1, map2])
                self.assertEqual(max_intersection.dtype, np.dtype(dtype))
                testing.assert_array_equal(max_intersection.valid_pixels, np.arange(2, 5))
                testing.assert_array_equal(max_intersection[np.arange(2, 5)], [-2, -1, 6])

    def test_min_max_dtype(self):
        """
        Test that the min and max operations do not change the datatype.
        """
        nside_coverage = 32
        nside_map = 128

        operations = [
            (healsparse.min_union, np.minimum, True),
            (healsparse.min_intersection, np.minimum, False),
            (healsparse.max_union, np.maximum, True),
            (healsparse.max_intersection, np.maximum, False),
        ]

        # Pixels 0-4 are in map1, pixels 2-6 are in map2.
        pixels1 = np.arange(0, 5)
        pixels2 = np.arange(2, 7)

        for dtype in [np.int16, np.int32, np.int64, np.uint8, np.uint64, np.float32, np.float64]:
            if np.issubdtype(dtype, np.integer):
                # Check large values; these cannot be represented by a
                # float64 for 64-bit integers.
                large = np.iinfo(dtype).max
                sentinel = 0
            else:
                # Check values larger than -UNSEEN.
                large = dtype(1e35)
                sentinel = hpg.UNSEEN
            values1 = np.array([large, 3, large, 1, 7], dtype=dtype)
            values2 = np.array([large - dtype(1), 4, 6, large, 9], dtype=dtype)

            map1 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype, sentinel=sentinel)
            map2 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, dtype, sentinel=sentinel)
            map1[pixels1] = values1
            map2[pixels2] = values2

            for operation, func, union in operations:
                with self.subTest(dtype=dtype.__name__, operation=operation.__name__):
                    expected = np.concatenate([values1[:2], func(values1[2:], values2[:3]), values2[3:]])
                    pixels = np.arange(7)
                    if not union:
                        expected, pixels = expected[2: 5], pixels[2: 5]

                    combined = operation([map1, map2])
                    self.assertEqual(combined.dtype, np.dtype(dtype))
                    testing.assert_array_equal(combined.valid_pixels, pixels)
                    testing.assert_array_equal(combined[pixels], expected)

        for bit_packed in [False, True]:
            map1 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.bool_,
                                                       bit_packed=bit_packed)
            map2 = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, np.bool_,
                                                       bit_packed=bit_packed)
            map1[pixels1] = True
            map2[pixels2] = True

            for operation, _, union in operations:
                with self.subTest(bit_packed=bit_packed, operation=operation.__name__):
                    combined = operation([map1, map2])
                    self.assertEqual(combined.dtype, np.dtype(np.bool_))
                    testing.assert_array_equal(combined.valid_pixels,
                                               np.arange(7) if union else np.arange(2, 5))

    def test_operations_chunked(self):
        """
        Test union/intersection operations against a full-sky brute-force
        computation, for different map types and chunk sizes.
        """
        nside_coverage = 8
        nside_map = 64

        rng = np.random.default_rng(12345)

        all_pixels = np.arange(hpg.nside_to_npixel(nside_map))

        # These maps partially overlap, and each has coverage pixels that
        # are not in the other maps.
        pixel_lists = []
        for ra in [50.0, 60.0, 45.0]:
            pixels = hpg.query_circle(nside_map, ra, 5.0, 15.0, nest=True)
            pixels = pixels[rng.uniform(size=pixels.size) < 0.9]
            # Put the coverage pixels out of order in memory.
            pixel_lists.append([pixels[pixels.size//2:], pixels[: pixels.size//2]])

        map_kwargs = {
            'float32': {'dtype': np.float32},
            'int32': {'dtype': np.int32},
            'bool': {'dtype': np.bool_},
            'bit_packed': {'dtype': np.bool_, 'bit_packed': True},
            'wide': {'dtype': healsparse.WIDE_MASK, 'wide_mask_maxbits': 20},
        }

        tests = [
            ('float32', healsparse.sum_union, np.add, True),
            ('float32', healsparse.sum_intersection, np.add, False),
            ('float32', healsparse.product_union, np.multiply, True),
            ('float32', healsparse.min_intersection, np.fmin, False),
            ('float32', healsparse.divide_intersection, np.divide, False),
            ('int32', healsparse.sum_union, np.add, True),
            ('int32', healsparse.or_union, np.bitwise_or, True),
            ('int32', healsparse.and_intersection, np.bitwise_and, False),
            ('bool', healsparse.sum_union, np.add, True),
            ('bit_packed', healsparse.sum_union, np.add, True),
            ('bit_packed', healsparse.sum_intersection, np.add, False),
            ('wide', healsparse.or_union, np.bitwise_or, True),
            ('wide', healsparse.or_intersection, np.bitwise_or, False),
        ]

        for name, operation, func, union in tests:
            maps = []
            for pixel_list in pixel_lists:
                m = healsparse.HealSparseMap.make_empty(nside_coverage, nside_map, **map_kwargs[name])
                for pixels in pixel_list:
                    if name == 'wide':
                        m.set_bits_pix(pixels, [2])
                        m.set_bits_pix(pixels[::3], [17])
                    elif m.dtype == np.bool_:
                        m[pixels] = True
                    else:
                        m[pixels] = rng.uniform(1, 100, size=pixels.size).astype(m.dtype)
                maps.append(m)

            # Compute the expected values from the full sky.
            valid = [m.get_values_pix(all_pixels, valid_mask=True) for m in maps]
            values = [m.get_values_pix(all_pixels) for m in maps]
            if m.dtype == np.bool_:
                values = [value.astype(np.int64) for value in values]
            elif operation is healsparse.divide_intersection:
                values = [value.astype(np.float64) for value in values]

            if union:
                good = np.any(valid, axis=0)
            else:
                good = np.all(valid, axis=0)
            self.assertGreater(good.sum(), 0)

            expected = np.zeros_like(values[0])
            touched = np.zeros(all_pixels.size, dtype=np.bool_)
            for value, use in zip(values, valid):
                first = use & ~touched
                expected[first] = value[first]
                again = use & touched
                expected[again] = func(expected[again], value[again])
                touched |= use

            # The coverage pixels have 64 pixels; these are all of the
            # coverage pixels at once, a few at a time, and one at a time.
            for chunk_size in [2**18, 200, 1]:
                with self.subTest(name=name, operation=operation.__name__, chunk_size=chunk_size):
                    with unittest.mock.patch('healsparse.operations._OPERATION_CHUNK_SIZE', chunk_size):
                        combined = operation(maps)

                    testing.assert_array_equal(combined.valid_pixels, all_pixels[good])
                    testing.assert_array_equal(combined.get_values_pix(all_pixels[good]), expected[good])


if __name__ == '__main__':
    unittest.main()
