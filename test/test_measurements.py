import os
import unittest
from tempfile import TemporaryDirectory

import imageio.v3 as imageio
import pandas as pd
import numpy as np
from skimage.measure import regionprops_table


class _CountingVolume:
    """A chunked in-memory volume that counts the reads of each chunk."""

    def __init__(self, data, chunks, delay=0.0, fail_once=False):
        import threading
        from collections import Counter

        self.data, self.chunks, self.shape, self.dtype, self.ndim = data, chunks, data.shape, data.dtype, data.ndim
        self.delay, self.fail_once = delay, fail_once
        self.reads = Counter()
        # A failing read waits for 'release' after it sets 'started'.
        self.started, self.release = threading.Event(), threading.Event()
        self._lock = threading.Lock()

    def __getitem__(self, box):
        import time

        chunk_id = tuple(s.start // ch for s, ch in zip(box, self.chunks))
        with self._lock:
            self.reads[chunk_id] += 1
            fail, self.fail_once = self.fail_once, False
        if fail:
            self.started.set()
            self.release.wait(5)
            raise RuntimeError("The read failed.")
        time.sleep(self.delay)
        return self.data[box].copy()


class TestMeasurements(unittest.TestCase):
    def setUp(self):
        from flamingo_tools.test_data import get_test_volume_and_segmentation

        tmp_dir = TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self.folder = tmp_dir.name
        self.image_path, self.seg_path, self.table_path = get_test_volume_and_segmentation(self.folder)

    def test_compute_object_measures(self):
        from flamingo_tools.postprocessing.measurements import compute_object_measures

        output_path = os.path.join(self.folder, "measurements.tsv")
        compute_object_measures(
            self.image_path, self.seg_path, self.table_path, output_path, n_threads=1
        )
        self.assertTrue(os.path.exists(output_path))

        table = pd.read_csv(output_path, sep="\t")
        self.assertTrue(len(table) >= 1)
        expected_columns = ["label_id", "mean", "stdev", "min", "max", "median"]
        expected_columns.extend([f"percentile-{p}" for p in (5, 10, 25, 75, 90, 95)])
        expected_columns.extend(["volume", "surface"])
        for col in expected_columns:
            self.assertIn(col, table.columns)

        n_objects = int(imageio.imread(self.seg_path).max())
        expected_shape = (n_objects, len(expected_columns))
        self.assertEqual(table.shape, expected_shape)

        image = imageio.imread(self.image_path)
        segmentation = imageio.imread(self.seg_path)
        properties = ("label", "intensity_mean", "intensity_std", "intensity_min", "intensity_max")
        expected_measures = regionprops_table(segmentation, intensity_image=image, properties=properties)
        expected_measures = pd.DataFrame(expected_measures)

        for (col, col_exp) in [
            ("label_id", "label"), ("mean", "intensity_mean"), ("stdev", "intensity_std"),
            ("min", "intensity_min"), ("max", "intensity_max"),
        ]:
            self.assertTrue(np.allclose(table[col].values, expected_measures[col_exp].values))

    # Test the object measurement functionality as it's used for the gfp intensity measurements:
    # - computing only median intensity
    # - with a dilation of 4
    # - with background subtraction
    # - and using a mask for the background subtraction
    def test_compute_object_measures_gfp(self):
        from flamingo_tools.postprocessing.measurements import compute_object_measures, compute_sgn_background_mask

        dilation = 4
        background_mask = compute_sgn_background_mask(self.image_path, self.seg_path, scale_factor=(2, 4, 4))

        output_path = os.path.join(self.folder, "measurements.tsv")
        compute_object_measures(
            self.image_path, self.seg_path, self.table_path, output_path, n_threads=1,
            dilation=dilation, median_only=True, feature_set="default_background_subtract",
            background_mask=background_mask,
        )
        self.assertTrue(os.path.exists(output_path))

        table = pd.read_csv(output_path, sep="\t")
        self.assertTrue(len(table) >= 1)
        expected_columns = ["label_id", "median"]
        for col in expected_columns:
            self.assertIn(col, table.columns)

    def test_background_mask_cache(self):
        """A background mask read from the cache equals the computed mask, and needs its scale factor."""
        from flamingo_tools.postprocessing.measurements import compute_sgn_background_mask, UpsampledMask

        cache_path = os.path.join(self.folder, "bg_mask.zarr")
        computed = compute_sgn_background_mask(self.image_path, self.seg_path, scale_factor=(2, 4, 4),
                                               cache_path=cache_path)
        cached = compute_sgn_background_mask(self.image_path, self.seg_path, scale_factor=(2, 4, 4),
                                             cache_path=cache_path)
        self.assertIsInstance(cached, UpsampledMask)
        np.testing.assert_array_equal(cached[:], computed[:])
        with self.assertRaises(ValueError):
            compute_sgn_background_mask(self.image_path, self.seg_path, scale_factor=(4, 4, 4),
                                        cache_path=cache_path)

    def test_object_measures_single_needs_output(self):
        from flamingo_tools.postprocessing.measurements import object_measures_single

        with self.assertRaises(ValueError):
            object_measures_single(self.table_path, self.seg_path, [self.image_path], out_paths=[])

    def test_object_measures_bg_cache_paths_without_json(self):
        from flamingo_tools.postprocessing.measurements import object_measures_json_wrapper

        out_path = os.path.join(self.folder, "measurements.tsv")
        cache_paths = [os.path.join(self.folder, f"bg_{i}.zarr") for i in range(2)]
        with self.assertRaises(ValueError):
            object_measures_json_wrapper(
                out_paths=[out_path], image_paths=[self.image_path], table_path=self.table_path,
                seg_path=self.seg_path, use_bg_mask=True, bg_cache_paths=cache_paths,
            )


class TestObjectFeatures(unittest.TestCase):
    """Feature functions on synthetic objects. These tests do not need the downloaded test data."""

    def test_normalize_background(self):
        """Every intensity measure drops by the background level, and the spread stays unchanged."""
        from flamingo_tools.postprocessing.measurements import _default_object_features, BACKGROUND_NORMALIZED_MEASURES

        background, voxel_size = 100, (0.38, 0.38, 0.38)
        rng = np.random.default_rng(0)
        shape = (80, 80, 80)
        bb = (slice(38, 44),) * 3

        image = np.full(shape, background, dtype="uint16")
        image[bb] = rng.integers(150, 400, size=(6, 6, 6)).astype("uint16")
        segmentation = np.zeros(shape, dtype="uint32")
        segmentation[bb] = 1
        table = pd.DataFrame({
            "label_id": [1],
            "bb_min_x": [38 * 0.38], "bb_min_y": [38 * 0.38], "bb_min_z": [38 * 0.38],
            "bb_max_x": [44 * 0.38], "bb_max_y": [44 * 0.38], "bb_max_z": [44 * 0.38],
            "anchor_x": [41 * 0.38], "anchor_y": [41 * 0.38], "anchor_z": [41 * 0.38],
        })

        raw = _default_object_features(1, table, image, segmentation, voxel_size=voxel_size)
        subtracted = _default_object_features(
            1, table, image, segmentation, voxel_size=voxel_size,
            background_radius=0.38 * 20, norm=np.subtract,
        )

        for measure in BACKGROUND_NORMALIZED_MEASURES:
            self.assertAlmostEqual(raw[measure] - subtracted[measure], background, places=6)
        # A constant offset does not change a spread.
        self.assertAlmostEqual(raw["stdev"], subtracted["stdev"], places=9)

        # The dilation widens the intensity mask only, the volume and surface stay those of the object.
        dilated = _default_object_features(
            1, table, image, segmentation, voxel_size=voxel_size,
            background_radius=0.38 * 20, norm=np.subtract, dilation=4,
        )
        self.assertAlmostEqual(dilated["volume"], raw["volume"], places=6)
        self.assertAlmostEqual(dilated["surface"], raw["surface"], places=6)

        percentiles = [
            subtracted[name] for name in
            ("percentile-5", "percentile-10", "percentile-25", "median",
             "percentile-75", "percentile-90", "percentile-95")
        ]
        self.assertEqual(percentiles, sorted(percentiles))

        # An object darker than its background gives a negative value, not an unsigned wraparound.
        dark = np.full(shape, background, dtype="uint16")
        dark[bb] = 40
        measures = _default_object_features(
            1, table, dark, segmentation, voxel_size=voxel_size,
            background_radius=0.38 * 20, norm=np.subtract,
        )
        self.assertAlmostEqual(measures["median"], 40 - background, places=6)

    def test_chunk_cached_volume(self):
        """A read through the chunk cache equals a direct read, also if the cache holds fewer chunks than a box."""
        import zarr
        from flamingo_tools.postprocessing.measurements import ChunkCachedVolume

        rng = np.random.default_rng(0)
        data = rng.integers(0, 1000, size=(37, 41, 29)).astype("uint16")
        with TemporaryDirectory() as tmp_dir:
            array = zarr.open_array(os.path.join(tmp_dir, "data.zarr"), mode="w", shape=data.shape,
                                    chunks=(8, 8, 8), dtype=data.dtype)
            array[:] = data
            cached = ChunkCachedVolume(array, max_bytes=4 * 8 ** 3 * data.itemsize, n_workers=4)
            self.assertEqual((cached.shape, cached.dtype, cached.chunks), (data.shape, data.dtype, (8, 8, 8)))

            boxes = [np.s_[:], np.s_[30:37, 35:41, 20:29], np.s_[5:5, 0:3, 0:3], np.s_[3, 2:9, :], np.s_[..., 7]]
            for _ in range(30):
                start = rng.integers(0, data.shape)
                stop = start + rng.integers(1, 20, size=3)
                boxes.append(tuple(slice(int(a), int(b)) for a, b in zip(start, stop)))
            for box in boxes:
                with self.subTest(box=box):
                    np.testing.assert_array_equal(cached[box], data[box])

    def test_chunk_cache_reads_each_chunk_once(self):
        """Parallel requests that miss the same chunk read it only once."""
        from concurrent import futures
        from flamingo_tools.postprocessing.measurements import ChunkCachedVolume

        data = np.random.default_rng(0).integers(0, 1000, size=(40, 40, 40)).astype("uint16")
        volume = _CountingVolume(data, chunks=(8, 8, 8), delay=0.01)
        cached = ChunkCachedVolume(volume, n_workers=4)
        boxes = [tuple(slice(start, start + 20) for start in (z, y, x))
                 for z, y, x in np.random.default_rng(1).integers(0, 20, size=(40, 3))]
        with futures.ThreadPoolExecutor(8) as pool:
            results = list(pool.map(cached.__getitem__, boxes))

        for box, result in zip(boxes, results):
            np.testing.assert_array_equal(result, data[box])
        self.assertEqual(max(volume.reads.values()), 1)

    def test_chunk_cache_failed_read(self):
        """A failed read raises in every request that waits for the chunk, and a later request reads it again."""
        import threading
        import time
        from flamingo_tools.postprocessing.measurements import ChunkCachedVolume

        data = np.arange(16 ** 3, dtype="uint16").reshape((16,) * 3)
        volume = _CountingVolume(data, chunks=(8, 8, 8), fail_once=True)
        cached = ChunkCachedVolume(volume, n_workers=1)
        box = np.s_[0:8, 0:8, 0:8]
        errors = []

        def read():
            try:
                cached[box]
            except RuntimeError as error:
                errors.append(error)

        first = threading.Thread(target=read)
        first.start()
        self.assertTrue(volume.started.wait(5))
        # The second request finds the chunk claimed by the first one and waits for it.
        second = threading.Thread(target=read)
        second.start()
        time.sleep(0.2)
        volume.release.set()
        first.join(5)
        second.join(5)

        self.assertEqual(len(errors), 2)
        np.testing.assert_array_equal(cached[box], data[box])
        self.assertEqual(volume.reads[(0, 0, 0)], 2)

    def test_upsampled_mask(self):
        """The low-resolution voxel i covers the voxels i * f to (i + 1) * f - 1."""
        from flamingo_tools.postprocessing.measurements import UpsampledMask

        rng = np.random.default_rng(0)
        shape, scale_factor = (10, 17, 13), (2, 4, 4)
        low = rng.random((5, 5, 4)) > 0.5
        expected = low.repeat(2, axis=0).repeat(4, axis=1).repeat(4, axis=2)[:10, :17, :13]
        mask = UpsampledMask(low, shape, scale_factor)
        self.assertEqual((mask.shape, mask.dtype), (shape, np.dtype(bool)))

        boxes = [np.s_[:], np.s_[9:10, 16:17, 12:13], np.s_[3:3, :, :], np.s_[4, 1:9, :], np.s_[..., 12]]
        for _ in range(30):
            start = rng.integers(0, shape)
            stop = np.minimum(start + rng.integers(1, 12, size=3), shape)
            boxes.append(tuple(slice(int(a), int(b)) for a, b in zip(start, stop)))
        for box in boxes:
            with self.subTest(box=box):
                np.testing.assert_array_equal(mask[box], expected[box])

        with self.assertRaises(ValueError):
            UpsampledMask(low, (10, 17, 17), scale_factor)

    def test_background_sphere_at_the_border(self):
        """The background sphere is centered on the object, also where the volume clips its box."""
        from flamingo_tools.postprocessing.measurements import _normalize_background

        shape, radius = (40, 40, 40), 10.5
        grid = np.indices(shape)
        # Each voxel has a different value, so the median depends on the position of the sphere.
        image = (grid[0] * 1600 + grid[1] * 40 + grid[2]).astype("uint16")
        for center in [(3, 20, 20), (20, 38, 1), (20, 20, 20)]:
            with self.subTest(center=center):
                inside = sum((g - c) ** 2 for g, c in zip(grid, center)) <= radius ** 2
                measures = _normalize_background(
                    {"median": 0.0}, image, None, center, (radius,) * 3, norm=np.subtract
                )
                self.assertEqual(-measures["median"], np.median(image[inside]))

    def test_spherical_mask_equal_radii(self):
        """For equal radii, the mask compares exact integer distances, so no voxel on the sphere moves by rounding."""
        from flamingo_tools.postprocessing.measurements import _spherical_mask

        # For the radius 13, the form sum(((g - c) / r) ** 2) <= 1 moves 72 voxels on the sphere by rounding.
        # 75 / 0.38 is the radius of the production data.
        cases = [
            ((31, 31, 31), 13.0, (15, 15, 15)),
            ((45, 45, 45), 20.0, (21, 22, 23)),
            ((30, 30, 30), 10.5, (3, 15, 29)),
            ((12, 400, 9), 75 / 0.38, (6, 198, 4)),
        ]
        for shape, radius, center in cases:
            with self.subTest(radius=radius):
                grid = np.ogrid[tuple(slice(0, s) for s in shape)]
                expected = sum((g - c) ** 2 for g, c in zip(grid, center)) <= radius ** 2
                np.testing.assert_array_equal(_spherical_mask(shape, (radius,) * 3, center), expected)

    def test_background_sphere_non_cubic_voxels(self):
        """The background region is a sphere in micrometer, also for voxels that are not cubes."""
        from flamingo_tools.postprocessing.measurements import _default_object_features

        # All three voxel sizes differ, so a swapped axis order gives a different region.
        voxel_size, background_radius = (0.25, 0.5, 1.0), 10.0
        shape, center = (26, 46, 86), (13, 23, 43)
        # Each voxel has a different value, so the median depends on the shape of the region.
        image = np.arange(np.prod(shape), dtype="uint32").reshape(shape)
        segmentation = np.zeros(shape, dtype="uint32")
        segmentation[12:15, 22:25, 42:45] = 1
        table = pd.DataFrame({
            "label_id": [1],
            "bb_min_x": [42 * 0.25], "bb_min_y": [22 * 0.5], "bb_min_z": [12 * 1.0],
            "bb_max_x": [45 * 0.25], "bb_max_y": [25 * 0.5], "bb_max_z": [15 * 1.0],
            "anchor_x": [43 * 0.25], "anchor_y": [23 * 0.5], "anchor_z": [13 * 1.0],
        })

        raw = _default_object_features(1, table, image, segmentation, voxel_size=voxel_size, median_only=True)
        subtracted = _default_object_features(
            1, table, image, segmentation, voxel_size=voxel_size, median_only=True,
            background_radius=background_radius, norm=np.subtract,
        )

        grid = np.indices(shape)
        distance2 = sum(((g - c) * size) ** 2 for g, c, size in zip(grid, center, voxel_size[::-1]))
        inside = distance2 <= background_radius ** 2
        self.assertEqual(raw["median"] - subtracted["median"], np.median(image[inside]))

    def test_spatial_order(self):
        """The objects are ordered along a Z-order curve of their anchors, with cells of 128 voxels."""
        from flamingo_tools.postprocessing.measurements import _spatial_order

        table = pd.DataFrame({
            "anchor_x": [300.0, 10.0, 10.0, 300.0, 20.0],
            "anchor_y": [10.0, 10.0, 300.0, 300.0, 20.0],
            "anchor_z": [10.0, 10.0, 10.0, 10.0, 10.0],
        })
        # The rows 1 and 4 share a cell, so they keep the order of the table.
        self.assertEqual(list(_spatial_order(table, (1.0, 1.0, 1.0))), [1, 4, 0, 2, 3])

    def test_chunked_data_gives_the_same_measures(self):
        """Chunked data goes through the caches in spatial order, and the table keeps the order of its rows."""
        import zarr
        from flamingo_tools.postprocessing.label_components import compute_table_on_the_fly
        from flamingo_tools.postprocessing.measurements import compute_object_measures_impl, _spatial_order

        voxel_size = (0.38, 0.38, 0.38)
        shape = (32, 300, 300)
        rng = np.random.default_rng(1)
        image = rng.integers(0, 1000, size=shape).astype("uint16")
        segmentation = np.zeros(shape, dtype="uint32")
        # The label order differs from the spatial order.
        for label_id, (y, x) in enumerate([(250, 250), (20, 20), (250, 20), (20, 250), (140, 140)], start=1):
            segmentation[12:20, y - 4:y + 4, x - 4:x + 4] = label_id
        table = compute_table_on_the_fly(segmentation, voxel_size=voxel_size)
        self.assertNotEqual(list(_spatial_order(table, voxel_size)), list(range(len(table))))
        background_mask = rng.random(shape) > 0.5

        kwargs = dict(
            n_threads=2, voxel_size=voxel_size, table=table, feature_set="default_background_subtract",
            background_mask=background_mask, dilation=1,
        )
        expected = compute_object_measures_impl(image, segmentation, **kwargs)
        ellipsoid_kwargs = dict(n_threads=2, voxel_size=voxel_size, table=table, feature_set="ellipsoid")
        expected_ellipsoids = compute_object_measures_impl(segmentation, segmentation, **ellipsoid_kwargs)
        with TemporaryDirectory() as tmp_dir:
            chunked = zarr.open_array(os.path.join(tmp_dir, "image.zarr"), mode="w", shape=shape,
                                      chunks=(16, 64, 64), dtype=image.dtype)
            chunked[:] = image
            chunked_seg = zarr.open_array(os.path.join(tmp_dir, "seg.zarr"), mode="w", shape=shape,
                                          chunks=(16, 64, 64), dtype=segmentation.dtype)
            chunked_seg[:] = segmentation
            measures = compute_object_measures_impl(chunked, chunked_seg, **kwargs)
            # The segmentation is also the image here, so both share one cache.
            ellipsoids = compute_object_measures_impl(chunked_seg, chunked_seg, **ellipsoid_kwargs)

        pd.testing.assert_frame_equal(measures, expected)
        self.assertEqual(list(measures.label_id), list(table.label_id))
        pd.testing.assert_frame_equal(ellipsoids, expected_ellipsoids)

    def test_ellipsoid_features(self):
        """The moment ellipsoid of a rotated solid ellipsoid has its semi-axes and its main axis."""
        from flamingo_tools.postprocessing.measurements import _ellipsoid_features
        from flamingo_tools.postprocessing.label_components import compute_table_on_the_fly

        voxel_size = 0.38
        semi_axes = np.array([14.0, 7.0, 5.0])
        # The unit axes in (x, y, z) order: a in the x-z plane, b along y.
        axes = np.array([[1.0, 0.0, 1.0], [0.0, 2 ** 0.5, 0.0], [1.0, 0.0, -1.0]]) / 2 ** 0.5
        coords = np.stack(np.indices((90, 90, 90))[::-1], axis=-1) * voxel_size - 45 * voxel_size
        inside = (((coords @ axes.T) / semi_axes) ** 2).sum(axis=-1) <= 1
        segmentation = inside.astype("uint32")

        table = compute_table_on_the_fly(segmentation, voxel_size)
        measures = _ellipsoid_features(1, table, segmentation, segmentation, voxel_size=(voxel_size,) * 3)
        np.testing.assert_allclose([measures["a"], measures["b"], measures["c"]], semi_axes, rtol=0.05)
        axis = np.array([measures["axis_x"], measures["axis_y"], measures["axis_z"]])
        self.assertLess(np.degrees(np.arccos(min(1.0, abs(axis @ axes[0])))), 3.0)


if __name__ == "__main__":
    unittest.main()
