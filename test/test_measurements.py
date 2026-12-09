import os
import unittest
from tempfile import TemporaryDirectory

import imageio.v3 as imageio
import pandas as pd
import numpy as np
from skimage.measure import regionprops_table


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

    def test_chunked_image_gives_the_same_measures(self):
        """A chunked image goes through the cache in spatial order, and the table keeps the order of its rows."""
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
        with TemporaryDirectory() as tmp_dir:
            chunked = zarr.open_array(os.path.join(tmp_dir, "image.zarr"), mode="w", shape=shape,
                                      chunks=(16, 64, 64), dtype=image.dtype)
            chunked[:] = image
            measures = compute_object_measures_impl(chunked, segmentation, **kwargs)

        pd.testing.assert_frame_equal(measures, expected)
        self.assertEqual(list(measures.label_id), list(table.label_id))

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
