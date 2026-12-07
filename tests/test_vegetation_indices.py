import unittest
import numpy as np

from src.preprocessing.vegetation_indices import (
    calculate_ndvi,
    calculate_gndvi,
    calculate_savi,
    calculate_evi,
    classify_vegetation,
    summarize_ndvi
)


class TestVegetationIndices(unittest.TestCase):

    def setUp(self):
        self.nir = np.array([[0.8, 0.7], [0.6, 0.9]])
        self.red = np.array([[0.2, 0.3], [0.2, 0.1]])
        self.green = np.array([[0.3, 0.4], [0.3, 0.2]])
        self.blue = np.array([[0.1, 0.2], [0.1, 0.1]])

    def test_ndvi_calculation(self):
        result = calculate_ndvi(self.nir, self.red)
        expected = (self.nir - self.red) / (self.nir + self.red)
        np.testing.assert_allclose(result, expected)

    def test_gndvi_calculation(self):
        result = calculate_gndvi(self.nir, self.green)
        self.assertEqual(result.shape, self.nir.shape)

    def test_savi_calculation(self):
        result = calculate_savi(self.nir, self.red)
        self.assertEqual(result.shape, self.nir.shape)

    def test_evi_calculation(self):
        result = calculate_evi(self.nir, self.red, self.blue)
        self.assertEqual(result.shape, self.nir.shape)

    def test_ndvi_range(self):
        result = calculate_ndvi(self.nir, self.red)
        self.assertTrue(np.all(result >= -1))
        self.assertTrue(np.all(result <= 1))

    def test_vegetation_classification(self):
        ndvi = np.array([0.1, 0.3, 0.5, 0.8])
        result = classify_vegetation(ndvi)

        self.assertEqual(result[0], "Poor Vegetation")
        self.assertEqual(result[1], "Low Vegetation")
        self.assertEqual(result[2], "Moderate Vegetation")
        self.assertEqual(result[3], "Healthy Vegetation")

    def test_ndvi_summary(self):
        ndvi = np.array([0.2, 0.4, 0.6, 0.8])
        result = summarize_ndvi(ndvi)

        self.assertEqual(result["minimum_ndvi"], 0.2)
        self.assertEqual(result["maximum_ndvi"], 0.8)
        self.assertEqual(result["average_ndvi"], 0.5)

    def test_invalid_band_shapes(self):
        with self.assertRaises(ValueError):
            calculate_ndvi(
                np.array([[0.5, 0.6]]),
                np.array([[0.2, 0.3, 0.4]])
            )


if __name__ == "__main__":
    unittest.main()