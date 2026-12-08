import unittest
from fastapi.testclient import TestClient

from backend.main import app


class TestTerraSpectraBackend(unittest.TestCase):

    def setUp(self):
        self.client = TestClient(app)

    # Test 1: Home endpoint
    def test_home_endpoint(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["project"],
            "TerraSpectra"
        )

    # Test 2: Health check
    def test_health_endpoint(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["status"],
            "healthy"
        )

    # Test 3: Application information
    def test_info_endpoint(self):
        response = self.client.get("/api/info")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["backend"],
            "FastAPI"
        )

    # Test 4: Vegetation report
    def test_vegetation_report(self):
        data = {
            "ndvi": [
                [0.7, 0.8],
                [0.5, 0.9]
            ]
        }

        response = self.client.post(
            "/vegetation/report",
            json=data
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["success"])

    # Test 5: Vegetation stress
    def test_vegetation_stress(self):
        data = {
            "ndvi": [
                [0.1, 0.8],
                [0.2, 0.7]
            ]
        }

        response = self.client.post(
            "/vegetation/stress",
            json=data
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["success"])

    # Test 6: Field zone analysis
    def test_field_zones(self):
        data = {
            "ndvi": [
                [0.7, 0.8],
                [0.5, 0.9]
            ],
            "grid_rows": 2,
            "grid_cols": 2
        }

        response = self.client.post(
            "/vegetation/zones",
            json=data
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["total_zones"], 4)

    # Test 7: Invalid NDVI input
    def test_invalid_ndvi(self):
        data = {
            "ndvi": [
                [1.5, 0.8],
                [0.5, 0.9]
            ]
        }

        response = self.client.post(
            "/vegetation/report",
            json=data
        )

        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()