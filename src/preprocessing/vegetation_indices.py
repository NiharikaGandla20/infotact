import numpy as np


# --------------------------------------------------
# 1. Validate input bands
# --------------------------------------------------

def validate_bands(*bands):
    """
    Check whether the input satellite bands are valid.
    All bands must have the same shape.
    """
    if not bands:
        raise ValueError("At least one band is required.")

    arrays = [np.asarray(band, dtype=float) for band in bands]

    if any(array.size == 0 for array in arrays):
        raise ValueError("Band data cannot be empty.")

    if any(not np.all(np.isfinite(array)) for array in arrays):
        raise ValueError("Band data contains invalid values.")

    if any(array.shape != arrays[0].shape for array in arrays):
        raise ValueError("All bands must have the same shape.")

    return arrays


# --------------------------------------------------
# 2. Safe division
# --------------------------------------------------

def safe_divide(numerator, denominator):
    """
    Perform division safely to avoid division-by-zero errors.
    """
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)

    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=denominator != 0
    )


# --------------------------------------------------
# 3. NDVI calculation
# --------------------------------------------------

def calculate_ndvi(nir, red):
    """
    Calculate Normalized Difference Vegetation Index.

    NDVI = (NIR - Red) / (NIR + Red)
    """
    nir, red = validate_bands(nir, red)

    ndvi = safe_divide(nir - red, nir + red)

    return np.clip(ndvi, -1, 1)


# --------------------------------------------------
# 4. GNDVI calculation
# --------------------------------------------------

def calculate_gndvi(nir, green):
    """
    Calculate Green Normalized Difference Vegetation Index.

    GNDVI = (NIR - Green) / (NIR + Green)
    """
    nir, green = validate_bands(nir, green)

    gndvi = safe_divide(nir - green, nir + green)

    return np.clip(gndvi, -1, 1)


# --------------------------------------------------
# 5. SAVI calculation
# --------------------------------------------------

def calculate_savi(nir, red, soil_factor=0.5):
    """
    Calculate Soil Adjusted Vegetation Index.

    SAVI = ((NIR - Red) / (NIR + Red + L)) * (1 + L)
    """
    nir, red = validate_bands(nir, red)

    if soil_factor < 0:
        raise ValueError("Soil factor cannot be negative.")

    savi = safe_divide(
        (nir - red) * (1 + soil_factor),
        nir + red + soil_factor
    )

    return savi


# --------------------------------------------------
# 6. EVI calculation
# --------------------------------------------------

def calculate_evi(nir, red, blue):
    """
    Calculate Enhanced Vegetation Index.

    EVI = 2.5 * (NIR - Red) /
          (NIR + 6*Red - 7.5*Blue + 1)
    """
    nir, red, blue = validate_bands(nir, red, blue)

    denominator = nir + 6 * red - 7.5 * blue + 1

    evi = safe_divide(
        2.5 * (nir - red),
        denominator
    )

    return evi


# --------------------------------------------------
# 7. Vegetation classification
# --------------------------------------------------

def classify_vegetation(ndvi):
    """
    Classify vegetation based on NDVI values.
    """
    ndvi = np.asarray(ndvi, dtype=float)

    if not np.all(np.isfinite(ndvi)):
        raise ValueError("NDVI contains invalid values.")

    if np.any(ndvi < -1) or np.any(ndvi > 1):
        raise ValueError("NDVI values must be between -1 and 1.")

    conditions = [
        ndvi < 0.2,
        (ndvi >= 0.2) & (ndvi < 0.4),
        (ndvi >= 0.4) & (ndvi < 0.6),
        ndvi >= 0.6
    ]

    categories = [
        "Poor Vegetation",
        "Low Vegetation",
        "Moderate Vegetation",
        "Healthy Vegetation"
    ]

    return np.select(conditions, categories, default="Unknown")


# --------------------------------------------------
# 8. NDVI summary
# --------------------------------------------------

def summarize_ndvi(ndvi):
    """
    Generate basic statistical information about NDVI.
    """
    ndvi = np.asarray(ndvi, dtype=float)

    if ndvi.size == 0:
        raise ValueError("NDVI array cannot be empty.")

    if not np.all(np.isfinite(ndvi)):
        raise ValueError("NDVI contains invalid values.")

    if np.any(ndvi < -1) or np.any(ndvi > 1):
        raise ValueError("NDVI values must be between -1 and 1.")

    return {
        "minimum_ndvi": round(float(np.min(ndvi)), 4),
        "maximum_ndvi": round(float(np.max(ndvi)), 4),
        "average_ndvi": round(float(np.mean(ndvi)), 4),
        "median_ndvi": round(float(np.median(ndvi)), 4)
    }


# --------------------------------------------------
# 9. Compare NDVI across two dates
# --------------------------------------------------

def calculate_ndvi_change(previous_ndvi, current_ndvi):
    """
    Calculate the difference between NDVI from two dates.
    """
    previous_ndvi, current_ndvi = validate_bands(
        previous_ndvi,
        current_ndvi
    )

    if (
        np.any(previous_ndvi < -1)
        or np.any(previous_ndvi > 1)
        or np.any(current_ndvi < -1)
        or np.any(current_ndvi > 1)
    ):
        raise ValueError("NDVI values must be between -1 and 1.")

    return current_ndvi - previous_ndvi


# --------------------------------------------------
# 10. Classify NDVI changes
# --------------------------------------------------

def classify_ndvi_change(change):
    """
    Identify whether vegetation health has improved,
    declined, or remained stable.
    """
    change = np.asarray(change, dtype=float)

    if not np.all(np.isfinite(change)):
        raise ValueError("Change data contains invalid values.")

    conditions = [
        change > 0.05,
        change < -0.05
    ]

    categories = [
        "Improved",
        "Declined"
    ]

    return np.select(
        conditions,
        categories,
        default="Stable"
    )


# --------------------------------------------------
# 11. Generate NDVI change summary
# --------------------------------------------------

def generate_change_summary(change_map):
    """
    Calculate the percentage of pixels that improved,
    declined, or remained stable.
    """
    change_map = np.asarray(change_map, dtype=float)

    if change_map.size == 0:
        raise ValueError("Change map cannot be empty.")

    if not np.all(np.isfinite(change_map)):
        raise ValueError("Change map contains invalid values.")

    classifications = classify_ndvi_change(change_map)

    total_pixels = change_map.size

    result = {}

    for category in ["Improved", "Declined", "Stable"]:
        count = int(np.sum(classifications == category))

        result[category] = {
            "pixel_count": count,
            "percentage": round(
                count / total_pixels * 100, 2
            )
        }

    return result


# --------------------------------------------------
# 12. Vegetation health percentage analysis
# --------------------------------------------------

def calculate_vegetation_health_percentage(ndvi):
    """
    Calculate the percentage of land in each
    vegetation health category.
    """
    ndvi = np.asarray(ndvi, dtype=float)

    if ndvi.size == 0:
        raise ValueError("NDVI array cannot be empty.")

    if not np.all(np.isfinite(ndvi)):
        raise ValueError("NDVI contains invalid values.")

    if np.any(ndvi < -1) or np.any(ndvi > 1):
        raise ValueError("NDVI values must be between -1 and 1.")

    total_pixels = ndvi.size

    categories = {
        "Poor Vegetation": np.sum(ndvi < 0.2),
        "Low Vegetation": np.sum(
            (ndvi >= 0.2) & (ndvi < 0.4)
        ),
        "Moderate Vegetation": np.sum(
            (ndvi >= 0.4) & (ndvi < 0.6)
        ),
        "Healthy Vegetation": np.sum(ndvi >= 0.6)
    }

    result = {}

    for category, count in categories.items():
        result[category] = {
            "pixel_count": int(count),
            "percentage": round(
                float(count / total_pixels * 100), 2
            )
        }

    return result


# --------------------------------------------------
# 13. Complete vegetation analysis
# --------------------------------------------------

def generate_vegetation_report(ndvi):
    """
    Generate a combined vegetation health report.
    """
    summary = summarize_ndvi(ndvi)

    health_percentages = calculate_vegetation_health_percentage(
        ndvi
    )

    return {
        "ndvi_statistics": summary,
        "vegetation_health": health_percentages
    }


# --------------------------------------------------
# 14. Test the functions
# --------------------------------------------------
# --------------------------------------------------
# 14. Vegetation Stress Detection
# --------------------------------------------------

def detect_vegetation_stress(ndvi, stress_threshold=0.3):
    """
    Identify vegetation areas that may be under stress
    using NDVI values.

    NDVI below the threshold is marked as stressed.
    """

    ndvi = np.asarray(ndvi, dtype=float)

    if ndvi.size == 0:
        raise ValueError("NDVI array cannot be empty.")

    if not np.all(np.isfinite(ndvi)):
        raise ValueError("NDVI contains invalid values.")

    if np.any(ndvi < -1) or np.any(ndvi > 1):
        raise ValueError("NDVI values must be between -1 and 1.")

    if not -1 <= stress_threshold <= 1:
        raise ValueError("Threshold must be between -1 and 1.")

    stressed_mask = ndvi < stress_threshold

    total_pixels = ndvi.size
    stressed_pixels = int(np.sum(stressed_mask))
    healthy_pixels = total_pixels - stressed_pixels

    return {
        "total_pixels": int(total_pixels),
        "stressed_pixels": stressed_pixels,
        "healthy_pixels": healthy_pixels,
        "stress_percentage": round(
            stressed_pixels / total_pixels * 100, 2
        ),
        "healthy_percentage": round(
            healthy_pixels / total_pixels * 100, 2
        )
    }
# --------------------------------------------------
# 15. Field Zone-wise Health Analysis
# --------------------------------------------------

def analyze_field_zones(ndvi, grid_rows=4, grid_cols=4):
    """
    Divide a field into smaller zones and analyze
    the vegetation health of each zone.
    """

    ndvi = np.asarray(ndvi, dtype=float)

    if ndvi.ndim != 2:
        raise ValueError("NDVI must be a 2D array.")

    if ndvi.size == 0:
        raise ValueError("NDVI data cannot be empty.")

    if not np.all(np.isfinite(ndvi)):
        raise ValueError("NDVI contains invalid values.")

    if np.any(ndvi < -1) or np.any(ndvi > 1):
        raise ValueError("NDVI values must be between -1 and 1.")

    if grid_rows <= 0 or grid_cols <= 0:
        raise ValueError("Grid dimensions must be positive.")

    if grid_rows > ndvi.shape[0] or grid_cols > ndvi.shape[1]:
        raise ValueError("Grid dimensions exceed image dimensions.")

    row_zones = np.array_split(ndvi, grid_rows, axis=0)
    results = []

    for row_index, row_zone in enumerate(row_zones):
        column_zones = np.array_split(
            row_zone, grid_cols, axis=1
        )

        for col_index, zone in enumerate(column_zones):
            average = float(np.mean(zone))

            if average < 0.2:
                health = "Poor"
            elif average < 0.4:
                health = "Low"
            elif average < 0.6:
                health = "Moderate"
            else:
                health = "Healthy"

            results.append({
                "zone": f"Zone {row_index + 1}-{col_index + 1}",
                "average_ndvi": round(average, 4),
                "health_status": health,
                "pixel_count": int(zone.size)
            })

    return results
if __name__ == "__main__":

    # Generate sample reflectance data.
    # This is synthetic data, not real satellite imagery.
    np.random.seed(42)

    nir = np.random.uniform(0.4, 0.9, (128, 128))
    red = np.random.uniform(0.05, 0.3, (128, 128))
    green = np.random.uniform(0.1, 0.4, (128, 128))
    blue = np.random.uniform(0.05, 0.25, (128, 128))

    # Calculate vegetation indices.
    ndvi = calculate_ndvi(nir, red)
    gndvi = calculate_gndvi(nir, green)
    savi = calculate_savi(nir, red)
    evi = calculate_evi(nir, red, blue)

    print("\n--- Vegetation Indices ---")
    print("Average NDVI:", round(float(np.mean(ndvi)), 4))
    print("Average GNDVI:", round(float(np.mean(gndvi)), 4))
    print("Average SAVI:", round(float(np.mean(savi)), 4))
    print("Average EVI:", round(float(np.mean(evi)), 4))

    # Generate vegetation report.
    report = generate_vegetation_report(ndvi)

    print("\n--- Vegetation Report ---")
    print(report)

    # Simulate NDVI data from an earlier date.
    previous_ndvi = np.random.uniform(0.2, 0.7, (128, 128))

    # Calculate vegetation changes.
    change_map = calculate_ndvi_change(
        previous_ndvi,
        ndvi
    )

    print("\n--- NDVI Change Summary ---")
    print(generate_change_summary(change_map))