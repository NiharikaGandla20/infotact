import numpy as np


# 1. Validate spectral bands
def validate_bands(*bands):
    """Validate input spectral bands."""

    arrays = [np.asarray(band, dtype=float) for band in bands]

    if any(array.shape != arrays[0].shape for array in arrays):
        raise ValueError("All spectral bands must have the same shape.")

    for array in arrays:
        if not np.all(np.isfinite(array)):
            raise ValueError("Bands must contain only finite values.")

    return arrays


# 2. Safe division
def safe_divide(numerator, denominator):
    """Perform division while avoiding division by zero."""

    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=np.abs(denominator) > 1e-10
    )


# 3. Calculate NDVI
def calculate_ndvi(nir, red):
    """
    Normalized Difference Vegetation Index.
    """

    nir, red = validate_bands(nir, red)

    return safe_divide(nir - red, nir + red)


# 4. Calculate GNDVI
def calculate_gndvi(nir, green):
    """
    Green Normalized Difference Vegetation Index.
    """

    nir, green = validate_bands(nir, green)

    return safe_divide(nir - green, nir + green)


# 5. Calculate SAVI
def calculate_savi(nir, red, soil_factor=0.5):
    """
    Soil Adjusted Vegetation Index.
    """

    nir, red = validate_bands(nir, red)

    numerator = (nir - red) * (1 + soil_factor)
    denominator = nir + red + soil_factor

    return safe_divide(numerator, denominator)


# 6. Calculate EVI
def calculate_evi(nir, red, blue):
    """
    Enhanced Vegetation Index.
    """

    nir, red, blue = validate_bands(nir, red, blue)

    numerator = 2.5 * (nir - red)
    denominator = nir + 6 * red - 7.5 * blue + 1

    return safe_divide(numerator, denominator)


# 7. Classify vegetation
def classify_vegetation(ndvi):
    """
    Classify vegetation according to NDVI values.
    """

    ndvi = np.asarray(ndvi, dtype=float)

    return np.select(
        [
            ndvi < 0.2,
            (ndvi >= 0.2) & (ndvi < 0.4),
            (ndvi >= 0.4) & (ndvi < 0.6),
            ndvi >= 0.6
        ],
        [
            "Poor Vegetation",
            "Low Vegetation",
            "Moderate Vegetation",
            "Healthy Vegetation"
        ],
        default="Unknown"
    )


# 8. Generate NDVI summary
def summarize_ndvi(ndvi):
    """
    Calculate NDVI statistics.
    """

    ndvi = np.asarray(ndvi, dtype=float)

    if ndvi.size == 0 or not np.all(np.isfinite(ndvi)):
        raise ValueError("NDVI must contain finite values.")

    return {
        "mean_ndvi": round(float(np.mean(ndvi)), 4),
        "minimum_ndvi": round(float(np.min(ndvi)), 4),
        "maximum_ndvi": round(float(np.max(ndvi)), 4)
    }


# 9. Calculate NDVI change between two dates
def calculate_ndvi_change(previous_ndvi, current_ndvi):
    """
    Compare vegetation health between two observation dates.
    """

    previous_ndvi = np.asarray(previous_ndvi, dtype=float)
    current_ndvi = np.asarray(current_ndvi, dtype=float)

    if previous_ndvi.shape != current_ndvi.shape:
        raise ValueError("Both NDVI arrays must have the same shape.")

    if previous_ndvi.size == 0:
        raise ValueError("NDVI arrays cannot be empty.")

    if not np.all(np.isfinite(previous_ndvi)):
        raise ValueError("Previous NDVI contains invalid values.")

    if not np.all(np.isfinite(current_ndvi)):
        raise ValueError("Current NDVI contains invalid values.")

    return current_ndvi - previous_ndvi


# 10. Classify NDVI changes
def classify_ndvi_change(change):
    """
    Identify vegetation improvement or decline.
    """

    change = np.asarray(change, dtype=float)

    if not np.all(np.isfinite(change)):
        raise ValueError("Change values must be finite.")

    return np.select(
        [
            change > 0.05,
            change < -0.05
        ],
        [
            "Vegetation Improved",
            "Vegetation Declined"
        ],
        default="No Significant Change"
    )


# 11. Generate vegetation change summary
def generate_change_summary(change_map):
    """
    Calculate pixel count and percentage
    for each vegetation change category.
    """

    change_map = np.asarray(change_map)

    if change_map.size == 0:
        raise ValueError("Change map cannot be empty.")

    categories, counts = np.unique(
        change_map,
        return_counts=True
    )

    total_pixels = change_map.size

    summary = {}

    for category, count in zip(categories, counts):

        summary[str(category)] = {
            "pixels": int(count),
            "percentage": round(
                float(count / total_pixels * 100), 2
            )
        }

    return summary


# 12. Main execution
if __name__ == "__main__":

    # Generate synthetic reflectance data
    nir = np.random.uniform(0.4, 0.9, (128, 128))
    red = np.random.uniform(0.1, 0.4, (128, 128))
    green = np.random.uniform(0.2, 0.5, (128, 128))
    blue = np.random.uniform(0.1, 0.3, (128, 128))

    print("===== TerraSpectra Vegetation Analysis =====")

    # Calculate vegetation indices
    ndvi = calculate_ndvi(nir, red)
    gndvi = calculate_gndvi(nir, green)
    savi = calculate_savi(nir, red)
    evi = calculate_evi(nir, red, blue)

    print("\nVegetation Indices:")
    print("NDVI:", summarize_ndvi(ndvi))
    print("GNDVI Mean:", round(float(np.mean(gndvi)), 4))
    print("SAVI Mean:", round(float(np.mean(savi)), 4))
    print("EVI Mean:", round(float(np.mean(evi)), 4))

    # Vegetation classification
    vegetation_map = classify_vegetation(ndvi)

    print("\nVegetation Classification:")

    categories, counts = np.unique(
        vegetation_map,
        return_counts=True
    )

    for category, count in zip(categories, counts):
        print(category, ":", int(count), "pixels")

    # Temporal NDVI change detection
    previous_ndvi = np.random.uniform(0.3, 0.6, (128, 128))
    current_ndvi = np.random.uniform(0.3, 0.8, (128, 128))

    change = calculate_ndvi_change(
        previous_ndvi,
        current_ndvi
    )

    change_map = classify_ndvi_change(change)

    print("\nTemporal Vegetation Change:")

    change_summary = generate_change_summary(change_map)

    for category, details in change_summary.items():
        print(category, ":", details)