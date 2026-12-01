import numpy as np


def validate_bands(*bands):
    """Check that input spectral bands have matching dimensions."""
    arrays = [np.asarray(band, dtype=float) for band in bands]

    if any(array.shape != arrays[0].shape for array in arrays):
        raise ValueError("All spectral bands must have the same shape.")

    if any(not np.all(np.isfinite(array)) for array in arrays):
        raise ValueError("Bands must contain only finite values.")

    return arrays


def safe_divide(numerator, denominator):
    """Perform division safely."""
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=np.abs(denominator) > 1e-10
    )


def calculate_ndvi(nir, red):
    """Calculate Normalized Difference Vegetation Index."""
    nir, red = validate_bands(nir, red)
    return safe_divide(nir - red, nir + red)


def calculate_gndvi(nir, green):
    """Calculate Green Normalized Difference Vegetation Index."""
    nir, green = validate_bands(nir, green)
    return safe_divide(nir - green, nir + green)


def calculate_savi(nir, red, soil_factor=0.5):
    """Calculate Soil Adjusted Vegetation Index."""
    nir, red = validate_bands(nir, red)

    numerator = (nir - red) * (1 + soil_factor)
    denominator = nir + red + soil_factor

    return safe_divide(numerator, denominator)


def calculate_evi(nir, red, blue):
    """Calculate Enhanced Vegetation Index."""
    nir, red, blue = validate_bands(nir, red, blue)

    numerator = 2.5 * (nir - red)
    denominator = nir + 6 * red - 7.5 * blue + 1

    return safe_divide(numerator, denominator)


def classify_vegetation(ndvi):
    """Classify vegetation based on NDVI values."""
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


def summarize_ndvi(ndvi):
    """Generate basic NDVI statistics."""
    ndvi = np.asarray(ndvi, dtype=float)

    return {
        "mean_ndvi": round(float(np.mean(ndvi)), 4),
        "minimum_ndvi": round(float(np.min(ndvi)), 4),
        "maximum_ndvi": round(float(np.max(ndvi)), 4)
    }


if __name__ == "__main__":

    # Synthetic reflectance data for demonstration
    nir = np.random.uniform(0.4, 0.9, (128, 128))
    red = np.random.uniform(0.1, 0.4, (128, 128))
    green = np.random.uniform(0.2, 0.5, (128, 128))
    blue = np.random.uniform(0.1, 0.3, (128, 128))

    ndvi = calculate_ndvi(nir, red)
    gndvi = calculate_gndvi(nir, green)
    savi = calculate_savi(nir, red)
    evi = calculate_evi(nir, red, blue)

    print("===== TerraSpectra Vegetation Analysis =====")
    print("NDVI:", summarize_ndvi(ndvi))
    print("GNDVI Mean:", round(float(np.mean(gndvi)), 4))
    print("SAVI Mean:", round(float(np.mean(savi)), 4))
    print("EVI Mean:", round(float(np.mean(evi)), 4))

    vegetation_map = classify_vegetation(ndvi)

    print("\nVegetation Classification:")
    categories, counts = np.unique(
        vegetation_map, return_counts=True
    )

    for category, count in zip(categories, counts):
        print(category, ":", int(count), "pixels")