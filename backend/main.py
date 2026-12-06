from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List
import numpy as np

from src.preprocessing.vegetation_indices import (
    generate_vegetation_report,
    detect_vegetation_stress,
    analyze_field_zones,
    calculate_ndvi_change,
    generate_change_summary
)


# ---------------------------------------------
# 1. Create FastAPI application
# ---------------------------------------------

app = FastAPI(
    title="TerraSpectra API",
    description="Backend API for precision agriculture analysis",
    version="1.0.0"
)


# ---------------------------------------------
# 2. Configure frontend connection
# ---------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ---------------------------------------------
# 3. Request data models
# ---------------------------------------------

class NDVIRequest(BaseModel):
    ndvi: List[List[float]]


class NDVIComparisonRequest(BaseModel):
    previous_ndvi: List[List[float]]
    current_ndvi: List[List[float]]


class ZoneRequest(BaseModel):
    ndvi: List[List[float]]
    grid_rows: int = Field(default=4, ge=1)
    grid_cols: int = Field(default=4, ge=1)


# ---------------------------------------------
# 4. Convert and validate NDVI data
# ---------------------------------------------

def prepare_ndvi(data):
    try:
        ndvi = np.asarray(data, dtype=float)

        if ndvi.ndim != 2 or ndvi.size == 0:
            raise ValueError("NDVI must be a non-empty 2D array.")

        if not np.all(np.isfinite(ndvi)):
            raise ValueError("NDVI contains invalid values.")

        if np.any(ndvi < -1) or np.any(ndvi > 1):
            raise ValueError("NDVI values must be between -1 and 1.")

        return ndvi

    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error))


# ---------------------------------------------
# 5. Home endpoint
# ---------------------------------------------

@app.get("/")
def home():
    return {
        "project": "TerraSpectra",
        "message": "Precision Agriculture API is running",
        "version": "1.0.0"
    }


# ---------------------------------------------
# 6. Health check endpoint
# ---------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "TerraSpectra",
        "backend": "running"
    }


# ---------------------------------------------
# 7. Vegetation report endpoint
# ---------------------------------------------

@app.post("/vegetation/report")
def vegetation_report(request: NDVIRequest):

    ndvi = prepare_ndvi(request.ndvi)

    try:
        report = generate_vegetation_report(ndvi)

        return {
            "success": True,
            "message": "Vegetation report generated",
            "report": report
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


# ---------------------------------------------
# 8. Vegetation stress endpoint
# ---------------------------------------------

@app.post("/vegetation/stress")
def vegetation_stress(request: NDVIRequest):

    ndvi = prepare_ndvi(request.ndvi)

    try:
        result = detect_vegetation_stress(ndvi)

        return {
            "success": True,
            "stress_analysis": result
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


# ---------------------------------------------
# 9. Field zone analysis endpoint
# ---------------------------------------------

@app.post("/vegetation/zones")
def field_zone_analysis(request: ZoneRequest):

    ndvi = prepare_ndvi(request.ndvi)

    try:
        zones = analyze_field_zones(
            ndvi,
            request.grid_rows,
            request.grid_cols
        )

        return {
            "success": True,
            "total_zones": len(zones),
            "zones": zones
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


# ---------------------------------------------
# 10. NDVI comparison endpoint
# ---------------------------------------------

@app.post("/vegetation/compare")
def compare_vegetation(request: NDVIComparisonRequest):

    previous = prepare_ndvi(request.previous_ndvi)
    current = prepare_ndvi(request.current_ndvi)

    if previous.shape != current.shape:
        raise HTTPException(
            status_code=400,
            detail="Both NDVI arrays must have the same dimensions."
        )

    try:
        change = calculate_ndvi_change(previous, current)

        summary = generate_change_summary(change)

        return {
            "success": True,
            "message": "Vegetation comparison completed",
            "change_summary": summary
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


# ---------------------------------------------
# 11. Application information
# ---------------------------------------------

@app.get("/api/info")
def application_info():

    return {
        "project": "TerraSpectra",
        "purpose": "Precision Agriculture",
        "features": [
            "Vegetation Health Analysis",
            "Vegetation Stress Detection",
            "Field Zone Analysis",
            "NDVI Temporal Comparison"
        ],
        "backend": "FastAPI",
        "analysis_library": "NumPy"
    }