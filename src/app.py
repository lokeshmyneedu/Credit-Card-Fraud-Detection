# src/app.py
"""
FastAPI Application for Credit Card Fraud Detection
====================================================
RESTful API for real-time fraud detection predictions.

Run with:
    uvicorn app:app --reload --port 8000

API Documentation:
    http://localhost:8000/docs (Swagger UI)
    http://localhost:8000/redoc (ReDoc)
"""

import sys
from pathlib import Path
from typing import Optional, List, Union
from datetime import datetime
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Add src to path for imports
src_path = Path(__file__).parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

try:
    from .predict import FraudPredictor
except ImportError:
    from predict import FraudPredictor

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# Pydantic Models for Request/Response
# =============================================================================

class TransactionInput(BaseModel):
    """Input schema for a single transaction."""
    
    Time: float = Field(..., description="Seconds elapsed since first transaction", example=50000)
    V1: float = Field(..., description="PCA component V1", example=-1.35)
    V2: float = Field(..., description="PCA component V2", example=0.56)
    V3: float = Field(..., description="PCA component V3", example=1.23)
    V4: float = Field(..., description="PCA component V4", example=0.89)
    V5: float = Field(..., description="PCA component V5", example=-0.45)
    V6: float = Field(..., description="PCA component V6", example=0.12)
    V7: float = Field(..., description="PCA component V7", example=-0.78)
    V8: float = Field(..., description="PCA component V8", example=0.34)
    V9: float = Field(..., description="PCA component V9", example=-0.23)
    V10: float = Field(..., description="PCA component V10", example=-1.56)
    V11: float = Field(..., description="PCA component V11", example=0.67)
    V12: float = Field(..., description="PCA component V12", example=-1.89)
    V13: float = Field(..., description="PCA component V13", example=0.45)
    V14: float = Field(..., description="PCA component V14 (key predictor)", example=-2.34)
    V15: float = Field(..., description="PCA component V15", example=0.23)
    V16: float = Field(..., description="PCA component V16", example=-0.56)
    V17: float = Field(..., description="PCA component V17", example=-1.12)
    V18: float = Field(..., description="PCA component V18", example=-0.34)
    V19: float = Field(..., description="PCA component V19", example=0.78)
    V20: float = Field(..., description="PCA component V20", example=0.12)
    V21: float = Field(..., description="PCA component V21", example=0.45)
    V22: float = Field(..., description="PCA component V22", example=0.23)
    V23: float = Field(..., description="PCA component V23", example=-0.12)
    V24: float = Field(..., description="PCA component V24", example=0.34)
    V25: float = Field(..., description="PCA component V25", example=-0.23)
    V26: float = Field(..., description="PCA component V26", example=0.56)
    V27: float = Field(..., description="PCA component V27", example=0.12)
    V28: float = Field(..., description="PCA component V28", example=0.08)
    Amount: float = Field(..., description="Transaction amount in USD", example=149.62, ge=0)

    class Config:
        json_schema_extra = {
            "example": {
                "Time": 50000,
                "V1": -1.35, "V2": 0.56, "V3": 1.23, "V4": 0.89,
                "V5": -0.45, "V6": 0.12, "V7": -0.78, "V8": 0.34,
                "V9": -0.23, "V10": -1.56, "V11": 0.67, "V12": -1.89,
                "V13": 0.45, "V14": -2.34, "V15": 0.23, "V16": -0.56,
                "V17": -1.12, "V18": -0.34, "V19": 0.78, "V20": 0.12,
                "V21": 0.45, "V22": 0.23, "V23": -0.12, "V24": 0.34,
                "V25": -0.23, "V26": 0.56, "V27": 0.12, "V28": 0.08,
                "Amount": 149.62
            }
        }


class SimplifiedTransactionInput(BaseModel):
    """Simplified input for quick testing with key features only."""
    
    Amount: float = Field(..., description="Transaction amount in USD", example=150.0, ge=0)
    Time: Optional[float] = Field(50000, description="Seconds elapsed (optional)", example=50000)
    V14: Optional[float] = Field(0, description="V14 - key fraud indicator", example=-2.5)
    V12: Optional[float] = Field(0, description="V12 - key fraud indicator", example=-1.8)
    V10: Optional[float] = Field(0, description="V10 - key fraud indicator", example=-1.5)
    V4: Optional[float] = Field(0, description="V4 - fraud indicator", example=1.2)
    V17: Optional[float] = Field(0, description="V17 - fraud indicator", example=-0.8)

    class Config:
        json_schema_extra = {
            "example": {
                "Amount": 150.0,
                "Time": 50000,
                "V14": -2.5,
                "V12": -1.8,
                "V10": -1.5,
                "V4": 1.2,
                "V17": -0.8
            }
        }


class PredictionResponse(BaseModel):
    """Response schema for fraud prediction."""
    
    is_fraud: bool = Field(..., description="Whether transaction is classified as fraud")
    fraud_probability: float = Field(..., description="Probability of fraud (0-1)")
    risk_level: str = Field(..., description="Risk category: LOW, MEDIUM, HIGH, CRITICAL")
    confidence: float = Field(..., description="Model confidence (0-1)")
    threshold_used: float = Field(..., description="Classification threshold used")
    timestamp: str = Field(..., description="Prediction timestamp")

    class Config:
        json_schema_extra = {
            "example": {
                "is_fraud": False,
                "fraud_probability": 0.1234,
                "risk_level": "LOW",
                "confidence": 0.7532,
                "threshold_used": 0.5,
                "timestamp": "2024-01-15T10:30:00"
            }
        }


class BatchPredictionRequest(BaseModel):
    """Request schema for batch predictions."""
    transactions: List[TransactionInput]


class BatchPredictionResponse(BaseModel):
    """Response schema for batch predictions."""
    predictions: List[PredictionResponse]
    total_transactions: int
    fraud_count: int
    fraud_rate: float


class ModelInfoResponse(BaseModel):
    """Response schema for model information."""
    model_type: str
    model_path: str
    feature_count: Union[int, str]
    threshold: float
    has_scaler: bool
    status: str


class HealthResponse(BaseModel):
    """Response schema for health check."""
    status: str
    model_loaded: bool
    timestamp: str


# =============================================================================
# Application Setup
# =============================================================================

# Global model wrapper
model_wrapper = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan - load model on startup."""
    logger.info("=" * 50)
    logger.info("Starting Fraud Detection API...")
    logger.info("=" * 50)
    
    try:
        logger.info("Loading ML Model...")
        model_wrapper["predictor"] = FraudPredictor()
        logger.info("✅ Model loaded successfully!")
        logger.info(f"Model info: {model_wrapper['predictor'].get_model_info()}")
    except FileNotFoundError as e:
        logger.warning(f"⚠️ Model not found: {e}")
        logger.warning("API will start but predictions will fail until model is trained.")
    except Exception as e:
        logger.error(f"❌ Failed to load model: {e}")
    
    yield
    
    logger.info("Shutting down Fraud Detection API...")
    model_wrapper.clear()


# Create FastAPI app
app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="""
## 🔒 Real-Time Fraud Detection Service

This API provides machine learning-powered fraud detection for credit card transactions.

### Features:
- **Real-time prediction** - Get fraud scores in milliseconds
- **Risk categorization** - LOW, MEDIUM, HIGH, CRITICAL risk levels
- **Batch processing** - Analyze multiple transactions at once
- **Configurable threshold** - Adjust sensitivity for your use case

### Models:
- Logistic Regression (interpretable, fast)
- Support Vector Machine (high accuracy)
- Decision Tree (explainable)

### Author:
**Lokesh** - Solutions Architect
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# API Endpoints
# =============================================================================

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Welcome to Credit Card Fraud Detection API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API health and model status."""
    return {
        "status": "healthy",
        "model_loaded": "predictor" in model_wrapper,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def get_model_info():
    """Get information about the loaded model."""
    if "predictor" not in model_wrapper:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train a model first."
        )
    
    info = model_wrapper["predictor"].get_model_info()
    info["status"] = "loaded"
    return info


@app.post("/model/threshold", tags=["Model"])
async def set_threshold(
    threshold: float = Query(..., ge=0, le=1, description="New classification threshold")
):
    """
    Update the classification threshold.
    
    - Lower threshold (e.g., 0.3): More sensitive, catches more fraud but more false alarms
    - Higher threshold (e.g., 0.7): Less sensitive, fewer false alarms but might miss fraud
    """
    if "predictor" not in model_wrapper:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    model_wrapper["predictor"].set_threshold(threshold)
    
    return {
        "message": f"Threshold updated to {threshold}",
        "new_threshold": threshold
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
async def predict_fraud(transaction: TransactionInput):
    """
    Predict fraud probability for a single transaction.
    
    Provide all 28 V-features (PCA components), Time, and Amount.
    """
    if "predictor" not in model_wrapper:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please ensure the model is trained and loaded."
        )
    
    try:
        result = model_wrapper["predictor"].predict(transaction.model_dump())
        result["timestamp"] = datetime.now().isoformat()
        return result
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/simple", response_model=PredictionResponse, tags=["Predictions"])
async def predict_fraud_simple(transaction: SimplifiedTransactionInput):
    """
    Simplified prediction endpoint - only requires key features.
    
    Missing features will be filled with default values.
    Best for quick testing or when full data isn't available.
    """
    if "predictor" not in model_wrapper:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Build full feature dict with defaults
        input_data = {
            "Time": transaction.Time or 50000,
            "Amount": transaction.Amount,
            "V14": transaction.V14 or 0,
            "V12": transaction.V12 or 0,
            "V10": transaction.V10 or 0,
            "V4": transaction.V4 or 0,
            "V17": transaction.V17 or 0,
        }
        
        # Fill remaining V features with 0
        for i in range(1, 29):
            key = f"V{i}"
            if key not in input_data:
                input_data[key] = 0
        
        result = model_wrapper["predictor"].predict(input_data)
        result["timestamp"] = datetime.now().isoformat()
        return result
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Predictions"])
async def predict_batch(request: BatchPredictionRequest):
    """
    Predict fraud for multiple transactions at once.
    
    Useful for batch processing historical data or bulk analysis.
    """
    if "predictor" not in model_wrapper:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        predictions = []
        fraud_count = 0
        
        for txn in request.transactions:
            result = model_wrapper["predictor"].predict(txn.model_dump())
            result["timestamp"] = datetime.now().isoformat()
            predictions.append(result)
            
            if result["is_fraud"]:
                fraud_count += 1
        
        total = len(predictions)
        
        return {
            "predictions": predictions,
            "total_transactions": total,
            "fraud_count": fraud_count,
            "fraud_rate": round(fraud_count / total, 4) if total > 0 else 0
        }
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.get("/examples/legitimate", tags=["Examples"])
async def example_legitimate():
    """Get an example of a legitimate transaction for testing."""
    return {
        "description": "Example legitimate transaction",
        "transaction": {
            "Time": 50000,
            "V1": 0.5, "V2": -0.3, "V3": 0.8, "V4": 0.1,
            "V5": -0.2, "V6": 0.4, "V7": -0.1, "V8": 0.2,
            "V9": 0.3, "V10": -0.5, "V11": 0.6, "V12": -0.4,
            "V13": 0.1, "V14": 0.2, "V15": -0.3, "V16": 0.4,
            "V17": -0.2, "V18": 0.5, "V19": -0.1, "V20": 0.3,
            "V21": -0.4, "V22": 0.2, "V23": -0.3, "V24": 0.1,
            "V25": -0.2, "V26": 0.4, "V27": -0.1, "V28": 0.2,
            "Amount": 150.0
        }
    }


@app.get("/examples/fraudulent", tags=["Examples"])
async def example_fraudulent():
    """Get an example of a fraudulent transaction for testing."""
    return {
        "description": "Example fraudulent transaction (typical fraud pattern)",
        "transaction": {
            "Time": 3600,
            "V1": -2.5, "V2": 1.8, "V3": -3.0, "V4": 2.5,
            "V5": -1.2, "V6": 0.4, "V7": -2.1, "V8": 0.2,
            "V9": -1.3, "V10": -2.5, "V11": 1.6, "V12": -3.4,
            "V13": 0.1, "V14": -4.2, "V15": -0.3, "V16": -2.4,
            "V17": -2.2, "V18": -1.5, "V19": 0.8, "V20": 0.3,
            "V21": 0.7, "V22": 0.2, "V23": -0.3, "V24": 0.1,
            "V25": -0.2, "V26": 0.4, "V27": 1.1, "V28": 0.5,
            "Amount": 1.00
        },
        "fraud_indicators": [
            "V14 is very negative (-4.2) - strongest fraud indicator",
            "V12 is very negative (-3.4) - second strongest indicator",
            "V10 is negative (-2.5) - common in fraud",
            "Transaction at 1am (Time=3600) - nighttime transaction",
            "Small amount ($1.00) - testing stolen card"
        ]
    }


# =============================================================================
# Run Application
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    
    print("=" * 60)
    print("🚀 Starting Fraud Detection API Server")
    print("=" * 60)
    print("Swagger UI: http://localhost:8000/docs")
    print("ReDoc:      http://localhost:8000/redoc")
    print("=" * 60)
    
    uvicorn.run(app, host="0.0.0.0", port=8000)