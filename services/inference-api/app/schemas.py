from pydantic import BaseModel, Field

# Prediction response schema
class PredictionResponse(BaseModel):
    grade: int = Field(..., ge=0, le=4, description="Diabetic retinopathy grade (0-4)")
    label: str
    confidence: float = Field(..., ge=0, le=1)
    is_urgent: bool
    inference_ms: float

# Health response schema
class HealthResponse(BaseModel):
    status: str
    weights_loaded: bool
