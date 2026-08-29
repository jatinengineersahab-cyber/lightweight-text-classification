"""
Pydantic schemas for API validation.
"""

from pydantic import BaseModel, Field, validator
from typing import List


class PredictionRequest(BaseModel):
    """Request schema for single text prediction."""
    
    text: str = Field(..., min_length=1, max_length=1000, description="Text to classify")
    
    @validator('text')
    def text_must_not_be_empty(cls, v):
        if not v.strip():
            raise ValueError('Text cannot be empty or whitespace only')
        return v.strip()
    
    class Config:
        json_schema_extra = {
            "example": {
                "text": "The basketball team won the championship game."
            }
        }


class PredictionResponse(BaseModel):
    """Response schema for single text prediction."""
    
    predicted_class: str = Field(..., description="Predicted topic class")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    class_probabilities: dict = Field(..., description="Probabilities for all classes")
    demo_mode: bool = Field(False, description="Whether demo mode was used")
    
    class Config:
        json_schema_extra = {
            "example": {
                "predicted_class": "Sports",
                "confidence": 0.85,
                "class_probabilities": {
                    "World": 0.05,
                    "Sports": 0.85,
                    "Business": 0.07,
                    "Sci/Tech": 0.03
                },
                "demo_mode": False
            }
        }


class BatchPredictionRequest(BaseModel):
    """Request schema for batch text prediction."""
    
    texts: List[str] = Field(..., min_items=1, max_items=50, description="List of texts to classify")
    
    @validator('texts')
    def texts_must_not_be_empty(cls, v):
        if not v:
            raise ValueError('Texts list cannot be empty')
        return [text.strip() if text.strip() else None for text in v]
    
    @validator('texts')
    def remove_empty_texts(cls, v):
        return [text for text in v if text is not None]
    
    class Config:
        json_schema_extra = {
            "example": {
                "texts": [
                    "The president announced new trade agreements.",
                    "The basketball team won the championship game."
                ]
            }
        }


class BatchPredictionResponse(BaseModel):
    """Response schema for batch text prediction."""
    
    predictions: List[PredictionResponse] = Field(..., description="List of predictions")
    total_processed: int = Field(..., description="Total number of texts processed")
    
    class Config:
        json_schema_extra = {
            "example": {
                "predictions": [
                    {
                        "predicted_class": "World",
                        "confidence": 0.82,
                        "class_probabilities": {
                            "World": 0.82,
                            "Sports": 0.08,
                            "Business": 0.07,
                            "Sci/Tech": 0.03
                        }
                    }
                ],
                "total_processed": 1
            }
        }


class HealthResponse(BaseModel):
    """Response schema for health check."""
    
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    device: str = Field(..., description="Device model is running on")
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "model_loaded": True,
                "device": "cpu"
            }
        }
