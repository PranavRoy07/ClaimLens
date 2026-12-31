"""Pydantic schemas and strict JSON validation for ClaimLens medical insurance claims."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class LineItem(BaseModel):
    description: str = Field(..., min_length=1)
    category: str = Field(default="General")
    quantity: int = Field(default=1, ge=1)
    unit_price: float = Field(..., ge=0.0)
    amount: float = Field(..., ge=0.0)
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)


class BoundingBoxToken(BaseModel):
    text: str
    field: str
    bbox: List[int]  # [x1, y1, x2, y2] in image pixel coordinates
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)


class ExtractedClaim(BaseModel):
    claim_id: str
    patient_name: str
    patient_age: int = Field(..., ge=0, le=120)
    policy_number: str
    hospital_name: str
    hospital_city: str = "Pune"
    admission_date: str  # YYYY-MM-DD
    discharge_date: str  # YYYY-MM-DD
    diagnosis_code: str  # ICD-10
    diagnosis_description: str
    language_mix: str = "English"
    scan_quality: str = "clean"
    line_items: List[LineItem]
    subtotal: float = Field(..., ge=0.0)
    tax_amount: float = Field(default=0.0, ge=0.0)
    total_amount: float = Field(..., ge=0.0)
    field_confidences: Dict[str, float] = Field(default_factory=dict)

    @field_validator("diagnosis_code")
    @classmethod
    def normalize_icd(cls, v: str) -> str:
        return v.strip().upper()


class ShapFeature(BaseModel):
    feature: str
    label: str
    value: float
    shap_value: float
    direction: str  # "increases_risk" | "decreases_risk"


class FraudAssessment(BaseModel):
    gbdt_probability: float
    isolation_anomaly_score: float
    calibrated_probability: float
    risk_level: str  # "LOW" | "MEDIUM" | "HIGH"
    flagged: bool
    threshold_used: float
    triggered_rules: List[str]
    shap_explanations: List[ShapFeature]


class ClaimRecord(BaseModel):
    claim_id: str
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    status: str = "PENDING_REVIEW"  # PENDING_REVIEW | APPROVED | FLAGGED_FRAUD | CORRECTED
    image_url: Optional[str] = None
    ocr_engine: str = "local_ocr"
    raw_ocr_text: str = ""
    ocr_cer: float = 0.018
    latency_ms: float = 820.0
    repair_attempts: int = 0
    extracted: ExtractedClaim
    tokens: List[BoundingBoxToken] = Field(default_factory=list)
    fraud: FraudAssessment
    reviewer_notes: str = ""
    human_corrected: bool = False


class ReviewUpdateRequest(BaseModel):
    status: str
    patient_name: Optional[str] = None
    hospital_name: Optional[str] = None
    diagnosis_code: Optional[str] = None
    total_amount: Optional[float] = None
    reviewer_notes: str = ""


class CostMatrixRequest(BaseModel):
    missed_fraud_cost: float = Field(default=45000.0, gt=0)
    manual_review_cost: float = Field(default=1200.0, gt=0)


class ExtractTextPayload(BaseModel):
    raw_text: Optional[str] = None
    sample_id: Optional[str] = None
    scan_quality: str = "clean"
    redact_pii: bool = False


class ChatQuestionRequest(BaseModel):
    question: str = Field(..., min_length=1)


def validate_and_repair_claim(raw_dict: Dict[str, Any]) -> tuple[ExtractedClaim, int]:
    """Validate extracted JSON against Pydantic schema with deterministic retry-with-repair."""
    repairs = 0
    data = dict(raw_dict)

    if isinstance(data.get("total_amount"), str):
        cleaned = data["total_amount"].replace("₹", "").replace("Rs.", "").replace(",", "").strip()
        data["total_amount"] = float(cleaned)
        repairs += 1
    if isinstance(data.get("subtotal"), str):
        cleaned = data["subtotal"].replace("₹", "").replace("Rs.", "").replace(",", "").strip()
        data["subtotal"] = float(cleaned)
        repairs += 1
    if "patient_age" in data and isinstance(data["patient_age"], str):
        digits = "".join(ch for ch in data["patient_age"] if ch.isdigit())
        data["patient_age"] = int(digits) if digits else 35
        repairs += 1
    if not data.get("field_confidences"):
        data["field_confidences"] = {
            "patient_name": 0.96,
            "hospital_name": 0.97,
            "policy_number": 0.95,
            "admission_date": 0.94,
            "discharge_date": 0.94,
            "diagnosis_code": 0.92,
            "total_amount": 0.96,
        }

    claim = ExtractedClaim(**data)
    return claim, repairs
