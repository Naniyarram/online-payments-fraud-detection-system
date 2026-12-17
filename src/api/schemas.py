from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.data.schemas import TransactionSchema


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)


class PredictionRequest(Payload):
    transaction: TransactionSchema


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float = Field(ge=0, le=1)
    decision: str
    threshold_applied: float


class Contribution(BaseModel):
    feature: str
    value: float
    shap_value: float


class Insights(BaseModel):
    base_value: float
    prediction_value: float
    top_fraud_contributors: list[Contribution]
    top_legit_contributors: list[Contribution]


class ExplanationResponse(BaseModel):
    transaction_id: str
    fraud_probability: float = Field(ge=0, le=1)
    shap_insights: Insights
    analyst_report: str
    copilot_source: Literal["groq", "fallback"] = "fallback"


class ChatRequest(Payload):
    question: str = Field(min_length=1, max_length=2000)
    report_context: str = Field(min_length=1, max_length=16000)


class ChatResponse(BaseModel):
    answer: str
    copilot_source: Literal["groq", "fallback"] = "fallback"


class RetrievalRequest(Payload):
    query: str = Field(min_length=1, max_length=512)
    top_k: int = Field(default=3, ge=1, le=10)


class RetrievalResponse(BaseModel):
    query: str = Field(min_length=1, max_length=512)
    cases: list[dict[str, Any]]
