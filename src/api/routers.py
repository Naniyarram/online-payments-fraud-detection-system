import hashlib
import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import APIRouter, HTTPException

from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    ExplanationResponse,
    PredictionRequest,
    PredictionResponse,
    RetrievalRequest,
    RetrievalResponse,
)
from src.genai.copilot import CopilotResult, FraudCopilot
from src.genai.db import HybridRetriever
from src.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()
MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL = PIPELINE = EXPLAINER = RETRIEVER = COPILOT = None
METADATA = {}
THRESHOLD = 0.35


def load_artifacts():
    global MODEL, PIPELINE, EXPLAINER, RETRIEVER, COPILOT, THRESHOLD, METADATA
    MODEL = PIPELINE = EXPLAINER = RETRIEVER = COPILOT = None
    METADATA = {}
    THRESHOLD = float(os.getenv("FRAUD_THRESHOLD", "0.35"))
    if not 0 <= THRESHOLD <= 1:
        raise ValueError("FRAUD_THRESHOLD must be between zero and one")
    try:
        paths = [
            MODEL_DIR / name for name in ("best_model.pkl", "feature_pipeline.pkl")
        ]
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        model, pipeline = map(joblib.load, paths)
        if (
            not pipeline.feature_names
            or model.get_booster().feature_names != pipeline.feature_names
        ):
            raise ValueError("Incompatible feature order")
        METADATA = {
            "model_version": hashes["best_model.pkl"][:12],
            "sha256": hashes,
            "features": len(pipeline.feature_names),
            "threshold": THRESHOLD,
        }
        MODEL, PIPELINE = model, pipeline
    except Exception as exc:  # noqa: BLE001 - failed deserialization must leave readiness false
        logger.error("Artifact loading failed (%s)", type(exc).__name__)
        return
    try:
        from src.models.explain import SHAPExplainer

        EXPLAINER = SHAPExplainer(model, pipeline.feature_names)
    except Exception:  # noqa: BLE001 - isolate optional integrations from inference
        logger.warning("SHAP unavailable")
    try:
        RETRIEVER = HybridRetriever()
        COPILOT = FraudCopilot(RETRIEVER, THRESHOLD)
    except Exception:  # noqa: BLE001 - isolate optional integrations from inference
        logger.warning("Copilot unavailable")


def score(request: PredictionRequest):
    if MODEL is None or PIPELINE is None:
        raise HTTPException(503, "Model unavailable")
    transaction = request.transaction.model_dump()
    features = PIPELINE.transform(pd.DataFrame([transaction]))
    probability = float(MODEL.predict_proba(features)[0, 1])
    return transaction, features, probability


@router.post("/predict")
def predict(request: PredictionRequest) -> PredictionResponse:
    transaction, _, probability = score(request)
    return PredictionResponse(
        transaction_id=transaction["trans_num"],
        fraud_probability=probability,
        decision="ALERT - HIGH FRAUD RISK" if probability >= THRESHOLD else "APPROVE",
        threshold_applied=THRESHOLD,
    )


@router.post("/explain")
def explain(request: PredictionRequest) -> ExplanationResponse:
    transaction, features, probability = score(request)
    if EXPLAINER is None:
        raise HTTPException(503, "Explanation unavailable")
    insights = EXPLAINER.explain_instance(features)
    report = CopilotResult("Copilot unavailable. Review SHAP contributors manually.")
    if COPILOT:
        try:
            report = COPILOT.generate_analyst_report(transaction, insights, probability)
        except Exception:  # noqa: BLE001 - isolate optional integrations from inference
            logger.warning("Report unavailable")
    return ExplanationResponse(
        transaction_id=transaction["trans_num"],
        fraud_probability=probability,
        shap_insights=insights,
        analyst_report=report.text,
        copilot_source=report.source,
    )


@router.post("/copilot/chat")
def copilot_chat(request: ChatRequest) -> ChatResponse:
    if not COPILOT:
        return ChatResponse(answer="Copilot offline.")
    result = COPILOT.chat(request.question, request.report_context)
    return ChatResponse(answer=result.text, copilot_source=result.source)


@router.post("/copilot/evidence")
def copilot_evidence(request: RetrievalRequest) -> RetrievalResponse:
    if not RETRIEVER:
        raise HTTPException(503, "Retrieval unavailable")
    return RetrievalResponse(
        query=request.query, cases=RETRIEVER.retrieve(request.query, request.top_k)
    )
