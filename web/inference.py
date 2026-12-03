"""Cached inference adapter for the existing ALDRA artifacts."""
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import torch

from config import (
    DOMAINS, MLP_INPUT_SIZE, TFIDF_VECTORIZER_PATH,
    MLP_MODEL_PATH, LOGISTIC_REGRESSION_PATH,
)
from model import create_mlp, verify_mlp_architecture
from preprocessing import preprocess_text


@lru_cache(maxsize=1)
def _load_vectorizer():
    path = Path(TFIDF_VECTORIZER_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"TF-IDF vectorizer is missing: {path}")
    vectorizer = joblib.load(path)
    if not hasattr(vectorizer, "transform"):
        raise ValueError("The saved TF-IDF vectorizer is invalid.")
    if len(getattr(vectorizer, "vocabulary_", {})) != MLP_INPUT_SIZE:
        raise ValueError(
            f"Expected a fitted {MLP_INPUT_SIZE}-feature vectorizer."
        )
    return vectorizer


@lru_cache(maxsize=2)
def _load_model(model_name):
    if model_name == "mlp":
        path = Path(MLP_MODEL_PATH)
        if not path.is_file():
            raise FileNotFoundError(f"MLP checkpoint is missing: {path}")
        checkpoint = torch.load(path, map_location="cpu")
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ValueError("Invalid MLP checkpoint format.")
        if checkpoint.get("domains") != DOMAINS:
            raise ValueError("MLP checkpoint domain order does not match config.")
        if checkpoint.get("input_size") != MLP_INPUT_SIZE:
            raise ValueError("MLP checkpoint feature size does not match config.")
        model = create_mlp()
        verify_mlp_architecture(model)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        return model

    if model_name == "logistic_regression":
        path = Path(LOGISTIC_REGRESSION_PATH)
        if not path.is_file():
            raise FileNotFoundError(f"Logistic Regression model is missing: {path}")
        model = joblib.load(path)
        if not hasattr(model, "predict_proba"):
            raise ValueError("Saved Logistic Regression model has no predict_proba.")
        return model

    raise ValueError("Unsupported model. Choose mlp or logistic_regression.")


def available_models():
    """Return only models whose artifact files currently exist."""
    result = []
    if Path(MLP_MODEL_PATH).is_file() and Path(TFIDF_VECTORIZER_PATH).is_file():
        result.append("mlp")
    if Path(LOGISTIC_REGRESSION_PATH).is_file() and Path(TFIDF_VECTORIZER_PATH).is_file():
        result.append("logistic_regression")
    return result


def predict(query, model_name="mlp"):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Enter a non-empty query.")
    if len(query) > 5000:
        raise ValueError("Query is too long. Maximum length is 5,000 characters.")

    normalized = preprocess_text(query)
    if not normalized:
        raise ValueError("Query contains no usable text.")

    vectorizer = _load_vectorizer()
    features = vectorizer.transform([normalized])
    if features.shape[1] != MLP_INPUT_SIZE:
        raise ValueError(
            f"Vectorizer produced {features.shape[1]} features; "
            f"ALDRA expects {MLP_INPUT_SIZE}."
        )

    model = _load_model(model_name)
    if model_name == "mlp":
        dense = torch.from_numpy(features.toarray().astype(np.float32))
        with torch.inference_mode():
            logits = model(dense)
            scores = torch.softmax(logits, dim=1).cpu().numpy()[0]
    else:
        class_scores = model.predict_proba(features)[0]
        scores = np.zeros(len(DOMAINS), dtype=np.float64)
        for class_id, score in zip(model.classes_, class_scores):
            class_id = int(class_id)
            if not 0 <= class_id < len(DOMAINS):
                raise ValueError(f"Unexpected class ID in model: {class_id}")
            scores[class_id] = float(score)

    if len(scores) != len(DOMAINS) or not np.isfinite(scores).all():
        raise ValueError("Model returned invalid probability scores.")

    total = float(scores.sum())
    if total <= 0:
        raise ValueError("Model returned an invalid probability distribution.")
    scores = scores / total

    predicted_id = int(np.argmax(scores))
    probabilities = {
        domain: round(float(scores[index]), 6)
        for index, domain in enumerate(DOMAINS)
    }
    return {
        "success": True,
        "query": query,
        "predicted_domain": DOMAINS[predicted_id],
        "confidence": round(float(scores[predicted_id]), 6),
        "probabilities": probabilities,
        "model": model_name,
    }


def health():
    models = available_models()
    vectorizer_exists = Path(TFIDF_VECTORIZER_PATH).is_file()
    return {
        "status": "ready" if models else "model_unavailable",
        "vectorizer_available": vectorizer_exists,
        "available_models": models,
        "message": (
            "ALDRA inference artifacts are available."
            if models else
            "Train ALDRA first. A trained model and fitted vectorizer are required."
        ),
    }
