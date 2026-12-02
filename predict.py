# ============================================================
# ALDRA inference interface
# Returns predicted domain, confidence, and class probabilities.
# ============================================================

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from config import (
    DOMAINS,
    TFIDF_VECTORIZER_PATH,
    LOGISTIC_REGRESSION_PATH,
    MLP_MODEL_PATH,
    MLP_INPUT_SIZE,
)
from model import create_mlp
from preprocessing import preprocess_text


def _load_vectorizer():
    path = Path(TFIDF_VECTORIZER_PATH)
    if not path.is_file():
        raise FileNotFoundError(
            f"TF-IDF vectorizer not found: {path}. Train the models first."
        )

    vectorizer = joblib.load(path)
    if not hasattr(vectorizer, "transform"):
        raise ValueError("Saved TF-IDF artifact is invalid.")
    return vectorizer


def _load_mlp():
    path = Path(MLP_MODEL_PATH)
    if not path.is_file():
        raise FileNotFoundError(
            f"ALDRA MLP checkpoint not found: {path}. Train the models first."
        )

    device = torch.device("cpu")
    checkpoint = torch.load(path, map_location=device)

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            "Invalid MLP checkpoint. Run the corrected training pipeline."
        )
    if checkpoint.get("domains") != DOMAINS:
        raise ValueError("MLP checkpoint domain order is incompatible.")
    if checkpoint.get("input_size") != MLP_INPUT_SIZE:
        raise ValueError("MLP checkpoint input size is incompatible.")

    model = create_mlp().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, device


def predict_domain(query: str, model_name: str = "mlp") -> dict:
    """Predict one query with the MLP or Logistic Regression model."""

    if not isinstance(query, str):
        raise TypeError("query must be a string.")
    if not query.strip():
        raise ValueError("query cannot be empty.")

    normalized_query = preprocess_text(query)
    vectorizer = _load_vectorizer()
    features = vectorizer.transform([normalized_query])

    if features.shape[1] != MLP_INPUT_SIZE:
        raise ValueError(
            f"Expected {MLP_INPUT_SIZE} TF-IDF features, "
            f"received {features.shape[1]}."
        )

    model_name = model_name.lower()

    if model_name == "mlp":
        model, device = _load_mlp()
        feature_tensor = torch.from_numpy(
            features.toarray().astype(np.float32)
        ).to(device)

        with torch.no_grad():
            logits = model(feature_tensor)
            probabilities_array = (
                torch.softmax(logits, dim=1).cpu().numpy()[0]
            )

    elif model_name in {"logistic", "logistic_regression"}:
        model_path = Path(LOGISTIC_REGRESSION_PATH)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Logistic Regression model not found: {model_path}"
            )

        model = joblib.load(model_path)
        raw_probabilities = model.predict_proba(features)[0]
        probabilities_array = np.zeros(
            len(DOMAINS), dtype=np.float64
        )

        for class_id, probability in zip(
            model.classes_, raw_probabilities
        ):
            probabilities_array[int(class_id)] = float(probability)

    else:
        raise ValueError(
            "model_name must be 'mlp' or 'logistic_regression'."
        )

    predicted_id = int(np.argmax(probabilities_array))
    probabilities = {
        domain: float(probabilities_array[index])
        for index, domain in enumerate(DOMAINS)
    }

    return {
        "query": query,
        "predicted_domain": DOMAINS[predicted_id],
        "confidence": float(probabilities_array[predicted_id]),
        "probabilities": probabilities,
        "model": model_name,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Classify a query using ALDRA."
    )
    parser.add_argument(
        "query",
        help="Natural-language query to classify.",
    )
    parser.add_argument(
        "--model",
        choices=["mlp", "logistic_regression"],
        default="mlp",
        help="Model to use (default: mlp).",
    )
    args = parser.parse_args()

    result = predict_domain(args.query, args.model)
    print(json.dumps(result, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()
