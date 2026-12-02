# ============================================================
# ALDRA evaluation
# Evaluates both models on the held-out test split only.
# ============================================================

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from config import (
    DOMAINS,
    DOMAIN_TO_ID,
    TEST_DATA_PATH,
    TFIDF_VECTORIZER_PATH,
    LOGISTIC_REGRESSION_PATH,
    MLP_MODEL_PATH,
    MLP_INPUT_SIZE,
    MLP_PARAMETER_COUNT,
    LOGISTIC_REGRESSION_RESULTS_PATH,
    MLP_RESULTS_PATH,
    METRICS_DIR,
    REPORTS_DIR,
)
from model import create_mlp, verify_mlp_architecture
from preprocessing import preprocess_dataset


def load_test_data():
    """Load the held-out split and convert labels to numeric IDs."""

    test_path = Path(TEST_DATA_PATH)
    if not test_path.is_file():
        raise FileNotFoundError(
            f"Test split not found at {test_path}. Run training first."
        )

    dataframe = pd.read_csv(test_path)
    required_columns = {"query", "domain"}
    missing_columns = required_columns - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"Test split is missing columns: {sorted(missing_columns)}"
        )
    if dataframe.empty:
        raise ValueError("Test split is empty.")
    if dataframe[["query", "domain"]].isnull().any().any():
        raise ValueError("Test split contains missing query/domain values.")

    invalid_domains = set(dataframe["domain"].unique()) - set(DOMAINS)
    if invalid_domains:
        raise ValueError(f"Invalid test labels: {invalid_domains}")

    dataframe = preprocess_dataset(dataframe)
    true_labels = dataframe["domain"].map(DOMAIN_TO_ID).to_numpy(
        dtype=np.int64
    )
    return dataframe, true_labels


def calculate_metrics(true_labels, predicted_labels):
    """Calculate macro-averaged metrics with all four classes included."""

    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=list(range(len(DOMAINS))),
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
    }


def save_model_results(
    model_name,
    result_path,
    true_labels,
    predicted_labels,
    metrics,
):
    """Save metrics, per-class report, and confusion matrix."""

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    report = classification_report(
        true_labels,
        predicted_labels,
        labels=list(range(len(DOMAINS))),
        target_names=DOMAINS,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=list(range(len(DOMAINS))),
    )

    result = {
        "model": model_name,
        "test_samples": int(len(true_labels)),
        "metrics": metrics,
        "per_class_metrics": report,
        "confusion_matrix": matrix.tolist(),
        "class_order": DOMAINS,
    }

    with Path(result_path).open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    report_path = REPORTS_DIR / f"{model_name.lower().replace(' ', '_')}_classification_report.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    matrix_path = METRICS_DIR / f"{model_name.lower().replace(' ', '_')}_confusion_matrix.csv"
    pd.DataFrame(
        matrix,
        index=DOMAINS,
        columns=DOMAINS,
    ).to_csv(matrix_path, index=True)

    return result


def evaluate_logistic_regression(vectorizer, dataframe, true_labels):
    """Evaluate the saved Logistic Regression baseline."""

    model_path = Path(LOGISTIC_REGRESSION_PATH)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Logistic Regression model not found: {model_path}"
        )

    model = joblib.load(model_path)
    test_features = vectorizer.transform(dataframe["query"].tolist())
    predicted_labels = model.predict(test_features).astype(np.int64)
    metrics = calculate_metrics(true_labels, predicted_labels)

    return save_model_results(
        "Logistic Regression",
        LOGISTIC_REGRESSION_RESULTS_PATH,
        true_labels,
        predicted_labels,
        metrics,
    )


def evaluate_mlp(vectorizer, dataframe, true_labels):
    """Evaluate the saved ALDRA MLP checkpoint."""

    model_path = Path(MLP_MODEL_PATH)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"ALDRA MLP checkpoint not found: {model_path}"
        )

    device = torch.device("cpu")
    checkpoint = torch.load(model_path, map_location=device)

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            "Invalid MLP checkpoint. Expected key 'model_state_dict'. "
            "Run the corrected training pipeline again."
        )
    if checkpoint.get("domains") != DOMAINS:
        raise ValueError(
            "Checkpoint domain order does not match config.DOMAINS."
        )
    if checkpoint.get("input_size") != MLP_INPUT_SIZE:
        raise ValueError("Checkpoint input size does not match configuration.")

    model = create_mlp().to(device)
    verify_mlp_architecture(model)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_features = vectorizer.transform(dataframe["query"].tolist())
    if test_features.shape[1] != MLP_INPUT_SIZE:
        raise ValueError(
            f"Expected {MLP_INPUT_SIZE} TF-IDF features, "
            f"received {test_features.shape[1]}."
        )

    test_tensor = torch.from_numpy(
        test_features.toarray().astype(np.float32)
    ).to(device)

    with torch.no_grad():
        logits = model(test_tensor)
        predicted_labels = torch.argmax(logits, dim=1).cpu().numpy()

    metrics = calculate_metrics(true_labels, predicted_labels)
    result = save_model_results(
        "ALDRA MLP",
        MLP_RESULTS_PATH,
        true_labels,
        predicted_labels,
        metrics,
    )
    result["parameter_count"] = int(
        checkpoint.get("parameter_count", MLP_PARAMETER_COUNT)
    )

    with Path(MLP_RESULTS_PATH).open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    return result


def evaluate_models():
    """Run test-set evaluation for both saved models."""

    vectorizer_path = Path(TFIDF_VECTORIZER_PATH)
    if not vectorizer_path.is_file():
        raise FileNotFoundError(
            f"TF-IDF vectorizer not found: {vectorizer_path}. "
            "Run training first."
        )

    dataframe, true_labels = load_test_data()
    vectorizer = joblib.load(vectorizer_path)

    if not hasattr(vectorizer, "transform"):
        raise ValueError("Saved TF-IDF artifact is not a vectorizer.")

    print(f"Test samples: {len(dataframe)}")
    print("\nEvaluating Logistic Regression...")
    logistic_result = evaluate_logistic_regression(
        vectorizer, dataframe, true_labels
    )

    print("\nEvaluating ALDRA MLP...")
    mlp_result = evaluate_mlp(
        vectorizer, dataframe, true_labels
    )

    combined = {
        "test_samples": int(len(dataframe)),
        "logistic_regression": logistic_result["metrics"],
        "aldra_mlp": mlp_result["metrics"],
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    combined_path = METRICS_DIR / "evaluation_summary.json"
    with combined_path.open("w", encoding="utf-8") as file:
        json.dump(combined, file, indent=4)

    print("\nTEST SET RESULTS")
    print("=" * 48)
    for name, result in [
        ("Logistic Regression", logistic_result),
        ("ALDRA MLP", mlp_result),
    ]:
        print(f"\n{name}")
        for metric, value in result["metrics"].items():
            print(f"  {metric}: {value:.4f}")

    print(f"\nEvaluation outputs saved in: {METRICS_DIR}")
    return combined


if __name__ == "__main__":
    evaluate_models()
