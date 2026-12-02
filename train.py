# ============================================================
# ALDRA model training
# Fits TF-IDF on training data only; validation guides early stopping.
# The held-out test split is not used during training.
# ============================================================

import copy
import random

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

from config import (
    RANDOM_SEED,
    DOMAINS,
    DOMAIN_TO_ID,
    TRAIN_RATIO,
    VALIDATION_RATIO,
    TEST_RATIO,
    MLP_INPUT_SIZE,
    MLP_HIDDEN_SIZE_1,
    MLP_HIDDEN_SIZE_2,
    MLP_OUTPUT_SIZE,
    MLP_PARAMETER_COUNT,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    EARLY_STOPPING,
    EARLY_STOPPING_PATIENCE,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    PROCESSED_DATASET_PATH,
    TRAIN_DATA_PATH,
    VALIDATION_DATA_PATH,
    TEST_DATA_PATH,
    VECTORIZER_DIR,
    TFIDF_VECTORIZER_PATH,
    MODELS_DIR,
    LOGISTIC_REGRESSION_PATH,
    MLP_MODEL_PATH,
    RESULTS_DIR,
    TRAINING_HISTORY_PATH,
    METRICS_DIR,
    PLOTS_DIR,
    REPORTS_DIR,
    METADATA_DIR,
    EXPERIMENTS_DIR,
)
from dataset import load_dataset, validate_dataset
from preprocessing import preprocess_dataset
from features import fit_tfidf, transform_tfidf
from model import (
    create_logistic_regression,
    create_mlp,
    verify_mlp_architecture,
    count_trainable_parameters,
)


def set_random_seeds() -> None:
    """Set random seeds for repeatable splits and model initialization."""

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)


def create_directories() -> None:
    """Create every directory used by the training pipeline."""

    directories = [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        VECTORIZER_DIR,
        MODELS_DIR,
        RESULTS_DIR,
        METRICS_DIR,
        PLOTS_DIR,
        REPORTS_DIR,
        METADATA_DIR,
        EXPERIMENTS_DIR,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def split_dataset(dataset: pd.DataFrame):
    """Create stratified train/validation/test splits."""

    ratio_total = TRAIN_RATIO + VALIDATION_RATIO + TEST_RATIO
    if not np.isclose(ratio_total, 1.0):
        raise ValueError(
            "TRAIN_RATIO + VALIDATION_RATIO + TEST_RATIO must equal 1."
        )

    train_data, temporary_data = train_test_split(
        dataset,
        test_size=(VALIDATION_RATIO + TEST_RATIO),
        random_state=RANDOM_SEED,
        stratify=dataset["domain"],
    )

    validation_share = (
        VALIDATION_RATIO / (VALIDATION_RATIO + TEST_RATIO)
    )

    validation_data, test_data = train_test_split(
        temporary_data,
        train_size=validation_share,
        random_state=RANDOM_SEED,
        stratify=temporary_data["domain"],
    )

    return (
        train_data.reset_index(drop=True),
        validation_data.reset_index(drop=True),
        test_data.reset_index(drop=True),
    )


def prepare_data():
    """Load, validate, split, preprocess, and create TF-IDF features."""

    dataset = validate_dataset(load_dataset())

    present_domains = set(dataset["domain"].unique())
    if present_domains != set(DOMAINS):
        raise ValueError(
            f"Dataset must contain all four domains. Found: {present_domains}"
        )

    dataset = preprocess_dataset(dataset)

    train_data, validation_data, test_data = split_dataset(dataset)

    # Persist the normalized dataset and splits for reproducibility.
    dataset.to_csv(PROCESSED_DATASET_PATH, index=False)
    train_data.to_csv(TRAIN_DATA_PATH, index=False)
    validation_data.to_csv(VALIDATION_DATA_PATH, index=False)
    test_data.to_csv(TEST_DATA_PATH, index=False)

    train_texts = train_data["query"].tolist()
    validation_texts = validation_data["query"].tolist()

    train_labels = train_data["domain"].map(DOMAIN_TO_ID).to_numpy(
        dtype=np.int64
    )
    validation_labels = validation_data["domain"].map(
        DOMAIN_TO_ID
    ).to_numpy(dtype=np.int64)

    vectorizer, train_features = fit_tfidf(train_texts)
    validation_features = transform_tfidf(
        vectorizer, validation_texts
    )

    actual_feature_count = train_features.shape[1]
    if actual_feature_count != MLP_INPUT_SIZE:
        raise ValueError(
            f"The MLP requires {MLP_INPUT_SIZE} TF-IDF features, "
            f"but the training vocabulary produced {actual_feature_count}. "
            "Add more varied training queries or revise the agreed input size."
        )

    joblib.dump(vectorizer, TFIDF_VECTORIZER_PATH)

    return (
        train_features,
        validation_features,
        train_labels,
        validation_labels,
    )


def train_logistic_regression(train_features, train_labels):
    """Train and save the Logistic Regression baseline."""

    model = create_logistic_regression()
    model.fit(train_features, train_labels)
    joblib.dump(model, LOGISTIC_REGRESSION_PATH)

    print("Logistic Regression training completed.")
    return model


def train_mlp(
    train_features,
    validation_features,
    train_labels,
    validation_labels,
):
    """Train the MLP with validation-loss early stopping."""

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = create_mlp().to(device)
    verify_mlp_architecture(model)

    if count_trainable_parameters(model) != MLP_PARAMETER_COUNT:
        raise ValueError("Unexpected MLP parameter count.")

    train_tensor = torch.from_numpy(
        train_features.toarray().astype(np.float32)
    )
    validation_tensor = torch.from_numpy(
        validation_features.toarray().astype(np.float32)
    )
    train_label_tensor = torch.from_numpy(
        np.asarray(train_labels, dtype=np.int64)
    )
    validation_label_tensor = torch.from_numpy(
        np.asarray(validation_labels, dtype=np.int64)
    )

    train_dataset = TensorDataset(
        train_tensor, train_label_tensor
    )
    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )

    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_validation_loss = float("inf")
    best_model_state = None
    patience_counter = 0
    history = []

    for epoch in range(EPOCHS):
        model.train()
        total_training_loss = 0.0

        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(features)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()

            total_training_loss += loss.item()

        average_training_loss = (
            total_training_loss / max(len(train_loader), 1)
        )

        model.eval()
        with torch.no_grad():
            validation_logits = model(validation_tensor.to(device))
            validation_loss = loss_function(
                validation_logits,
                validation_label_tensor.to(device),
            ).item()

        history.append({
            "epoch": epoch + 1,
            "training_loss": average_training_loss,
            "validation_loss": validation_loss,
        })

        print(
            f"Epoch {epoch + 1:03d}/{EPOCHS} | "
            f"train loss: {average_training_loss:.4f} | "
            f"validation loss: {validation_loss:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_model_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            patience_counter = 0
        else:
            patience_counter += 1

        if EARLY_STOPPING and (
            patience_counter >= EARLY_STOPPING_PATIENCE
        ):
            print("Early stopping triggered.")
            break

    if best_model_state is None:
        raise RuntimeError("MLP training did not produce a valid checkpoint.")

    model.load_state_dict(best_model_state)

    checkpoint = {
        "model_state_dict": best_model_state,
        "input_size": MLP_INPUT_SIZE,
        "hidden_size_1": MLP_HIDDEN_SIZE_1,
        "hidden_size_2": MLP_HIDDEN_SIZE_2,
        "output_size": MLP_OUTPUT_SIZE,
        "domains": DOMAINS,
        "parameter_count": MLP_PARAMETER_COUNT,
        "best_validation_loss": best_validation_loss,
    }
    torch.save(checkpoint, MLP_MODEL_PATH)

    pd.DataFrame(history).to_csv(
        TRAINING_HISTORY_PATH, index=False
    )

    print(f"MLP checkpoint saved: {MLP_MODEL_PATH}")
    return model


def train_models():
    """Run the complete training workflow."""

    set_random_seeds()
    create_directories()

    print("Loading and preparing ALDRA dataset...")
    (
        train_features,
        validation_features,
        train_labels,
        validation_labels,
    ) = prepare_data()

    print("\nTraining Logistic Regression baseline...")
    train_logistic_regression(train_features, train_labels)

    print("\nTraining ALDRA MLP...")
    train_mlp(
        train_features,
        validation_features,
        train_labels,
        validation_labels,
    )

    print("\nALDRA training completed.")
    return {
        "train_samples": int(train_features.shape[0]),
        "validation_samples": int(validation_features.shape[0]),
        "feature_count": int(train_features.shape[1]),
        "parameter_count": MLP_PARAMETER_COUNT,
    }


def main():
    train_models()


if __name__ == "__main__":
    main()
