# ALDRA Training Module
# Placeholder for training pipeline

from numpy import dtype
import copy, random, joblib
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
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    EARLY_STOPING,
    EARLY_STOPING_PATIENCE,
    TRAIN_DATA_PATH,
    VALIDATION_DATA_PATH,
    TFIDF_VECTORIZER_PATH,
    LOGISTIC_REGRESSION_PATH,
    MPL_MODEL_PATH,
    PROCESSED_DATA_DIR,
    VECTORIZE_DIR,
    MODELS_DIR, TEST_DATA_PATH    
)

from dataset import load_dataset, validate_dataset
from preprocessing import preprocess_dataset
from features import fit_tfidf, transform_tfidf
from model import (
    create_logistic_regression,
    create_mlp,
    verify_mlp_architecture
)


# ------------------------------------------------------------
# 1. REPRODUCIBILITY
# ------------------------------------------------------------

def set_random_seeds():

    random.seed(RANDOM_SEED)

    np.random.seed(RANDOM_SEED)

    torch.manual_seed(RANDOM_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)


# ------------------------------------------------------------
# 2. CREATE PROJECT DIRECTORIES
# ------------------------------------------------------------

def create_directories():

    DIRECTORIES=[
        PROCESSED_DATA_DIR,
        VECTORIZE_DIR,
        MODELS_DIR
    ]

    for DIRECTORY in DIRECTORIES:
        DIRECTORY.mkdir(parents=True, exist_ok=True)

    
# ------------------------------------------------------------
# 3. SPLIT DATASET
# ------------------------------------------------------------

def split_dataset(DATASET):

    TRAIN_DATA,TEMP_DATA=train_test_split(
        DATASET,
        test_size=1-TRAIN_RATIO,
        random_state=RANDOM_SEED,
        stratify=DATASET["domain"]
    )

    VALIDATION_SHARE=(
        VALIDATION_RATIO/
        (VALIDATION_RATIO+TEST_RATIO)
    )

    VALIDATION_DATA, TEST_DATA=train_test_split(
        TEMP_DATA,
        train_size=VALIDATION_SHARE,
        random_state=RANDOM_SEED,
        stratify=TEMP_DATA["domain"]
    )

    return (
        TRAIN_DATA.reset_index(drop=True),
        VALIDATION_DATA.reset_index(drop=True),
        TEST_DATA.reset_index(drop=True)
    )


# ------------------------------------------------------------
# 4. PREPARE DATA AND TF-IDF FEATURES
# ------------------------------------------------------------

def prepare_data():

    DATASET=load_dataset()

    DATASET=validate_dataset(DATASET)

    if set(DATASET["domain"].unique())!=set(DOMAINS):
        raise ValueError("Dataset must comtain all four domains.")

    TRAIN_DATA, VALIDATION_DATA, TEST_DATA=split_dataset(DATASET)

    TRAIN_DATA=preprocess_dataset(TRAIN_DATA)

    VALIDATION_DATA=preprocess_dataset(VALIDATION_DATA)

    TEST_DATA=preprocess_dataset(TEST_DATA)
    
    TRAIN_DATA.to_csv(TRAIN_DATA_PATH, index=False)

    VALIDATION_DATA.to_csv(VALIDATION_DATA_PATH, index=False)

    TEST_DATA.to_csv(TEST_DATA_PATH, index=False)

    TRAIN_TEXTS=TRAIN_DATA["query"].tolist()

    VALIDATION_TEXT=VALIDATION_DATA["query"].tolist()

    TRAIN_LABELS=TRAIN_DATA["domin"].map(DOMAIN_TO_ID).tolist()

    VALIDATION_LABELS=(
        VALIDATION_DATA["domain"].map(DOMAIN_TO_ID).tolist()
    )

    VECTORIZER, TRAIN_FEATURES=fit_tfidf(TRAIN_TEXTS)

    VALIDATION_FEATURES=transform_tfidf(
        VECTORIZER,
        VALIDATION_TEXT
    )

    if TRAIN_FEATURES.shape[1] !=320:
        raise ValueError(
            f"Expected 320 TF-IDF features,\n got{TRAIN_FEATURES.shape[1]}"
        )
    
    joblib.dump(VECTORIZER,TFIDF_VECTORIZER_PATH)

    return (
        TRAIN_FEATURES,
        VALIDATION_FEATURES,
        TRAIN_LABELS,
        VALIDATION_LABELS
    )


# ------------------------------------------------------------
# 5. TRAIN LOGISTIC REGRESSION
# ------------------------------------------------------------

def train_logistic_regression(TRAIN_FEATURES, TRAIN_LABELS):

    MODEL=create_logistic_regression()

    MODEL.fit(TRAIN_FEATURES, TRAIN_LABELS)

    joblib.dump(MODEL, LOGISTIC_REGRESSION_PATH)

    print("Logistic Regression training completed.")

    return MODEL


# ------------------------------------------------------------
# 6. TRAIN MLP
# ------------------------------------------------------------

def train_mlp(
    TRAIN_FEATURES,
    VALIDATON_FEATURES,
    TRAIN_LABELS,
    VALIDATION_LABELS
):
    DEVICE=torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    MODEL=create_mlp().to(DEVICE)

    verify_mlp_architecture(MODEL)

    TRAIN_FEATURES=torch.tensor(
        TRAIN_FEATURES.toarray(),
        dtype=torch.float32
    )

    VALIDATON_FEATURES=torch.tensor(
        VALIDATON_FEATURES.toarray(),
        dtype=torch.float32
    )

    TRAIN_LABELS=torch.tensor(
        TRAIN_LABELS,
        dtype=torch.long
    )

    VALIDATION_LABELS=torch.tensor(
        VALIDATION_LABELS,
        dtype=torch.long
    )

    TRAIN_DATASET=TensorDataset(
        TRAIN_FEATURES,
        TRAIN_LABELS
    )

    TRAIN_LOADER=DataLoader(
        TRAIN_DATASET,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    LOSS_FUNCTION=nn.CrossEntropyLoss()

    OPTMIZER=torch.optima.Adam(
        MODEL.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    BEST_VALIDATION_LOSS=float("inf")

    BEST_MODEL_STATE=None

    PATIENCE_COUNTER=0

    for EPOCH in range(EPOCHS):

        MODEL.train()

        TOTAL_TRAINING_LOSS=0.0

        for FEATURES, LABELS in TRAIN_LOADER:

            FEATURES=FEATURES.to(DEVICE)

            LABELS=LABELS.to(DEVICE)

            OPTMIZER.zero_grad()

            OUTPUTS=MODEL(FEATURES)

            LOSS=LOSS_FUNCTION(OUTPUTS, LABELS)

            LOSS.backward()

            OPTMIZER.step()

            TOTAL_TRAINING_LOSS +=LOSS.item()

        AVERAGE_TRAINING_LOSS=(
            TOTAL_TRAINING_LOSS / len(TRAIN_LOADER)
        )

        MODEL.eval()

        with torch.no_grad():
            
            VALIDATION_OUTPUTS=MODEL(
                VALIDATON_FEATURES.to(DEVICE)
            )

            VALIDATION_LOSS=LOSS_FUNCTION(
                VALIDATION_OUTPUTS,
                VALIDATION_LABELS.to(DEVICE)
            ).item()

        print(
            f"""
            Epoch [{EPOCH+1}/{EPOCHS}]\n
            Training Loss: {AVERAGE_TRAINING_LOSS:.4f}\n
            Validation Loss: {VALIDATION_LOSS:.4f}            
            """
        )

        if VALIDATION_LOSS < BEST_VALIDATION_LOSS:
            
            BEST_VALIDATION_LOSS=VALIDATION_LOSS

            BEST_MODEL_STATE=copy.deepcopy(
                MODEL.state_dict()
            )

            PATIENCE_COUNTER=0
        
        else:

            PATIENCE_COUNTER += 1

        if EARLY_STOPING and (
            PATIENCE_COUNTER >= EARLY_STOPING_PATIENCE
        ):
            
            print("Early stopping triggered.")

            break

    if BEST_MODEL_STATE is None:
        raise RuntimeError("MLP training failed to produce a checkpoint.")

    MODEL.load_state_dict(BEST_MODEL_STATE)

    torch.save(
        {
            "model_state_dist":MODEL.state_dict(),
            "input_size": 320,
            "hidden_size_1":128,
            "hidden_size_2": 64,
            "output_size": 4,
            "domains": DOMAINS
        },
        MPL_MODEL_PATH
    )

    print("MLP training completed.")

    return MODEL


# ------------------------------------------------------------
# 7. MAIN TRAINING PIPELINE
# ------------------------------------------------------------

def main():

    set_random_seeds()
    create_directories()

    print("Preparing ALDRA dataset...")

    (
        TRAIN_FEATURES,
        VALIDATION_FEATURES,
        TRAIN_LABELS,
        VALIDATION_LABELS
    )=prepare_data()

    print("\nTraining Logistic Regression...")

    train_logistic_regression(
        TRAIN_FEATURES,
        TRAIN_LABELS
    )

    print("\nTraining MLP...")

    train_mlp(
        TRAIN_FEATURES,
        VALIDATION_FEATURES,
        TRAIN_LABELS,
        VALIDATION_LABELS
    )

    print("\nALDRA training pipeline completed.")


if __name__=="__main__":
    main()