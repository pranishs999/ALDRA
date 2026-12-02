# ALDRA Evaluation Module
# Placeholder for evaluation metrics and reporting


from multiprocessing.sharedctypes import Value
from matplotlib.rcsetup import ValidateInStrings
import json 
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from sklearn import (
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
    MPL_MODEL_PATH, BASE_DIR, RESULTS_DIR
)

from model import create_mlp
from preprocessing import preprocess_dataset, preprocess_text


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

BASE_DIR=Path(__file__).resolve().parent
RESULTS_DIR=BASE_DIR / "results"


# --------------------------------------------------
# 2. Load and validate test dataset
# --------------------------------------------------

def load_test_data():
    
    test_path=Path(TEST_DATA_PATH)

    if not test_path.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {test_path}"
        )

    dataframe=pd.read_csv(test_path)

    required_columns={"query","domain"}

    if not required_columns.issubset(dataframe.columns):
        raise ValueError(
            "Test dataset must contain query and domain columns."
        )
    
    if dataframe.empty:
        raise ValueError("Test dataset is empty.")
    
    if dataframe[["query","domain"]].isnull().any().any():
        raise ValueError("Test dataset contains missing values.")

    dataframe["query"]=dataframe["query"].map(preprocess_text)

    invalid_domains= set(dataframe["domain"])-set(DOMAINS)

    if invalid_domains:
        raise ValueError(
            f"Invalid domain labels: {invalid_domains}"
        )

    true_labels=dataframe["domain"].map(DOMAIN_TO_ID)

    return dataframe, true_labels.to_numpy()


# --------------------------------------------------
# 3. Calculate evaluation metrics
# --------------------------------------------------

def calculate_metrics(true_labels, predicted_labels):
    