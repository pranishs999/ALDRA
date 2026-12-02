# ALDRA Dataset Module
# Placeholder for dataset loading and processing

import pandas as pd 

from config import (
    DATASET_COLUMNS,
    DOMAINS,
    RAW_DATA_DIR
)


# ------------------------------------------------
# 1. Load Dataset
# ------------------------------------------------

def load_dataset():

    if not RAW_DATA_DIR.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_DIR}"
        )
    
    try:
        DATASET=pd.read_csv(RAW_DATA_DIR)
    
    except pd.errors.EmptyDataError:
        raise ValueError("Dataset file is empty.")

    return DATASET


# ------------------------------------------------------------
# 2. VALIDATE DATASET
# ------------------------------------------------------------

def validate_dataset(DATASET):
    
    # Check whether dataset records 
    if DATASET.empty:
        raise ValueError("Dataset contains no records")

    # Check required columns
    MISSING_COLUMNS=[
        COLUMN 
        for COLUMN in DATASET_COLUMNS
        if COLUMN not in DATASET.columns
    ]

    if MISSING_COLUMNS:
        raise ValueError(
            f"Missing required columns: {MISSING_COLUMNS}"
        )
    
    # Keep only required columns
    DATASET= DATASET[DATASET_COLUMNS].copy()

    # Check missing values 
    if DATASET.isnull().any().any():
        MISSING_VALUES=DATASET.isnull().sum()
        MISSING_VALUES=MISSING_VALUES[MISSING_VALUES>0]

        raise ValueError(
            f"Missing value detected:\n{MISSING_VALUES}"
        )
    
    # Convert values to strings and remove surrounding whitespace
    for COLUMN in DATASET_COLUMNS:
        DATASET[COLUMN]=(
            DATASET[COLUMN]
            .astype("string")
            .str.strip()
        )

    # Check empty values
    EMPTY_VALUES=(DATASET=="").sum()
    EMPTY_VALUES=EMPTY_VALUES[EMPTY_VALUES>0]

    if not EMPTY_VALUES.empty:
        raise ValueError(
            f"Empty values detected:\n {EMPTY_VALUES}"
        )

    # Check duplicate sample IDs
    DUPLICATE_IDS=DATASET[
        DATASET["sample_id"].duplicated(keep=False)
    ]

    if not DUPLICATE_IDS.empty:
        raise ValueError(
            f"Duplicate sample IDs detected:\n {DUPLICATE_IDS['sample_id'].tolist()}"
        )
    

    # Check duplicate queries 
    DUPLICATE_QUERIES=DATASET[
        DATASET["query"].duplicated(keep=False)
    ]

    if not DUPLICATE_QUERIES.empty:
        raise ValueError(
            f"Duplicate queries detected:\n {DUPLICATE_QUERIES['query'].tolist()}"
        )
    

    # Check valid domain labels 
    INVALID_DOMAINS=(
        set(DATASET["domains"].unique()) - set(DOMAINS)
    )

    if INVALID_DOMAINS:
        raise ValueError(
            f"Invalid domain labels: {INVALID_DOMAINS}"
        )


    # Reset row indexes
    DATASET=DATASET.reset_index(drop=True)

    return DATASET