# ============================================================
# ALDRA - Adaptive Language Domain Recognition Architecture
# Central Project Configuration
# ============================================================


from pathlib import Path


# ------------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ------------------------------------------------------------

PROJECT_NAME= "ALDRA"
RANDOM_SEED=42

# ------------------------------------------------------------
# 2. DOMAIN CONFIGURATION
# ------------------------------------------------------------

DOMAINS= [
    "Mathematics",
    "Science",
    "Computer Science",
    "General"
]

DOMAIN_TO_ID={
    "Mathematics": 0,
    "Science": 1,
    "Computer Science": 2,
    "General": 3
}

NUM_CLASSES=len(DOMAINS)


# ------------------------------------------------------------
# 3. DATASET CONFIGURATION
# ------------------------------------------------------------

TARGET_DATASET_SIZE=8000

SAMPLE_PER_CLASS= TARGET_DATASET_SIZE // NUM_CLASSES

DATASET_COLUMNS=[
    "sample_id",
    "query",
    "domain",
    "source",
    "difficulty"
]


# ------------------------------------------------------------
# 4. DATASET SPLITTING
# ------------------------------------------------------------

TRAIN_RATIO=0.70
VALIDATION_RATIO=0.15
TEST_RATIO=0.15


# ------------------------------------------------------------
# 5. TEXT PREPROCESSING CONFIGURATION
# ------------------------------------------------------------

UNICODE_NORMALIZATION="NFKC"

LOWERCASE_TEXT=True

NORMALIZE_WHITESPACE=True

PRESERVE_MATH_AND_PROGRAMMING_SYMBOLS=True


# ------------------------------------------------------------
# 6. TF-IDF CONFIGURATION
# ------------------------------------------------------------

TFIDF_MAX_FEATURES=320

TFIDF_NGRAM_RANGE=(1, 2)

TFIDF_STRIP_ACCENTS="unicode"

TFIDF_SUBLINEAR_TF=True

TFIDF_LOWERCASE=False

TFIDF_TOKEN_PATTERN=R"(?u)\b\w+\b|[^\w\s]"


# ------------------------------------------------------------
# 7. MODEL CONFIGURATION
# ------------------------------------------------------------

# Logistic Regression - Baseline

LOGISTIC_REGRESSION_C=1.0

LOGISTIC_REGRESSION_MAX_ITER=1000


# MLP - Primary Model

MLP_INPUT_SIZE=TFIDF_MAX_FEATURES

MLP_HIDDEN_SIZE_1=128

MLP_HIDDEN_SIZE_2=64

MLP_OUTPUT_SIZE=NUM_CLASSES


# Total trainable parameters

MLP_PARAMETER_COUNT=(
(MLP_INPUT_SIZE * MLP_HIDDEN_SIZE_1 + MLP_HIDDEN_SIZE_1)
+
(MLP_HIDDEN_SIZE_1 * MLP_HIDDEN_SIZE_2 + MLP_HIDDEN_SIZE_2)
+
(MLP_HIDDEN_SIZE_2 * MLP_OUTPUT_SIZE + MLP_OUTPUT_SIZE)

)

# ------------------------------------------------------------
# 8. TRAINING CONFIGURATION
# ------------------------------------------------------------

LEARNING_RATE=0.001

BATCH_SIZE=32

EPOCHS=100

WEIGHT_DECAY=0.0001

EARLY_STOPING = True

EARLY_STOPING_PATIENCE= 10


# ------------------------------------------------------------
# 9. EVALUATION CONFIGURATION
# ------------------------------------------------------------

EVALUATION_METRICS=[
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro"
]


# ------------------------------------------------------------
# 10. PROJECT DIRECTORY CONFIGURATION
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

RAW_DATA_DIR =DATA_DIR / "raw"

PROCESSED_DATA_DIR = DATA_DIR / "processed"

EXTERNAL_DATA_DIR = DATA_DIR / "external"


# Raw dataset

RAW_DATA_PATH= RAW_DATA_DIR / "aldra_dataset.csv"


# Processed dataset

TRAIN_DATA_PATH=PROCESSED_DATA_DIR / "train.csv"

VALIDATION_DATA_PATH=PROCESSED_DATA_DIR / "validation.csv"

TEST_DATA_PATH=PROCESSED_DATA_DIR / "test.csv"

EXTERNAL_TEST_DATA_PATH=EXTERNAL_DATA_DIR / "independent_test.csv"


# Model artifacts

ARTIFACTS_DIR=BASE_DIR / "artifacts"

VECTORIZE_DIR=ARTIFACTS_DIR / "vectorizer"

MODELS_DIR=ARTIFACTS_DIR / "models"

METADATA_DIR=ARTIFACTS_DIR / "metadata"


# Saved models and vectorizer

TFIDF_VECTORIZER_PATH=VECTORIZE_DIR / "tfidf_vectorizer.pkl"

LOGISTIC_REGRESSION_PATH=MODELS_DIR / "logistic_regression.pkl"

MPL_MODEL_PATH=MODELS_DIR / "aldra_mlp.pth"

MODEL_METADATA_PATH=METADATA_DIR / "model_metadata.json"


# Experimental result

RESULTS_DIR=BASE_DIR / "results"

METRICS_DIR=RESULTS_DIR / "metrics"

PLOTS_DIR=RESULTS_DIR / "plots"

REPORTS_DIR=RESULTS_DIR / "reports"


# Results files

LOGISTIC_REGRESSION_RESULTS_PATH=METRICS_DIR / "logistic_regression.json"

MLP_RESULTS_PATH=METRICS_DIR / "mlp.json"

CONFUSION_METRIX_PATH=PLOTS_DIR / "confusion_matrix.png"

TRAINING_LOSS_PATH=PLOTS_DIR / "training_loss.png"

MODEL_COMPARISON_PATH=PLOTS_DIR / "model_comparison.png"

EVALUATION_REPORT_PATH=REPORTS_DIR / "evaluation_report.txt"


# Experiment tracking

EXPERIMENTS_DIR=BASE_DIR / "experiments"

EXPERIMENT_LOG_PATH=EXPERIMENTS_DIR / "experiments_log.csv"