# ============================================================
# ALDRA - Adaptive Language Domain Recognition Architecture
# Central project configuration
# ============================================================

from pathlib import Path

PROJECT_NAME = "ALDRA"
RANDOM_SEED = 42

# Domain labels and stable numeric IDs.
DOMAINS = [
    "Mathematics",
    "Science",
    "Computer Science",
    "General",
]
DOMAIN_TO_ID = {
    domain: index for index, domain in enumerate(DOMAINS)
}
NUM_CLASSES = len(DOMAINS)

# Dataset schema and expected project size.
TARGET_DATASET_SIZE = 8000
SAMPLES_PER_CLASS = TARGET_DATASET_SIZE // NUM_CLASSES
DATASET_COLUMNS = [
    "sample_id",
    "query",
    "domain",
    "source",
    "difficulty",
]
VALID_DIFFICULTIES = {"easy", "medium", "hard"}
RAW_DATA_GLOB = "batch_*.jsonl"

# Stratified train/validation/test split.
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

# Text preprocessing.
UNICODE_NORMALIZATION = "NFKC"
LOWERCASE_TEXT = True
NORMALIZE_WHITESPACE = True
PRESERVE_MATH_AND_PROGRAMMING_SYMBOLS = True

# TF-IDF features.
TFIDF_MAX_FEATURES = 320
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_STRIP_ACCENTS = "unicode"
TFIDF_SUBLINEAR_TF = True
TFIDF_LOWERCASE = False
TFIDF_TOKEN_PATTERN = r"(?u)\b\w+\b|[^\w\s]"

# Logistic Regression baseline.
LOGISTIC_REGRESSION_C = 1.0
LOGISTIC_REGRESSION_MAX_ITER = 1000

# ALDRA MLP: 320 -> 128 -> 64 -> 4.
MLP_INPUT_SIZE = TFIDF_MAX_FEATURES
MLP_HIDDEN_SIZE_1 = 128
MLP_HIDDEN_SIZE_2 = 64
MLP_OUTPUT_SIZE = NUM_CLASSES
MLP_PARAMETER_COUNT = (
    (MLP_INPUT_SIZE * MLP_HIDDEN_SIZE_1 + MLP_HIDDEN_SIZE_1)
    + (MLP_HIDDEN_SIZE_1 * MLP_HIDDEN_SIZE_2 + MLP_HIDDEN_SIZE_2)
    + (MLP_HIDDEN_SIZE_2 * MLP_OUTPUT_SIZE + MLP_OUTPUT_SIZE)
)

# Training.
LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 100
WEIGHT_DECAY = 0.0001
EARLY_STOPPING = True
EARLY_STOPPING_PATIENCE = 10

# Evaluation.
EVALUATION_METRICS = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
]

# Project directories.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

PROCESSED_DATASET_PATH = PROCESSED_DATA_DIR / "aldra_dataset.csv"
TRAIN_DATA_PATH = PROCESSED_DATA_DIR / "train.csv"
VALIDATION_DATA_PATH = PROCESSED_DATA_DIR / "validation.csv"
TEST_DATA_PATH = PROCESSED_DATA_DIR / "test.csv"
EXTERNAL_TEST_DATA_PATH = EXTERNAL_DATA_DIR / "independent_test.csv"

# Model and vectorizer artifacts.
ARTIFACTS_DIR = BASE_DIR / "artifacts"
VECTORIZER_DIR = ARTIFACTS_DIR / "vectorizer"
MODELS_DIR = ARTIFACTS_DIR / "models"
METADATA_DIR = ARTIFACTS_DIR / "metadata"

TFIDF_VECTORIZER_PATH = VECTORIZER_DIR / "tfidf_vectorizer.joblib"
LOGISTIC_REGRESSION_PATH = MODELS_DIR / "logistic_regression.joblib"
MLP_MODEL_PATH = MODELS_DIR / "aldra_mlp.pth"
MODEL_METADATA_PATH = METADATA_DIR / "model_metadata.json"

# Evaluation outputs.
RESULTS_DIR = BASE_DIR / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
PLOTS_DIR = RESULTS_DIR / "plots"
REPORTS_DIR = RESULTS_DIR / "reports"

LOGISTIC_REGRESSION_RESULTS_PATH = METRICS_DIR / "logistic_regression.json"
MLP_RESULTS_PATH = METRICS_DIR / "mlp.json"
TRAINING_HISTORY_PATH = RESULTS_DIR / "training_history.csv"

# Experiment tracking.
EXPERIMENTS_DIR = BASE_DIR / "experiments"
EXPERIMENT_LOG_PATH = EXPERIMENTS_DIR / "experiment_log.csv"
