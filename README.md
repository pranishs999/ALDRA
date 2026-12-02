# ALDRA
**Adaptive Language Domain Recognition Architecture**

ALDRA is a lightweight query-domain prediction system. It classifies a user query into one of four domains:

1. Mathematics
2. Science
3. Computer Science
4. General

The current implementation performs domain prediction only. It does not route queries to specialist language models.

## Architecture

The primary classifier is a small multilayer perceptron (MLP):

- Input: 320 TF-IDF features
- Hidden layer 1: 128 neurons, ReLU
- Hidden layer 2: 64 neurons, ReLU
- Output: 4 logits
- Trainable parameters: 49,604

Softmax is applied during inference to convert logits into class probabilities. It is not part of the training model because PyTorch CrossEntropyLoss consumes logits directly.

A Logistic Regression classifier is trained as a baseline.

## Dataset format

Place the original Qwen-generated JSONL batches in data/raw/, using names such as batch_01.jsonl, batch_02.jsonl, and batch_03.jsonl.

Each line must contain one JSON object with these fields:

- sample_id
- query
- domain
- source
- difficulty

Allowed domain values are Mathematics, Science, Computer Science, and General. Difficulty values are easy, medium, and hard.

The raw CSV batch files are preserved. Convert them to JSONL for the current loader with `python convert_csv_to_json.py`. This creates a matching `.jsonl` file beside each CSV without changing the original. Training combines and validates the JSONL batches, creates stratified 70/15/15 splits, and fits TF-IDF on the training split only. The MLP requires exactly 320 learned TF-IDF features; training stops with a clear error if the training vocabulary produces fewer.

## Setup

Use Python 3.10 or newer. Create and activate a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install ALDRA dependencies with the hardware-aware installer:

    python install_dependencies.py

The installer checks for a working NVIDIA driver/GPU or AMD ROCm runtime. If neither is detected, it installs CPU-only PyTorch. If a GPU runtime is detected, it asks you to provide the matching official wheel index URL rather than guessing a CUDA/ROCm build. To force CPU installation:

    python install_dependencies.py --force-cpu

The remaining requirements.txt contains NumPy, pandas, scikit-learn, and joblib. PyTorch is installed separately so a generic pip install cannot accidentally select the wrong compute build.

## Run

Train both classifiers:

    python main.py train

Train and then evaluate on the held-out test set:

    python main.py all

Evaluate previously trained models:

    python main.py evaluate

Predict with the MLP:

    python main.py predict "How do I calculate the derivative of x squared?"

Use the Logistic Regression baseline:

    python main.py predict "What is a linked list?" --model logistic_regression

The prediction interface returns JSON containing the predicted domain, confidence score, and probabilities for all four classes. These probabilities are model scores and should not be assumed to be calibrated confidence estimates.

## Project structure

    ALDRA/
    ├── config.py
    ├── dataset.py
    ├── preprocessing.py
    ├── features.py
    ├── model.py
    ├── train.py
    ├── evaluate.py
    ├── predict.py
    ├── main.py
    ├── requirements.txt
    ├── data/
    │   ├── raw/
    │   ├── processed/
    │   └── external/
    ├── artifacts/
    │   ├── vectorizer/
    │   ├── models/
    │   └── metadata/
    ├── results/
    │   ├── metrics/
    │   ├── plots/
    │   └── reports/
    └── experiments/

## Outputs

Training creates the processed dataset and stratified splits under data/processed/, the fitted TF-IDF vectorizer and trained models under artifacts/, and the MLP training history under results/.

Evaluation writes aggregate metrics, per-class reports, and confusion matrices under results/.

## Reproducibility and evaluation

The random seed and model hyperparameters are centralized in config.py. The test split is not used for fitting TF-IDF, training, or early stopping. Evaluate it only after model selection is complete.

The current dataset-generation plan uses synthetic queries. Report this provenance accurately and use an independently sourced test set for a stronger generalization assessment.
