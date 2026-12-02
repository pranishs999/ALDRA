# ALDRA - Adaptive Language Domain Recognition Architecture

A lightweight machine learning system for classifying user queries into four domains:
1. Mathematics
2. Science
3. Computer Science
4. General

## Project Structure

```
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
├── README.md
├── .gitignore
│
├── data/
│   ├── raw/
│   │   └── aldra_dataset.csv
│   │
│   ├── processed/
│   │   ├── train.csv
│   │   ├── validation.csv
│   │   └── test.csv
│   │
│   └── external/
│       └── independent_test.csv
│
├── artifacts/
│   ├── vectorizer/
│   │   └── tfidf_vectorizer.pkl
│   │
│   ├── models/
│   │   ├── logistic_regression.pkl
│   │   └── aldra_mlp.pth
│   │
│   └── metadata/
│       └── model_metadata.json
│
├── results/
│   ├── metrics/
│   │   ├── logistic_regression.json
│   │   └── mlp.json
│   │
│   ├── plots/
│   │   ├── confusion_matrix.png
│   │   ├── training_loss.png
│   │   └── model_comparison.png
│   │
│   └── reports/
│       └── evaluation_report.txt
│
└── experiments/
    └── experiment_log.csv
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the pipeline
python main.py
```

## Model Architecture

- **Input**: 320 TF-IDF features
- **Hidden Layer 1**: 128 neurons, ReLU
- **Hidden Layer 2**: 64 neurons, ReLU
- **Output**: 4 neurons, Softmax
- **Total Parameters**: 49,604

## License

MIT