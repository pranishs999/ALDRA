# ALDRA Configuration Explanation

Let's go through the entire `config.py` line by line. I'll explain what Python does, why we need each setting, and how the other ALDRA components will use it.

The most important idea is that **`config.py` stores decisions; it does not perform the actual machine learning operations.** For example, defining `LEARNING_RATE = 0.001` does not train anything. It simply makes that value available to the training code.

---

## 1. Importing `Path`

```python
from pathlib import Path
```

- `from` tells Python that we want something from a module.
- `pathlib` is a built-in Python module for working with file and directory paths.
- `import Path` imports the `Path` class from that module.

**Why do we need it?**

We need to define locations for our dataset, models, and experimental results.

For example:

```python
DATA_DIR = BASE_DIR / "data"
```

Using `Path` makes path construction easier and more portable than manually joining strings.

---

## 2. Project configuration

```python
PROJECT_NAME = "ALDRA"
RANDOM_SEED = 42
```

### `PROJECT_NAME = "ALDRA"`

Creates a variable containing the project's name.

We may use it when generating reports, experiment logs, or model metadata.

### `RANDOM_SEED = 42`

Stores the random seed.

Machine learning involves random operations, including:
- Randomly initializing neural network weights.
- Randomly splitting datasets.
- Shuffling training examples.

A fixed seed helps reproduce experiments.

**Why 42?** It is simply a chosen integer. There is nothing mathematically special about it.

Later, we will use it with functions such as:

```python
random.seed(RANDOM_SEED)
```

and the corresponding NumPy and PyTorch seed functions.

---

## 3. Domain configuration

```python
DOMAINS = [
    "Mathematics",
    "Science",
    "Computer Science",
    "General"
]
```

This creates a Python list containing our four classification categories.

A list:
- Stores multiple values.
- Maintains their order.
- Allows access through numerical indexes.

For example:

```python
DOMAINS[0]  # Mathematics
DOMAINS[1]  # Science
DOMAINS[2]  # Computer Science
DOMAINS[3]  # General
```

Remember that Python indexing starts at zero.

### Domain-to-ID mapping

```python
DOMAIN_TO_ID = {
    DOMAIN: INDEX
    for INDEX, DOMAIN in enumerate(DOMAINS)
}
```

This is a **dictionary comprehension**.

Let's break it down.

**First: `enumerate(DOMAINS)`**

`enumerate()` returns each list item together with its index.

Conceptually, it produces:

```
(0, "Mathematics")
(1, "Science")
(2, "Computer Science")
(3, "General")
```

**Second: `for INDEX, DOMAIN in enumerate(DOMAINS)`**

This loops through those pairs.

During each iteration:

| INDEX | DOMAIN           |
| ----- | ---------------- |
| 0     | Mathematics      |
| 1     | Science          |
| 2     | Computer Science |
| 3     | General          |

Python unpacks each pair into two variables.

**Third: `DOMAIN: INDEX`**

This defines the key-value relationship in the dictionary.

For example:
```
"Mathematics": 0
```

The result is:
```python
{
    "Mathematics": 0,
    "Science": 1,
    "Computer Science": 2,
    "General": 3
}
```

**Why do we need numerical IDs?**

Our dataset contains text labels, but machine learning algorithms need numerical representations of their target classes.

For example:

| Query                   | Domain           | Domain ID |
| ----------------------- | ---------------- | --------- |
| Calculate 5 + 5         | Mathematics      | 0         |
| Explain photosynthesis  | Science          | 1         |
| Write a Python function | Computer Science | 2         |
| Tell me a joke          | General          | 3         |

This mapping will be useful when preparing labels for model training.

### Number of classes

```python
NUM_CLASSES = len(DOMAINS)
```

`len()` returns the number of elements in a collection.

Our list contains four domains, so:

```
NUM_CLASSES = 4
```

**Why calculate it instead of writing `4` manually?**

Because it automatically follows changes to `DOMAINS`.

For example, adding another domain would automatically increase `NUM_CLASSES`.

This is an example of avoiding duplicated information.

---

## 4. Dataset configuration

```python
TARGET_DATASET_SIZE = 8000
```

Defines our intended dataset size.

We are targeting 8,000 query records.

This variable does not create records or guarantee that the dataset actually contains 8,000 records. Dataset validation will check that later.

```
SAMPLES_PER_CLASS = TARGET_DATASET_SIZE // NUM_CLASSES
```

Let's understand the operator `//`.

It is called **floor division**. It divides two numbers and returns an integer rounded down.

For example:
```
8000 // 4
```
Result:
```
2000
```

Therefore, our planned dataset distribution is:

| Domain           | Target samples |
| ---------------- | -------------- |
| Mathematics      | 2,000          |
| Science          | 2,000          |
| Computer Science | 2,000          |
| General          | 2,000          |
| **Total**        | **8,000**      |

This assumes a balanced dataset.

```python
DATASET_COLUMNS = [
    "sample_id",
    "query",
    "domain",
    "source",
    "difficulty"
]
```

This defines the expected column names of our dataset.

For example, one CSV record might look like:

| sample_id    | query            | domain      | source        | difficulty |
| ------------ | ---------------- | ----------- | ------------- | ---------- |
| ALDRA_000001 | Calculate 10 × 5 | Mathematics | self_authored | Easy       |

We will use these names when validating the CSV file.

The `source` column tracks where the record came from. This matters for research transparency.

---

## 5. Dataset splitting

```python
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15
```

These variables determine how we divide our dataset.

Let's calculate the expected distribution.

**Dataset split: 8,000 records**

**70% Training** → **5,600**

**15% Validation** → **1,200**

**15% Testing** → **1,200**

**Training data:** Used to teach the model.

**Validation data:** Used during development to assess performance and make model decisions, such as selecting hyperparameters.

**Test data:** Used for final evaluation after model development.

**Why not train on all 8,000 records?**

Because we need records that the model has never seen during training to evaluate whether it can generalize to new queries.

One more important concept: we will use **stratified splitting** to preserve the domain proportions in each subset.

---

## 6. Text preprocessing configuration

```python
UNICODE_NORMALIZATION = "NFKC"
```

Unicode is a standard for representing text and characters.

The value `"NFKC"` specifies a normalization form.

It helps standardize different Unicode representations that should be treated equivalently.

For example, some visually similar characters may have different underlying encodings.

This is useful because our dataset can contain mathematical symbols, programming characters, and Unicode text.

```python
LOWERCASE_TEXT = True
```

This is a Boolean variable.

It has two possible values:
- `True`: Convert text to lowercase.
- `False`: Do not convert text to lowercase.

For example:
```
PYTHON PROGRAMMING
Python Programming
python programming
```
After lowercase normalization:
```
python programming
python programming
python programming
```

This reduces unnecessary vocabulary variations.

```python
NORMALIZE_WHITESPACE = True
```

Controls whether repeated whitespace should be normalized.

For example:
```
"Explain     neural       networks"
```
Becomes:
```
"Explain neural networks"
```

```python
PRESERVE_MATH_AND_PROGRAMMING_SYMBOLS = True
```

This records our decision to preserve important mathematical and programming symbols.

Examples:
```
x + y = 10
a != b
print("Hello")
x ** 2
```

**Why?**

Because removing these symbols could destroy useful information.

For instance, `+`, `-`, `==`, and `**` can help distinguish mathematical or programming questions from general questions.

**Important:** These four settings do not automatically preprocess text. Our future `preprocessing.py` must read and apply them.

---

## 7. TF-IDF configuration

This is an important section because TF-IDF converts our text into numerical features.

```python
TFIDF_MAX_FEATURES = 320
```

This sets the maximum vocabulary size to 320 features.

Suppose our dataset contains thousands of distinct words and symbols.

TF-IDF will select up to 320 features according to its feature-selection rules.

**Why 320?**

Our research architecture uses an input layer of 320 neurons.

```python
TFIDF_NGRAM_RANGE = (1, 2)
```

This controls the size of word combinations extracted from text.

An **n-gram** is a sequence of consecutive tokens.

Consider:
```
machine learning is interesting
```

With `(1, 2)`, TF-IDF can extract:

**Unigrams:**
```
machine
learning
is
interesting
```

**Bigrams:**
```
machine learning
learning is
is interesting
```

**Why use both?**

A single word may not express the full meaning of a query. Word combinations can preserve useful context.

```python
TFIDF_STRIP_ACCENTS = "unicode"
```

Specifies Unicode-based accent removal.

For example, accented characters can be converted to their unaccented equivalents where supported.

This is more useful for some languages than others. We will assess whether it is appropriate for our actual data.

```python
TFIDF_SUBLINEAR_TF = True
```

This enables sublinear term-frequency scaling.

Normally, term frequency uses the count of a word in a document.

With sublinear scaling, scikit-learn uses:

```
TF = 1 + log(f)
```

Where `f` is the term frequency.

**Why?**

A word appearing 20 times should not necessarily receive 20 times the weight of a word appearing once.

Logarithmic scaling reduces the influence of repeated words.

```python
TFIDF_LOWERCASE = False
```

This disables lowercase conversion inside the TF-IDF vectorizer.

**Why?**

We already intend to perform lowercase conversion in `preprocessing.py`.

Doing it again inside TF-IDF would be redundant.

```python
TFIDF_TOKEN_PATTERN = r"(?u)\b\w+\b|[^\w\s]"
```

This is a regular expression used by scikit-learn to identify tokens.

Let's break it down:

| Expression | Meaning                                                     |
| ---------- | ----------------------------------------------------------- |
| `r`        | Creates a raw string, so Python preserves backslashes       |
| `(?u)`     | Enables Unicode-aware matching                              |
| `\b`       | Word boundary                                               |
| `\w+`      | One or more word characters                                 |
| `\b`       | Another word boundary                                       |
| `\|`       | OR alternative in the regular expression                    |
| `[^\w\s]`  | A character that is neither a word character nor whitespace |

This allows the tokenizer to capture ordinary words and individual punctuation or operator symbols.

For example:
```
x + y == 10
```

Can produce tokens such as:
```
x
+
y
=
=
10
```

Bigrams can then capture adjacent token combinations.

This is useful for ALDRA because symbols can carry domain information.

---

## 8. Model configuration

First, we configure the baseline model.

```python
LOGISTIC_REGRESSION_C = 1.0
```

This sets the regularization parameter for Logistic Regression.

In scikit-learn, `C` is the inverse of regularization strength.
- Smaller `C` means stronger regularization.
- Larger `C` means weaker regularization.

Regularization helps reduce overfitting.

```python
LOGISTIC_REGRESSION_MAX_ITER = 1000
```

Sets the maximum number of optimization iterations.

It does not mean the model must run exactly 1,000 iterations. It can converge earlier.

---

Now our main MLP model.

```python
MLP_INPUT_SIZE = TFIDF_MAX_FEATURES
```

Sets the input layer size to the configured maximum number of TF-IDF features.

Currently:
```
MLP_INPUT_SIZE = 320
```

```python
MLP_HIDDEN_SIZE_1 = 128
```

Defines the number of neurons in the first hidden layer.

```python
MLP_HIDDEN_SIZE_2 = 64
```

Defines the number of neurons in the second hidden layer.

```python
MLP_OUTPUT_SIZE = NUM_CLASSES
```

Defines the number of output neurons.

Currently:
```
MLP_OUTPUT_SIZE = 4
```

Each output neuron corresponds to one domain.

Our architecture is therefore:

**320 → 128 → 64 → 4**

```
320 → 128 → 64 → 4
```

### MLP parameter count

```python
MLP_PARAMETER_COUNT = (
    (MLP_INPUT_SIZE * MLP_HIDDEN_SIZE_1 + MLP_HIDDEN_SIZE_1)
    + (MLP_HIDDEN_SIZE_1 * MLP_HIDDEN_SIZE_2 + MLP_HIDDEN_SIZE_2)
    + (MLP_HIDDEN_SIZE_2 * MLP_OUTPUT_SIZE + MLP_OUTPUT_SIZE)
)
```

This calculates the total number of trainable parameters.

Every fully connected layer has:
```
Parameters = (Inputs × Outputs) + Outputs
```

Why add `Outputs`?

Because every output neuron has one bias parameter.

**First layer: 320 → 128**
```
320 × 128 + 128 = 41,088
```

**Second layer: 128 → 64**
```
128 × 64 + 64 = 8,256
```

**Third layer: 64 → 4**
```
64 × 4 + 4 = 260
```

Total:
```
41,088 + 8,256 + 260 = 49,604
```

**49,604 trainable parameters**

This value is calculated automatically from the layer sizes. It is not manually entered.

---

## 9. Training configuration

```python
LEARNING_RATE = 0.001
```

Controls how large the optimizer's parameter updates are.

The learning rate affects how quickly the model learns.
- Too large: training can become unstable.
- Too small: training can become very slow.

We start with `0.001`, which is a common initial value for Adam.

```python
BATCH_SIZE = 32
```

Defines how many training examples are processed in one batch.

For example, instead of processing all 5,600 training records at once, the model processes 32 examples per batch.

The approximate number of batches per epoch is:
```
5600 / 32 = 175
```

There will be 175 complete batches if the final incomplete batch is retained separately.

```python
EPOCHS = 100
```

Defines the maximum number of complete passes through the training dataset.

One epoch means the model has processed the entire training dataset once.

100 epochs means up to 100 complete passes.

```python
WEIGHT_DECAY = 0.0001
```

Controls weight regularization in the optimizer.

It discourages excessively large model weights and can help reduce overfitting.

Its exact behavior depends on which optimizer we use. With PyTorch AdamW, it applies decoupled weight decay.

```python
EARLY_STOPPING = True
```

Enables the use of early stopping.

Instead of always training for 100 epochs, training can stop when validation performance stops improving.

```python
EARLY_STOPPING_PATIENCE = 10
```

Sets the number of consecutive validation checks without improvement that we tolerate before stopping.

For example:

| Epoch | Validation loss |
| ----- | --------------- |
| 1     | 0.90            |
| 2     | 0.75            |
| 3     | 0.60            |
| 4     | 0.62            |
| 5     | 0.63            |

The model's best validation loss is currently at epoch 3.

If validation loss does not improve for the configured patience period, training stops.

---

## 10. Evaluation configuration

```python
EVALUATION_METRICS = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro"
]
```

This list records which metrics our evaluation component should calculate.

**Accuracy**
The proportion of correctly classified examples.
```
Accuracy = Correct Predictions / Total Predictions
```

**Macro precision**
Calculates precision separately for each domain and averages the four values equally.

**Macro recall**
Calculates recall separately for each domain and averages them equally.

**Macro F1**
Calculates the F1 score for each domain and averages them equally.

**Why macro metrics?**

Because they give every domain equal importance, even when the dataset is imbalanced.

This configuration only lists metric names. `evaluate.py` will implement the calculations.

---

## 11. Project directory configuration

```python
BASE_DIR = Path(__file__).resolve().parent
```

This is one of the most important lines in the configuration.

Let's break it down.

`__file__`

Python provides this variable to identify the location of the current Python file.

In our case, it identifies `config.py`.

`Path(__file__)`
Converts that file location into a `Path` object.

`.resolve()`
Resolves the path into an absolute path.

`.parent`
Returns the containing directory.

For example, suppose the project is located at:
```
/home/user/ALDRA/config.py
```

Then:
```
BASE_DIR
```
will represent:
```
/home/user/ALDRA
```

**Why use this?**

Because ALDRA should work even when you execute Python from another directory.

### Main data directory

```python
DATA_DIR = BASE_DIR / "data"
```

The `/` operator is overloaded by `Path` to join directory names.

The result is:
```
/home/user/ALDRA/data
```

It does not perform mathematical division here.

```python
RAW_DATA_DIR = DATA_DIR / "raw"
```
Creates a path reference to:
```
ALDRA/data/raw
```

```python
PROCESSED_DATA_DIR = DATA_DIR / "processed"
```
Points to:
```
ALDRA/data/processed
```

```python
EXTERNAL_DATA_DIR = DATA_DIR / "external"
```
Points to:
```
ALDRA/data/external
```

We keep original, processed, and independent evaluation data separate.

### Raw dataset path

```python
RAW_DATA_PATH = RAW_DATA_DIR / "aldra_dataset.csv"
```

Identifies the original dataset file:
```
ALDRA/data/raw/aldra_dataset.csv
```

### Processed dataset paths

```python
TRAIN_DATA_PATH = PROCESSED_DATA_DIR / "train.csv"
```
Identifies the training dataset.

```python
VALIDATION_DATA_PATH = PROCESSED_DATA_DIR / "validation.csv"
```
Identifies the validation dataset.

```python
TEST_DATA_PATH = PROCESSED_DATA_DIR / "test.csv"
```
Identifies the test dataset.

```python
EXTERNAL_TEST_DATA_PATH = EXTERNAL_DATA_DIR / "independent_test.csv"
```
Identifies an independent test dataset.

This dataset should come from an independently collected source and should not be used for training or model selection.

---

## 12. Model artifact paths

```python
ARTIFACTS_DIR = BASE_DIR / "artifacts"
```

Defines the directory for saved machine learning artifacts.

An artifact is a file produced during model development, such as trained weights or a fitted vectorizer.

```python
VECTORIZER_DIR = ARTIFACTS_DIR / "vectorizer"
```
Defines where our fitted TF-IDF vectorizer will be saved.

```python
MODELS_DIR = ARTIFACTS_DIR / "models"
```
Defines where trained models will be saved.

```python
METADATA_DIR = ARTIFACTS_DIR / "metadata"
```
Defines where model metadata will be saved.

### Saved vectorizer and models

```python
TFIDF_VECTORIZER_PATH = VECTORIZER_DIR / "tfidf_vectorizer.pkl"
```

Identifies the file where we will save the fitted TF-IDF vectorizer.

**Why save it?**

Because prediction queries must be transformed using exactly the same vocabulary and IDF values learned during training.

We must not fit a new TF-IDF vectorizer for every prediction.

```python
LOGISTIC_REGRESSION_PATH = MODELS_DIR / "logistic_regression.pkl"
```

Identifies the saved Logistic Regression model.

The `.pkl` extension is commonly used for Python pickle serialization.

```python
MLP_MODEL_PATH = MODELS_DIR / "aldra_mlp.pth"
```

Identifies the saved PyTorch model weights.

The `.pth` extension is commonly used for PyTorch model files.

```python
MODEL_METADATA_PATH = METADATA_DIR / "model_metadata.json"
```

Identifies the metadata file.

This can store information such as:
- Model architecture.
- Domain labels.
- Training configuration.
- Dataset version.
- Experiment identifier.

---

## 13. Experimental results paths

```python
RESULTS_DIR = BASE_DIR / "results"
```
Defines the main output directory for experimental results.

```python
METRICS_DIR = RESULTS_DIR / "metrics"
```
Stores numerical evaluation results.

```python
PLOTS_DIR = RESULTS_DIR / "plots"
```
Stores generated charts and visualizations.

```python
REPORTS_DIR = RESULTS_DIR / "reports"
```
Stores written evaluation reports.

### Individual result files

```python
LOGISTIC_REGRESSION_RESULTS_PATH = METRICS_DIR / "logistic_regression.json"
```
Stores the baseline model's evaluation metrics.

```python
MLP_RESULTS_PATH = METRICS_DIR / "mlp.json"
```
Stores the MLP's evaluation metrics.

```python
CONFUSION_MATRIX_PATH = PLOTS_DIR / "confusion_matrix.png"
```
Defines where the confusion matrix image will be saved.

A confusion matrix helps us identify which domains the model confuses with each other.

```python
TRAINING_LOSS_PATH = PLOTS_DIR / "training_loss.png"
```
Defines where the training loss graph will be saved.

This graph helps us understand how the model learns over successive epochs.

```python
MODEL_COMPARISON_PATH = PLOTS_DIR / "model_comparison.png"
```
Defines where the comparison chart between Logistic Regression and MLP will be saved.

```python
EVALUATION_REPORT_PATH = REPORTS_DIR / "evaluation_report.txt"
```
Defines where the evaluation report will be written.

---

## 14. Experiment tracking

```python
EXPERIMENTS_DIR = BASE_DIR / "experiments"
```

Defines the directory for experiment records.

**Why do we need an experiment log?**

Suppose you run three experiments:

| Experiment | Learning rate | Batch size | Macro F1      |
| ---------- | ------------- | ---------- | ------------- |
| EXP001     | 0.001         | 32         | Actual result |
| EXP002     | 0.0005        | 32         | Actual result |
| EXP003     | 0.001         | 64         | Actual result |

Without experiment tracking, it becomes difficult to determine which settings produced which results.

```python
EXPERIMENT_LOG_PATH = EXPERIMENTS_DIR / "experiment_log.csv"
```

Defines the location of the experiment log.

We can use this CSV to record each experiment's settings and actual results.

---

## Important things to understand before we move on

There are four details in this configuration that we need to handle carefully during implementation.

### 1. Configuration does not create directories.

This line:
```python
MODELS_DIR = ARTIFACTS_DIR / "models"
```
only creates a Python path object. It does not create the physical folder.

Later, we will create directories using:
```python
MODELS_DIR.mkdir(parents=True, exist_ok=True)
```

### 2. TF-IDF may produce fewer than 320 features.

`TFIDF_MAX_FEATURES = 320` means *at most* 320 features.

Our MLP expects 320 inputs. Before training, we must verify that the actual feature matrix has exactly 320 columns. Otherwise, we need to resolve the mismatch.

### 3. Split ratios should add up to 1.0.

We should eventually validate:
```python
TRAIN_RATIO + VALIDATION_RATIO + TEST_RATIO == 1.0
```

Floating-point comparisons are better handled with `math.isclose()` rather than relying on exact equality.

### 4. Configuration is not implementation.

For example, `EARLY_STOPPING = True` does not implement early stopping. The training algorithm must actually check validation performance and stop when the configured condition is met.

---

## Test your understanding

Before moving ahead, try these questions. They test the concepts that will become important when we write `dataset.py` and `features.py`.

### ALDRA configuration quiz

**1. What does `enumerate(DOMAINS)` return?**
- Only domain names
- **Indexes together with domain names** ✓
- Only numerical IDs

**2. What does `TARGET_DATASET_SIZE // NUM_CLASSES` calculate?**
- Total number of features
- **Number of samples per class** ✓
- Number of training epochs

**3. Why do we use `BASE_DIR = Path(__file__).resolve().parent`?**
- To train the model
- **To find the directory containing config.py** ✓
- To create the data directory

**4. Why must we save the fitted TF-IDF vectorizer?**
- **To avoid fitting a different vocabulary and IDF values during prediction** ✓
- To increase the neural network's layer count
- To convert CSV files into JSON

**5. Does `EARLY_STOPPING = True` implement early stopping by itself?**
- Yes
- **No, training code must implement it** ✓

---

Understanding the configuration is more useful than simply having a working file. Once these concepts are clear, we'll implement `dataset.py` and learn how to load and validate ALDRA's actual 8,000 records.