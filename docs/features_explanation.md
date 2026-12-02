# ALDRA Features Module Explanation

Let's go through `features.py` line by line. I'll explain what each line does, why we need it, and why this specific approach was chosen over alternatives.

---

## Module Overview

This module handles **TF-IDF feature engineering** for the ALDRA domain classification pipeline. It converts preprocessed text queries into numerical feature vectors that machine learning models can consume.

**Key responsibilities:**
1. `validate_texts()` - Validate input text collections before vectorization
2. `create_vectorizer()` - Instantiate a configured TF-IDF vectorizer
3. `fit_tfidf()` - Fit vectorizer on training data and transform
4. `transform_tfidf()` - Transform new data using fitted vectorizer

**Design philosophy:** All TF-IDF hyperparameters come from `config.py`. This module applies them—it doesn't decide them.

---

## 1. Imports

```python
# ALDRA Feature Engineering Module
# Placeholder for TF-IDF and feature extraction
```

Module docstring describing the purpose.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
```

Imports scikit-learn's TF-IDF vectorizer.

**Why scikit-learn's TfidfVectorizer?**
- Industry standard, battle-tested implementation
- Handles sparse matrix output efficiently (CSR format)
- Built-in n-gram extraction, sublinear TF, accent stripping
- Integrates seamlessly with scikit-learn models and pipelines
- Optimized C implementations for speed

```python
from config import (
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
    TFIDF_STRIP_ACCENTS,
    TFIDF_SUBLINEAR_TF,
    TFIDF_LOWERCASE,
    TFIDF_TOKEN_PATTERN
)
```

Imports TF-IDF configuration from `config.py`.

**Config parameters explained:**

| Parameter | Config Value | Purpose |
|-----------|-------------|---------|
| `TFIDF_MAX_FEATURES` | 320 | Max vocabulary size (matches MLP input) |
| `TFIDF_NGRAM_RANGE` | (1, 2) | Unigrams + bigrams |
| `TFIDF_STRIP_ACCENTS` | "unicode" | Unicode accent stripping |
| `TFIDF_SUBLINEAR_TF` | True | Log scaling of term frequency |
| `TFIDF_LOWERCASE` | False | Disable (done in preprocessing) |
| `TFIDF_TOKEN_PATTERN` | `r"(?u)\b\w+\b\|[^\w\s]"` | Custom token regex |

**Why import from config?**
- Single source of truth for all TF-IDF hyperparameters
- Enables experimentation without code changes
- Configuration = experiment record

---

## 2. Validate Texts Function

```python
# ------------------------------------------------------------
# 1. VALIDATE TEXT INPUT
# ------------------------------------------------------------

def validate_texts(TEXTS):
```

Validates a collection of texts before vectorization.

```python
    if TEXTS is None or isinstance(TEXTS, str):
        raise TypeError(
            "TEXTS must be a collection is strings."
        )
```

**Input validation - catches common mistakes:**

| Input | `isinstance(TEXTS, str)` | Result |
|-------|-------------------------|--------|
| `"single string"` | True | **Raises TypeError** |
| `["a", "b", "c"]` | False | Passes |
| `None` | False (first check) | **Raises TypeError** |

**Why check `isinstance(TEXTS, str)`?**
- A single string is iterable (yields characters)
- Would pass `len()` and `all()` checks silently
- Would produce character-level tokens instead of document-level
- This catches the "passed a single string instead of list" bug early

```python
    if len(TEXTS) == 0:
        raise ValueError("TEXTS collection is empty.")
```

**Empty collection check:**
- Prevents fitting on empty data (would raise cryptic sklearn error later)
- Clear error message

```python
    if not all(isinstance(TEXTS, str) for TEXT in TEXTS):
        raise TypeError("All inputs must be strings.")
```

**Element type validation:**
- Ensures every element is a string
- Catches `None`, numbers, or other types mixed in the list

**BUG ALERT:** The loop variable name is wrong!

```python
for TEXT in TEXTS  # iterates over TEXTS, assigns each to TEXT
isinstance(TEXTS, str)  # BUG: checks TEXTS (the list), not TEXT (the element)
```

**Should be:**
```python
if not all(isinstance(TEXT, str) for TEXT in TEXTS):
```

```python
    if any(not TEXTS.strip() for TEXT in TEXTS):
        raise ValueError("Empty text detected.")
```

**Empty string check:**

**SAME BUG:** Uses `TEXTS.strip()` instead of `TEXT.strip()`

```python
for TEXT in TEXTS  # TEXT is each element
TEXTS.strip()  # BUG: calls .strip() on the list, not the string
```

**Should be:**
```python
if any(not TEXT.strip() for TEXT in TEXTS):
```

**What this catches:**
- Empty strings `""`
- Whitespace-only strings `"   "`
- Both would produce zero features and break downstream

---

## 2. Create Vectorizer Function

```python
# ------------------------------------------------------------
# 2. CREATE TF-IDF VECTORIZER
# ------------------------------------------------------------

def create_vectorizer():
```

Factory function that creates a configured `TfidfVectorizer` instance.

```python
    VECTORIZER = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        strip_accents=TFIDF_STRIP_ACCENTS,
        sublinear_tf=TFIDF_SUBLINEAR_TF,
        lowercase=TFIDF_LOWERCASE,
        token_pattern=TFIDF_TOKEN_PATTERN
    )
```

**Parameter-by-parameter breakdown:**

| Parameter | Config Value | Effect |
|-----------|-------------|--------|
| `max_features=320` | `TFIDF_MAX_FEATURES = 320` | Limits vocabulary to top 320 terms by document frequency. Matches MLP input size (320). |
| `ngram_range=(1, 2)` | `TFIDF_NGRAM_RANGE = (1, 2)` | Extracts unigrams (single tokens) AND bigrams (token pairs). Captures phrases like "machine learning". |
| `strip_accents="unicode"` | `TFIDF_STRIP_ACCENTS = "unicode"` | Converts accented chars to ASCII equivalents (é → e). Uses Unicode normalization. |
| `sublinear_tf=True` | `TFIDF_SUBLINEAR_TF = True` | Uses `1 + log(tf)` instead of raw term frequency. Reduces impact of very frequent terms. |
| `lowercase=False` | `TFIDF_LOWERCASE = False` | Disables internal lowercasing. We already lowercased in `preprocessing.py`. Doing it twice is redundant. |
| `token_pattern=...` | `TFIDF_TOKEN_PATTERN = r"(?u)\b\w+\b|[^\w\s]"` | Custom regex that captures words AND individual symbols (`+`, `-`, `=`, etc.). |

```python
    return VECTORIZER
```

Returns the **unfitted** vectorizer. Fitting happens separately.

---

## 3. Fit TF-IDF on Training Data

```python
# ------------------------------------------------------------
# 3. FIT TF-IDF ON TRAINING DATA
# ------------------------------------------------------------

def fit_tfidf(TRAIN_TEXTS):
```

Fits the vectorizer on training data and transforms it.

```python
    validate_texts(TRAIN_TEXTS)
```

Validates training texts before fitting. Catches data issues early.

```python
    VECTORIZER = create_vectorizer()
```

Creates a fresh, unfitted vectorizer with config parameters.

```python
    TRAIN_FREATURES = VECTORIZER.fit_transform(TRAIN_TEXTS)
```

**`fit_transform()` does two things:**
1. **`fit()`** - Learns vocabulary and IDF weights from training data
2. **`transform()`** - Converts training texts to TF-IDF feature matrix

**Output:** Sparse matrix (CSR format) of shape `(n_train_samples, n_features ≤ 320)`

**Why `fit_transform()` not separate `fit()` + `transform()`?**
- Single method call is more efficient (single pass over data)
- Equivalent to `fit()` then `transform()` but faster
- Standard sklearn pattern

**TYPO ALERT:** `TRAIN_FREATURES` → should be `TRAIN_FEATURES`

```python
    return VECTORIZER, TRAIN_FREATURES
```

Returns both:
- **Fitted vectorizer** - Needed to transform validation/test/new data
- **Training features** - Sparse matrix for model training

---

## 4. Transform Validation, Test, or New Data

```python
# ------------------------------------------------------------
# 4. TRANSFORM VALIDATION, TEST OR NEW DATA
# ------------------------------------------------------------

def transform_tfidf(VECTORIZER, TEXTS):
```

Transforms new texts using an **already fitted** vectorizer.

```python
    if not isinstance(VECTORIZER, TEXTS):
        raise TypeError("Invalid TF-IDF vectorizer.")
```

**CRITICAL BUG:** This condition makes no sense!

```python
isinstance(VECTORIZER, TEXTS)
```

**What it does:** Checks if `VECTORIZER` is an instance of... the `TEXTS` object (which is a list of strings).

**What it should be:**
```python
if not isinstance(VECTORIZER, TfidfVectorizer):
```

Or better, check for fitted state:
```python
if not hasattr(VECTORIZER, "vocabulary_") or not VECTORIZER.vocabulary_:
```

```python
    validate_texts(TEXTS)
```

Validates the texts to transform (same validation as training).

```python
    FEATURES = VECTORIZER.transform(TEXTS)
```

**`transform()` only** - uses already-fitted vocabulary and IDF values.

**Critical principle:** Never call `fit()` or `fit_transform()` on validation/test/new data!
- Would leak information from validation/test into vocabulary
- Would change IDF weights
- Invalidates evaluation metrics

```python
    return FEATURES
```

Returns sparse feature matrix for the input texts.

---

## Bugs Summary

| Line | Bug | Impact |
|------|-----|--------|
| 31 | `isinstance(TEXTS, str)` should check elements | Single string passes validation incorrectly |
| 35 | `not TEXTS.strip()` uses wrong variable | Checks list.strip() instead of element.strip() |
| 35 | Same bug | Same |
| 77 | `isinstance(VECTORIZER, TEXTS)` nonsensical | Type check always fails/wrong |
| 66 | `TRAIN_FREATURES` typo | Variable name misspelled |

---

## Why This Approach Over Alternatives?

### 1. Separate Fit vs. Transform Functions

**Chosen:** Separate `fit_tfidf()` and `transform_tfidf()`

| Approach | Data Leakage Risk | Code Clarity |
|----------|-------------------|--------------|
| Separate (chosen) | None | Explicit |
| Single `fit_transform()` for all | High (if misused) | Simpler but dangerous |

**Why separate?**
- Makes data leakage impossible by design
- Forces explicit: "fit on train, transform on val/test"
- Clear contract: `fit_tfidf()` returns fitted vectorizer for reuse

### 2. Validation Before Vectorization

**Chosen:** Explicit `validate_texts()` before every operation

| Approach | Data Quality | Debugging |
|----------|--------------|-----------|
| Validate early (chosen) | Catches issues at source | Clear error location |
| Let sklearn fail | Cryptic errors | Hard to trace |

### 3. Config-Driven Vectorizer Creation

| Approach | Experimentation | Reproducibility |
|----------|-----------------|-----------------|
| Factory function (chosen) | Change config, re-run | Config = experiment record |
| Hardcoded params | Edit code | Lost in git history |

### 4. Return Both Vectorizer and Features

```python
return VECTORIZER, TRAIN_FREATURES
```

**Why return both?**
- Training needs features matrix
- Validation/test need the fitted vectorizer
- Avoids re-fitting or pickling/unpickling in same session

---

## Bugs & Fixes Summary

| Line | Bug | Fix |
|------|-----|-----|
| 31 | `isinstance(TEXTS, str)` | `isinstance(TEXT, str) for TEXT in TEXTS` |
| 35 | `TEXTS.strip()` | `TEXT.strip()` |
| 35 | Same | Same |
| 66 | `TRAIN_FREATURES` | `TRAIN_FEATURES` |
| 77 | `isinstance(VECTORIZER, TEXTS)` | `isinstance(VECTORIZER, TfidfVectorizer)` or `hasattr(VECTORIZER, "vocabulary_")` |

---

## Why This Approach Over Alternatives?

### 1. Explicit Validation vs. Silent Failure

| Approach | Silent Failures | Debugging |
|----------|-----------------|-----------|
| Explicit validation (chosen) | None | Immediate, clear |
| Let sklearn handle | Empty vocab, NaN features | Cryptic, far from source |

### 2. Factory Function for Vectorizer

```python
def create_vectorizer():
    return TfidfVectorizer(...)
```

vs. inline:
```python
vectorizer = TfidfVectorizer(...)  # repeated everywhere
```

**Factory benefits:**
- Single source of truth for parameters
- Easy to mock in tests
- Centralized config application

### 3. Separate Fit/Transform Enforces Correct ML Practice

```
TRAIN: fit_transform() → learns vocabulary + IDF
VAL/TEST: transform() only → uses trained vocabulary + IDF
```

**Why this matters:**
- Vocabulary fixed after training
- IDF weights fixed after training
- Evaluation measures generalization to unseen queries with same feature space

---

## Test Your Understanding

**1. What does `validate_texts()` check before vectorization?**
- A) Only that the list isn't empty
- **B) Type, emptiness, all strings, no empty strings** ✓
- C) Only that all elements are strings

**2. What is the bug in `isinstance(VECTORIZER, TEXTS)`?**
- A) Checks if vectorizer is a list
- **B) Checks if vectorizer is an instance of the texts list (nonsensical)** ✓
- C) Checks if texts is a vectorizer

**3. Why separate `fit_tfidf()` and `transform_tfidf()`?**
- A) Code organization
- **B) Prevents data leakage—enforces fit on train, transform on val/test** ✓
- C) Sklearn requires it

**4. Why `TFIDF_LOWERCASE = False` in config?**
- A) Lowercase breaks TF-IDF
- **B) Already done in preprocessing.py—doing twice is redundant** ✓
- C) Lowercase reduces accuracy

**5. What does `sublinear_tf=True` do?**
- A) Uses raw term frequency
- **B) Uses 1 + log(tf) to dampen frequent terms** ✓
- C) Removes stop words

---

## Next Steps

With `features.py` understood (and bugs noted), the next modules:

1. **`models.py`** - Logistic Regression and MLP classes with config-driven hyperparameters
2. **`train.py`** - Orchestrates training loop, evaluation, artifact saving
3. **`evaluate.py`** - Metrics computation (accuracy, macro F1, confusion matrix)

Each module will import from `config` and use the fitted vectorizer from `fit_tfidf()`.