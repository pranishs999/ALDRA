# ALDRA Dataset Module Explanation

Let's go through `dataset.py` line by line. I'll explain what each line does, why we need it, and why this specific approach was chosen over alternatives.

---

## Module Overview

This module handles **loading and validating** the ALDRA dataset. It does not perform machine learning—it prepares clean, structured data for the pipeline.

**Key responsibilities:**
1. Load the raw CSV dataset
2. Validate structure, content, and integrity
3. Return a clean, validated `pandas.DataFrame`

---

## 1. Imports

```python
# ALDRA Dataset Module
# Placeholder for dataset loading and processing
```

A module docstring describing the purpose. The "Placeholder" comment suggests this is a starting point that may expand.

```python
import pandas as pd
```

Imports pandas, the standard Python library for tabular data manipulation.

**Why pandas?**
- Industry standard for CSV/Excel/Parquet I/O
- Powerful validation operations (`.isnull()`, `.duplicated()`, `.astype()`)
- Integrates with scikit-learn and PyTorch
- Optimized C implementations for speed

```python
from config import (
    DATASET_COLUMNS,
    DOMAINS,
    RAW_DATA_DIR
)
```

Imports configuration constants from `config.py`.

**Why import from config instead of hardcoding?**
- Single source of truth
- Changes to column names or paths only need one update
- Enables testing with different configurations

---

## 2. Load Dataset Function

```python
# ------------------------------------------------
# 1. Load Dataset
# ------------------------------------------------

def load_dataset():
```

Section comment and function definition. The function returns a pandas DataFrame.

```python
    if not RAW_DATA_DIR.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_DIR}"
        )
```

**`RAW_DATA_DIR`** is a `Path` object from config (points to `data/raw/aldra_dataset.csv`).

**`is_file()`** checks if the path exists AND is a file (not a directory).

**Why raise `FileNotFoundError` instead of letting pandas fail?**
- Clear, actionable error message with the exact path
- Fails fast before attempting to parse
- Caller can catch `FileNotFoundError` specifically

```python
    try:
        DATASET = pd.read_csv(RAW_DATA_DIR)
```

**`pd.read_csv()`** reads the CSV into a DataFrame.

**Why not specify `encoding`?**
- Default UTF-8 works for most modern CSVs
- If encoding issues arise, we can add `encoding="utf-8"` or `encoding_errors="replace"`

```python
    except pd.errors.EmptyDataError:
        raise ValueError("Dataset file is empty.")
```

Catches pandas-specific `EmptyDataError` (file exists but has no data).

**Why convert to `ValueError`?**
- More generic, callers don't need to import pandas exceptions
- "Empty dataset" is a data quality issue, not a file system issue

```python
    return DATASET
```

Returns the raw DataFrame. No validation yet—just loading.

---

## 3. Validate Dataset Function

```python
# ------------------------------------------------------------
# 2. VALIDATE DATASET
# ------------------------------------------------------------

def validate_dataset(DATASET):
```

Accepts the raw DataFrame from `load_dataset()`. Returns a validated, cleaned DataFrame.

```python
    # Check whether dataset records 
    if DATASET.empty:
        raise ValueError("Dataset contains no records")
```

**Why check after loading?**
- `pd.read_csv` on a file with only headers returns an empty DataFrame (no `EmptyDataError`)
- Catches the case where file has headers but zero data rows

```python
    # Check required columns
    MISSING_COLUMNS = [
        COLUMN
        for COLUMN in DATASET_COLUMNS
        if COLUMN not in DATASET.columns
    ]
```

List comprehension to find columns defined in config but missing from the CSV.

**Why check columns before anything else?**
- Fails fast with clear message
- Later operations would fail with confusing `KeyError` if columns missing

```python
    if MISSING_COLUMNS:
        raise ValueError(
            f"Missing required columns: {MISSING_COLUMNS}"
        )
```

Lists all missing columns in the error, not just the first one.

```python
    # Keep only required columns
    DATASET = DATASET[DATASET_COLUMNS].copy()
```

**Column selection with `.copy()`:**
- Selects only the 5 required columns (drops extras silently)
- `.copy()` avoids `SettingWithCopyWarning` on subsequent modifications
- Extra columns (if any) are ignored—dataset strictly follows schema

```python
    # Check missing values 
    if DATASET.isnull().any().any():
        MISSING_VALUES = DATASET.isnull().sum()
        MISSING_VALUES = MISSING_VALUES[MISSING_VALUES > 0]
```

**`isnull().any().any()`**:
- First `.any()`: checks each column for any null → Series of bools
- Second `.any()`: checks if ANY column has nulls → single bool

**Why two-step missing values reporting?**
- First counts per column
- Second filters to only columns with actual nulls
- Error shows exactly which columns have how many nulls

```python
        raise ValueError(
            f"Missing value detected:\n{MISSING_VALUES}"
        )
```

Error shows column names and null counts for debugging.

```python
    # Convert values to strings and remove surrounding whitespace
    for COLUMN in DATASET_COLUMNS:
        DATASET[COLUMN] = (
            DATASET[COLUMN]
            .astype("string")
            .str.strip()
        )
```

**Three operations in one chain:**

1. **`.astype("string")`** - Converts column to pandas `StringDtype` (nullable string)
   - Why not Python `str`? Pandas `string` dtype handles `NaN` properly
   
2. **`.str.strip()`** - Removes leading/trailing whitespace from each value
   - Vectorized operation (C-level loop, not Python loop)
   - Handles `NaN` gracefully (returns `NaN`)

**Why convert ALL columns to string?**
- `sample_id`, `domain`, `source`, `difficulty` are categorical
- `query` is text
- Uniform string type simplifies downstream processing
- Ensures consistent comparison (no `int` vs `str` mismatches)

```python
    # Check empty values
    EMPTY_VALUES = (DATASET == "").sum()
    EMPTY_VALUES = EMPTY_VALUES[EMPTY_VALUES > 0]
```

**`(DATASET == "")`** creates boolean DataFrame (True where value is empty string).

**`.sum()`** counts True values per column (True=1, False=0).

Filters to only columns with empty strings.

```python
    if not EMPTY_VALUES.empty:
        raise ValueError(
            f"Empty values detected:\n {EMPTY_VALUES}"
        )
```

**Why check after stripping?**
- A value like `"   "` becomes `""` after `.strip()`
- Catches whitespace-only values that look valid in raw CSV

```python
    # Check duplicate sample IDs
    DUPLICATE_IDS = DATASET[
        DATASET["sample_id"].duplicated(keep=False)
    ]
```

**`.duplicated(keep=False)`** marks ALL occurrences of duplicated IDs as True (not just second+ occurrences).

**Why `keep=False`?**
- `keep="first"` (default): marks 2nd+ as duplicate
- `keep=False`: marks ALL duplicates so you see ALL problematic rows

```python
    if not DUPLICATE_IDS.empty:
        raise ValueError(
            f"Duplicate sample IDs detected:\n {DUPLICATE_IDS['sample_id'].tolist()}"
        )
```

Shows all duplicate IDs in error for easy debugging.

```python
    # Check duplicate queries 
    DUPLICATE_QUERIES = DATASET[
        DATASET["query"].duplicated(keep=False)
    ]
```

Same logic for query text.

**Why check duplicate queries?**
- Duplicate queries with different labels = labeling inconsistency
- Duplicate queries with same label = redundant training data
- Both indicate data quality issues

```python
    if not DUPLICATE_QUERIES.empty:
        raise ValueError(
            f"Duplicate queries detected:\n {DUPLICATE_QUERIES['query'].tolist()}"
        )
```

```python
    # Check valid domain labels 
    INVALID_DOMAINS = (
        set(DATASET["domains"].unique()) - set(DOMAINS)
    )
```

**Set difference operation:**
- `DATASET["domain"].unique()` gets unique domain values from data
- `set(DOMAINS)` gets valid domains from config
- Subtraction finds values in data but not in config

**Typo in column name:** The code uses `"domains"` but config has `"domain"` (singular). This would cause a KeyError.

```python
    if INVALID_DOMAINS:
        raise ValueError(
            f"Invalid domain labels: {INVALID_DOMAINS}"
        )
```

```python
    # Reset row indexes
    DATASET = DATASET.reset_index(drop=True)
```

**`.reset_index(drop=True)`:**
- Resets index to 0, 1, 2... after row filtering/removal
- `drop=True` discards old index instead of adding as column

```python
    return DATASET
```

Returns the fully validated, cleaned DataFrame.

---

## Why This Approach Over Alternatives?

### 1. Pandas vs. Pure Python CSV Module

| Aspect | Pandas (Chosen) | csv module |
|--------|-----------------|------------|
| Null detection | `.isnull().any().any()` | Manual loop |
| Duplicate detection | `.duplicated()` | Manual dict/set |
| Type conversion | `.astype("string")` | Manual |
| Performance | C-optimized | Python loops |
| Code clarity | 1-liners | 10+ lines each |

**Verdict:** Pandas is the right tool for tabular validation.

### 2. Fail-Fast Validation vs. Collect All Errors

**Chosen: Fail-fast (raise on first error)**

```python
if MISSING_COLUMNS:
    raise ValueError(...)
if DATASET.isnull().any().any():
    raise ValueError(...)
```

**Alternative: Collect all errors, report at once**

```python
errors = []
if MISSING_COLUMNS: errors.append(...)
if DATASET.isnull().any().any(): errors.append(...)
if errors: raise ValueError("\n".join(errors))
```

**Why fail-fast?**
- Simpler code
- First error is usually the root cause
- Fix one, re-run, find next
- Less complexity for a validation step

### 3. Strict vs. Lenient Cleaning

**Chosen: Strict (raise on issues)**

```python
if DATASET.isnull().any().any():
    raise ValueError(...)  # Don't fill, don't drop—fail
```

**Alternative: Lenient (auto-fix)**

```python
DATASET = DATASET.dropna()  # Silent drop
DATASET = DATASET.fillna("")  # Silent fill
```

**Why strict?**
- Silent fixes hide data quality problems
- Forces human review of data issues
- Prevents "garbage in, garbage out" silently

### 4. Column Selection: Explicit vs. Implicit

**Chosen: Explicit allowlist**

```python
DATASET = DATASET[DATASET_COLUMNS].copy()
```

**Alternative: Drop unknown columns**

```python
extra = set(DATASET.columns) - set(DATASET_COLUMNS)
DATASET = DATASET.drop(columns=extra)
```

**Why explicit allowlist?**
- Guarantees exact schema
- Fails if config columns missing from CSV
- Prevents silent inclusion of unexpected columns

### 5. Copy vs. View

**Chosen: Explicit `.copy()`**

```python
DATASET = DATASET[DATASET_COLUMNS].copy()
```

**Why?**
- Pandas column selection may return a view
- Modifying a view triggers `SettingWithCopyWarning`
- `.copy()` guarantees independent DataFrame

---

## Common Issues & Fixes

### 1. Column Name Mismatch (Line 109)

```python
set(DATASET["domains"].unique())  # BUG: "domains" plural
```

**Config has:** `DOMAINS` but column is `"domain"` (singular)

**Fix:** Use `DATASET["domain"]` or config constant.

### 2. Case Sensitivity in Domain Check

```python
set(DATASET["domain"].unique()) - set(DOMAINS)
```

If CSV has `"mathematics"` but config has `"Mathematics"`, it fails.

**Fix:** Normalize case before comparison if case-insensitive matching needed.

### 3. Large Dataset Memory

For 8,000 records, memory is trivial. For millions:
- Use `chunksize` in `read_csv`
- Validate chunk by chunk

---

## Test Your Understanding

**1. Why does `load_dataset()` raise `FileNotFoundError` instead of letting pandas fail?**
- A) Pandas doesn't raise errors
- **B) Clearer error message with exact path** ✓
- C) It's faster

**2. Why use `.astype("string")` instead of `.astype(str)`?**
- A) Faster
- **B) Handles NaN properly (nullable string dtype)** ✓
- C) Required by pandas

**3. What does `duplicated(keep=False)` do?**
- A) Marks only the second occurrence
- **B) Marks ALL occurrences of duplicated values** ✓
- C) Removes duplicates

**4. Why does validation fail on empty strings instead of filling them?**
- A) It's easier to code
- **B) Forces human review of data quality issues** ✓
- C) Empty strings are valid data

**5. Why `.copy()` after column selection?**
- A) Makes it faster
- **B) Avoids SettingWithCopyWarning on subsequent modifications** ✓
- C) Required by pandas

---

## Next Steps

With `dataset.py` understood, the next modules will:

1. **`preprocessing.py`** - Apply text normalization (lowercase, whitespace, unicode)
2. **`features.py`** - Fit TF-IDF vectorizer on training data only
3. **`models.py`** - Define Logistic Regression and MLP classes
4. **`train.py`** - Orchestrate training with config hyperparameters

Each module will import from `config` and use the validated DataFrame from `validate_dataset()`.