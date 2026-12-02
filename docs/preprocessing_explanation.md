# ALDRA Preprocessing Module Explanation

Let's go through `preprocessing.py` line by line. I'll explain what each line does, why we need it, and why this specific approach was chosen over alternatives.

---

## Module Overview

This module handles **text preprocessing** for the ALDRA domain classification pipeline. It transforms raw query text into a normalized form suitable for TF-IDF vectorization.

**Key responsibilities:**
1. `preprocess_text()` - Normalize a single text string
2. `preprocess_dataset()` - Apply normalization to the entire dataset's `query` column

**Design philosophy:** All preprocessing decisions come from `config.py`. This module applies them—it doesn't decide them.

---

## 1. Imports

```python
# ALDRA Preprocessing Module
# Placeholder for text preprocessing functions
```

Module docstring describing the purpose.

```python
import re
```

Imports Python's built-in regular expression module.

**Why `re`?**
- Pattern matching for whitespace normalization
- Character class filtering (punctuation removal)
- Fast C-optimized operations

```python
import unicodedata
```

Imports Python's built-in Unicode database module.

**Why `unicodedata`?**
- Unicode normalization (NFKC, NFC, NFD, NFKD)
- Character category queries
- Standard library, no external dependency

```python
import pandas as pd
```

Imports pandas for DataFrame operations.

```python
from config import (
    UNICODE_NORMALIZATION,
    LOWERCASE_TEXT,
    NORMALIZE_WHITESPACE,
    PRESERVE_MATH_AND_PROGRAMMING_SYMBOLS
)
```

Imports preprocessing configuration from `config.py`.

**Why import from config?**
- Single source of truth for all preprocessing decisions
- Enables experimentation without code changes
- Enables testing with different configurations

---

## 2. Preprocess Individual Text Function

```python
# ------------------------------------------------------------
# 1. PREPROCESS INDIVIDUAL TEXT
# ------------------------------------------------------------

def preprocess_text(TEXT: str) -> str:
```

Function signature with type hints:
- Input: `TEXT` (string)
- Output: `str` (normalized string)

```python
    if not isinstance(TEXT, str):
        raise TypeError("Input must be a string.")
```

**Input validation:**
- Checks type explicitly before processing
- Raises `TypeError` with clear message if input isn't a string
- Fails fast with actionable error

**Why not silently convert?**
- `str(123)` would silently convert numbers
- `str(None)` produces `"None"` string
- Explicit error catches bugs early (e.g., passing `None` or `pd.NA`)

---

### Step 1: Unicode Normalization

```python
    # Unicode normalization 
    if UNICODE_NORMALIZATION:
        TEXT = unicodedata.normalize(
            UNICODE_NORMALIZATION,
            TEXT
        )
```

**What is Unicode normalization?**
Unicode allows multiple byte sequences to represent the same visual character.

Examples:
| Character | Form | Code Points |
|-----------|------|-------------|
| é | NFC | U+00E9 (single code point) |
| é | NFD | U+0065 + U+0301 (e + combining acute) |
| ﬁ (ligature) | NFKC | f + i (decomposed) |

**`unicodedata.normalize(form, text)`** converts all characters to a standard form.

**Config value:** `UNICODE_NORMALIZATION = "NFKC"` (from config)

**NFKC (Compatibility Decomposition + Canonical Composition):**
- Decomposes compatibility characters (ligatures, circled numbers, etc.)
- Recomposes canonical equivalents
- Best for text processing/search

| Input | NFKC Output |
|-------|-------------|
| `ﬁ` (U+FB01) | `fi` |
| `①` (U+2460) | `1` |
| `Ｈｅｌｌｏ` (fullwidth) | `Hello` |
| `e\u0301` (e + combining acute) | `é` (U+00E9) |

**Why conditional `if UNICODE_NORMALIZATION:`?**
- Allows disabling via config (`UNICODE_NORMALIZATION = None` or `""`)
- Some datasets may need raw Unicode preserved

---

### Step 2: Lowercase Conversion

```python
    # Convert text to lowercase 
    if LOWERCASE_TEXT:
        TEXT = TEXT.lower()
```

**`str.lower()`** converts all uppercase characters to lowercase.

| Input | Output |
|-------|--------|
| `PYTHON PROGRAMMING` | `python programming` |
| `What Is AI?` | `what is ai?` |
| `x + Y = 10` | `x + y = 10` |

**Why conditional?**
- `LOWERCASE_TEXT = True/False` in config
- Some tasks (e.g., case-sensitive code) may need original case

**Why after Unicode normalization?**
- Normalization can change case (e.g., fullwidth → halfwidth)
- Lowercase after ensures consistent result

---

### Step 3: Symbol Preservation or Removal

```python
    # Preserve or remove punctuation and special symbols
    if not PRESERVE_MATH_AND_PROGRAMMING_SYMBOLS:
        TEXT = re.sub(r"[^\w\s]", "", TEXT)
```

**Logic:** If config says **don't** preserve symbols, remove them.

**Regex breakdown:** `r"[^\w\s]"`

| Part | Meaning |
|------|---------|
| `[...]` | Character class (match any one of these) |
| `^` | Negation (match anything NOT in this class) |
| `\w` | Word character: `[a-zA-Z0-9_]` (Unicode-aware in Python 3) |
| `\s` | Whitespace: space, tab, newline, etc. |
| `[^\w\s]` | Any character that is NOT a word char AND NOT whitespace |

**Effect:** Removes punctuation, symbols, operators, emoji, etc.

| Input | Output (if not preserving) |
|-------|---------------------------|
| `x + y = 10` | `x y 10` |
| `print("Hello!")` | `print Hello` |
| `x**2 + y**2 == z**2` | `x2 y2 z2` |
| `a != b` | `a b` |

**Why conditional on `not PRESERVE_MATH_AND_PROGRAMMING_SYMBOLS`?**
- Config: `PRESERVE_MATH_AND_PROGRAMMING_SYMBOLS = True`
- If `True`: keeps `+`, `-`, `=`, `!`, `*`, `/`, `(`, `)`, `{`, `}`, `[`, `]`, etc.
- If `False`: strips them (legacy behavior for simpler models)

**Why preserve by default?**
- Mathematical queries: `x^2 + y^2`, `∫ f(x) dx`
- Programming queries: `for i in range(10):`, `x == y`
- Scientific notation: `1.5e-10`, `6.022e23`
- Symbols carry domain signal (math/CS vs general)

---

### Step 4: Whitespace Normalization

```python
    # Normalize whitespace
    if NORMALIZE_WHITESPACE:
        TEXT = re.sub(r"\s+", "", TEXT).strip()
```

**BUG ALERT:** This regex has a critical error!

**Current:** `re.sub(r"\s+", "", TEXT)`
- `\s+` matches one or more whitespace characters
- Replaces with `""` (empty string)
- **Result: ALL whitespace removed!**

| Input | Current Output | Expected Output |
|-------|----------------|-----------------|
| `what   is   python` | `whatispython` | `what is python` |
| `explain    neural    networks` | `explainneuralnetworks` | `explain neural networks` |

**Correct regex:** `re.sub(r"\s+", " ", TEXT)`

| Part | Meaning |
|------|---------|
| `\s+` | One or more whitespace characters |
| `" "` | Replace with single space |
| `.strip()` | Remove leading/trailing whitespace |

**Correct behavior:**
| Input | Correct Output |
|-------|----------------|
| `what   is   python` | `what is python` |
| `  explain    neural  ` | `explain neural` |

```python
    return TEXT
```

Returns the fully normalized string.

---

## 3. Preprocess Complete Dataset Function

```python
# ------------------------------------------------------------
# 2. PREPROCESS COMPLETE DATASET
# ------------------------------------------------------------

def preprocess_dataset(DATASET: pd.DataFrame) -> pd.DataFrame:
```

Batch processing function for the entire dataset.

```python
    if "query" not in DATASET.columns:
        raise KeyError("Dataset must contain a 'query' column.")
```

**Input validation:**
- Checks for required `query` column before processing
- Raises `KeyError` (appropriate for missing dict/DataFrame key)
- Fails fast with clear message

```python
    PROCESSED_DATASET = DATASET.copy()
```

**Creates a copy:**
- Avoids modifying original DataFrame
- Prevents `SettingWithCopyWarning`
- Original data preserved for audit/reprocessing

```python
    PROCESSED_DATASET["query"] = (
        PROCESSED_DATASET["query"].map(preprocess_text)
    )
```

**`.map(preprocess_text)`** applies the single-text function to each element in the column.

**Why `.map()` not `.apply()`?**
- `.map()` is optimized for element-wise transformations on Series
- `.apply()` is more general (works on DataFrames too) but slower
- `.map()` clearly signals element-wise transformation

**Alternative: Vectorized string operations**
```python
# Faster for simple operations, but less flexible
PROCESSED_DATASET["query"] = (
    PROCESSED_DATASET["query"]
    .str.lower()
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
)
```

**Why `.map(preprocess_text)`?**
- Single function encapsulates all logic
- Easy to test independently
- Handles complex logic (Unicode, conditional symbol preservation)
- Readable and maintainable

```python
    return PROCESSED_DATASET
```

Returns the DataFrame with normalized `query` column.

---

## Why This Approach Over Alternatives?

### 1. Config-Driven vs. Hardcoded

| Aspect | Config-Driven (Chosen) | Hardcoded |
|--------|------------------------|-----------|
| Experimentation | Change config, re-run | Edit code, re-run |
| Reproducibility | Config = experiment record | Lost in code history |
| Testing | Test with different configs | Requires code changes |

### 2. Pipeline Order: Why This Sequence?

```
1. Unicode normalize → 2. Lowercase → 3. Symbol handling → 4. Whitespace
```

| Step | Before | After | Reason |
|------|--------|-------|--------|
| Unicode | `ﬁ` | `fi` | Decompose first |
| Lowercase | `PYTHON` | `python` | After normalization |
| Symbols | Keep/remove | - | After case normalization |
| Whitespace | `a  b` | `a b` | Last, clean up |

**Why this order?**
- Unicode first: Decomposes characters that might affect later steps
- Lowercase second: After normalization (fullwidth → halfwidth changes case)
- Symbols third: After case (some symbols case-sensitive in rare cases)
- Whitespace last: Cleans up artifacts from previous steps

### 3. Single-Text Function + Map vs. Vectorized Ops

**Chosen:** `preprocess_text()` + `.map()`

| Approach | Pros | Cons |
|----------|------|------|
| `.map(preprocess_text)` | Readable, testable, handles complex logic | Slower (Python loop) |
| `.str.lower().str.replace()` | Fast (vectorized) | Hard to handle conditional logic |

**Why `.map()`?**
- 8,000 records is small (milliseconds difference)
- Readability > micro-optimization
- Single function = single test target

### 4. Error Handling Philosophy

| Error Type | Approach |
|------------|----------|
| Non-string input | `TypeError` immediately |
| Missing column | `KeyError` immediately |
| Unicode errors | Let `unicodedata` raise (rare) |
| Regex errors | Let `re` raise (should not happen) |

**Philosophy:** Fail fast, fail loud. Preprocessing bugs should be visible immediately.

---

## Bugs & Issues Identified

### 1. Critical Bug: Whitespace Removal (Line 43)

```python
TEXT = re.sub(r"\s+", "", TEXT).strip()  # WRONG
```

**Should be:**
```python
TEXT = re.sub(r"\s+", " ", TEXT).strip()  # CORRECT
```

**Impact:** All queries become concatenated strings without spaces, destroying tokenization.

### 2. Symbol Removal Regex Over-Aggressive

```python
re.sub(r"[^\w\s]", "", TEXT)
```

**Removes:** `+`, `-`, `=`, `!`, `?`, `.`, `,`, `:`, `;`, `(`, `)`, `[`, `]`, `{`, `}`, `@`, `#`, `$`, `%`, `^`, `&`, `*`, `/`, `\`, `|`, `<`, `>`, `~`, `` ` ``, `'`, `"`, `_` (wait, `_` is in `\w`)

**But keeps:** `_` (underscore is word char)

**If preserving symbols, this branch is skipped entirely.**

### 3. No Handling of `None`/`NaN` in Single Text

```python
if not isinstance(TEXT, str):
    raise TypeError("Input must be a string.")
```

If dataset has `NaN` in query column, `.map()` passes `NaN` (float) → raises `TypeError`.

**Fix needed in `preprocess_dataset()`:**
```python
PROCESSED_DATASET["query"] = (
    PROCESSED_DATASET["query"]
    .fillna("")  # Handle NaN
    .map(preprocess_text)
)
```

### 4. No Handling of Empty Strings After Preprocessing

If query becomes empty after preprocessing (e.g., only symbols removed), no check.

---

## Why This Approach Over Alternatives?

### Config-Driven vs. Hardcoded

| Approach | Flexibility | Reproducibility |
|----------|-------------|-----------------|
| Config-driven | Change config, re-run | Config = experiment record |
| Hardcoded | Edit code, re-run | Lost in git history |

### Pipeline Order Justification

```
Unicode → Lowercase → Symbols → Whitespace
```

| Step | Input | Output | Why This Order |
|------|-------|--------|----------------|
| Unicode | `ﬁ` | `fi` | Decompose first |
| Lowercase | `PYTHON` | `python` | After normalization |
| Symbols | `x+y` | `x+y` | After case |
| Whitespace | `a  b` | `a b` | Cleanup last |

### Single-Text Function + Map vs. Vectorized

| Approach | Pros | Cons |
|----------|------|------|
| `.map(preprocess_text)` | Readable, testable, complex logic | Slower (Python loop) |
| `.str.lower().str.replace()` | Fast (C-level) | Hard conditional logic |

**Verdict:** 8,000 records = milliseconds difference. Readability wins.

---

## Bugs & Fixes Summary

| Line | Issue | Fix |
|------|-------|-----|
| 43 | `re.sub(r"\s+", "", TEXT)` removes ALL spaces | `re.sub(r"\s+", " ", TEXT)` |
| 54 | No NaN handling before `.map()` | Add `.fillna("")` before `.map()` |
| 38 | Symbol removal too aggressive | Only used when `PRESERVE_...=False` |
| 23 | No NaN handling in single text | Could handle in dataset function |

---

## Test Your Understanding

**1. What does `unicodedata.normalize("NFKC", text)` do?**
- A) Converts to lowercase
- **B) Decomposes compatibility characters and recomposes canonically** ✓
- C) Removes all punctuation

**2. What is the bug in `re.sub(r"\s+", "", TEXT)`?**
- A) Only removes tabs
- **B) Removes ALL whitespace (no spaces between words)** ✓
- C) Only removes newlines

**3. Why is `preprocess_text` applied with `.map()` instead of vectorized `.str` methods?**
- A) Much faster
- **B) Handles conditional logic (Unicode, symbols, config flags) cleanly** ✓
- C) Required by pandas

**4. What happens if `PRESERVE_MATH_AND_PROGRAMMING_SYMBOLS = True`?**
- A) All punctuation removed
- **B) Symbols preserved (regex branch skipped)** ✓
- C) Only math symbols preserved

**4. Why does `preprocess_text` raise `TypeError` for non-string input?**
- A) To be annoying
- **B) Fail fast—catch bugs early (e.g., None/NaN passed)** ✓
- C) Python requires it

---

## Next Steps

With `preprocessing.py` understood (and bugs noted), the next modules:

1. **`features.py`** - Fit TF-IDF on training queries, transform all splits
2. **`models.py`** - Logistic Regression and MLP classes
3. **`train.py`** - Orchestrate training loop with config hyperparameters

Each module will import from `config` and use the preprocessed DataFrame from `preprocess_dataset()`.