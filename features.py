# ============================================================
# ALDRA TF-IDF feature engineering
# ============================================================

from collections.abc import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer

from config import (
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
    TFIDF_STRIP_ACCENTS,
    TFIDF_SUBLINEAR_TF,
    TFIDF_LOWERCASE,
    TFIDF_TOKEN_PATTERN,
)


def validate_texts(texts: Iterable[str]) -> list[str]:
    """Validate a collection of non-empty strings and return a list."""

    if texts is None or isinstance(texts, (str, bytes)):
        raise TypeError("texts must be a collection of strings.")

    try:
        text_list = list(texts)
    except TypeError as error:
        raise TypeError(
            "texts must be an iterable collection of strings."
        ) from error

    if not text_list:
        raise ValueError("texts collection is empty.")

    if not all(isinstance(text, str) for text in text_list):
        raise TypeError("Every item in texts must be a string.")

    if any(not text.strip() for text in text_list):
        raise ValueError("Empty text detected in texts.")

    return text_list


def create_vectorizer() -> TfidfVectorizer:
    """Create the configured TF-IDF vectorizer."""

    return TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        strip_accents=TFIDF_STRIP_ACCENTS,
        sublinear_tf=TFIDF_SUBLINEAR_TF,
        lowercase=TFIDF_LOWERCASE,
        token_pattern=TFIDF_TOKEN_PATTERN,
    )


def fit_tfidf(train_texts):
    """Fit TF-IDF on training text only and transform that text."""

    train_texts = validate_texts(train_texts)
    vectorizer = create_vectorizer()
    train_features = vectorizer.fit_transform(train_texts)

    return vectorizer, train_features


def transform_tfidf(vectorizer, texts):
    """Transform validation, test, or new text without refitting."""

    if not isinstance(vectorizer, TfidfVectorizer):
        raise TypeError("vectorizer must be a fitted TfidfVectorizer.")

    texts = validate_texts(texts)

    try:
        features = vectorizer.transform(texts)
    except Exception as error:
        raise RuntimeError(
            "TF-IDF transformation failed. Check that the vectorizer "
            "has been fitted on training data."
        ) from error

    return features
