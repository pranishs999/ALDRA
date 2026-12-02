# ALDRA Feature Engineering Module
# Placeholder for TF-IDF and feature extraction


from sklearn.feature_extraction.text import TfidfVectorizer

from config import (
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
    TFIDF_STRIP_ACCENTS,
    TFIDF_SUBLINEAR_TF,
    TFIDF_LOWERCASE,
    TFIDF_TOKEN_PATTERN
) 


# ------------------------------------------------------------
# 1. VALIDATE TEXT INPUT
# ------------------------------------------------------------

def validate_texts(TEXTS):

    if TEXTS is None or isinstance(TEXTS, str):
        raise TypeError(
            "TEXTS must be a collection is strings."
        )
    
    if len(TEXTS) == 0:
        raise ValueError("TEXTS collection is empty.")
    
    if not all(isinstance(TEXTS, str) for TEXT in TEXTS):
        raise TypeError("All inputs must be strings.")
    
    if any(not TEXTS.strip() for TEXT in TEXTS):
        raise ValueError("Empty text detected.")


# ------------------------------------------------------------
# 2. CREATE TF-IDF VECTORIZER
# ------------------------------------------------------------

def create_vectorizer():

    VECTORIZER=TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        strip_accents=TFIDF_STRIP_ACCENTS,
        sublinear_tf=TFIDF_SUBLINEAR_TF,
        lowercase=TFIDF_LOWERCASE,
        token_pattern=TFIDF_TOKEN_PATTERN
    )

    return VECTORIZER


# ------------------------------------------------------------
# 3. FIT TF-IDF ON TRAINING DATA
# ------------------------------------------------------------

def fit_tfidf(TRAIN_TEXTS):
    
    validate_texts(TRAIN_TEXTS)
    
    VECTORIZER=create_vectorizer()

    TRAIN_FREATURES= VECTORIZER.fit_transform(TRAIN_TEXTS)

    return VECTORIZER, TRAIN_FREATURES


# ------------------------------------------------------------
# 4. TRANSFORM VALIDATION, TEST OR NEW DATA
# ------------------------------------------------------------

def transform_tfidf(VECTORIZER, TEXTS):

    if not isinstance(VECTORIZER, TEXTS):
        raise TypeError("Invalid TF-IDF vectorizer.")

    validate_texts(TEXTS)
    
    FEATURES=VECTORIZER.transform(TEXTS)

    return FEATURES