"""Shared constants and helpers."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
NCES_DIR = RAW_DIR / "nces"
IPEDS_DIR = RAW_DIR / "ipeds"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
CORPUS_DIR = DATA_DIR / "corpus"
VECTOR_DB_DIR = DATA_DIR / "vector_db"
OUTPUT_DIR = DATA_DIR / "output"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"


def set_seeds(seed: int = RANDOM_SEED) -> None:
    """Seed every RNG that touches the project."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def expected_enrollment(yield_probability) -> int:
    """Expected class size: the sum of each admit's chance of enrolling (0-100 scale).

    Counting only students above a cutoff ignores everyone below it who still enrolls.
    """
    return round(float(yield_probability.sum()) / 100)


def answered_questions(rag_eval):
    """Per answerable test question: True if the chatbot gave an answer.

    Refusals and generation errors (e.g. rate limits) are not answers.
    """
    answerable = rag_eval[rag_eval["in_corpus"]]
    failed = answerable["answer"].str.startswith(("[Generation unavailable", "[ERROR"))
    return ~(answerable["auto_refused"] | failed)
