"""Checks behind the numbers shown in the README and dashboard."""
import pickle
import re
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import forecasting as fc
from src.utils import OUTPUT_DIR, VECTOR_DB_DIR, answered_questions, expected_enrollment


def test_enrollment_uses_actual_counts():
    df = fc.load_total_enrollment().set_index("year")["enrollment"]
    assert df[2022] == 18_583_497  # the old table held a projection of 20,031,000
    assert df.index.max() == 2023


def test_forecast_beats_repeating_the_last_value():
    df = fc.load_total_enrollment()
    s = df.set_index("year")["enrollment"]
    actual, train = s.loc[2018:2023].values, s.loc[:2017].values
    assert fc._mape(actual, fc.damped_trend(train, 6)) < fc._mape(actual, fc.repeat_last(train, 6))
    scores = [
        fc._backtest_mape(fc.backtest(df, "enrollment", method))
        for method in (fc.damped_trend, fc.repeat_last)
    ]
    assert scores[0] < scores[1]


def test_damped_trend_fades():
    steps = np.diff(fc.damped_trend([100, 110, 120, 130], 5), prepend=130)
    assert np.allclose(steps, [8, 6.4, 5.12, 4.096, 3.2768])


def test_expected_class_size_is_close_to_actual():
    df = pd.read_csv(OUTPUT_DIR / "yield_predictions.csv")
    assert abs(expected_enrollment(df["yield_probability"]) / df["admit_to_enroll"].sum() - 1) < 0.05


def test_answer_rate_excludes_refusals_and_errors():
    answered = answered_questions(pd.read_csv(OUTPUT_DIR / "rag_eval_raw.csv"))
    assert (answered.sum(), len(answered)) == (21, 25)


def _without_source_line(text):
    return re.sub(r"\A# Source: .*\n+", "", text)


def test_chatbot_index_has_no_repeats():
    meta = pickle.loads((VECTOR_DB_DIR / "faiss_meta.pkl").read_bytes())
    texts = [_without_source_line(t) for t in meta["texts"]]
    assert len(set(texts)) == len(texts) == faiss.read_index(str(VECTOR_DB_DIR / "faiss.index")).ntotal


def test_ingest_drops_repeats_and_removed_pages(tmp_path, monkeypatch):
    from src.rag import ingest

    monkeypatch.setattr(ingest, "embed_texts", lambda texts: [[1.0] * ingest.EMBEDDING_DIM for _ in texts])
    corpus, store = tmp_path / "corpus", tmp_path / "store"
    corpus.mkdir()
    for name, body in {"http%3A%2F%2Fx.edu": "a", "https%3A%2F%2Fx.edu": "a", "https%3A%2F%2Fy.edu": "b"}.items():
        (corpus / f"{name}.md").write_text(f"# Source: {name}\n\n{body * 250}", encoding="utf-8")

    def sources():
        return sorted(pickle.loads((store / "faiss_meta.pkl").read_bytes())["sources"])

    assert ingest.ingest_corpus(corpus, store) == 2
    assert sources() == ["https://x.edu", "https://y.edu"]
    (corpus / "https%3A%2F%2Fy.edu.md").unlink()
    assert ingest.ingest_corpus(corpus, store) == 1
    assert sources() == ["https://x.edu"]
    assert ingest.ingest_corpus(tmp_path / "missing", store) == 1  # never empties the store
