"""Retrieval over contract descriptions (the "R" in RAG).

TF-IDF over "description | vendor | department", word 1-2 grams. It runs on
CPU, needs no API key, and gives the same answer every time, which keeps the
retrieval eval deterministic in CI.

The index is built once by build_db.py and saved next to the database
(<db>.index.joblib), so the web app starts in seconds.

GUESS: TF-IDF is a deliberate first version. Swapping in dense embeddings is
a one-class change (same `search()` signature) and the eval set tells you
whether it helped. Character n-grams were tried for typo tolerance but needed
~6 GB of RAM at 1.27M rows; the vendor and department tools match fuzzily instead.
"""
from __future__ import annotations

import threading
from pathlib import Path

import duckdb
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class ContractIndex:
    def __init__(self, con: duckdb.DuckDBPyConnection):
        docs = con.execute("""
            SELECT reference_number,
                   coalesce(description_en, '') AS description_en,
                   vendor_name_clean,
                   department_name_en
            FROM stg_contracts
            ORDER BY row_id
        """).df()
        self.n_rows = len(docs)
        text = (docs["description_en"] + " | " + docs["vendor_name_clean"].str.title()
                + " | " + docs["department_name_en"]).str.lower()
        min_df = 2 if len(docs) > 50_000 else 1
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, sublinear_tf=True,
                                          stop_words="english", dtype=np.float32)
        self.matrix = self.vectorizer.fit_transform(text).tocsr()

    def search(self, query: str, k: int = 10, candidates: np.ndarray | None = None) -> list[tuple[int, float]]:
        """Top-k (row_id, score) for `query`. With `candidates` (row_ids from
        stg_contracts), rank only those rows (filters are applied before ranking, not after, so a filter never
        hides a match that ranked below unrelated rows)."""
        qv = self.vectorizer.transform([query.lower()])
        if candidates is None:
            rows = np.arange(self.n_rows)
            scores = (self.matrix @ qv.T).toarray().ravel()
        else:
            rows = np.asarray(candidates, dtype=np.int64)
            if len(rows) == 0:
                return []
            scores = (self.matrix[rows] @ qv.T).toarray().ravel()
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(rows[i]), float(scores[i])) for i in top if scores[i] > 0]


def index_path(db_path: str | Path) -> Path:
    return Path(str(db_path) + ".index.joblib")


def build_index(con: duckdb.DuckDBPyConnection, db_path: str | Path) -> Path:
    path = index_path(db_path)
    joblib.dump(ContractIndex(con), path, compress=3)
    return path


_lock = threading.Lock()
_cache: dict[str, ContractIndex] = {}


def get_index(con: duckdb.DuckDBPyConnection, db_path: str) -> ContractIndex:
    """Load the saved index for this database, or build it in memory if missing."""
    with _lock:
        if db_path not in _cache:
            p = index_path(db_path)
            _cache[db_path] = joblib.load(p) if p.exists() else ContractIndex(con)
        return _cache[db_path]
