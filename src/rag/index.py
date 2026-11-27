"""Embed PubMed abstracts and search them by meaning.

    records (pubmed_fetch) --make_chunks--> chunks (title + abstract text)
                           --embed--------> one 384-number vector per chunk
                           --save---------> data/processed/pubmed_index/
                                              embeddings.npy, chunks.parquet, meta.json
    search(question) -> embed question -> cosine similarity -> top k chunks

Vectors are L2-normalised, so cosine similarity is just a dot product.

Run:  python -m src.rag.index      (builds the index from data/raw/pubmed/)
"""

from __future__ import annotations

import json
import re
import time
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from src.kg.loader import _abs, load_config

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_index_cache: dict[str, tuple[np.ndarray, pd.DataFrame]] = {}
_model_cache: dict[str, Any] = {}


def merge_records(records: list[dict]) -> list[dict]:
    """Merge records with the same PMID (one paper can match two diseases).

    Output: one record per PMID with a `diseases` list instead of `disease`.
    """
    by_pmid: dict[str, dict] = {}
    for r in records:
        if r["pmid"] in by_pmid:
            if r["disease"] not in by_pmid[r["pmid"]]["diseases"]:
                by_pmid[r["pmid"]]["diseases"].append(r["disease"])
        else:
            m = {k: v for k, v in r.items() if k != "disease"}
            m["diseases"] = [r["disease"]]
            by_pmid[r["pmid"]] = m
    return list(by_pmid.values())


def chunk_text(title: str, abstract: str, max_words: int = 350) -> list[str]:
    """Return 'title. abstract' as one chunk, or several if it is too long.

    Long texts are split on sentence boundaries into pieces of at most
    `max_words` words (title included), and every piece starts with the title
    so it still makes sense on its own. A single sentence longer than the limit
    becomes its own (oversized) piece rather than being cut mid-sentence.
    """
    full = f"{title} {abstract}".strip()
    if len(full.split()) <= max_words:
        return [full]
    budget = max(max_words - len(title.split()), 1)
    pieces, cur, cur_n = [], [], 0
    for sent in _SENT_SPLIT.split(abstract):
        n = len(sent.split())
        if cur and cur_n + n > budget:
            pieces.append(cur)
            cur, cur_n = [], 0
        cur.append(sent)
        cur_n += n
    if cur:
        pieces.append(cur)
    return [f"{title} {' '.join(p)}" for p in pieces]


def make_chunks(records: list[dict], max_words: int = 350) -> pd.DataFrame:
    """One row per chunk: chunk_id, pmid, part, title, text, year, journal, diseases."""
    rows = []
    for r in merge_records(records):
        for part, text in enumerate(chunk_text(r["title"], r["abstract"], max_words)):
            rows.append({"chunk_id": f"{r['pmid']}_{part}", "pmid": r["pmid"],
                         "part": part, "title": r["title"], "text": text,
                         "year": r.get("year"), "journal": r.get("journal"),
                         "diseases": r["diseases"]})
    return pd.DataFrame(rows)


def get_model(name: str):
    """Load a sentence-transformers model once per process (CPU)."""
    if name not in _model_cache:
        from sentence_transformers import SentenceTransformer  # slow import
        _model_cache[name] = SentenceTransformer(name, device="cpu")
    return _model_cache[name]


def embed(model, texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Encode texts to L2-normalised float32 vectors, shape (n, dim)."""
    v = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                     show_progress_bar=len(texts) > batch_size, convert_to_numpy=True)
    return np.asarray(v, dtype=np.float32)


def build_index(cfg: dict | None = None, records: list[dict] | None = None) -> dict:
    """Chunk, embed and save all abstracts. Returns a small summary dict."""
    from src.rag.pubmed_fetch import load_records

    cfg = cfg or load_config()
    dc = cfg["retrieval"]["docs"]
    records = records if records is not None else load_records(cfg)
    chunks = make_chunks(records, dc["max_chunk_words"])
    vecs = embed(get_model(dc["embedding_model"]), chunks["text"].tolist(),
                 dc["embed_batch_size"])

    out = _abs(dc["index_dir"])
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", vecs)
    chunks.to_parquet(out / "chunks.parquet", index=False)
    meta = {"model": dc["embedding_model"], "built_on": date.today().isoformat(),
            "records": len(records), "unique_pmids": int(chunks["pmid"].nunique()),
            "chunks": len(chunks), "dim": int(vecs.shape[1]),
            "max_chunk_words": dc["max_chunk_words"]}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    _index_cache.pop(str(out), None)
    return meta


def load_index(cfg: dict | None = None) -> tuple[np.ndarray, pd.DataFrame]:
    """Load (once per process) the saved vectors and chunk table."""
    cfg = cfg or load_config()
    d = _abs(cfg["retrieval"]["docs"]["index_dir"])
    if str(d) not in _index_cache:
        _index_cache[str(d)] = (np.load(d / "embeddings.npy"),
                                pd.read_parquet(d / "chunks.parquet"))
    return _index_cache[str(d)]


def search(
    question: str,
    k: int = 5,
    disease: str | None = None,
    cfg: dict | None = None,
    index: tuple[np.ndarray, pd.DataFrame] | None = None,
    model=None,
) -> list[dict]:
    """Return the k chunks most similar in meaning to the question.

    Input:  question text; k; optional disease key (e.g. "hypertension") to
            search only abstracts fetched for that disease. `index` and `model`
            can be passed in (tests); by default the saved index and the
            configured embedding model are used.
    Output: list of dicts sorted by score (high to low):
            pmid, title, abstract (the chunk text), score, chunk_id, year,
            journal, diseases. Score = cosine similarity (about 0.3-0.9).
    """
    cfg = cfg or load_config()
    dc = cfg["retrieval"]["docs"]
    vecs, chunks = index if index is not None else load_index(cfg)
    model = model or get_model(dc["embedding_model"])
    # bge models were trained with an instruction prefix on queries only.
    q = embed(model, [dc.get("query_instruction", "") + question])[0]

    scores = vecs @ q
    if disease is not None:
        mask = chunks["diseases"].apply(lambda ds: disease in list(ds)).to_numpy()
        if not mask.any():
            raise KeyError(f"No abstracts indexed for disease {disease!r}")
        scores = np.where(mask, scores, -np.inf)
    k = min(k, int(np.isfinite(scores).sum()))
    top = np.argsort(-scores, kind="stable")[:k]

    results = []
    for i in top:
        row = chunks.iloc[int(i)]
        results.append({"pmid": row["pmid"], "title": row["title"],
                        "abstract": row["text"], "score": float(scores[i]),
                        "chunk_id": row["chunk_id"], "year": row["year"],
                        "journal": row["journal"], "diseases": list(row["diseases"])})
    return results


if __name__ == "__main__":
    t0 = time.perf_counter()
    print(build_index())
    print(f"index built in {time.perf_counter() - t0:.1f}s")
