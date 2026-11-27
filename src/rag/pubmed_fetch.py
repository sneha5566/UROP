"""Download PubMed abstracts for our three diseases (NCBI E-utilities).

For each disease in config.yaml `pubmed.queries`:
    esearch  -> up to 1000 PMIDs, sorted by relevance
    efetch   -> article XML in batches of 200
    parse    -> {pmid, title, abstract, year, journal, pub_types, disease}
    save     -> data/raw/pubmed/<disease>.jsonl  (+ <disease>.meta.json with the
                exact query, hit count and fetch date, for reproducibility)

If <disease>.jsonl already exists and its meta.json records the same query, it
is NOT downloaded again; the saved file acts as the cache for these API calls.
If the query in config.yaml has changed, the disease is re-fetched.

Run:  python -m src.rag.pubmed_fetch
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import date
from pathlib import Path
from typing import Any, Iterable

from Bio import Entrez
from dotenv import load_dotenv

from src.kg.loader import _abs, load_config


class _RateLimiter:
    """Wait so that calls are at least 1/rate seconds apart.

    Biopython also throttles internally; this makes the limit explicit and
    configurable rather than relying on library internals.
    """

    def __init__(self, per_second: float):
        self.gap = 1.0 / per_second
        self.last = 0.0

    def wait(self) -> None:
        delay = self.last + self.gap - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self.last = time.monotonic()


def _text(x: Any) -> str:
    """Flatten an Entrez XML value (str, StringElement or list) to plain text."""
    if isinstance(x, (list, tuple)):
        return " ".join(_text(i) for i in x)
    return re.sub(r"\s+", " ", str(x)).strip()


def parse_article(article: dict, disease: str) -> dict | None:
    """Turn one PubmedArticle (from Entrez.read) into our record format.

    Structured abstracts ("BACKGROUND: ... METHODS: ...") keep their section
    labels. Returns None if the article has no abstract text.
    """
    cit = article["MedlineCitation"]
    art = cit["Article"]
    parts = []
    for sec in art.get("Abstract", {}).get("AbstractText", []):
        label = getattr(sec, "attributes", {}).get("Label")
        txt = _text(sec)
        if txt:
            parts.append(f"{label}: {txt}" if label else txt)
    abstract = " ".join(parts)
    if not abstract:
        return None

    journal = art.get("Journal", {})
    pubdate = journal.get("JournalIssue", {}).get("PubDate", {})
    # Year is usually PubDate/Year; some records only have MedlineDate
    # like "2016 Jan-Feb", so take the first 4-digit number.
    m = re.search(r"\d{4}", str(pubdate.get("Year") or pubdate.get("MedlineDate") or ""))
    return {
        "pmid": str(cit["PMID"]),
        "title": _text(art.get("ArticleTitle", "")),
        "abstract": abstract,
        "year": int(m.group()) if m else None,
        "journal": _text(journal.get("Title", "")),
        # e.g. ["Journal Article", "Review"]; used to check the type filter.
        "pub_types": [_text(t) for t in art.get("PublicationTypeList", [])],
        "disease": disease,
    }


def _batches(items: list, n: int) -> Iterable[list]:
    for i in range(0, len(items), n):
        yield items[i:i + n]


_limiter: _RateLimiter | None = None


def setup_entrez(cfg: dict) -> _RateLimiter:
    """Set Entrez.email / api_key from .env and return the shared rate limiter."""
    global _limiter
    pc = cfg["pubmed"]
    load_dotenv(_abs(".env"))
    email = os.environ.get(pc["entrez_email_env"])
    if not email:
        raise RuntimeError(f"Set {pc['entrez_email_env']} in .env (NCBI requires an email).")
    Entrez.email = email
    Entrez.api_key = os.environ.get(pc["api_key_env"]) or None
    if _limiter is None:
        _limiter = _RateLimiter(pc["requests_per_second"])
    return _limiter


def search_and_fetch(term: str, retmax: int, disease: str,
                     cfg: dict) -> tuple[int, list[str], list[dict]]:
    """esearch `term` (relevance order) then efetch the records.

    Input:  full PubMed query, max PMIDs, disease tag stored on each record.
    Output: (total hit count, PMIDs in relevance order, parsed records in the
            same order; papers without an abstract are dropped).
    """
    pc = cfg["pubmed"]
    limiter = setup_entrez(cfg)
    limiter.wait()
    with Entrez.esearch(db="pubmed", term=term, retmax=retmax, sort=pc["sort"]) as h:
        res = Entrez.read(h)
    pmids = list(res["IdList"])
    records = []
    for batch in _batches(pmids, pc["efetch_batch_size"]):
        limiter.wait()
        with Entrez.efetch(db="pubmed", id=",".join(batch), rettype="xml") as h:
            data = Entrez.read(h)
        for art in data.get("PubmedArticle", []):
            rec = parse_article(art, disease)
            if rec:
                records.append(rec)
    # Keep esearch's relevance order (efetch does not promise to keep it).
    rank = {p: i for i, p in enumerate(pmids)}
    records.sort(key=lambda r: rank.get(r["pmid"], len(rank)))
    return int(res["Count"]), pmids, records


def build_term(disease: str, cfg: dict) -> str:
    """Full PubMed query for one disease: MeSH query AND filters."""
    pc = cfg["pubmed"]
    return f"{pc['queries'][disease]} AND {pc['filters']}"


def fetch_disease(disease: str, cfg: dict | None = None) -> Path:
    """Fetch and save abstracts for one disease; skip if already fetched with this query.

    Input:  disease key from config.yaml pubmed.queries.
    Output: path to data/raw/pubmed/<disease>.jsonl.
    """
    cfg = cfg or load_config()
    pc = cfg["pubmed"]
    out = _abs(pc["raw_dir"]) / f"{disease}.jsonl"
    term = build_term(disease, cfg)
    meta_path = out.with_suffix(".meta.json")
    if out.exists() and meta_path.exists() and json.loads(meta_path.read_text())["query"] == term:
        print(f"[skip] {out} exists (same query)")
        return out

    count, pmids, records = search_and_fetch(term, pc["max_results_per_query"], disease, cfg)
    print(f"[{disease}] {count} hits, fetched {len(pmids)} PMIDs")

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".jsonl.tmp")      # write then rename: no half files
    with open(tmp, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(out)
    meta = {"query": term, "sort": pc["sort"], "total_hits": count,
            "pmids_requested": len(pmids), "records_saved": len(records),
            "fetched_on": date.today().isoformat()}
    meta_path.write_text(json.dumps(meta, indent=2))
    return out


def load_records(cfg: dict | None = None) -> list[dict]:
    """Read all saved <disease>.jsonl files into one list of records."""
    cfg = cfg or load_config()
    recs = []
    for disease in cfg["pubmed"]["queries"]:
        path = _abs(cfg["pubmed"]["raw_dir"]) / f"{disease}.jsonl"
        with open(path) as f:
            recs.extend(json.loads(line) for line in f)
    return recs


if __name__ == "__main__":
    cfg = load_config()
    for d in cfg["pubmed"]["queries"]:
        t0 = time.perf_counter()
        p = fetch_disease(d, cfg)
        n = sum(1 for _ in open(p))
        print(f"[{d}] {n} abstracts, {p.stat().st_size / 1e6:.1f} MB, "
              f"{time.perf_counter() - t0:.1f}s")
