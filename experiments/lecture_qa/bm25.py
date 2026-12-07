"""A reproducible BM25 baseline over frozen source passages, using only stdlib.

The scorer uses the standard term-frequency/length normalization and positive
log1p IDF documented by Lucene. It is not a byte-for-byte Lucene implementation:
tokenization is Unicode word extraction plus casefold, query terms are binary,
and no stemming or implicit stopword list is applied. Every choice is recorded
in the index metadata. Questions and reference answers are never indexed.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import os
import re
import sqlite3
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

IMPLEMENTATION = "lecture-qa.bm25-log1p.v1"
TOKENIZER = "unicode-word-casefold.v1"
_WORDS = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_PARTITIONS = {"train", "dev", "test"}


def tokenize(text: str, stopwords: frozenset[str] = frozenset()) -> list[str]:
    return [term for term in _WORDS.findall(text.casefold()) if term not in stopwords]


def _json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _partitions(values: Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, str) or not values or not set(values) <= _PARTITIONS:
        raise ValueError("partitions must be a nonempty sequence drawn from train, dev, test")
    return tuple(sorted(set(values)))


def _parameters(k1: float, b: float) -> None:
    if type(k1) not in (float, int) or not math.isfinite(k1) or k1 < 0:
        raise ValueError("k1 must be finite and nonnegative")
    if type(b) not in (float, int) or not math.isfinite(b) or not 0 <= b <= 1:
        raise ValueError("b must be finite and between zero and one")


def _stopwords(values: Sequence[str]) -> frozenset[str]:
    if isinstance(values, str):
        raise ValueError("stopwords must be a sequence of individual words")
    result = set()
    for value in values:
        if not isinstance(value, str) or len(terms := tokenize(value)) != 1:
            raise ValueError("each stopword must tokenize to exactly one word")
        result.add(terms[0])
    return frozenset(result)


def _document(row: dict[str, Any]) -> dict[str, Any]:
    if any(key in row for key in ("question", "answer", "reference_answer", "messages")):
        raise ValueError("the BM25 corpus must contain source passages, not QA examples")
    for field in ("passage_id", "document_id", "text", "source_partition"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            raise ValueError(f"passage is missing a nonempty {field}")
    if row["source_partition"] not in _PARTITIONS:
        raise ValueError("source_partition must be train, dev or test")
    for field in ("title", "source_url"):
        if not isinstance(row.get(field, ""), str):
            raise ValueError(f"passage {field} must be a string")
    digest = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
    if "text_sha256" in row and row["text_sha256"] != digest:
        raise ValueError("passage text differs from text_sha256")
    return {
        "passage_id": row["passage_id"],
        "document_id": row["document_id"],
        "title": row.get("title", ""),
        "text": row["text"],
        "source_partition": row["source_partition"],
        "source_url": row.get("source_url", ""),
        "text_sha256": digest,
    }


def build_index(
    corpus_path: str | Path,
    index_path: str | Path,
    *,
    partitions: Sequence[str] = ("train",),
    k1: float = 1.2,
    b: float = 0.75,
    stopwords: Sequence[str] = (),
    include_title: bool = True,
) -> dict[str, Any]:
    """Create a new frozen index; refuse to overwrite an existing experiment.

    Partition membership is validated across the whole input, even when only a
    subset is indexed. No article may occur on both sides of a source split.
    The input JSONL SHA-256 and a row-order-independent indexed-corpus hash are
    retained. Publication is an atomic no-replace hard link on one filesystem.
    """
    _parameters(k1, b)
    included, stops = _partitions(partitions), _stopwords(stopwords)
    if type(include_title) is not bool:
        raise ValueError("include_title must be a boolean")
    source, target = Path(corpus_path), Path(index_path)
    if target.exists():
        raise FileExistsError(f"index already exists: {target}; use a new experiment path")
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=target.name + ".building-", dir=target.parent)
    os.close(descriptor)
    temporary = Path(name)
    connection = sqlite3.connect(temporary)
    source_digest = hashlib.sha256()
    try:
        connection.executescript(
            """
            PRAGMA journal_mode=DELETE;
            PRAGMA synchronous=FULL;
            CREATE TABLE articles (document_id TEXT PRIMARY KEY, partition TEXT NOT NULL);
            CREATE TABLE source_ids (passage_id TEXT PRIMARY KEY);
            CREATE TABLE documents (
              id INTEGER PRIMARY KEY, passage_id TEXT UNIQUE NOT NULL,
              document_id TEXT NOT NULL, source_partition TEXT NOT NULL,
              length INTEGER NOT NULL, record_json TEXT NOT NULL
            );
            CREATE INDEX document_partition ON documents(source_partition);
            CREATE TABLE postings (
              term TEXT NOT NULL, document INTEGER NOT NULL, frequency INTEGER NOT NULL,
              PRIMARY KEY (term, document)
            ) WITHOUT ROWID;
            CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """
        )
        source_rows, total_tokens = 0, 0
        initial = source.stat()
        with source.open("rb") as handle:
            for line_number, raw in enumerate(handle, 1):
                source_digest.update(raw)
                if not raw.strip():
                    raise ValueError(f"blank corpus row at line {line_number}")
                row = json.loads(raw)
                if not isinstance(row, dict):
                    raise ValueError(f"corpus row {line_number} must be an object")
                document = _document(row)
                source_rows += 1
                article = connection.execute(
                    "SELECT partition FROM articles WHERE document_id=?", (document["document_id"],)
                ).fetchone()
                if article is not None and article[0] != document["source_partition"]:
                    raise ValueError("one source article appears in multiple partitions")
                connection.execute(
                    "INSERT OR IGNORE INTO articles VALUES (?,?)",
                    (document["document_id"], document["source_partition"]),
                )
                try:
                    connection.execute(
                        "INSERT INTO source_ids VALUES (?)", (document["passage_id"],)
                    )
                except sqlite3.IntegrityError as error:
                    raise ValueError("duplicate passage_id in frozen corpus") from error
                if document["source_partition"] not in included:
                    continue
                indexed_text = (
                    document["title"] + "\n" + document["text"]
                    if include_title
                    else document["text"]
                )
                terms = Counter(tokenize(indexed_text, stops))
                length = sum(terms.values())
                total_tokens += length
                cursor = connection.execute(
                    "INSERT INTO documents(passage_id,document_id,source_partition,length,record_json) "
                    "VALUES (?,?,?,?,?)",
                    (
                        document["passage_id"],
                        document["document_id"],
                        document["source_partition"],
                        length,
                        _json(document),
                    ),
                )
                connection.executemany(
                    "INSERT INTO postings VALUES (?,?,?)",
                    ((term, cursor.lastrowid, count) for term, count in sorted(terms.items())),
                )
        final = source.stat()
        if (initial.st_size, initial.st_mtime_ns) != (final.st_size, final.st_mtime_ns):
            raise ValueError("source corpus changed while building the BM25 index")
        document_count = connection.execute("SELECT count(*) FROM documents").fetchone()[0]
        if not document_count or not total_tokens:
            raise ValueError("selected source partitions contain no indexable passage content")
        corpus_digest = hashlib.sha256()
        for (record,) in connection.execute(
            "SELECT record_json FROM documents ORDER BY passage_id"
        ):
            corpus_digest.update((record + "\n").encode("utf-8"))
        metadata = {
            "implementation": IMPLEMENTATION,
            "tokenizer": TOKENIZER,
            "unicode_version": unicodedata.unidata_version,
            "query_term_frequency": "binary",
            "stemming": False,
            "stopwords": sorted(stops),
            "include_title": include_title,
            "k1": float(k1),
            "b": float(b),
            "partitions": list(included),
            "source_jsonl_sha256": source_digest.hexdigest(),
            "indexed_corpus_sha256": corpus_digest.hexdigest(),
            "source_rows": source_rows,
            "document_count": document_count,
            "total_tokens": total_tokens,
            "average_document_length": total_tokens / document_count,
            "indexed_fields": ["title", "text"] if include_title else ["text"],
        }
        connection.execute("INSERT INTO metadata VALUES ('manifest',?)", (_json(metadata),))
        connection.commit()
        connection.close()
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.link(temporary, target)
        directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return metadata
    finally:
        connection.close()
        temporary.unlink(missing_ok=True)


class BM25Index:
    def __init__(self, path: str | Path) -> None:
        self.connection = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
        try:
            row = self.connection.execute(
                "SELECT value FROM metadata WHERE key='manifest'"
            ).fetchone()
            if row is None:
                raise ValueError("BM25 index has no completion metadata")
            self.metadata = json.loads(row[0])
            if (
                self.metadata["implementation"] != IMPLEMENTATION
                or self.metadata["tokenizer"] != TOKENIZER
                or self.metadata["unicode_version"] != unicodedata.unidata_version
            ):
                raise ValueError("BM25 index implementation/tokenizer differs from this runtime")
            self.stopwords = _stopwords(self.metadata["stopwords"])
            _parameters(self.metadata["k1"], self.metadata["b"])
            self.partitions = _partitions(self.metadata["partitions"])
        except BaseException:
            self.connection.close()
            raise

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> BM25Index:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def available_sources(
        self, passage_ids: Sequence[str], *, allowed_partitions: Sequence[str] | None = None
    ) -> set[str]:
        """Post-hoc known-support availability; never used to choose retrieval results."""
        included = (
            self.partitions if allowed_partitions is None else _partitions(allowed_partitions)
        )
        if not set(included) <= set(self.partitions):
            raise ValueError("requested partition was not included in this frozen index")
        result = set()
        for passage_id in passage_ids:
            found = self.connection.execute(
                "SELECT source_partition FROM documents WHERE passage_id=?", (passage_id,)
            ).fetchone()
            if found is not None and found[0] in included:
                result.add(passage_id)
        return result

    def search(
        self, query: str, top_k: int = 8, *, allowed_partitions: Sequence[str] | None = None
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or type(top_k) is not int or top_k < 1:
            raise ValueError("query must be text and top_k must be a positive integer")
        included = (
            self.partitions if allowed_partitions is None else _partitions(allowed_partitions)
        )
        if not set(included) <= set(self.partitions):
            raise ValueError("requested partition was not included in this frozen index")
        placeholders = ",".join("?" for _ in included)
        count, total_length = self.connection.execute(
            f"SELECT count(*),coalesce(sum(length),0) FROM documents "
            f"WHERE source_partition IN ({placeholders})",
            included,
        ).fetchone()
        if not count or not total_length:
            return []
        average = total_length / count
        scores: dict[int, float] = {}
        identities: dict[int, str] = {}
        k1, b = self.metadata["k1"], self.metadata["b"]
        # Stable term order also fixes floating-point summation order. A repeated
        # question word does not silently increase its relevance weight.
        for term in sorted(set(tokenize(query, self.stopwords))):
            rows = self.connection.execute(
                "SELECT d.id,d.passage_id,d.length,p.frequency FROM postings p "
                "JOIN documents d ON d.id=p.document WHERE p.term=? "
                f"AND d.source_partition IN ({placeholders}) ORDER BY d.id",
                (term, *included),
            ).fetchall()
            frequency = len(rows)
            if not frequency:
                continue
            idf = math.log1p((count - frequency + 0.5) / (frequency + 0.5))
            for identifier, passage_id, length, tf in rows:
                score = idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * length / average))
                scores[identifier] = scores.get(identifier, 0.0) + score
                identities[identifier] = passage_id
        best = heapq.nsmallest(top_k, scores, key=lambda item: (-scores[item], identities[item]))
        result = []
        for identifier in best:
            row = self.connection.execute(
                "SELECT record_json FROM documents WHERE id=?", (identifier,)
            ).fetchone()
            result.append({**json.loads(row[0]), "score": scores[identifier]})
        return result


def build_context(
    hits: Iterable[dict[str, Any]], *, max_context_chars: int, max_passages_per_document: int = 2
) -> dict[str, Any]:
    """Build cited excerpts under an explicit character cap, not a token claim.

    The generation runner must enforce the model's actual token budget as well.
    The returned sources identify only passages actually placed in the context.
    """
    if type(max_context_chars) is not int or max_context_chars < 0:
        raise ValueError("max_context_chars must be a nonnegative integer")
    if type(max_passages_per_document) is not int or max_passages_per_document < 1:
        raise ValueError("max_passages_per_document must be a positive integer")
    parts: list[str] = []
    sources: list[dict[str, Any]] = []
    used = 0
    documents: Counter[str] = Counter()
    seen: set[str] = set()
    for hit in hits:
        if hit["passage_id"] in seen or documents[hit["document_id"]] >= max_passages_per_document:
            continue
        citation = f"S{len(sources) + 1}"
        header = f"[{citation}] {hit['title']}\n"
        prefix = ("\n\n" if parts else "") + header
        available = max_context_chars - used - len(prefix)
        if available <= 0:
            continue
        excerpt = hit["text"][:available]
        if not excerpt:
            continue
        part = prefix + excerpt
        parts.append(part)
        used += len(part)
        seen.add(hit["passage_id"])
        documents[hit["document_id"]] += 1
        sources.append(
            {
                "citation": citation,
                "passage_id": hit["passage_id"],
                "document_id": hit["document_id"],
                "source_url": hit.get("source_url", ""),
                "score": hit["score"],
                "text": excerpt,
                "truncated": len(excerpt) != len(hit["text"]),
            }
        )
        if used == max_context_chars:
            break
    return {
        "text": "".join(parts),
        "sources": sources,
        "characters": used,
        "budget_unit": "characters",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="operation", required=True)
    build = operations.add_parser("build")
    build.add_argument("--corpus", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--partitions", nargs="+", default=["train"])
    build.add_argument("--k1", type=float, default=1.2)
    build.add_argument("--b", type=float, default=0.75)
    build.add_argument("--stopwords-file", type=Path, help="JSON array of explicit stopwords")
    build.add_argument("--no-title", action="store_true")
    search = operations.add_parser("search")
    search.add_argument("--index", type=Path, required=True)
    search.add_argument("--query", required=True)
    search.add_argument("--top-k", type=int, default=8)
    search.add_argument("--allowed-partitions", nargs="+")
    search.add_argument("--max-context-chars", type=int, default=12000)
    search.add_argument("--max-passages-per-document", type=int, default=2)
    arguments = parser.parse_args(argv)
    if arguments.operation == "build":
        stops = json.loads(arguments.stopwords_file.read_text()) if arguments.stopwords_file else []
        result = build_index(
            arguments.corpus,
            arguments.output,
            partitions=arguments.partitions,
            k1=arguments.k1,
            b=arguments.b,
            stopwords=stops,
            include_title=not arguments.no_title,
        )
    else:
        with BM25Index(arguments.index) as index:
            hits = index.search(
                arguments.query, arguments.top_k, allowed_partitions=arguments.allowed_partitions
            )
            result = {
                "hits": hits,
                "index": index.metadata,
                "context": build_context(
                    hits,
                    max_context_chars=arguments.max_context_chars,
                    max_passages_per_document=arguments.max_passages_per_document,
                ),
            }
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
