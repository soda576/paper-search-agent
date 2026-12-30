import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from urllib.parse import urlparse

import httpx
import numpy as np

from paper_search.literature.candidate_pool import normalize_arxiv_id, normalize_doi, normalize_title
from paper_search.literature.providers.local_bm25 import CorpusPaper, LocalBm25Source
from paper_search.literature.sources import LiteratureQuery, LiteratureSourceError, SourcePaper
from paper_search.orchestration.budget import ApiCallLedger

_EMBEDDING_MODEL = "qwen3-embedding:0.6b"
_STOP = frozenset(
    "a an and as at by for from in into is it of on or the that this to using with find paper papers".split()
)


def build_index(corpus_path: Path, output: Path, vectors_path: Path | None = None) -> int:
    if output.exists():
        raise FileExistsError(output)
    papers = LocalBm25Source._load(corpus_path)
    vectors = np.load(vectors_path, allow_pickle=False) if vectors_path else None
    if vectors is not None and (
        vectors.ndim != 2 or vectors.shape[0] != len(papers) or not np.isfinite(vectors).all()
    ):
        raise ValueError("Corpus vectors must match the corpus rows")
    with closing(sqlite3.connect(output)) as connection, connection:
        connection.executescript(
            """
            CREATE TABLE papers (
                id INTEGER PRIMARY KEY, title_key TEXT, doi TEXT, arxiv TEXT,
                year INTEGER, citations INTEGER, payload TEXT
            );
            CREATE INDEX exact_title ON papers(title_key);
            CREATE INDEX exact_doi ON papers(doi);
            CREATE INDEX exact_arxiv ON papers(arxiv);
            CREATE VIRTUAL TABLE paper_text USING fts5(title, abstract, tokenize='porter unicode61');
            CREATE TABLE embeddings (model TEXT, dimensions INTEGER, values_blob BLOB);
            """
        )
        for index, paper in enumerate(papers, 1):
            doi = normalize_doi(paper.doi)
            arxiv = normalize_arxiv_id(paper.arxiv_id)
            if not arxiv and doi and doi.startswith("10.48550/arxiv."):
                arxiv = normalize_arxiv_id(doi.removeprefix("10.48550/arxiv."))
            connection.execute(
                "INSERT INTO papers VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    index,
                    normalize_title(paper.title),
                    doi,
                    arxiv,
                    paper.year,
                    paper.citation_count or 0,
                    paper.model_dump_json(),
                ),
            )
            connection.execute("INSERT INTO paper_text VALUES (?, ?)", (paper.title, paper.abstract or ""))
        if vectors is not None:
            connection.execute(
                "INSERT INTO embeddings VALUES (?, ?, ?)",
                (_EMBEDDING_MODEL, vectors.shape[1], vectors.astype("<f4", copy=False).tobytes()),
            )
    return len(papers)


class LocalIndexSource:
    name = "local_index"

    def __init__(self, path: Path, *, embedding_base_url: str | None = None) -> None:
        self.uri = f"{path.resolve().as_uri()}?mode=ro"
        self.embedding_url = None
        self.vectors = None
        if embedding_base_url and urlparse(embedding_base_url).hostname in {"127.0.0.1", "::1", "localhost"}:
            self.embedding_url = f"{embedding_base_url.rstrip('/')}/embeddings"
        with closing(sqlite3.connect(self.uri, uri=True)) as connection:
            stored = connection.execute(
                "SELECT dimensions, values_blob FROM embeddings WHERE model = ?", (_EMBEDDING_MODEL,)
            ).fetchone()
            if stored and self.embedding_url:
                dimensions, values = stored
                self.vectors = np.frombuffer(values, dtype="<f4").reshape(-1, dimensions)
            self.years = np.asarray(
                [year or 0 for (year,) in connection.execute("SELECT year FROM papers ORDER BY id")],
                dtype=np.int32,
            )
        if self.vectors is not None and len(self.vectors) != len(self.years):
            raise ValueError("Local index vectors do not match the paper rows")

    async def search(
        self, query: LiteratureQuery, *, ledger: ApiCallLedger | None = None
    ) -> list[SourcePaper]:
        del ledger
        text = query.query.strip()
        low = query.year_from or 0
        high = query.year_to or 9999
        if query.published_before:
            high = min(high, query.published_before.year)
        with closing(sqlite3.connect(self.uri, uri=True)) as connection:
            title_key = normalize_title(re.sub(r"\s*论文\s*$", "", text))
            doi = normalize_doi(text)
            arxiv = normalize_arxiv_id(
                re.sub(r"^https?://arxiv\.org/(?:abs|pdf)/", "", text, flags=re.IGNORECASE)
                .removesuffix(".pdf")
            )
            exact = connection.execute(
                """
                SELECT payload FROM papers WHERE (title_key = ? OR doi = ? OR arxiv = ?)
                AND coalesce(year, 0) BETWEEN ? AND ? ORDER BY citations DESC LIMIT ?
                """,
                (title_key, doi, arxiv, low, high, query.limit),
            ).fetchall()
            if exact:
                return self._papers(exact, query)

            terms = list(
                dict.fromkeys(
                    word
                    for word in re.findall(r"[a-z][a-z0-9]+|[\u3400-\u9fff]{2,}", text.casefold())
                    if word not in _STOP
                )
            )
            match = " OR ".join(f'"{word}"' for word in terms[:40])
            lexical = (
                connection.execute(
                    """
                SELECT papers.id FROM paper_text JOIN papers ON papers.id = paper_text.rowid
                WHERE paper_text MATCH ? AND coalesce(year, 0) BETWEEN ? AND ?
                ORDER BY bm25(paper_text, 4.0, 1.0), papers.id LIMIT 120
                """,
                    (match, low, high),
                ).fetchall()
                if match
                else []
            )
            semantic = await self._semantic(text, low, high)
            scores: dict[int, float] = {}
            for weight, channel in ((1.0, [index for (index,) in lexical]), (1.2, semantic)):
                for rank, index in enumerate(channel, 1):
                    scores[index] = scores.get(index, 0.0) + weight / (30 + rank)
            ranked = sorted(scores, key=lambda index: (-scores[index], index))
            if not ranked:
                return []
            placeholders = ",".join("?" for _ in ranked)
            papers = dict(
                connection.execute(
                    f"SELECT id, payload FROM papers WHERE id IN ({placeholders})",
                    ranked,  # noqa: S608
                )
            )
        return self._papers([(papers[index],) for index in ranked], query)

    @staticmethod
    def _papers(rows: list, query: LiteratureQuery) -> list[SourcePaper]:
        papers = []
        for (payload,) in rows:
            paper = CorpusPaper.model_validate(json.loads(payload))
            if LocalBm25Source._matches_filters(paper, query):
                papers.append(SourcePaper(provider="local_index", **paper.model_dump()))
        return papers[: query.limit]

    async def _semantic(self, text: str, low: int, high: int) -> list[int]:
        if self.vectors is None:
            return []
        prompt = f"Instruct: Retrieve academic papers that satisfy the research query.\nQuery: {text}"
        try:
            async with httpx.AsyncClient(timeout=0.6, trust_env=False) as client:
                response = await client.post(
                    self.embedding_url, json={"model": _EMBEDDING_MODEL, "input": prompt}
                )
                response.raise_for_status()
                vector = np.asarray(response.json()["data"][0]["embedding"], dtype=np.float32)
        except (httpx.HTTPError, ValueError, KeyError, IndexError) as error:
            raise LiteratureSourceError("LOCAL_EMBEDDING_UNAVAILABLE", "本地向量模型没有及时返回") from error
        scores = np.einsum("ij,j->i", self.vectors, vector[: self.vectors.shape[1]])
        order = np.argsort(-scores, kind="stable")
        return [int(index) + 1 for index in order if low <= self.years[index] <= high][:120]
