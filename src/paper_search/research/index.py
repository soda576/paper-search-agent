"""Persistent keyword + vector index and scope-limited hybrid retrieval.

Adapted from `rag_tutorials/agentic_typed_rag_pydanticai/rag.py`
(`InMemoryVectorStore.search` cosine computation) and the project's own
`ranking/rrf_ranker.py` reciprocal-rank-fusion formula.

Differences from the reference, all required by the contract:

* vectors live in SQLite as little-endian float32 instead of process memory;
* every query is filtered to a fixed (document, index) scope, so chunks from
  other topics or other document versions can never leak into an answer;
* keyword recall runs through FTS5 with parameterised MATCH and rank fusion;
* NaN / zero / mixed-dimension vectors are rejected instead of being normalised
  into something meaningless.
"""

import re
from uuid import UUID, uuid4

import numpy as np

from paper_search.research.budget import JobContext
from paper_search.research.models import (
    DocumentIndex,
    DocumentScope,
    EmbeddingBatch,
    IndexStatus,
    RetrievalResult,
    RetrievalStatus,
    RetrievedPassage,
    TextChunk,
    utcnow,
)
from paper_search.research.providers import (
    EmbeddingProvider,
    ProviderFailed,
    normalize_vectors,
)
from paper_search.research.repository import ResearchRepository

RRF_K = 60
# How many chunks of the same page may be taken before other pages get a
# turn. Two keeps a long page useful without letting it crowd out the rest
# of the document.
MAX_CHUNKS_PER_PAGE = 2
# A bounded bonus for the chunk the keyword route ranked first. It is
# larger than the spread RRF can accumulate over the candidate pool, so a
# literal top hit is not displaced by vector noise, but it is not so large
# that it would outrank a genuinely better chunk on its own.
KEYWORD_TOP_BONUS = 0.05
CANDIDATES_PER_ROUTE = 30
DEFAULT_TOP_K = 8
TARGET_ACTIVE_CHUNKS = 10_000

_FTS_TOKEN = re.compile(r"[\w一-鿿]+", re.UNICODE)


class IndexCapacityError(RuntimeError):
    """The active chunk budget for exact NumPy search would be exceeded."""


def build_match_query(query: str) -> str:
    """Turn a natural-language query into a safe FTS5 MATCH expression.

    User text is never interpolated raw: quotes and FTS operators are stripped and
    each remaining token is quoted, so a stray `"` or `*` cannot cause an error or
    change the query shape.
    """
    tokens = _FTS_TOKEN.findall(query or "")
    if not tokens:
        return ""
    quoted = ['"' + token.replace('"', "") + '"' for token in tokens if token]
    return " OR ".join(quoted)


# A Chinese question retrieves poorly against English papers: the query has no
# lexical overlap with "recordings" or "dataset", and the cross-lingual vector
# alone did not put the right page in the top 20. This maps a small set of
# domain words that actually occur in the corpus, so the keyword route has
# something to match. It is deliberately a fixed table: no model, no extra
# framework, and no unbounded query rewriting.
_QUERY_TERM_TRANSLATIONS: dict[str, tuple[str, ...]] = {
    "数据集": ("dataset", "datasets", "corpus", "benchmarks"),
    "语料": ("dataset", "corpus"),
    "录音": ("recordings", "interviews"),
    "访谈": ("interviews", "interview", "recordings"),
    "样本": ("samples", "participants", "subjects"),
    "数量": ("how many", "number", "count"),
    "多少": ("how many", "number", "count"),
    "局限": ("limitations", "limitation", "constraint"),
    "局限性": ("limitations", "limitation", "constraint"),
    "核心局限": ("limitations", "limitation", "constraint"),
    "限制": ("limitations", "limitation", "constraint"),
    "缺陷": ("limitations", "weakness"),
    "结论": ("conclusion", "we conclude"),
    "指标": ("metric", "metrics", "F1", "MAE", "RMSE"),
    "准确率": ("accuracy", "F1", "precision", "recall"),
    "结果": ("results", "performance", "achieves"),
    "实验": ("experiments", "experimental"),
    "方法": ("method", "approach", "model", "framework"),
    "模型": ("model", "framework", "network"),
    "训练": ("training", "trained", "fine-tune"),
    "推理": ("inference", "infer", "inference-time"),
    "证据": ("evidence", "grounding"),
    "不确定性": ("uncertainty", "aleatoric", "epistemic"),
    "可解释": ("explainable", "interpretability", "rationale"),
    "基线": ("baseline", "baselines"),
    "划分": ("split", "train", "validation", "test"),
}


def expand_query_terms(query: str) -> str:
    """Append English corpus terms for the Chinese words in `query`.

    The original query is kept, so this can only widen the keyword route. An
    unknown word adds nothing, and an English query is returned unchanged.
    """
    if not query:
        return query
    additions: list[str] = []
    for chinese, english in _QUERY_TERM_TRANSLATIONS.items():
        if chinese in query:
            additions.extend(english)
    if not additions:
        return query
    # Keep the order stable so the generated MATCH expression is reproducible.
    unique = list(dict.fromkeys(additions))
    return f"{query} {' '.join(unique)}"


def _pack(vector: list[float] | np.ndarray) -> bytes:
    array = np.asarray(vector, dtype="<f4")
    return array.tobytes()


def _unpack(blob: bytes, dimension: int) -> np.ndarray:
    values = np.frombuffer(blob, dtype="<f4")
    if values.size != dimension:
        raise ProviderFailed("VECTOR_BLOB_DIMENSION_MISMATCH")
    return values


class PersistentIndex:
    """Builds and queries the research index for one embedding configuration."""

    def __init__(
        self,
        repository: ResearchRepository,
        embeddings: EmbeddingProvider | None,
        *,
        parser_version: str,
    ) -> None:
        self.repository = repository
        self.embeddings = embeddings
        self.parser_version = parser_version

    # ------------------------------------------------------------------
    # building
    # ------------------------------------------------------------------
    def fingerprint(self) -> str:
        if self.embeddings is None:
            return "fts5-only-v1"
        getter = getattr(self.embeddings, "fingerprint", None)
        if callable(getter):
            return str(getter())
        return f"{getattr(self.embeddings, 'name', 'unknown')}@{self.embeddings.dimension}"

    def prepare(self, document_id: UUID) -> DocumentIndex:
        """Create or reuse the staging index for this document + configuration."""
        fingerprint = self.fingerprint()
        existing = self.repository.find_index(document_id, self.parser_version, fingerprint)
        if existing is not None:
            return existing
        return self.repository.save_index(
            DocumentIndex(
                id=uuid4(),
                document_id=document_id,
                parser_version=self.parser_version,
                embedding_fingerprint=fingerprint,
                embedding_dimension=self.embeddings.dimension if self.embeddings is not None else 0,
                status=IndexStatus.STAGING,
                created_at=utcnow(),
            )
        )

    def store(self, index_id: UUID, chunks: list[TextChunk], batch: EmbeddingBatch | None) -> None:
        """Write chunks and vectors for a staging index.

        The index is not activated here: activation happens in `activate` only
        after every chunk and vector is durable.
        """
        stored = self.repository.index(index_id)
        if batch is not None:
            if len(chunks) != len(batch.vectors):
                raise ProviderFailed("EMBEDDING_COUNT_MISMATCH")
            dimension = batch.dimension
            normalized = normalize_vectors(batch.vectors)
            if stored is not None and stored.embedding_dimension != dimension:
                raise ProviderFailed("EMBEDDING_DIMENSION_MISMATCH")
        self.repository.store_chunks(index_id, chunks)
        if batch is not None:
            self.repository.store_vectors(
                index_id, dimension, [(chunk.id, _pack(normalized[row])) for row, chunk in enumerate(chunks)]
            )
        if stored is not None:
            self.repository.save_index(
                stored.model_copy(update={"chunk_count": len(chunks), "status": IndexStatus.STAGING})
            )

    def activate(self, document_id: UUID, index_id: UUID) -> DocumentIndex:
        """Switch the document to this index in one short transaction."""
        self.repository.activate_index(document_id, index_id)
        activated = self.repository.index(index_id)
        if activated is None:  # pragma: no cover - defensive
            raise ProviderFailed("INDEX_NOT_FOUND")
        return activated

    def abort(self, index_id: UUID) -> None:
        """Mark a failed build. The previously active index is left untouched."""
        self.repository.fail_index(index_id)

    # ------------------------------------------------------------------
    # retrieval
    # ------------------------------------------------------------------
    def expand_context(
        self, retrieval: RetrievalResult, max_passages: int, *, requirements=(),
    ) -> RetrievalResult:
        """Select distinct relevant evidence before spending the same bound on neighbors."""
        allowed = {(item.document_id, item.index_id) for item in retrieval.scope}
        active = set(self.repository.ready_index_ids(retrieval.scope))
        seeds = [p for p in retrieval.passages if (p.document_id, p.chunk.index_id) in allowed
                 and p.chunk.index_id in active
                 and self.repository.index_owner(p.chunk.index_id) == (p.document_id, p.paper_id)]
        candidates = {p.chunk.id: p for p in seeds}
        for passage in seeds:
            for chunk in self.repository.neighboring_chunks(passage.chunk):
                candidates.setdefault(chunk.id, passage.model_copy(update={"chunk": chunk}))
        candidates = list(candidates.values())

        def terms(text):
            return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+|[一-鿿]{2,}", text.casefold())
                    if len(w) > 1 and w not in {"the", "and", "of", "to", "in", "for", "with"}}

        seed_ids = {p.chunk.id for p in seeds}
        tokens = {p.chunk.id: terms(p.chunk.text) for p in candidates}
        selected = {}
        covered = {}

        def take(pool, query):
            if not pool or len(selected) >= max_passages:
                return
            wanted = terms(query)
            def rank(p):
                hits = tokens[p.chunk.id] & wanted
                return (len(hits - covered.get(p.paper_id, set())), len(hits),
                        p.chunk.id in seed_ids)
            best = max(pool, key=rank)
            selected[best.chunk.id] = best
            covered.setdefault(best.paper_id, set()).update(tokens[best.chunk.id] & wanted)

        # Requirement queries carry the retrieval intent even when the question
        # and the source use different languages. Search all cached candidates,
        # not only the first hit tagged by each retrieval call.
        for requirement in requirements:
            papers = requirement.paper_ids or list(dict.fromkeys(p.paper_id for p in seeds))
            for paper in papers:
                take([p for p in candidates if p.paper_id == paper],
                     requirement.search_query or requirement.description)
        if not requirements:
            protected = {}
            for passage in seeds:
                for requirement_id in passage.requirement_ids:
                    protected.setdefault((requirement_id, passage.paper_id), passage)
            for passage in protected.values():
                if len(selected) < max_passages:
                    selected.setdefault(passage.chunk.id, passage)
        # Reserve representation per paper; repeated contexts cannot crowd out
        # another paper's evidence. Without requirements preserve retrieval rank.
        for paper in dict.fromkeys(p.paper_id for p in seeds):
            if not any(p.paper_id == paper for p in selected.values()):
                take([p for p in candidates if p.paper_id == paper], retrieval.query)
        query = " ".join([retrieval.query, *(r.search_query or r.description for r in requirements)])
        while len(selected) < max_passages:
            pool = [p for p in candidates if p.chunk.id not in selected]
            if not pool:
                break
            take(pool, query)
        passages = list(selected.values())
        return retrieval.model_copy(update={
            "passages": passages,
            "status": RetrievalStatus.EVIDENCE_FOUND if passages else RetrievalStatus.NO_HITS,
        })

    async def retrieve(
        self,
        query: str,
        scope: list[DocumentScope],
        ctx: JobContext,
        top_k: int = DEFAULT_TOP_K,
    ) -> RetrievalResult:
        query = (query or "").strip()
        if not scope:
            return RetrievalResult(query=query, scope=[], status=RetrievalStatus.NO_HITS)
        if not query:
            return RetrievalResult(query=query, scope=scope, status=RetrievalStatus.NO_HITS)

        # Only indices that finished building may be searched; a staging or
        # failed index in the scope is reported as not ready rather than read.
        allowed = self.repository.ready_index_ids(scope)
        if not allowed:
            return RetrievalResult(
                query=query,
                scope=scope,
                status=RetrievalStatus.INDEX_NOT_READY,
                error_code="INDEX_NOT_READY",
            )
        dimensions = self.repository.index_dimensions(allowed)
        if (
            self.embeddings is not None
            and len({dimensions.get(value) for value in allowed if dimensions.get(value)}) > 1
        ):
            return RetrievalResult(
                query=query,
                scope=scope,
                status=RetrievalStatus.PROVIDER_FAILED,
                error_code="EMBEDDING_DIMENSION_MISMATCH",
            )

        keyword_order = self._keyword_route(query, allowed)
        try:
            vector_order, vector_scores = await self._vector_route(query, allowed, ctx)
        except ProviderFailed as error:
            return RetrievalResult(
                query=query,
                scope=scope,
                status=RetrievalStatus.PROVIDER_FAILED,
                error_code=error.code,
            )

        if not keyword_order and not vector_order:
            return RetrievalResult(query=query, scope=scope, status=RetrievalStatus.NO_HITS)

        return self._fuse(
            query=query,
            scope=scope,
            keyword_order=keyword_order,
            vector_order=vector_order,
            vector_scores=vector_scores,
            top_k=top_k,
        )

    @staticmethod
    def _active_index_ids(scope: list[DocumentScope]) -> list[UUID]:
        seen: dict[UUID, None] = {}
        for item in scope:
            seen.setdefault(item.index_id, None)
        return list(seen)

    def _keyword_route(self, query: str, index_ids: list[UUID]) -> list[str]:
        match_query = build_match_query(expand_query_terms(query))
        if not match_query:
            return []
        hits = self.repository.keyword_hits(index_ids, match_query, CANDIDATES_PER_ROUTE)
        return [chunk_id for chunk_id, _rank in hits]

    async def _vector_route(
        self, query: str, index_ids: list[UUID], ctx: JobContext
    ) -> tuple[list[str], dict[str, float]]:
        if self.embeddings is None:
            return [], {}
        rows = self.repository.vectors_for(index_ids)
        if not rows:
            return [], {}
        dimension = rows[0][2]
        chunk_ids = [row[0] for row in rows]
        matrix = np.vstack([_unpack(row[1], dimension) for row in rows])
        if matrix.shape[0] > TARGET_ACTIVE_CHUNKS:
            raise ProviderFailed("INDEX_TOO_LARGE")

        batch = await self.embeddings.embed([query], ctx)
        if not batch.vectors:
            return [], {}
        query_vector = normalize_vectors(batch.vectors)[0]
        if query_vector.shape[0] != matrix.shape[1]:
            raise ProviderFailed("EMBEDDING_DIMENSION_MISMATCH")
        scores = matrix @ query_vector
        order = np.argsort(-scores)[:CANDIDATES_PER_ROUTE]
        ranked = [chunk_ids[int(position)] for position in order]
        return ranked, {chunk_ids[int(position)]: float(scores[position]) for position in order}

    def _fuse(
        self,
        *,
        query: str,
        scope: list[DocumentScope],
        keyword_order: list[str],
        vector_order: list[str],
        vector_scores: dict[str, float],
        top_k: int,
    ) -> RetrievalResult:
        scores: dict[str, float] = {}
        for rank, chunk_id in enumerate(keyword_order, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
        for rank, chunk_id in enumerate(vector_order, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
        # A chunk the keyword route ranked first has already matched the query
        # literally, which a dense cross-lingual score alone does not guarantee.
        # On "…多少条访谈录音？" the gold chunk was FTS rank 1 and still fell out
        # of the top 8, so the literal hit is given a bounded bonus rather than
        # left to compete with vector noise.
        if keyword_order:
            top_literal = keyword_order[0]
            scores[top_literal] = scores.get(top_literal, 0.0) + KEYWORD_TOP_BONUS

        allowed = set(self._active_index_ids(scope))
        keyword_rank = {value: index for index, value in enumerate(keyword_order, start=1)}
        vector_rank = {value: index for index, value in enumerate(vector_order, start=1)}

        passages: list[RetrievedPassage] = []
        for chunk_id, fusion in scores.items():
            chunk = self.repository.chunk(chunk_id)
            if chunk is None or chunk.index_id not in allowed:
                # Defence in depth: scope filtering happens again after lookup.
                continue
            owner = self.repository.index_owner(chunk.index_id)
            if owner is None:
                continue
            document_id, paper_id = owner
            passages.append(
                RetrievedPassage(
                    chunk=chunk,
                    paper_id=paper_id,
                    document_id=document_id,
                    keyword_rank=keyword_rank.get(chunk_id),
                    vector_rank=vector_rank.get(chunk_id),
                    vector_score=vector_scores.get(chunk_id),
                    fusion_score=round(fusion, 8),
                )
            )
        passages.sort(key=lambda item: (-item.fusion_score, item.chunk.page, item.chunk.ordinal))
        # Keep a bounded leading share from each retrieval route before page
        # diversity. Otherwise page round-robin can discard a route's strongest
        # evidence merely because another hit happens to share its page.
        route_slots = top_k // 4
        protected = set(keyword_order[:route_slots] + vector_order[:route_slots])
        primary = [p for p in passages if p.chunk.id in protected]
        remaining = [p for p in passages if p.chunk.id not in protected]
        selected = primary + self._diversify_by_page(remaining, top_k - len(primary))
        chosen = {p.chunk.id for p in selected}
        selected = [p for p in passages if p.chunk.id in chosen]
        candidates = [{"chunk_id":p.chunk.id,"paper_id":str(p.paper_id),"page":p.chunk.page,
                       "keyword_rank":p.keyword_rank,"vector_rank":p.vector_rank,
                       "vector_score":p.vector_score,"fusion_score":p.fusion_score,
                       "selected":p.chunk.id in chosen,
                       "selection_reason":"selected" if p.chunk.id in chosen else "fusion_or_page_quota"}
                      for p in passages]
        return RetrievalResult(
            query=query,
            scope=scope,
            passages=selected, candidates=candidates,
            status=RetrievalStatus.EVIDENCE_FOUND if passages else RetrievalStatus.NO_HITS,
        )

    @staticmethod
    def _diversify_by_page(
        passages: list[RetrievedPassage], top_k: int
    ) -> list[RetrievedPassage]:
        """Fill `top_k` without letting one page take every slot.

        A long page produces several near-identical chunks, and RRF happily
        ranks all of them together. On a real paper that pushed the chunk
        holding "It comprises 189 recordings" out of the top 8 even though the
        right paper was ranked first — the answer was unreachable for reasons
        that had nothing to do with the model. Taking the best few chunks per
        page first, then filling up, keeps the ranking meaningful while letting
        a document's other pages compete. Filled to `top_k` as before, so this
        changes which passages appear, never how many.
        """
        if top_k <= 0:
            return []
        by_page: dict[tuple[UUID, int], list[RetrievedPassage]] = {}
        for item in passages:
            by_page.setdefault((item.document_id, item.chunk.page), []).append(item)

        picked: list[RetrievedPassage] = []
        for round_index in range(MAX_CHUNKS_PER_PAGE):
            for group in by_page.values():
                if round_index < len(group) and len(picked) < top_k:
                    picked.append(group[round_index])
            if len(picked) >= top_k:
                break
        if len(picked) < top_k:
            chosen = {id(item) for item in picked}
            for item in passages:
                if id(item) in chosen:
                    continue
                picked.append(item)
                if len(picked) >= top_k:
                    break
        order = {id(item): position for position, item in enumerate(passages)}
        picked.sort(key=lambda item: order[id(item)])
        return picked[:top_k]
