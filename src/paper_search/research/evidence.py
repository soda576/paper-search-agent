"""Per-claim citation validation.

Adapted from `rag_tutorials/agentic_typed_rag_pydanticai/agent.py`
(`Citation`, `validate_grounded_answer`). The reference filtered citations and
could keep an unsupported sentence; this module works per claim and removes the
claim itself when its evidence does not check out, so no unverified fact can
survive by dropping only its citation.

Deliberate differences:

* no `casefold` on quotes — mathematical symbols and case are preserved;
* the 0.2 relevance threshold from the reference is not treated as a confidence
  score, and a quote must match a real page span rather than a fuzzy similarity;
* a passing location check proves position only, never semantic support.
"""

import re
import unicodedata
from uuid import uuid4

from pydantic import BaseModel, Field

from paper_search.research.models import (
    Citation,
    Claim,
    ClaimKind,
    DocumentScope,
    EvidenceAnswer,
    SourceKind,
)
from paper_search.research.repository import ResearchRepository

MIN_QUOTE_CHARS = 8
MAX_QUOTE_CHARS = 600
MAX_COMPARISON_QUOTE_CITATIONS = 8

_WHITESPACE = re.compile(r"\s+")


def _normalize(value: str) -> str:
    """NFC + whitespace collapse. Case and symbols are left untouched."""
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFC", value or "")).strip()


def quote_is_substring(quote: str, haystack: str) -> bool:
    return _normalize(quote) in _normalize(haystack)


class InvalidCitation:
    __slots__ = ("citation_id", "reason")

    def __init__(self, citation_id, reason: str) -> None:
        self.citation_id = citation_id
        self.reason = reason


def validate_citation(
    citation: Citation,
    scope: list[DocumentScope],
    repository: ResearchRepository,
) -> tuple[Citation | None, str]:
    """Check one citation against the pinned scope and the stored page text.

    Returns (citation, "") when valid, otherwise (None, reason).
    """
    scoped = next(
        (
            item
            for item in scope
            if item.document_id == citation.document_id
            and item.index_id == citation.index_id
        ),
        None,
    )
    if scoped is None:
        return None, "CITATION_OUT_OF_SCOPE"

    owner = repository.index_owner(citation.index_id)
    if owner is None:
        return None, "INDEX_NOT_FOUND"
    document_id, paper_id = owner
    if document_id != citation.document_id or paper_id != citation.paper_id:
        return None, "CITATION_IDENTITY_MISMATCH"

    if citation.source_kind is SourceKind.PAGE_IMAGE:
        # Image citations cannot prove a text quote in this version.
        if repository.page(citation.document_id, citation.page) is None:
            return None, "PAGE_NOT_FOUND"
        return citation, ""

    chunk = repository.chunk(citation.chunk_id) if citation.chunk_id else None
    if chunk is None:
        return None, "CHUNK_NOT_FOUND"
    if chunk.index_id != citation.index_id:
        return None, "CHUNK_INDEX_MISMATCH"
    if chunk.page != citation.page:
        return None, "CITATION_PAGE_MISMATCH"

    page = repository.page(citation.document_id, citation.page)
    if page is None:
        return None, "PAGE_NOT_FOUND"

    if citation.span_start is None or citation.span_end is None:
        return None, "SPAN_MISSING"
    start, end = citation.span_start, citation.span_end
    if not (0 <= start < end <= len(page.normalized_text)):
        return None, "SPAN_OUT_OF_PAGE"
    if not (chunk.span_start <= start < end <= chunk.span_end):
        return None, "SPAN_OUT_OF_CHUNK"

    quoted = citation.quoted_span or ""
    if len(_normalize(quoted).replace(" ", "")) < MIN_QUOTE_CHARS:
        return None, "QUOTE_TOO_SHORT"
    if len(quoted) > MAX_QUOTE_CHARS:
        return None, "QUOTE_TOO_LONG"
    actual = page.normalized_text[start:end]
    if not quote_is_substring(quoted, actual):
        return None, "QUOTE_NOT_IN_SPAN"

    return citation, ""


class CitationAudit(BaseModel):
    """What the model originally produced, and what happened to each citation.

    Recorded *before* filtering, so the raw denominator is measured rather than
    inferred. The independent acceptance showed the difference: one claim with
    two citations, one valid and one not, keeps the claim and loses a citation,
    so the removed-claim count is 0 while the raw citation count is 2. Guessing
    the raw count from the removed-claim message reported 1.
    """

    attempt_id: str = ""
    # Every citation the model emitted, with the claim it belonged to.
    raw_citations: list[dict] = Field(default_factory=list)
    raw_claims: int = 0
    kept_citations: int = 0
    kept_claims: int = 0
    # Claims dropped by validation, with the citations they carried.
    removed_claims: list[dict] = Field(default_factory=list)
    # Citations dropped while their claim survived.
    dropped_citations: list[dict] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @property
    def raw_citation_count(self) -> int:
        return len(self.raw_citations)

    def summary(self) -> dict:
        return {
            "attempt_id": self.attempt_id,
            "raw_claims": self.raw_claims,
            "raw_citations": self.raw_citation_count,
            "kept_claims": self.kept_claims,
            "kept_citations": self.kept_citations,
            "removed_claims": self.removed_claims,
            "dropped_citations": self.dropped_citations,
        }


def audit_draft(draft, passages, scope, repository, *, complete_references: bool = False) -> dict:
    """在转换前记录原始 ordinal；无法解析的身份保留 null。"""
    raw = draft.model_dump(mode="json")
    records, removed = [], []
    kept_claims = 0
    for ordinal, claim in enumerate(draft.claims):
        claim_records = []
        for citation_ordinal, reference in enumerate(claim.citations):
            record = {
                "claim_ordinal": ordinal, "citation_ordinal": citation_ordinal,
                "claim_text": claim.text, "passage": reference.passage, "quote": reference.quote,
                "paper_id": None, "document_id": None, "index_id": None,
                "chunk_id": None, "page": None, "span_start": None, "span_end": None,
                "valid": False, "reason": "PASSAGE_OUT_OF_RANGE", "kept": False,
            }
            if 0 <= reference.passage < len(passages):
                citation = citation_from_passage(passages[reference.passage], quoted_span=reference.quote)
                checked, reason = validate_citation(citation, scope, repository)
                if complete_references:
                    group = citations_from_passage(
                        passages[reference.passage], quoted_span=reference.quote,
                        scope=scope, repository=repository,
                    )
                    checked = citation if group else None
                    reason = "" if group else reason or "QUOTE_NOT_IN_SPAN"
                identity = citation.model_dump(mode="json")
                for key in (
                    "paper_id", "document_id", "index_id", "chunk_id", "page", "span_start", "span_end",
                ):
                    record[key] = identity[key]
                record.update(valid=checked is not None, reason=reason)
                record["kept"] = checked is not None and bool(claim.text.strip())
            claim_records.append(record)
        if complete_references and not all(r["kept"] for r in claim_records):
            for record in claim_records:
                record["kept"] = False
        records.extend(claim_records)
        if any(r["kept"] for r in claim_records):
            kept_claims += 1
        else:
            removed.append({"ordinal": ordinal, **raw["claims"][ordinal],
                            "reason": "EMPTY_CLAIM" if not claim.text.strip() else "NO_VALID_CITATION"})
    return {
        "raw_response": raw, "raw_claim_records": raw["claims"],
        "raw_claims": len(raw["claims"]), "raw_citations": records,
        "raw_citation_count": len(records), "kept_claims": kept_claims,
        "kept_citations": sum(r["kept"] for r in records),
        "removed_claims": removed, "dropped_citations": [r for r in records if not r["kept"]],
    }


def audit_answer(
    answer: EvidenceAnswer,
    scope: list[DocumentScope],
    repository: ResearchRepository,
    *,
    attempt_id: str = "",
) -> tuple[EvidenceAnswer, CitationAudit]:
    """Validate as `validate_answer` does, and also report what was filtered.

    The returned answer is identical to `validate_answer`'s; the audit is extra
    information for measurement and is never shown to the user.
    """
    claim_text = {str(claim.id): claim.text for claim in answer.claims}
    citation_owner: dict[str, list[str]] = {}
    for claim in answer.claims:
        for citation_id in claim.citation_ids:
            citation_owner.setdefault(str(citation_id), []).append(claim_text[str(claim.id)])

    verdicts: dict[str, tuple[Citation | None, str]] = {}
    for citation in answer.citations:
        verdicts[str(citation.id)] = validate_citation(citation, scope, repository)

    audit = CitationAudit(
        attempt_id=attempt_id,
        raw_claims=len(answer.claims),
        kept_citations=0,
        raw_citations=[
            {
                "citation_id": str(citation.id),
                "page": citation.page,
                "chunk_id": citation.chunk_id,
                "span_start": citation.span_start,
                "span_end": citation.span_end,
                "quoted_span": citation.quoted_span,
                "claims": citation_owner.get(str(citation.id), []),
                "valid": verdicts[str(citation.id)][0] is not None,
                "reason": verdicts[str(citation.id)][1],
            }
            for citation in answer.citations
        ],
    )
    result = validate_answer(answer, scope, repository)
    kept_citation_ids = {str(item.id) for item in result.citations}
    audit.kept_claims = len(result.claims)
    audit.kept_citations = len(result.citations)

    kept_claim_texts = {claim.text for claim in result.claims}
    for record in audit.raw_citations:
        if record["citation_id"] in kept_citation_ids:
            continue
        owners = record["claims"]
        # A citation disappears either because its claim was dropped, or
        # because the claim survived on another citation. The two cases are
        # reported separately so the raw denominator stays interpretable.
        claim_dropped = bool(owners) and not any(
            text in kept_claim_texts for text in owners
        )
        audit.dropped_citations.append(
            {
                **record,
                "claim_dropped": claim_dropped,
            }
        )
        if claim_dropped:
            audit.removed_claims.append(
                {
                    "text": owners[0] if owners else "",
                    "citations": [
                        {
                            "page": item["page"],
                            "quoted_span": item["quoted_span"],
                            "reason": item["reason"],
                        }
                        for item in audit.raw_citations
                        if item["claims"] == owners
                    ],
                }
            )
    return result, audit


def validate_answer(
    answer: EvidenceAnswer,
    scope: list[DocumentScope],
    repository: ResearchRepository,
) -> EvidenceAnswer:
    """Drop unsupported claims, then re-derive the answer status.

    A claim survives only if at least one of its citations is valid. When no
    claim survives the answer becomes INSUFFICIENT_EVIDENCE; when some survive it
    is PARTIAL. Deleting only the citation and keeping the sentence is not
    allowed.
    """
    if not scope:
        return EvidenceAnswer(
            status="INSUFFICIENT_EVIDENCE",
            claims=[],
            citations=[],
            missing_evidence=answer.missing_evidence
            or ["当前范围没有可用的全文索引，无法核对引用"],
            basis=answer.basis,
        )

    valid_citations: dict[str, Citation] = {}
    reasons: list[str] = []
    for citation in answer.citations:
        checked, reason = validate_citation(citation, scope, repository)
        if checked is None:
            reasons.append(reason)
        else:
            valid_citations[str(checked.id)] = checked

    kept_claims: list[Claim] = []
    rejected_claims = 0
    for claim in answer.claims:
        surviving = [
            valid_citations[str(citation_id)]
            for citation_id in claim.citation_ids
            if str(citation_id) in valid_citations
        ]
        if not surviving:
            rejected_claims += 1
            continue
        kept_claims.append(
            claim.model_copy(
                update={"citation_ids": [item.id for item in surviving]}
            )
        )

    used_ids = {str(value) for claim in kept_claims for value in claim.citation_ids}
    kept_citations = [
        citation for citation_id, citation in valid_citations.items() if citation_id in used_ids
    ]

    missing = list(answer.missing_evidence)
    if rejected_claims:
        missing.append(f"{rejected_claims} 条主张因引用无法核对到原文而移除")
    for reason in sorted(set(reasons)):
        missing.append(f"引用校验未通过：{reason}")

    if not kept_claims:
        return EvidenceAnswer(
            status="INSUFFICIENT_EVIDENCE",
            claims=[],
            citations=[],
            missing_evidence=missing or ["所选全文中没有支持该问题的证据"],
            basis=answer.basis,
        )
    if rejected_claims or missing:
        return EvidenceAnswer(
            status="PARTIAL",
            claims=kept_claims,
            citations=kept_citations,
            missing_evidence=missing,
            basis=answer.basis,
        )
    return EvidenceAnswer(
        status="ANSWERED",
        claims=kept_claims,
        citations=kept_citations,
        missing_evidence=[],
        basis=answer.basis,
    )


def locate_span(haystack: str, needle: str) -> tuple[int, int] | None:
    """Find `needle` in `haystack`, tolerating whitespace differences.

    PDF extraction keeps line breaks inside a sentence, so a model asked to
    quote verbatim usually returns the sentence with the line breaks collapsed
    to spaces. A plain `str.find` misses that and the citation silently falls
    back to the whole chunk, which then fails `QUOTE_NOT_IN_SPAN` and drops an
    otherwise well-supported claim.

    Matching therefore runs over whitespace-normalised copies, and the matched
    region is mapped back onto the original offsets. Only whitespace is
    flexible: case and symbols must still match exactly.
    """
    if not needle or not haystack:
        return None
    direct = haystack.find(needle)
    if direct >= 0:
        return direct, direct + len(needle)

    # Collapse whitespace on both sides while remembering where each collapsed
    # character came from, so a match can be projected back to real offsets.
    flat_chars: list[str] = []
    offsets: list[int] = []
    previous_space = True  # collapse leading whitespace away
    for position, char in enumerate(haystack):
        if char.isspace():
            if previous_space:
                continue
            flat_chars.append(" ")
            offsets.append(position)
            previous_space = True
        else:
            flat_chars.append(unicodedata.normalize("NFC", char))
            offsets.append(position)
            previous_space = False
    if previous_space and flat_chars:
        flat_chars.pop()
        offsets.pop()

    flat_needle = _normalize(needle)
    if not flat_needle:
        return None
    flat_haystack = "".join(flat_chars)
    index = flat_haystack.find(flat_needle)
    if index < 0:
        return None
    start = offsets[index]
    last = index + len(flat_needle) - 1
    end = offsets[last] + 1
    return start, end


def citation_from_passage(passage, *, quoted_span: str) -> Citation:
    """Build a citation for a retrieved passage with a concrete page span."""
    chunk = passage.chunk
    quote = quoted_span
    start = chunk.span_start
    end = chunk.span_end
    if quote:
        found = locate_span(chunk.text, quote)
        if found is not None:
            offset, stop = found
            start = chunk.span_start + offset
            end = chunk.span_start + stop
    return Citation(
        paper_id=passage.paper_id,
        document_id=passage.document_id,
        index_id=chunk.index_id,
        source_kind=SourceKind.TEXT_CHUNK,
        page=chunk.page,
        chunk_id=chunk.id,
        quoted_span=quote or None,
        span_start=start,
        span_end=end,
    )


def citations_from_passage(passage, *, quoted_span: str, scope, repository) -> list[Citation]:
    """Split an exact, unique long quote without losing any of its support."""
    citation = citation_from_passage(passage, quoted_span=quoted_span)
    if len(quoted_span) <= MAX_QUOTE_CHARS:
        return [citation] if validate_citation(citation, scope, repository)[0] else []
    if len(quoted_span) > MAX_COMPARISON_QUOTE_CITATIONS * MAX_QUOTE_CHARS:
        return []

    chunk = repository.chunk(passage.chunk.id)
    page = repository.page(passage.document_id, passage.chunk.page)
    if chunk != passage.chunk or page is None:
        return []
    offset = chunk.text.find(quoted_span)
    if offset < 0 or chunk.text.find(quoted_span, offset + 1) >= 0:
        return []
    start = chunk.span_start + offset
    if page.normalized_text[start:start + len(quoted_span)] != quoted_span:
        return []

    citations = []
    position = 0
    while position < len(quoted_span):
        if len(citations) >= MAX_COMPARISON_QUOTE_CITATIONS:
            return []
        stop = min(position + MAX_QUOTE_CHARS, len(quoted_span))
        # Leave enough non-whitespace characters for a legal final fragment.
        while (position < stop < len(quoted_span)
               and len("".join(quoted_span[stop:].split())) < MIN_QUOTE_CHARS):
            stop -= 1
        if stop <= position:
            return []
        fragment = citation.model_copy(update={
            "id": uuid4(),
            "quoted_span": quoted_span[position:stop],
            "span_start": start + position, "span_end": start + stop,
        })
        if validate_citation(fragment, scope, repository)[0] is None:
            return []
        citations.append(fragment)
        position = stop
    return citations


def all_citations(claims: list[Claim], citations: list[Citation]) -> list[Citation]:
    by_id = {str(citation.id): citation for citation in citations}
    ordered: list[Citation] = []
    seen: set[str] = set()
    for claim in claims:
        for citation_id in claim.citation_ids:
            key = str(citation_id)
            if key in by_id and key not in seen:
                seen.add(key)
                ordered.append(by_id[key])
    return ordered


def count_by_kind(claims: list[Claim]) -> dict[str, int]:
    counts = {kind.value: 0 for kind in ClaimKind}
    for claim in claims:
        counts[claim.kind.value] += 1
    return counts
