"""Verify a described publication against a retrieved record and its own paper."""
import asyncio
import math
import re
import unicodedata
from collections.abc import Sequence
from io import BytesIO

import httpx
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from paper_search.literature.candidate_pool import normalize_title
from paper_search.models import PaperCandidate
from paper_search.planning.models import CriterionKind, ParsedSearchIntent
from paper_search.planning.task_router import described_work
from paper_search.ranking.pre_ranker import ScoredCandidate
from paper_search.verification.models import CriterionVerdict, RelevanceBand

_CLAIM = re.compile(r"\b(?:we (?:propose|present|introduce|develop|describe|show|provide|report)|"
                    r"this (?:paper|work) (?:presents|introduces|proposes))\b", re.I)
_CONTENT = {CriterionKind.METHOD, CriterionKind.TOPIC, CriterionKind.DATASET, CriterionKind.MODALITY}


def rank_originals(intent: ParsedSearchIntent, scored: list[ScoredCandidate]) -> list[ScoredCandidate]:
    """Prefer an author's own contribution over mentions of a predecessor."""
    query = intent.original_query.lower()
    terms = set(re.findall(r"[a-z][a-z0-9]{2,}", query))
    terms -= set("find paper the which that and for uses using with from this presenting combines".split())
    for phrase, term in (("回归", "regression"), ("边界框", "bounding"), ("图像块", "patches"),
                         ("卷积", "convolution"), ("自注意力", "attention"), ("蒸馏", "distillation")):
        if phrase in query:
            terms.add(term)
    adjusted = []
    for item in scored:
        paper = item.candidate
        opening = (paper.abstract or "")[:400]
        claim = bool(_CLAIM.search(opening) or re.search(
            r"\b(?:we (?:explore|develop)|this paper shows|our (?:method|model|approach))\b", opening, re.I
        ))
        # Cap the prior. It never bypasses the later verification of required criteria.
        impact = (
            min(1.0, math.log10(1 + paper.citation_count) / 4) if paper.citation_count is not None else 0.5
        )
        evidence = set(re.findall(r"[a-z][a-z0-9]{2,}", f"{paper.title} {paper.abstract or ''}".lower()))
        # Restore clues lost when the provider query was shortened. A venue mention
        # is only a preference here. Explicit metadata filters are still verified.
        coverage = len(terms & evidence) / len(terms) if terms else item.score
        venue = (paper.venue or "").strip().lower()
        venue_match = len(venue) >= 3 and re.search(r"(?<![a-z])" + re.escape(venue) + r"(?![a-z])", query)
        score = 0.42 * item.score + 0.17 * impact + 0.11 * claim + 0.30 * coverage
        if venue_match:
            score += 0.5 * (1 - score)
        adjusted.append(item.model_copy(update={"score": score}))
    return sorted(adjusted, key=lambda item: -item.score)


def _sentences(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", text)
    return re.split(r"(?<=[.!?])\s+", " ".join(text.split()))


def named_invention(query: str) -> str | None:
    match = re.search(
        r"(?:提出|首创)(?:了)?\s*([A-Za-z][A-Za-z0-9-]+)(?=\s*(?:架构|模型|算法|方法|[，、,。]|的(?:那篇)?论文))",
        query,
    )
    if not match:
        match = re.search(
            r"\bwhich (?:paper|work) (?:first )?(?:introduced|proposed) (?:the )?"
            r"([A-Za-z][\w-]+)(?=\s*(?:architecture|model|algorithm|[?.]|$))",
            query,
            re.I,
        )
    return match[1] if match else None


def _contribution(intent: ParsedSearchIntent, paper: PaperCandidate) -> str | None:
    # For an explicitly named invention require its name as the object of the
    # authors' claim. "We introduce an extension of X" does not identify X.
    named = named_invention(intent.original_query)
    exact = bool(intent.title_hint and normalize_title(intent.title_hint) == normalize_title(paper.title))
    for sentence in _sentences(paper.abstract or ""):
        claim = _CLAIM.search(sentence)
        if not claim:
            continue
        if named:
            obj = sentence[claim.end():].strip()
            name = re.escape(named)
            if re.match(
                rf"(?:[^,;.]{{1,90}}\s+(?:called|named|dubbed)\s+|the\s+)?{name}(?![\w-])|[^,;]{{1,90}},\s*(?:the\s+)?{name}(?=[,;:.\s]|$)",
                obj,
                re.I,
            ):
                return sentence
        elif exact:
            return sentence
    return None


async def _read_opening(arxiv_id: str, title: str) -> list[str]:
    if not re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", arxiv_id):
        return []
    def extract(data: bytes) -> list[str]:
        pages = PdfReader(BytesIO(data)).pages
        texts = [pages[i].extract_text() or "" for i in range(min(4, len(pages)))]
        def compact(value: str) -> str:
            return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", value).lower())
        if not texts or not compact(title) or compact(title) not in compact(texts[0]):
            return []
        return texts

    try:
        async with asyncio.timeout(4), httpx.AsyncClient() as client:
            async with client.stream("GET", f"https://arxiv.org/pdf/{arxiv_id}") as response:
                response.raise_for_status()
                data = bytearray()
                async for chunk in response.aiter_bytes():
                    data.extend(chunk)
                    if len(data) > 6_000_000:
                        return []
            if not data.startswith(b"%PDF-"):
                return []
            return await asyncio.to_thread(extract, bytes(data))
    except (TimeoutError, httpx.HTTPError, PyPdfError, ValueError, TypeError, KeyError, IndexError, OSError):
        return []


def _supporting_line(value: str, text: str) -> str | None:
    # Compound names often appear hyphenated or pluralized in scientific text.
    terms = re.findall(r"[a-z0-9]+", value.lower())
    if not terms or re.search(r"[\u3400-\u9fff]", value):
        return None
    words = [re.escape(t) + (r"s?" if len(t) >= 4 and not t.endswith("s") else "") for t in terms]
    phrase = r"\b" + r"[-\s]+".join(words) + r"\b"
    for line in _sentences(text):
        if len(line) > 500 or re.search(r"\b(?:prior|previous|unlike|without|not|never|et al)\b", line, re.I):
            continue
        if not re.search(
            r"\b(?:we|our|proposed|using|uses|achieves?|accuracy|outperforms?|evaluated)\b", line, re.I
        ):
            continue
        if re.search(phrase, line, re.I):
            return line
    return None


async def verify_original(
    intent: ParsedSearchIntent, papers: Sequence[PaperCandidate]
) -> PaperCandidate | None:
    if not described_work(intent):
        return None
    required = {c.criterion_id for c in intent.verification_criteria if c.required}
    if not required:
        return None
    fetched = False
    for paper in papers:
        if paper.relevance_band is RelevanceBand.EXCLUDED:
            continue
        if ((intent.year_from and (paper.year is None or paper.year < intent.year_from))
                or (intent.year_to and (paper.year is None or paper.year > intent.year_to))):
            continue
        claim = _contribution(intent, paper)
        if not claim:
            continue
        if required - {j.criterion_id for j in paper.criterion_judgements}:
            continue
        missing = [j for j in paper.criterion_judgements if j.criterion_id in required
                   and j.kind is not CriterionKind.EXCLUSION and j.verdict is not CriterionVerdict.SUPPORT]
        if any(j.kind not in _CONTENT or j.verdict is CriterionVerdict.CONTRADICT for j in missing):
            continue
        quotes = {}
        for j in missing:
            if line := _supporting_line(j.value, paper.abstract or ""):
                quotes[j.criterion_id] = ("ABSTRACT", f"摘要 · {line}")
        unresolved = [j for j in missing if j.criterion_id not in quotes]
        if unresolved:
            if fetched or not paper.arxiv_id:
                continue
            fetched = True
            pages = await _read_opening(paper.arxiv_id or "", paper.title)
            for j in unresolved:
                for page_no, page in enumerate(pages, 1):
                    if line := _supporting_line(j.value, page):
                        quotes[j.criterion_id] = ("FULL_TEXT", f"原文第 {page_no} 页 · {line}")
                        break
            if len(quotes) != len(missing):
                continue
        judgements = [
            j.model_copy(
                update={
                    "verdict": CriterionVerdict.SUPPORT,
                    "reason": quotes[j.criterion_id][1],
                    "evidence_level": quotes[j.criterion_id][0],
                }
            )
            if j.criterion_id in quotes
            else j
            for j in paper.criterion_judgements
        ]
        reasons = tuple(
            dict.fromkeys(
                [f"作者在摘要中说明 · {claim}", *(j.reason for j in judgements if j.criterion_id in required)]
            )
        )
        return paper.model_copy(update={"criterion_judgements": judgements, "match_reasons": reasons})
    return None
