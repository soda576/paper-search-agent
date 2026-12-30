import re
from collections.abc import Callable, Iterable
from functools import cache

from paper_search.literature.candidate_pool import normalize_title
from paper_search.literature.identity import normalize_venue_name
from paper_search.models import PaperCandidate
from paper_search.planning.models import (
    CriterionKind,
    ParsedSearchIntent,
    QueryPurpose,
    VerificationCriterion,
)
from paper_search.verification.models import (
    CriterionJudgement,
    CriterionVerdict,
    RelevanceBand,
    VerificationResult,
)

_TEXT_KINDS = {
    CriterionKind.TOPIC,
    CriterionKind.METHOD,
    CriterionKind.DATASET,
    CriterionKind.MODALITY,
}
_HARD_METADATA_KINDS = {
    CriterionKind.AUTHOR,
    CriterionKind.VENUE,
    CriterionKind.YEAR,
    CriterionKind.CITATION_COUNT,
    CriterionKind.PUBLICATION_TYPE,
}
_STOP_WORDS = {
    "a",
    "an",
    "and",
    "article",
    "find",
    "for",
    "from",
    "in",
    "of",
    "on",
    "paper",
    "papers",
    "study",
    "that",
    "the",
    "to",
    "uses",
    "using",
    "with",
}
_REVIEW_TERMS = ("review", "survey", "systematic review", "综述")


class DeterministicVerifier:
    def __init__(self, *, expand_modalities: bool = False) -> None:
        self.expand_modalities = expand_modalities

    def verify(
        self,
        intent: ParsedSearchIntent,
        candidate: PaperCandidate,
        *,
        judgements: tuple[CriterionJudgement, ...] | None = None,
    ) -> VerificationResult:
        @cache
        def tokens(text: str) -> set[str]:
            if self.expand_modalities:
                text = re.sub(r"(?<=[A-Za-z])[-‐‑–](?=[A-Za-z])", " ", text)
            return set(self._tokens(text))

        def coverage(expected: str, evidence: str) -> float:
            expected_tokens = tokens(expected)
            return len(expected_tokens & tokens(evidence)) / max(1, len(expected_tokens))

        if judgements is None:
            judgements = tuple(
                self._judge(criterion, candidate, coverage) for criterion in intent.verification_criteria
            )
        relevance_queries = self._relevance_queries(intent)
        title_coverage = max(
            coverage(query, candidate.title) for query in relevance_queries
        )
        abstract_coverage = max(
            coverage(query, candidate.abstract or "") for query in relevance_queries
        )
        lexical_score = min(
            1.0,
            max(
                title_coverage,
                0.7 * title_coverage + 0.3 * abstract_coverage,
            ),
        )
        band = self._band(judgements, lexical_score)
        score = self._score(judgements, lexical_score)
        reasons = self._reasons(judgements, title_coverage, abstract_coverage)
        return VerificationResult(
            candidate_id=candidate.id,
            band=band,
            score=score,
            judgements=judgements,
            reasons=reasons,
        )

    def _judge(
        self,
        criterion: VerificationCriterion,
        candidate: PaperCandidate,
        coverage: Callable[[str, str], float],
    ) -> CriterionJudgement:
        if criterion.kind is CriterionKind.YEAR:
            return self._judge_year(criterion, candidate)
        if criterion.kind is CriterionKind.CITATION_COUNT:
            return self._judge_citation_count(criterion, candidate)
        if criterion.kind is CriterionKind.PUBLICATION_TYPE:
            return self._judge_publication_type(criterion, candidate)
        if criterion.kind is CriterionKind.AUTHOR:
            return self._judge_author(criterion, candidate)
        if criterion.kind is CriterionKind.VENUE:
            return self._judge_venue(criterion, candidate)
        if criterion.kind is CriterionKind.EXCLUSION:
            return self._judge_exclusion(criterion, candidate)
        if criterion.kind is CriterionKind.QUALITY:
            return self._unknown(criterion, "Quality ranking metadata is unavailable")
        if criterion.kind in _TEXT_KINDS:
            return self._judge_text(criterion, candidate, coverage)
        return self._unknown(criterion, "No deterministic verifier is available")

    def _judge_year(
        self,
        criterion: VerificationCriterion,
        candidate: PaperCandidate,
    ) -> CriterionJudgement:
        if candidate.year is None:
            return self._unknown(criterion, "Publication year is unavailable")
        start_text, end_text = criterion.value.split(":", maxsplit=1)
        start = int(start_text) if start_text else None
        end = int(end_text) if end_text else None
        matches = (start is None or candidate.year >= start) and (
            end is None or candidate.year <= end
        )
        verdict = CriterionVerdict.SUPPORT if matches else CriterionVerdict.CONTRADICT
        reason = (
            f"Publication year {candidate.year} satisfies {criterion.value}"
            if matches
            else f"Publication year {candidate.year} conflicts with {criterion.value}"
        )
        return self._judgement(criterion, verdict, reason, "METADATA")

    def _judge_publication_type(
        self,
        criterion: VerificationCriterion,
        candidate: PaperCandidate,
    ) -> CriterionJudgement:
        inferred = self._publication_types(candidate)
        required = criterion.value.casefold()
        if not inferred:
            return self._unknown(criterion, "Publication type metadata is unavailable")
        if required in inferred:
            return self._judgement(
                criterion,
                CriterionVerdict.SUPPORT,
                f"Metadata identifies the work as {required}",
                "METADATA",
            )
        if required in {"journal", "conference"} and not inferred.intersection({"journal", "conference"}):
            return self._unknown(criterion, "Venue type metadata is unavailable")
        return self._judgement(
            criterion,
            CriterionVerdict.CONTRADICT,
            f"Metadata identifies {', '.join(sorted(inferred))}, not {required}",
            "METADATA",
        )

    def _judge_citation_count(
        self,
        criterion: VerificationCriterion,
        candidate: PaperCandidate,
    ) -> CriterionJudgement:
        if candidate.citation_count is None:
            return self._unknown(criterion, "Citation count metadata is unavailable")
        minimum = int(criterion.value)
        matches = candidate.citation_count >= minimum
        return self._judgement(
            criterion,
            CriterionVerdict.SUPPORT if matches else CriterionVerdict.CONTRADICT,
            (
                f"Citation count {candidate.citation_count} satisfies minimum {minimum}"
                if matches
                else f"Citation count {candidate.citation_count} is below minimum {minimum}"
            ),
            "METADATA",
        )

    def _judge_author(
        self,
        criterion: VerificationCriterion,
        candidate: PaperCandidate,
    ) -> CriterionJudgement:
        if not candidate.authors:
            return self._unknown(criterion, "Author metadata is unavailable")
        expected = normalize_title(criterion.value)
        authors = {normalize_title(author) for author in candidate.authors}
        matches = expected in authors or (
            len(expected.split()) == 1
            and any(expected in author.split() for author in authors)
        )
        return self._judgement(
            criterion,
            CriterionVerdict.SUPPORT if matches else CriterionVerdict.CONTRADICT,
            (
                f"Author metadata includes {criterion.value}"
                if matches
                else f"Author metadata does not include {criterion.value}"
            ),
            "METADATA",
        )

    def _judge_venue(
        self,
        criterion: VerificationCriterion,
        candidate: PaperCandidate,
    ) -> CriterionJudgement:
        if candidate.venue is None:
            return self._unknown(criterion, "Venue metadata is unavailable")
        expected = normalize_venue_name(criterion.value)
        actual = normalize_venue_name(candidate.venue)
        matches = actual == expected
        return self._judgement(
            criterion,
            CriterionVerdict.SUPPORT if matches else CriterionVerdict.CONTRADICT,
            (
                f"Venue metadata matches {criterion.value}"
                if matches
                else f"Venue {candidate.venue} conflicts with {criterion.value}"
            ),
            "METADATA",
        )

    def _judge_exclusion(
        self,
        criterion: VerificationCriterion,
        candidate: PaperCandidate,
    ) -> CriterionJudgement:
        value = criterion.value.casefold()
        text = normalize_title(f"{candidate.title} {candidate.abstract or ''}")
        excluded = value == "review" and any(term in text for term in _REVIEW_TERMS)
        if excluded:
            return self._judgement(
                criterion,
                CriterionVerdict.CONTRADICT,
                "Title or abstract explicitly identifies a review or survey",
                "ABSTRACT" if candidate.abstract else "METADATA",
            )
        return self._unknown(
            criterion,
            "Available evidence does not prove or disprove the exclusion",
        )

    def _judge_text(
        self,
        criterion: VerificationCriterion,
        candidate: PaperCandidate,
        coverage: Callable[[str, str], float],
    ) -> CriterionJudgement:
        title = candidate.title
        abstract = candidate.abstract
        if self.expand_modalities and abstract:
            # Indexes sometimes include a translator or summary generator credit.
            abstract = re.sub(r"^\s*[\w.-]+\s+(?:said|sanoi|dijo|a dit)\s*:\s*", "", abstract, flags=re.I)
            abstract = re.sub(
                r"\(?\b(?:abstract|summary|translation) (?:generated|translated|written)"
                r" by [^.!?\n]{1,120}\)?[.]?\s*$",
                "",
                abstract,
                flags=re.I,
            )
        value = criterion.value
        if self.expand_modalities and criterion.kind is CriterionKind.TOPIC:
            if value.casefold() in {"affective computing", "情感计算"}:
                subtopic = re.search(
                    r"\b(?:multimodal sentiment analysis|emotion recognition)\b", title, re.I
                )
                if subtopic:
                    return self._judgement(
                        criterion,
                        CriterionVerdict.SUPPORT,
                        f"Title identifies affective computing subtopic: {subtopic[0]}",
                        "METADATA",
                    )

            def normalize_depression_task(text: str) -> str:
                return re.sub(r"\bdepression (?:detection|recognition)\b",
                              "depression detection", text, flags=re.IGNORECASE)

            value = normalize_depression_task(value)
            title = normalize_depression_task(title)
            if abstract is not None:
                abstract = normalize_depression_task(abstract)
        if self.expand_modalities and criterion.kind is CriterionKind.MODALITY:
            aliases = {
                "speech": r"\b(?:voice|spoken (?:audio|language)|(?:interview|speech) audio)\b|语音",
                "text": r"\b(?:textual|transcripts?|transcriptions?|written text)\b|文本|转录",
            }
            name = normalize_title(criterion.value)
            if pattern := aliases.get({"语音": "speech", "文本": "text"}.get(name, name)):
                title = re.sub(pattern, f" {name} ", title, flags=re.IGNORECASE)
                if abstract is not None:
                    abstract = re.sub(pattern, f" {name} ", abstract, flags=re.IGNORECASE)
        title_coverage = coverage(value, title)
        if title_coverage >= 0.75:
            return self._judgement(
                criterion,
                CriterionVerdict.SUPPORT,
                f"Title lexical coverage is {title_coverage:.2f}",
                "METADATA",
            )
        if abstract is None:
            return self._unknown(
                criterion,
                "Title is insufficient and abstract is unavailable",
            )
        evidence = f"{title} {abstract}"
        evidence_coverage = coverage(value, evidence)
        if evidence_coverage >= 0.75:
            verdict = CriterionVerdict.SUPPORT
        elif evidence_coverage >= 0.4:
            verdict = CriterionVerdict.PARTIAL_SUPPORT
        else:
            return self._unknown(
                criterion,
                "The phrase was not found reliably in the title or abstract",
            )
        return self._judgement(
            criterion,
            verdict,
            f"Title and abstract lexical coverage is {evidence_coverage:.2f}",
            "ABSTRACT",
        )

    @staticmethod
    def _band(
        judgements: tuple[CriterionJudgement, ...],
        lexical_score: float,
    ) -> RelevanceBand:
        if any(item.verdict is CriterionVerdict.CONTRADICT for item in judgements):
            return RelevanceBand.EXCLUDED
        if any(
            item.kind in _HARD_METADATA_KINDS
            and item.verdict is CriterionVerdict.UNKNOWN
            for item in judgements
        ):
            return RelevanceBand.PENDING_VERIFICATION
        if judgements and all(item.verdict is CriterionVerdict.SUPPORT for item in judgements):
            return RelevanceBand.HIGH
        if any(
            item.verdict in {CriterionVerdict.SUPPORT, CriterionVerdict.PARTIAL_SUPPORT}
            for item in judgements
        ):
            return RelevanceBand.PARTIAL
        if judgements:
            return RelevanceBand.PENDING_VERIFICATION
        if lexical_score >= 0.6:
            return RelevanceBand.HIGH
        if lexical_score >= 0.25:
            return RelevanceBand.PARTIAL
        return RelevanceBand.PENDING_VERIFICATION

    @staticmethod
    def _score(
        judgements: tuple[CriterionJudgement, ...],
        lexical_score: float,
    ) -> float:
        if not judgements:
            return lexical_score
        weights = {
            CriterionVerdict.SUPPORT: 1.0,
            CriterionVerdict.PARTIAL_SUPPORT: 0.6,
            CriterionVerdict.UNKNOWN: 0.25,
            CriterionVerdict.CONTRADICT: 0.0,
        }
        criterion_score = sum(weights[item.verdict] for item in judgements) / len(judgements)
        return min(1.0, 0.7 * criterion_score + 0.3 * lexical_score)

    @staticmethod
    def _reasons(
        judgements: tuple[CriterionJudgement, ...],
        title_coverage: float,
        abstract_coverage: float,
    ) -> tuple[str, ...]:
        reasons = [item.reason for item in judgements]
        if title_coverage > 0:
            reasons.append(f"Title query-term coverage: {title_coverage:.2f}")
        elif abstract_coverage > 0:
            reasons.append(f"Abstract query-term coverage: {abstract_coverage:.2f}")
        return tuple(reasons) or ("No explicit supporting evidence was found",)

    @staticmethod
    def _relevance_queries(intent: ParsedSearchIntent) -> tuple[str, ...]:
        queries = tuple(
            dict.fromkeys(
                value
                for value in (
                    intent.semantic_query,
                    *intent.topics,
                    *intent.methods,
                    *intent.datasets,
                    *intent.modalities,
                    *(
                        query.text
                        for query in intent.generated_queries
                        if query.purpose is not QueryPurpose.PRIMARY
                    ),
                )
                if value
            )
        )
        return queries or (intent.original_query,)

    @staticmethod
    def _tokens(text: str) -> Iterable[str]:
        normalized = normalize_title(text)
        for token in re.findall(r"[a-z][a-z0-9]*|[\u4e00-\u9fff]{2,}", normalized):
            if token not in _STOP_WORDS:
                yield token

    @staticmethod
    def _publication_types(candidate: PaperCandidate) -> set[str]:
        venue = normalize_title(candidate.venue or "")
        title = normalize_title(candidate.title)
        inferred = {candidate.venue_type} if candidate.venue_type in {"journal", "conference"} else set()
        if "journal" in venue:
            inferred.add("journal")
        if "conference" in venue or "proceedings" in venue:
            inferred.add("conference")
        if any(term in title for term in _REVIEW_TERMS):
            inferred.add("review")
        return inferred

    @staticmethod
    def _unknown(
        criterion: VerificationCriterion,
        reason: str,
    ) -> CriterionJudgement:
        return DeterministicVerifier._judgement(
            criterion,
            CriterionVerdict.UNKNOWN,
            reason,
            "METADATA",
        )

    @staticmethod
    def _judgement(
        criterion: VerificationCriterion,
        verdict: CriterionVerdict,
        reason: str,
        evidence_level: str,
    ) -> CriterionJudgement:
        return CriterionJudgement(
            criterion_id=criterion.criterion_id,
            kind=criterion.kind,
            value=criterion.value,
            verdict=verdict,
            reason=reason,
            evidence_level=evidence_level,
        )
