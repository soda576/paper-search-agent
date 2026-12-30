from paper_search.planning.models import (
    CriterionKind,
    GeneratedQuery,
    ParsedSearchIntent,
    QueryLanguage,
    QueryPurpose,
    VerificationCriterion,
)
from paper_search.verification.models import CriterionVerdict, RelevanceBand
from paper_search.verification.verifier import DeterministicVerifier
from tests.ranking.test_pre_ranker import candidate


def intent_with(*criteria: VerificationCriterion) -> ParsedSearchIntent:
    query = "graph attention networks from 2023 to 2025"
    return ParsedSearchIntent(
        original_query=query,
        year_from=2023,
        year_to=2025,
        verification_criteria=criteria,
        generated_queries=(
            GeneratedQuery(
                query_id="q0",
                text=query,
                language=QueryLanguage.EN,
                purpose=QueryPurpose.PRIMARY,
            ),
        ),
    )


def test_year_metadata_supports_or_excludes_candidate() -> None:
    criterion = VerificationCriterion(
        criterion_id="c0",
        kind=CriterionKind.YEAR,
        value="2023:2025",
    )
    verifier = DeterministicVerifier()

    matching = verifier.verify(intent_with(criterion), candidate(year=2024))
    mismatching = verifier.verify(intent_with(criterion), candidate(year=2020))

    assert matching.judgements[0].verdict is CriterionVerdict.SUPPORT
    assert matching.band is RelevanceBand.HIGH
    assert mismatching.judgements[0].verdict is CriterionVerdict.CONTRADICT
    assert mismatching.band is RelevanceBand.EXCLUDED


def test_citation_count_is_a_hard_metadata_constraint() -> None:
    criterion = VerificationCriterion(
        criterion_id="c0",
        kind=CriterionKind.CITATION_COUNT,
        value="51",
    )
    verifier = DeterministicVerifier()

    matching = verifier.verify(
        intent_with(criterion),
        candidate().model_copy(update={"citation_count": 75}),
    )
    mismatching = verifier.verify(
        intent_with(criterion),
        candidate().model_copy(update={"citation_count": 50}),
    )

    assert matching.judgements[0].verdict is CriterionVerdict.SUPPORT
    assert mismatching.judgements[0].verdict is CriterionVerdict.CONTRADICT
    assert mismatching.band is RelevanceBand.EXCLUDED


def test_missing_abstract_never_claims_textual_support() -> None:
    criterion = VerificationCriterion(
        criterion_id="c0",
        kind=CriterionKind.METHOD,
        value="graph attention",
    )
    intent = intent_with(criterion).model_copy(update={"year_from": None, "year_to": None})

    result = DeterministicVerifier().verify(
        intent,
        candidate(title="Neural architectures", abstract=None),
    )

    assert result.judgements[0].verdict is CriterionVerdict.UNKNOWN
    assert result.band is RelevanceBand.PENDING_VERIFICATION


def test_title_can_support_textual_criterion_without_abstract() -> None:
    criterion = VerificationCriterion(
        criterion_id="c0",
        kind=CriterionKind.TOPIC,
        value="multimodal emotion recognition",
    )

    result = DeterministicVerifier().verify(
        intent_with(criterion),
        candidate(
            title="Robust Multimodal Emotion Recognition",
            abstract=None,
        ),
    )

    assert result.judgements[0].verdict is CriterionVerdict.SUPPORT
    assert result.judgements[0].evidence_level == "METADATA"
    assert result.band is RelevanceBand.HIGH


def test_abstract_can_support_an_explicit_method() -> None:
    criterion = VerificationCriterion(
        criterion_id="c0",
        kind=CriterionKind.METHOD,
        value="graph attention",
    )
    intent = intent_with(criterion).model_copy(update={"year_from": None, "year_to": None})

    result = DeterministicVerifier().verify(
        intent,
        candidate(
            title="Neural architectures",
            abstract="We introduce graph attention for representation learning.",
        ),
    )

    assert result.judgements[0].verdict is CriterionVerdict.SUPPORT
    assert result.judgements[0].evidence_level == "ABSTRACT"
    assert result.band is RelevanceBand.HIGH


def test_explicit_review_title_contradicts_review_exclusion() -> None:
    criterion = VerificationCriterion(
        criterion_id="c0",
        kind=CriterionKind.EXCLUSION,
        value="review",
    )
    intent = intent_with(criterion).model_copy(update={"year_from": None, "year_to": None})

    result = DeterministicVerifier().verify(
        intent,
        candidate(title="A Systematic Review of Graph Attention Networks"),
    )

    assert result.judgements[0].verdict is CriterionVerdict.CONTRADICT
    assert result.band is RelevanceBand.EXCLUDED


def test_quality_constraint_stays_unknown_without_quality_metadata() -> None:
    criterion = VerificationCriterion(
        criterion_id="c0",
        kind=CriterionKind.QUALITY,
        value="JCR:Q1",
    )
    intent = intent_with(criterion).model_copy(update={"year_from": None, "year_to": None})

    result = DeterministicVerifier().verify(intent, candidate())

    assert result.judgements[0].verdict is CriterionVerdict.UNKNOWN
    assert result.band is RelevanceBand.PENDING_VERIFICATION


def test_named_venue_is_a_hard_metadata_constraint() -> None:
    criterion = VerificationCriterion(
        criterion_id="c0",
        kind=CriterionKind.VENUE,
        value="Neurocomputing",
    )
    verifier = DeterministicVerifier()

    matching = verifier.verify(
        intent_with(criterion),
        candidate(venue="Neurocomputing"),
    )
    mismatching = verifier.verify(
        intent_with(criterion),
        candidate(venue="IEEE Transactions on Pattern Analysis and Machine Intelligence"),
    )
    missing = verifier.verify(intent_with(criterion), candidate(venue=None))

    assert matching.judgements[0].verdict is CriterionVerdict.SUPPORT
    assert mismatching.judgements[0].verdict is CriterionVerdict.CONTRADICT
    assert mismatching.band is RelevanceBand.EXCLUDED
    assert missing.judgements[0].verdict is CriterionVerdict.UNKNOWN
    assert missing.band is RelevanceBand.PENDING_VERIFICATION


def test_named_venue_accepts_canonical_alias() -> None:
    criterion = VerificationCriterion(
        criterion_id="c0",
        kind=CriterionKind.VENUE,
        value="NeurIPS",
    )

    result = DeterministicVerifier().verify(
        intent_with(criterion),
        candidate(venue="Advances in Neural Information Processing Systems"),
    )

    assert result.judgements[0].verdict is CriterionVerdict.SUPPORT


def test_surname_only_author_constraint_matches_full_author_name() -> None:
    criterion = VerificationCriterion(
        criterion_id="c0",
        kind=CriterionKind.AUTHOR,
        value="Lewis",
    )
    paper = candidate().model_copy(update={"authors": ("Mike Lewis", "Yinhan Liu")})

    result = DeterministicVerifier().verify(intent_with(criterion), paper)

    assert result.judgements[0].verdict is CriterionVerdict.SUPPORT
    assert result.band is RelevanceBand.HIGH


def test_generated_title_query_verifies_mixed_language_exact_title() -> None:
    original = "Generative Adversarial Networks 生成对抗网络"
    intent = ParsedSearchIntent(
        original_query=original,
        generated_queries=(
            GeneratedQuery(
                query_id="q0",
                text=original,
                language=QueryLanguage.MIXED,
                purpose=QueryPurpose.PRIMARY,
            ),
            GeneratedQuery(
                query_id="q1",
                text="Generative Adversarial Networks",
                language=QueryLanguage.EN,
                purpose=QueryPurpose.TITLE,
            ),
        ),
    )

    result = DeterministicVerifier().verify(
        intent,
        candidate(title="Generative Adversarial Networks", abstract=None),
    )

    assert result.band is RelevanceBand.HIGH
    assert result.score == 1.0


def test_source_venue_type_survives_normalization_and_pooling():
    from paper_search.literature.candidate_pool import CandidatePool
    from paper_search.literature.providers.crossref import CrossrefSource
    from paper_search.literature.providers.openalex import OpenAlexSource

    title = "Multimodal sentiment analysis"
    record = CrossrefSource._normalize({"DOI": "10.1234/example", "title": [title],
        "container-title": ["Neurocomputing"], "type": "journal-article"})
    pool = CandidatePool()
    pool.add(OpenAlexSource._normalize({"title": title, "doi": "10.1234/example",
        "primary_location": {"source": {"display_name": "Neurocomputing"}}}), query_id="q0", rank=1)
    paper = pool.add(record, query_id="q1", rank=1)
    criteria = intent_with(
        VerificationCriterion(criterion_id="c0", kind="PUBLICATION_TYPE", value="journal"),
        VerificationCriterion(criterion_id="c1", kind="TOPIC", value="affective computing"),
    )
    verifier = DeterministicVerifier(expand_modalities=True)
    assert all(j.verdict is CriterionVerdict.SUPPORT for j in verifier.verify(criteria, paper).judgements)
    conference = paper.model_copy(update={"venue_type": "conference"})
    assert verifier.verify(criteria, conference).judgements[0].verdict is CriterionVerdict.CONTRADICT


def test_an_abstract_generator_credit_is_not_a_research_topic():
    criteria = intent_with(VerificationCriterion(criterion_id="c0", kind="TOPIC", value="ChatGPT"))
    for abstract in ("ChatGPT sanoi: The road was resurfaced.",
                     "We measured pavement durability. (Abstract generated by AI tool ChatGPT 4)"):
        paper = candidate(title="Pavement restoration", abstract=abstract)
        assert (
            DeterministicVerifier(expand_modalities=True).verify(criteria, paper).judgements[0].verdict
            is CriterionVerdict.UNKNOWN
        )
