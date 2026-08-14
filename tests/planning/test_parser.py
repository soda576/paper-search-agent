import pytest

from paper_search.models import CreateSearch
from paper_search.planning.models import QualitySystem
from paper_search.planning.parser import DeterministicConstraintParser


def test_parser_keeps_chinese_year_exclusion_and_cas_constraint() -> None:
    parser = DeterministicConstraintParser(reference_year=2026)
    parsed = parser.parse(
        CreateSearch(
            query="查找2021至2025年语音和文本多模态抑郁识别论文，排除综述，中科院二区及以上"
        )
    )

    assert (parsed.year_from, parsed.year_to) == (2021, 2025)
    assert parsed.exclusions == ("review",)
    assert parsed.quality_constraints[0].system is QualitySystem.CAS
    assert parsed.quality_constraints[0].level == "2_or_better"


def test_explicit_request_years_override_query_years() -> None:
    parser = DeterministicConstraintParser(reference_year=2026)
    parsed = parser.parse(
        CreateSearch(query="papers from 2018 to 2020", year_from=2022, year_to=2024)
    )

    assert (parsed.year_from, parsed.year_to) == (2022, 2024)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("papers with more than 50 citations", 51),
        ("papers with at least 50 citations", 50),
        ("被引超过50次的论文", 51),
        ("引用次数不少于50的论文", 50),
    ],
)
def test_parser_extracts_minimum_citation_count(
    query: str,
    expected: int,
) -> None:
    parsed = DeterministicConstraintParser(reference_year=2026).parse(
        CreateSearch(query=query)
    )

    assert parsed.citation_count_min == expected


def test_unknown_quality_wording_is_not_mapped_to_jcr_or_cas() -> None:
    parser = DeterministicConstraintParser(reference_year=2026)
    parsed = parser.parse(CreateSearch(query="查找多模态抑郁识别的顶刊论文"))

    assert parsed.quality_constraints[0].system is QualitySystem.UNKNOWN
    assert parsed.warnings[0].code == "QUALITY_SYSTEM_UNKNOWN"


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("papers from 2021 to 2025", (2021, 2025)),
        ("papers 2021-2025", (2021, 2025)),
        ("2021年以来的论文", (2021, None)),
        ("papers since 2021", (2021, None)),
        ("papers from 2021", (2021, None)),
        ("近5年的论文", (2022, 2026)),
        ("papers from the last 5 years", (2022, 2026)),
        ("给我找一下今年的论文", (2026, 2026)),
        ("find papers from the current year", (2026, 2026)),
        ("查找 2020 年的视觉模型论文", (2020, 2020)),
        ("find the 2019 biomedical paper", (2019, 2019)),
    ],
)
def test_parser_supports_required_year_expressions(
    query: str,
    expected: tuple[int | None, int | None],
) -> None:
    parsed = DeterministicConstraintParser(reference_year=2026).parse(CreateSearch(query=query))

    assert (parsed.year_from, parsed.year_to) == expected


def test_reversed_year_range_produces_warning() -> None:
    parsed = DeterministicConstraintParser(reference_year=2026).parse(
        CreateSearch(query="papers from 2025 to 2021")
    )

    assert parsed.warnings[0].code == "YEAR_RANGE_INVALID"


def test_repeated_exclusions_deduplicate_in_first_seen_order() -> None:
    parsed = DeterministicConstraintParser(reference_year=2026).parse(
        CreateSearch(query="excluding reviews and without review papers")
    )

    assert parsed.exclusions == ("review",)


def test_jcr_q2_never_produces_cas_constraint() -> None:
    parsed = DeterministicConstraintParser(reference_year=2026).parse(
        CreateSearch(query="multimodal depression papers in JCR Q2")
    )

    assert parsed.quality_constraints[0].system is QualitySystem.JCR
    assert all(item.system is not QualitySystem.CAS for item in parsed.quality_constraints)


def test_ccf_level_is_parsed_when_followed_by_chinese_venue_type() -> None:
    parsed = DeterministicConstraintParser(reference_year=2026).parse(
        CreateSearch(query="查找CCF A会议的知识图谱论文")
    )

    assert parsed.quality_constraints[0].system is QualitySystem.CCF
    assert parsed.quality_constraints[0].level == "A"


@pytest.mark.parametrize(
    ("query", "expected_type"),
    [
        ("journal papers", "journal"),
        ("会议论文", "conference"),
        ("recent preprint papers", "preprint"),
        ("综述论文", "review"),
    ],
)
def test_parser_normalizes_publication_types(query: str, expected_type: str) -> None:
    parsed = DeterministicConstraintParser(reference_year=2026).parse(CreateSearch(query=query))

    assert parsed.publication_types == (expected_type,)
