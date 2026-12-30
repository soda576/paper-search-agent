import re
from collections.abc import Iterable
from dataclasses import dataclass

from paper_search.models import CreateSearch
from paper_search.planning.models import PlanningWarning, QualityConstraint, QualitySystem


@dataclass(frozen=True)
class ParsedConstraints:
    year_from: int | None
    year_to: int | None
    citation_count_min: int | None
    publication_types: tuple[str, ...]
    exclusions: tuple[str, ...]
    quality_constraints: tuple[QualityConstraint, ...]
    warnings: tuple[PlanningWarning, ...]


class DeterministicConstraintParser:
    _EXCLUSION_PATTERNS = (
        (r"排除\s*综述", "review"),
        (r"不包括\s*综述", "review"),
        (r"excluding\s+reviews?", "review"),
        (r"without\s+review\s+papers?", "review"),
    )
    _PUBLICATION_TYPE_PATTERNS = (
        (r"综述|reviews?", "review"),
        (r"期刊|journals?", "journal"),
        (r"会议|conferences?", "conference"),
        (r"预印本|preprints?", "preprint"),
    )

    def __init__(self, *, reference_year: int) -> None:
        self.reference_year = reference_year

    def parse(self, command: CreateSearch) -> ParsedConstraints:
        query = command.query
        if command.desktop_mode == "local" and re.fullmatch(
            r"(?:(?:arxiv|doi):\s*|https?://(?:arxiv\.org/(?:abs|pdf)/|(?:dx\.)?doi\.org/))?"
            r"(?:\d{4}\.\d{4,5}(?:v\d+)?(?:\.pdf)?|[a-z.-]+/\d{7}(?:v\d+)?|10\.\d{4,9}/\S+)",
            query.strip(),
            re.IGNORECASE,
        ):
            query = ""
        parsed_from, parsed_to, year_warnings = self._parse_years(
            query, directional=bool(command.desktop_mode and not command.competition_mode)
        )
        year_from = command.year_from if command.year_from is not None else parsed_from
        year_to = command.year_to if command.year_to is not None else parsed_to
        publication_types = self._parse_publication_types(command.query)
        exclusions = self._parse_exclusions(command.query)
        citation_count_min = self._parse_citation_count(command.query)
        quality_constraints, quality_warnings = self._parse_quality(command.query)
        warnings = (*year_warnings, *quality_warnings)
        if year_from is not None and year_to is not None and year_from > year_to:
            warnings = (
                *warnings,
                PlanningWarning(
                    code="YEAR_RANGE_INVALID",
                    detail="year_from is greater than year_to",
                    original_text=command.query,
                ),
            )
        return ParsedConstraints(
            year_from=year_from,
            year_to=year_to,
            citation_count_min=citation_count_min,
            publication_types=publication_types,
            exclusions=exclusions,
            quality_constraints=quality_constraints,
            warnings=warnings,
        )

    @staticmethod
    def _parse_citation_count(query: str) -> int | None:
        patterns = (
            (r"(?:more\s+than|over|>)\s*(\d+)\s+citations?", 1),
            (r"(?:at\s+least|>=|≥)\s*(\d+)\s+citations?", 0),
            (r"(?:被引|引用次数)\s*(?:超过|大于|>)\s*(\d+)", 1),
            (r"(?:被引|引用次数)\s*(?:至少|不少于|>=|≥)\s*(\d+)", 0),
        )
        for pattern, increment in patterns:
            if match := re.search(pattern, query, flags=re.IGNORECASE):
                return int(match[1]) + increment
        return None

    def _parse_years(
        self,
        query: str,
        *,
        directional: bool = False,
    ) -> tuple[int | None, int | None, tuple[PlanningWarning, ...]]:
        if re.search(r"今年|(?:this|current)\s+year", query, flags=re.IGNORECASE):
            return self.reference_year, self.reference_year, ()

        range_patterns = (
            r"(?P<start>\d{4})\s*(?:至|到|-|–|—)\s*(?P<end>\d{4})",
            r"from\s+(?P<start>\d{4})\s+to\s+(?P<end>\d{4})",
        )
        for pattern in range_patterns:
            if match := re.search(pattern, query, flags=re.IGNORECASE):
                return int(match["start"]), int(match["end"]), ()

        if directional:
            after = re.search(
                r"\bafter\s+((?:19|20)\d{2})\b|((?:19|20)\d{2})\s*年?(?:之后|以后|后)", query, re.I
            )
            before = re.search(
                r"\bbefore\s+((?:19|20)\d{2})\b|((?:19|20)\d{2})\s*年?(?:之前|以前|前)", query, re.I
            )
            if after or before:
                return (
                    int(after[1] or after[2]) + 1 if after else None,
                    int(before[1] or before[2]) - 1 if before else None,
                    (),
                )

        lower_bound_patterns = (
            r"(?P<start>\d{4})\s*年?以来",
            r"since\s+(?P<start>\d{4})",
            r"from\s+(?P<start>\d{4})",
        )
        for pattern in lower_bound_patterns:
            if match := re.search(pattern, query, flags=re.IGNORECASE):
                return int(match["start"]), None, ()

        recent_patterns = (
            r"近\s*(?P<count>\d+)\s*年",
            r"(?:from\s+the\s+)?(?:last|past)\s+(?P<count>\d+)\s+years?",
        )
        for pattern in recent_patterns:
            if match := re.search(pattern, query, flags=re.IGNORECASE):
                count = int(match["count"])
                return self.reference_year - count + 1, self.reference_year, ()

        standalone_years = {
            int(value)
            for value in re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", query)
            if int(value) <= self.reference_year + 1
        }
        if len(standalone_years) == 1:
            year = standalone_years.pop()
            return year, year, ()
        return None, None, ()

    def _parse_publication_types(self, query: str) -> tuple[str, ...]:
        positive_query = query
        for pattern, _ in self._EXCLUSION_PATTERNS:
            positive_query = re.sub(pattern, " ", positive_query, flags=re.IGNORECASE)
        return self._collect_normalized(positive_query, self._PUBLICATION_TYPE_PATTERNS)

    def _parse_exclusions(self, query: str) -> tuple[str, ...]:
        return self._collect_normalized(query, self._EXCLUSION_PATTERNS)

    def _parse_quality(
        self,
        query: str,
    ) -> tuple[tuple[QualityConstraint, ...], tuple[PlanningWarning, ...]]:
        matches: list[tuple[int, QualityConstraint, PlanningWarning | None]] = []
        zone_names = {"一": "1", "二": "2", "三": "3", "四": "4"}

        for match in re.finditer(r"中科院\s*([一二三四1-4])区(\s*及以上)?", query):
            zone = zone_names.get(match[1], match[1])
            level = f"{zone}_or_better" if match[2] else zone
            matches.append((match.start(), self._quality(QualitySystem.CAS, level, match[0]), None))

        for match in re.finditer(
            r"JCR\s*Q([1-4])(\s*(?:及以上|or\s+better|\+))?",
            query,
            flags=re.IGNORECASE,
        ):
            level = f"Q{match[1]}_or_better" if match[2] else f"Q{match[1]}"
            matches.append((match.start(), self._quality(QualitySystem.JCR, level, match[0]), None))

        for match in re.finditer(r"CCF\s*([ABC])(?=\b|[\u4e00-\u9fff])", query, flags=re.IGNORECASE):
            matches.append(
                (match.start(), self._quality(QualitySystem.CCF, match[1].upper(), match[0]), None)
            )

        for match in re.finditer(
            r"CiteScore(?:\s*(?:>=|≥|at\s+least)?\s*(\d+(?:\.\d+)?))?",
            query,
            flags=re.IGNORECASE,
        ):
            level = f">={match[1]}" if match[1] else "explicit"
            matches.append(
                (match.start(), self._quality(QualitySystem.CITESCORE, level, match[0]), None)
            )

        for match in re.finditer(r"顶刊|高水平期刊|top\s+venue", query, flags=re.IGNORECASE):
            warning = PlanningWarning(
                code="QUALITY_SYSTEM_UNKNOWN",
                detail="quality wording does not name a supported ranking system",
                original_text=match[0],
            )
            matches.append(
                (
                    match.start(),
                    self._quality(QualitySystem.UNKNOWN, "unspecified", match[0]),
                    warning,
                )
            )

        constraints: list[QualityConstraint] = []
        warnings: list[PlanningWarning] = []
        seen: set[tuple[QualitySystem, str]] = set()
        for _, constraint, warning in sorted(matches, key=lambda item: item[0]):
            key = (constraint.system, constraint.level)
            if key in seen:
                continue
            seen.add(key)
            constraints.append(constraint)
            if warning is not None:
                warnings.append(warning)
        return tuple(constraints), tuple(warnings)

    @staticmethod
    def _collect_normalized(
        query: str,
        patterns: Iterable[tuple[str, str]],
    ) -> tuple[str, ...]:
        matches: list[tuple[int, str]] = []
        for pattern, normalized in patterns:
            matches.extend(
                (match.start(), normalized)
                for match in re.finditer(pattern, query, flags=re.IGNORECASE)
            )
        values: list[str] = []
        for _, value in sorted(matches):
            if value not in values:
                values.append(value)
        return tuple(values)

    @staticmethod
    def _quality(system: QualitySystem, level: str, original_text: str) -> QualityConstraint:
        return QualityConstraint(system=system, level=level, original_text=original_text)
