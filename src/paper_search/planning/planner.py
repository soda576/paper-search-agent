from paper_search.models import CreateSearch
from paper_search.planning.models import (
    CriterionKind,
    GeneratedQuery,
    ParsedSearchIntent,
    PlanningWarning,
    QueryPurpose,
    VerificationCriterion,
)
from paper_search.planning.parser import DeterministicConstraintParser, ParsedConstraints
from paper_search.planning.provider import QueryAnalysisProviderError
from paper_search.planning.query_generator import (
    DeterministicQueryGenerator,
    QueryAugmentation,
    QueryAugmenter,
    detect_query_language,
)
from paper_search.planning.task_router import QueryTaskRouter


class QueryPlanner:
    def __init__(
        self,
        *,
        reference_year: int,
        augmenter: QueryAugmenter | None = None,
        deep_only_augmentation: bool = False,
    ) -> None:
        self.parser = DeterministicConstraintParser(reference_year=reference_year)
        self.augmenter = augmenter
        self.deep_only_augmentation = deep_only_augmentation
        self.generator = DeterministicQueryGenerator()
        self.task_router = QueryTaskRouter()

    @staticmethod
    def build_verification_criteria(
        parsed: ParsedConstraints,
        augmentation: QueryAugmentation,
    ) -> tuple[VerificationCriterion, ...]:
        values: list[tuple[CriterionKind, str]] = []
        year_from = parsed.year_from if parsed.year_from is not None else augmentation.year_from
        year_to = parsed.year_to if parsed.year_to is not None else augmentation.year_to
        if year_from is not None or year_to is not None:
            values.append((CriterionKind.YEAR, f"{year_from or ''}:{year_to or ''}"))
        citation_count_min = (
            parsed.citation_count_min
            if parsed.citation_count_min is not None
            else augmentation.citation_count_min
        )
        if citation_count_min is not None:
            values.append((CriterionKind.CITATION_COUNT, str(citation_count_min)))
        values.extend(
            (CriterionKind.PUBLICATION_TYPE, value)
            for value in dict.fromkeys((*parsed.publication_types, *augmentation.publication_types))
        )
        values.extend(
            (CriterionKind.EXCLUSION, value)
            for value in dict.fromkeys((*parsed.exclusions, *augmentation.exclusions))
        )
        values.extend(
            (CriterionKind.QUALITY, f"{value.system.value}:{value.level}")
            for value in parsed.quality_constraints
        )
        fields = (
            (CriterionKind.AUTHOR, augmentation.authors),
            (CriterionKind.VENUE, augmentation.venues),
            (CriterionKind.TOPIC, augmentation.topics),
            (CriterionKind.METHOD, augmentation.methods),
            (CriterionKind.DATASET, augmentation.datasets),
            (CriterionKind.MODALITY, augmentation.modalities),
        )
        for kind, field_values in fields:
            values.extend((kind, value) for value in field_values)
        return tuple(
            VerificationCriterion(
                criterion_id=f"c{index}",
                kind=kind,
                value=value,
            )
            for index, (kind, value) in enumerate(values)
        )

    async def plan(self, command: CreateSearch) -> ParsedSearchIntent:
        reference_date = command.reference_date or command.published_before
        if reference_date is not None:
            self.parser.reference_year = reference_date.year
            if self.augmenter is not None and hasattr(self.augmenter, "reference_date"):
                self.augmenter.reference_date = reference_date
        parsed = self.parser.parse(command)
        primary = GeneratedQuery(
            query_id="q0",
            text=command.query,
            language=detect_query_language(command.query),
            purpose=QueryPurpose.PRIMARY,
        )
        intent = ParsedSearchIntent(
            original_query=command.query,
            year_from=parsed.year_from,
            year_to=parsed.year_to,
            published_before=command.published_before,
            citation_count_min=parsed.citation_count_min,
            publication_types=parsed.publication_types,
            exclusions=parsed.exclusions,
            quality_constraints=parsed.quality_constraints,
            generated_queries=(primary,),
            warnings=parsed.warnings,
        )
        augmentation = QueryAugmentation()
        should_augment = self.augmenter is not None and (
            command.use_crawler
            or command.use_supervisor
            or command.competition_mode
            or not self.deep_only_augmentation
        )
        if should_augment:
            try:
                augmentation = await self.augmenter.augment(intent)
            except QueryAnalysisProviderError as error:
                warning = PlanningWarning(
                    code="QUERY_AUGMENTATION_FAILED",
                    detail="query augmentation provider request failed",
                    original_text=command.query,
                    error_type=error.error_type,
                    http_status=error.http_status,
                    attempt_number=error.attempt_number,
                    model=error.model,
                    safe_error_code=error.safe_error_code,
                )
                intent = intent.model_copy(update={"warnings": (*intent.warnings, warning)})
            except Exception:
                warning = PlanningWarning(
                    code="QUERY_AUGMENTATION_FAILED",
                    detail="query augmentation provider request failed",
                    original_text=command.query,
                    error_type="UNEXPECTED",
                    safe_error_code="QUERY_AUGMENTATION_UNEXPECTED",
                )
                intent = intent.model_copy(update={"warnings": (*intent.warnings, warning)})
        year_from = parsed.year_from if parsed.year_from is not None else augmentation.year_from
        year_to = parsed.year_to if parsed.year_to is not None else augmentation.year_to
        citation_count_min = (
            parsed.citation_count_min
            if parsed.citation_count_min is not None
            else augmentation.citation_count_min
        )
        publication_types = tuple(
            dict.fromkeys((*parsed.publication_types, *augmentation.publication_types))
        )
        exclusions = tuple(dict.fromkeys((*parsed.exclusions, *augmentation.exclusions)))
        intent = intent.model_copy(
            update={
                "semantic_query": augmentation.semantic_query,
                "topics": augmentation.topics,
                "methods": augmentation.methods,
                "datasets": augmentation.datasets,
                "modalities": augmentation.modalities,
                "authors": augmentation.authors,
                "venues": augmentation.venues,
                "year_from": year_from,
                "year_to": year_to,
                "citation_count_min": citation_count_min,
                "publication_types": publication_types,
                "exclusions": exclusions,
                "verification_criteria": self.build_verification_criteria(
                    parsed, augmentation
                ),
                "analysis_trace": augmentation.analysis_trace,
            }
        )
        intent = intent.model_copy(
            update={
                "task_type": self.task_router.classify(
                    intent,
                    augmentation.task_type,
                )
            }
        )
        return intent.model_copy(
            update={"generated_queries": self.generator.generate(intent, augmentation)}
        )
