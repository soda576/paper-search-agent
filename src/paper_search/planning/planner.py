import re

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
    deterministic_search_variant,
)
from paper_search.planning.task_router import QueryTaskRouter
from paper_search.ranking.original_work import named_invention


def _description_terms(query: str) -> QueryAugmentation:
    if not re.search(r"[\u3400-\u9fff]", query) or "\n追加条件：" in query:
        return QueryAugmentation()
    # A name before “论文：” is usually the subject, followed by verification clues.
    subject = re.split(r"论文[：:]|[：:](?=[\u3400-\u9fff])", query)[0]
    subject = re.sub(r"(?:无需|不依赖|不需要|不使用|排除)[^，、。]*?(?=即可|[，、。]|$)", " ", subject)
    subject = re.sub(r"\b(?:ICML|CVPR|ECCV|ICCV|NIPS|NeurIPS|ACL|EMNLP|ICLR)\b", " ", subject, flags=re.I)
    phrases = re.findall(r"[A-Za-z][A-Za-z0-9+-]*(?:[ :]+[A-Za-z][A-Za-z0-9+-]*)*", subject)
    translated = [term for phrase, term in (
        ("图像分类", "image classification"), ("目标检测", "object detection"),
        ("实时", "real time"), ("集合预测", "set prediction"),
        ("图像分割", "image segmentation"), ("图像生成", "image generation"),
        ("语音识别", "speech recognition"), ("弱监督", "weak supervision"),
        ("对比学习", "contrastive learning"), ("视觉表征", "visual representations"),
        ("体渲染", "volume rendering"), ("新视角", "novel views"),
        ("扩散模型", "diffusion models"), ("潜空间", "latent"),
        ("非对称编码器", "asymmetric encoder"), ("图像块", "image patches"), ("自监督", "self-supervised"),
        ("机器翻译", "machine translation"), ("图神经网络", "graph neural networks"),
        ("文本分类", "text classification"), ("知识蒸馏", "knowledge distillation"),
    ) if phrase in subject]
    title_prefix = phrases and query.startswith(phrases[0]) and len(phrases[0].split()) >= 3
    if not translated and not title_prefix and not re.search(r"论文|文献|^查找.+[：:]", query):
        return QueryAugmentation()
    if not phrases and not translated:
        return QueryAugmentation()
    if len(phrases) > 1 and re.search(r"[A-Za-z][A-Za-z0-9+-]*\s*论文$", subject):
        domain = phrases[0] if not translated and len(phrases[0].split()) >= 2 else ""
        phrases = [f"{phrases[-1]} {domain}".strip()]
    terms = " ".join((*phrases[:1], *translated[:2]))
    return QueryAugmentation(semantic_query=terms, topics=(terms,))


def _desktop_terms(query: str) -> QueryAugmentation:
    """Use explicit bilingual terms when a model did not supply a search plan."""
    venue = re.search(
        r"(?:发表在|发表于|刊登于|收录于|在(?=[A-Za-z .-]+(?:期刊|杂志)))\s*"
        r"《?([A-Za-z][A-Za-z0-9 &.:-]{1,95}?)》?\s*(?=期刊|杂志|上的)",
        query,
    )
    venues = (venue[1].strip(),) if venue else ()
    if venue:
        query = query[:venue.start()] + query[venue.end():]
    named = named_invention(query)
    if named and "\n追加条件：" not in query:
        terms = named + (" attention" if "自注意力" in query else "")
        return QueryAugmentation(semantic_query=terms, topics=(named,), venues=venues)

    topics = []
    for pattern, term in (
        ("多模态情感分析", "multimodal sentiment analysis"),
        ("多模态情感识别", "multimodal emotion recognition"),
        ("情感计算", "affective computing"),
        ("情感分析", "sentiment analysis"),
        ("情绪识别|情感识别", "emotion recognition"),
        ("抑郁症?(?:检测|识别)", "depression detection"),
    ):
        if re.search(pattern, query):
            topics.append(term)
            query = re.sub(pattern, " ", query)
    modalities = ()
    if re.search(r"语音|音频", query) and "文本" in query and not re.search(r"或|排除|不含|不要", query):
        modalities = ("speech", "text")
    # A time-only follow-up should not turn the original English topic into a title lookup.
    if "\n追加条件：" in query or venues or topics or modalities:
        for part in query.split("\n追加条件："):
            part = re.sub(r"\b(?:since|after|before|from)\s+(?:19|20)\d{2}\b", "", part, flags=re.I)
            phrase = part.strip() if part.isascii() else deterministic_search_variant(part)
            if phrase and phrase.casefold() not in {"and", "text", "speech"}:
                topics.append(phrase)
    if venues and not topics and not modalities:
        topics.extend(_description_terms(query).topics)
    if not (venues or topics or modalities):
        return _description_terms(query)
    topics = list(dict.fromkeys(topics))
    terms = " ".join((*modalities, *topics))
    return QueryAugmentation(
        semantic_query=terms or None, topics=tuple(topics), modalities=modalities, venues=venues
    )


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
        use_planner = command.desktop_mode != "local" and not (
            command.desktop_mode == "balanced"
            and command.flash_assist is False
            and not command.competition_mode
        )
        should_augment = use_planner and self.augmenter is not None and (
            command.use_crawler
            or command.use_supervisor
            or command.competition_mode
            or command.desktop_mode is not None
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
        fallback = False
        if command.desktop_mode in {"balanced", "deep"} and not command.competition_mode:
            terms = _desktop_terms(command.query)
            if terms.venues and not augmentation.venues:
                augmentation = augmentation.model_copy(update={"venues": terms.venues})
            if terms.semantic_query and not (
                augmentation.semantic_query or augmentation.topics or augmentation.methods
                or augmentation.authors or augmentation.datasets or augmentation.modalities
                or augmentation.title_hint or augmentation.topic_queries or augmentation.translations
                or augmentation.method_queries or augmentation.dataset_queries
            ):
                fallback = True
                augmentation = augmentation.model_copy(update={
                    "topics": terms.topics,
                    "modalities": terms.modalities,
                    "semantic_query": terms.semantic_query,
                })
        if (
            command.desktop_mode
            and not command.competition_mode
            and (parsed.year_from is not None or parsed.year_to is not None)
        ):
            augmentation = augmentation.model_copy(
                update={"year_from": parsed.year_from, "year_to": parsed.year_to}
            )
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
                "title_hint": augmentation.title_hint if command.desktop_mode else None,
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
        if fallback:
            return intent
        return intent.model_copy(
            update={"generated_queries": self.generator.generate(intent, augmentation)}
        )
