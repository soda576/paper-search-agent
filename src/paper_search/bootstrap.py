from datetime import date

from paper_search.agents.crawler import (
    BoundedCrawler,
    OpenAICompatibleCrawlerProvider,
)
from paper_search.agents.supervisor import (
    BoundedSupervisor,
    OpenAICompatibleSupervisorProvider,
)
from paper_search.citations.expander import CitationExpander
from paper_search.citations.providers.semantic_scholar import (
    SemanticScholarCitationProvider,
)
from paper_search.config import Settings
from paper_search.literature.flash_recall import MODEL, FlashRecall
from paper_search.literature.providers.arxiv import ArxivSource
from paper_search.literature.providers.crossref import CrossrefSource
from paper_search.literature.providers.local_bm25 import LocalBm25Source
from paper_search.literature.providers.local_index import LocalIndexSource
from paper_search.literature.providers.openalex import OpenAlexSource
from paper_search.literature.providers.pubmed import PubMedSource
from paper_search.literature.providers.semantic_scholar import SemanticScholarSource
from paper_search.literature.providers.serper import SerperSource
from paper_search.literature.search_service import SearchService
from paper_search.literature.snapshots import (
    SnapshottingLiteratureSource,
    SourceSnapshotStore,
)
from paper_search.orchestration.search_controller import SearchController
from paper_search.orchestration.source_router import SourceRouter
from paper_search.planning.planner import QueryPlanner
from paper_search.planning.provider import OpenAICompatibleQueryAugmenter
from paper_search.planning.query_evolver import QueryEvolver
from paper_search.ranking.cross_encoder import (
    CrossEncoderReranker,
    FlagEmbeddingScorer,
)
from paper_search.ranking.evidence_reranker import EvidenceReranker
from paper_search.ranking.p15_final_ranker import build_p15_final_ranker
from paper_search.ranking.pre_ranker import PreRanker
from paper_search.repository import SearchRepository
from paper_search.verification.model_selector import (
    BoundedModelSelector,
    SelectorLimits,
)
from paper_search.verification.provider import OpenAICompatibleSelectorProvider
from paper_search.verification.verifier import DeterministicVerifier


def build_default_service(settings: Settings) -> SearchService:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    semantic_scholar = SemanticScholarSource(settings)
    arxiv = ArxivSource(settings)
    providers = {
        "crossref": CrossrefSource(settings),
        "openalex": OpenAlexSource(settings),
        "semantic_scholar": semantic_scholar,
        "arxiv": arxiv,
        "pubmed": PubMedSource(settings),
    }
    if settings.serper_api_key:
        providers["serper"] = SerperSource(settings, hydrator=arxiv)
    if settings.local_corpus_path is not None:
        if settings.local_corpus_path.suffix == ".sqlite3":
            providers["local_index"] = LocalIndexSource(
                settings.local_corpus_path, embedding_base_url=settings.research_embedding_base_url,
            )
        else:
            providers["local_bm25"] = LocalBm25Source(settings.local_corpus_path)
    if settings.source_snapshot_mode != "off":
        if settings.source_snapshot_dir is None:
            raise ValueError(
                "SOURCE_SNAPSHOT_DIR is required when snapshot mode is enabled"
            )
        snapshot_store = SourceSnapshotStore(settings.source_snapshot_dir)
        providers = {
            name: SnapshottingLiteratureSource(
                provider,
                snapshot_store,
                mode=settings.source_snapshot_mode,
                replay_failures=not settings.source_snapshot_retry_failures,
            )
            for name, provider in providers.items()
        }
    role_models = {
        "supervisor": settings.supervisor_model or settings.selector_model,
        "crawler": settings.crawler_model or settings.selector_model,
        "selector": settings.selector_model,
        "selector_review": (
            settings.selector_review_model
            or settings.supervisor_model
            or settings.selector_model
        ),
    }
    connection_values = (
        settings.selector_base_url,
        settings.selector_api_key,
    )
    if (
        any(connection_values) != all(connection_values)
        or (any(connection_values) and not any(role_models.values()))
        or (any(role_models.values()) and not all(connection_values))
    ):
        raise ValueError(
            "SELECTOR_BASE_URL and SELECTOR_API_KEY must be configured together "
            "with at least one role model"
        )
    model_selector = None
    review_selector = None
    query_evolver = None
    query_augmenter = None
    supervisor = None
    semantic_reranker = (
        CrossEncoderReranker(
            FlagEmbeddingScorer(settings.semantic_reranker_model),
            max_candidates=settings.semantic_reranker_max_candidates,
            output_limit=settings.semantic_reranker_output_limit,
        )
        if settings.semantic_reranker_model
        else None
    )
    if all(connection_values):
        connection_options = {
            "base_url": settings.selector_base_url,
            "api_key": settings.selector_api_key,
        }
        fast_connection_options = {
            **connection_options,
            "timeout_seconds": settings.selector_timeout_seconds,
        }
        strong_connection_options = {
            **connection_options,
            "timeout_seconds": settings.strong_model_timeout_seconds,
        }
        selector_model = role_models["selector"]
        crawler_model = role_models["crawler"]
        supervisor_model = role_models["supervisor"]
        selector_review_model = role_models["selector_review"]
        if selector_model is not None:
            model_selector = BoundedModelSelector(
                OpenAICompatibleSelectorProvider(
                    **fast_connection_options,
                    model=selector_model,
                    abstract_char_limit=3_000,
                ),
                limits=SelectorLimits(
                    max_candidates=100,
                    batch_size=10,
                    max_batches=10,
                    max_total_tokens=600_000,
                    max_batch_output_tokens=8_000,
                ),
            )
        if selector_review_model is not None:
            review_selector = BoundedModelSelector(
                OpenAICompatibleSelectorProvider(
                    **strong_connection_options,
                    model=selector_review_model,
                    abstract_char_limit=3_000,
                ),
                limits=SelectorLimits(
                    max_candidates=100,
                    batch_size=10,
                    max_batches=10,
                    max_total_tokens=200_000,
                    max_batch_output_tokens=8_000,
                ),
            )
        if crawler_model is not None:
            query_evolver = QueryEvolver(
                BoundedCrawler(
                    OpenAICompatibleCrawlerProvider(
                        **fast_connection_options,
                        model=crawler_model,
                    )
                )
            )
        if supervisor_model is not None:
            query_augmenter = OpenAICompatibleQueryAugmenter(
                **strong_connection_options,
                model=supervisor_model,
                max_output_tokens=4_000,
            )
            supervisor = BoundedSupervisor(
                OpenAICompatibleSupervisorProvider(
                    **strong_connection_options,
                    model=supervisor_model,
                ),
                max_output_tokens=4_000,
            )
    return SearchService(
        SearchRepository(str(settings.data_dir / "searches.sqlite3")),
        list(providers.values()),
        flash=FlashRecall(settings.selector_base_url, settings.selector_api_key)
        if (settings.selector_model == MODEL and settings.selector_api_key and
            settings.selector_base_url.rstrip("/") in {"https://api.deepseek.com", "https://api.deepseek.com/v1"})
        else None,
        planner=QueryPlanner(
            reference_year=date.today().year,
            augmenter=query_augmenter,
            deep_only_augmentation=True,
        ),
        controller=SearchController(
            providers,
            SourceRouter(),
            query_evolver=query_evolver,
            citation_expander=CitationExpander(
                {
                    "semantic_scholar": SemanticScholarCitationProvider(
                        semantic_scholar
                    )
                }
            ),
        ),
        pre_ranker=PreRanker(),
        p15_final_ranker=build_p15_final_ranker(
            base_url=settings.selector_base_url,
            api_key=settings.selector_api_key,
        ),
        reranker=EvidenceReranker(DeterministicVerifier()),
        model_selector=model_selector,
        review_selector=review_selector,
        supervisor=supervisor,
        semantic_reranker=semantic_reranker,
        p23_output_strategy_enabled=True,
    )
