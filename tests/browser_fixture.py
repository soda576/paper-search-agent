import asyncio
import os
import tempfile
from pathlib import Path

from paper_search.api import create_app
from paper_search.config import Settings
from paper_search.library import LibraryService
from paper_search.literature.search_service import SearchService
from paper_search.planning.planner import QueryPlanner
from paper_search.ranking.p15_final_ranker import P15FinalRanker
from paper_search.repository import (
    LibraryRepository,
    SearchJobRepository,
    SearchRepository,
    SummaryCacheRepository,
)
from paper_search.research.repository import ResearchRepository
from paper_search.research.wiring import build_research_services
from paper_search.runtime_config import RuntimeConfigStore
from paper_search.search_jobs import SearchJobService
from paper_search.summaries import PaperSummaryService, SummaryProviderResult
from tests.test_api import FrozenCompetitionController, FrozenP15Client, TwentySource


def _slow_if_requested():
    """Build the fixture model, honouring BROWSER_FIXTURE_SLOW_SECONDS.

    A browser test that has to observe a RUNNING job (to cancel it, or to
    reload the page and re-attach) needs the run to stay open long enough to be
    seen. Setting the variable makes every decision wait; leaving it unset keeps
    the fast path the other tests rely on.
    """
    model = BrowserResearchModel()
    raw = os.environ.get("BROWSER_FIXTURE_SLOW_SECONDS", "").strip()
    if raw:
        try:
            model.slow_seconds = max(0.0, float(raw))
        except ValueError:
            model.slow_seconds = 0.0
    return model


class BrowserEmbeddingProvider:
    """Deterministic offline embedding for browser tests only."""

    name = "browser-fixture-embedding"
    dimension = 64

    def fingerprint(self):
        return f"{self.name}@{self.dimension}"

    def _vector(self, text):
        import hashlib
        import re

        tokens = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.casefold())
        vector = [0.0] * self.dimension
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            vector[int.from_bytes(digest, "big") % self.dimension] += (
                1.0 if digest[0] & 1 else -1.0
            )
        norm = sum(value * value for value in vector) ** 0.5
        return [value / norm for value in vector] if norm else vector

    async def embed(self, texts, ctx):
        from paper_search.research.models import EmbeddingBatch, ModelUsage

        return EmbeddingBatch(
            vectors=[self._vector(text) for text in texts],
            model=self.name,
            dimension=self.dimension,
            usage=ModelUsage(input_tokens=len(texts) * 8, output_tokens=0, estimated=True),
        )


class BrowserResearchModel:
    """Deterministic offline model for browser tests.

    Returns a grounded answer for QA prompts and a small scripted decision for
    controller prompts, so a full research run can be exercised without a cloud
    model. The decision reads the observation it is given: when the prompt shows
    passages it answers, otherwise it retrieves first.
    """

    name = "browser-fixture-model"

    # When set, every decision waits this many seconds before returning. It
    # exists so a browser test can observe a job that is genuinely RUNNING and
    # then cancel it or reload the page; without a real delay the job finishes
    # before the test can look at it, and "cancel" would only ever be tested
    # against an already-finished job.
    slow_seconds = 0.0

    def __init__(self):
        from paper_search.research.controller import DecisionDraft
        from paper_search.research.models import ResearchAction
        from paper_search.research.qa import AnswerDraft
        from paper_search.research.reports import ReportDraft

        # Copied from the fixture PDF verbatim: it wraps after "retrieval", and
        # the validator requires the quote to appear exactly as in the page text.
        self.quote = (
            "We design a retrieval\nmodule that explicitly optimizes for evidence grounding."
        )
        self.plan = ReportDraft(claims=[], missing_evidence=[])
        self._decide = DecisionDraft
        self._actions = ResearchAction
        self._answer_cls = AnswerDraft

    def _answer_for(self, prompt: str):
        """Cite the passage that actually contains the quote.

        Retrieval order is not guaranteed, so this reads the passage number out of
        the prompt the way a real model does; hardcoding 0 would cite page 2.

        A question the corpus cannot support gets no claims. Without this the
        fixture answers *any* question with the same sentence, and a test for
        "must refuse" would pass for the wrong reason or fail for the wrong one
        — it would be measuring the fixture, not the refusal path.
        """
        question = _current_question(prompt).casefold()
        unsupported = (
            "量子计算",
            "quantum",
            "药物",
            "drug",
            "训练代码",
            "开源",
        )
        if any(marker in question for marker in unsupported):
            return self._answer_cls(claims=[], missing_evidence=[
                "所给段落没有涉及该问题所需的证据，因此不生成任何主张。"
            ])
        index = _passage_index_of(prompt, self.quote)
        return self._answer_cls(
            claims=[
                {
                    "text": "这篇论文显式优化证据约束，并在证据不足时拒答。",
                    "kind": "PAPER_FACT",
                    "citations": [{"passage": index, "quote": self.quote}],
                }
            ]
        )

    def _decision(self, prompt: str):
        """Pick the next action from what the observation actually shows."""
        Action = self._actions
        if "passages returned" in prompt:
            question = _current_question(prompt)
            return self._decide(
                action=Action.ANSWER_QUESTION, args={"question": question}
            )
        if "Current sub-question" in prompt and "answered" not in prompt:
            question = _current_question(prompt)
            return self._decide(
                action=Action.RETRIEVE_PASSAGES, args={"query": question}
            )
        return self._decide(action=Action.STOP, reason="没有可用证据")

    async def generate(self, messages, output_schema, ctx, *, use_held: bool = False):
        from paper_search.research.budget import ReservationKind
        from paper_search.research.controller import DecisionDraft
        from paper_search.research.models import ModelResult, ModelUsage
        from paper_search.research.qa import AnswerDraft
        from paper_search.research.reports import ReportDraft

        ctx.ledger.reserve(
            ReservationKind.MODEL, input_estimate=256, max_output_tokens=512
        )
        prompt = str(messages[-1].get("content", "")) if messages else ""
        if self.slow_seconds:
            # A real await, so the job stays RUNNING and cancellable.
            import asyncio

            await asyncio.sleep(self.slow_seconds)
        # Pick the output by schema identity: AnswerDraft and ReportDraft share
        # the same field names, so a field-based heuristic cannot tell them apart.
        from paper_search.research.planner import PlanDraft, TaskDraft
        if output_schema is PlanDraft:
            goal = prompt.split("Research goal: ", 1)[-1].split("\n", 1)[0]
            output = PlanDraft(tasks=[TaskDraft(question=goal, purpose="核对目标要求")])
        elif output_schema is DecisionDraft:
            output = self._decision(prompt)
        elif output_schema is ReportDraft:
            output = self.plan
        elif output_schema is AnswerDraft:
            output = self._answer_for(prompt)
        else:
            output = self._answer_for(prompt)
        return ModelResult(
            output=output,
            usage=ModelUsage(input_tokens=120, output_tokens=60, estimated=False),
        )


def _passage_index_of(prompt: str, quote: str) -> int:
    """Find which numbered passage in the prompt contains `quote`.

    Passages are rendered as "[n] paper=... page=...\n<text>".
    """
    needle = quote.split("\n")[0].strip()[:28]
    blocks = prompt.split("\n\n")
    for block in blocks:
        if block.startswith("[") and needle in block:
            try:
                return int(block[1 : block.index("]")])
            except ValueError:
                continue
    return 0


# The decision prompt labels the task one way and the answering prompt another,
# so both are recognised. Matching only one made a refusal branch unreachable:
# the question it read was always the fallback, never the one asked.
_QUESTION_LABELS = ("Current sub-question:", "Question:")


def _current_question(prompt: str) -> str:
    for line in prompt.splitlines():
        for label in _QUESTION_LABELS:
            if line.startswith(label):
                value = line.split(":", 1)[1].strip()
                if value:
                    return value
    return "这篇论文的核心结论是什么？"


class BrowserSummaryProvider:
    model = "deepseek-v4-flash"

    async def translate_abstract(self, abstract: str) -> str:
        await asyncio.sleep(0.45)
        return "示例译文：论文描述了图注意力方法及其检索应用。"

    async def summarize(self, papers):
        return SummaryProviderResult(
            summaries={
                paper.id: (
                    "该论文围绕图注意力方法展开研究，并依据摘要说明其核心问题与方法设计。"
                )
                for paper in papers
            },
            prompt_tokens=120,
            completion_tokens=45,
        )


fixture_data_dir = os.environ.get("BROWSER_FIXTURE_DATA_DIR")
temporary_data_dir = (
    tempfile.TemporaryDirectory(
        prefix="paper-search-browser-",
        dir=Path(os.environ["PAPER_SEARCH_TEST_DATA_DIR"]).parent,
    )
    if not fixture_data_dir
    else None
)
database_path = str(Path(fixture_data_dir or temporary_data_dir.name) / "searches.sqlite3")
Path(database_path).parent.mkdir(parents=True, exist_ok=True)
source = TwentySource()
search_repository = SearchRepository(database_path)
search_service = SearchService(
    search_repository,
    [source],
    planner=QueryPlanner(reference_year=2026),
    controller=FrozenCompetitionController(source),
    p15_final_ranker=P15FinalRanker(FrozenP15Client()),
    p23_output_strategy_enabled=True,
)
summary_provider = BrowserSummaryProvider()
summary_service = PaperSummaryService(
    search_repository,
    SummaryCacheRepository(database_path),
    summary_provider,
    translator=summary_provider,
)
browser_settings = Settings(
    data_dir=Path(database_path).parent,
    selector_provider="custom",
    selector_base_url="https://fixture.example/v1",
    selector_api_key="fixture-only-key",
    selector_model="fixture-model",
)
# The research store is wired with deterministic fake providers so browser tests
# never touch the network or a model key.
research_services = build_research_services(
    browser_settings,
    ResearchRepository(str(Path(database_path).parent / "research.sqlite3")),
    storage_dir=Path(database_path).parent / "research-documents",
    searches=search_service,
    embedding_provider=BrowserEmbeddingProvider(),
    research_model=_slow_if_requested(),
)
app = create_app(
    search_service,
    jobs=SearchJobService(SearchJobRepository(database_path), search_service),
    summaries=summary_service,
    library=LibraryService(
        LibraryRepository(database_path),
        search_repository,
        summary_service,
    ),
    runtime_config=RuntimeConfigStore(Path(database_path).parent / "runtime.env"),
    settings=browser_settings,
    research=research_services,
)
