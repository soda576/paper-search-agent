import json
import os
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import ToolDef

from paper_search.bootstrap import build_default_service
from paper_search.config import Settings
from paper_search.evaluation.adapters.astabench_official import (
    AstaCompletion,
    AstaPublicTask,
    AstaQueryType,
    build_astabench_completion_from_tool_payload,
)
from paper_search.evaluation.astabench_scorer import configure_astabench_scorer
from paper_search.evaluation.astabench_solver import (
    AstaSolverBridge,
    SearchServiceAstaBackend,
    SemanticScholarCorpusIdResolver,
)


@solver
def paper_search_solver(
    *,
    top_k: int = 50,
    use_crawler: bool = True,
    use_supervisor: bool = True,
) -> Solver:
    configure_astabench_scorer()
    data_dir = tempfile.TemporaryDirectory(prefix="paper-search-astabench-")
    settings = Settings(data_dir=Path(data_dir.name))
    service = build_default_service(settings)
    resolver = SemanticScholarCorpusIdResolver(settings)
    backend = SearchServiceAstaBackend(
        service,
        top_k=top_k,
        use_crawler=use_crawler,
        use_supervisor=use_supervisor,
        corpus_id_resolver=resolver,
    )
    bridge = AstaSolverBridge(
        backend,
        max_results=top_k,
    )

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        del generate
        started = time.monotonic()
        if not Path(data_dir.name).exists():
            raise RuntimeError("AstaBench temporary data directory is unavailable")
        query_id = str(state.sample_id)
        task = AstaPublicTask(
            query_id=query_id,
            query=str(state.metadata["raw_query"]),
            query_type=AstaQueryType(query_id.split("_", 1)[0]),
        )
        try:
            completion = await bridge.solve(task)
        except Exception as error:
            _append_trace(
                {
                    "run_id": os.getenv("ASTA_RUN_ID"),
                    "recorded_at": datetime.now(UTC).isoformat(),
                    "query_id": query_id,
                    "query_type": task.query_type,
                    "status": "failed",
                    "error": type(error).__name__,
                    "elapsed_ms": int((time.monotonic() - started) * 1000),
                    "search_metrics": (
                        backend.last_search.metrics.model_dump(mode="json")
                        if backend.last_search is not None
                        and backend.last_search.metrics is not None
                        else None
                    ),
                }
            )
            raise
        asta_tool_calls: list[dict[str, object]] = []
        if (
            not completion.output.results
            and task.query_type in {AstaQueryType.SPECIFIC, AstaQueryType.METADATA}
        ):
            completion, asta_tool_calls = await _search_with_asta_tools(
                state,
                task,
                top_k=top_k,
            )
        state.output.completion = completion.model_dump_json()
        _append_trace(
            {
                "run_id": os.getenv("ASTA_RUN_ID"),
                "recorded_at": datetime.now(UTC).isoformat(),
                "query_id": query_id,
                "query_type": task.query_type,
                "status": "completed",
                "top_k": top_k,
                "use_crawler": use_crawler,
                "use_supervisor": use_supervisor,
                "result_count": len(completion.output.results),
                "elapsed_ms": int((time.monotonic() - started) * 1000),
                "search_metrics": (
                    backend.last_search.metrics.model_dump(mode="json")
                    if backend.last_search is not None
                    and backend.last_search.metrics is not None
                    else None
                ),
                "execution_trace": (
                    backend.last_search.execution_trace
                    if backend.last_search is not None
                    else None
                ),
                "corpus_id_resolution": {
                    "requested_count": resolver.last_requested_count,
                    "request_attempts": resolver.last_request_attempts,
                    "error": resolver.last_error,
                },
                "asta_tool_calls": asta_tool_calls,
            }
        )
        return state

    return solve


async def _search_with_asta_tools(
    state: TaskState,
    task: AstaPublicTask,
    *,
    top_k: int,
) -> tuple[AstaCompletion, list[dict[str, object]]]:
    tools = {ToolDef(tool).name: tool for tool in state.tools}
    searches = (
        ("search_paper_by_title", {"title": task.query}),
        ("search_papers_by_relevance", {"keyword": task.query, "limit": top_k}),
    )
    traces: list[dict[str, object]] = []
    for name, arguments in searches:
        tool = tools.get(name)
        if tool is None:
            traces.append({"tool": name, "status": "unavailable"})
            continue
        try:
            response = await tool(**arguments)
        except Exception as error:
            traces.append(
                {
                    "tool": name,
                    "status": "failed",
                    "error": type(error).__name__,
                }
            )
            continue
        for item in response:
            completion = build_astabench_completion_from_tool_payload(
                task,
                json.loads(item.text),
                max_results=top_k,
            )
            if completion.output.results:
                traces.append(
                    {
                        "tool": name,
                        "status": "completed",
                        "result_count": len(completion.output.results),
                    }
                )
                return completion, traces
        traces.append({"tool": name, "status": "empty", "result_count": 0})
    return (
        build_astabench_completion_from_tool_payload(
            task,
            [],
            max_results=top_k,
        ),
        traces,
    )


def _append_trace(record: dict[str, object]) -> None:
    value = os.getenv("PAPER_SEARCH_RUN_TRACE_FILE")
    if not value:
        return
    path = Path(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
