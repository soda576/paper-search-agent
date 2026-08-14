from paper_search.orchestration.context_compiler import ContextCompiler
from paper_search.orchestration.models import AgentRole, SearchState
from tests.agents.test_evidence_judge import intent
from tests.ranking.test_pre_ranker import candidate


def test_contexts_are_role_specific_and_reproducible() -> None:
    current = SearchState(
        original_query=intent().original_query,
        immutable_constraints=("c0", "c1", "c2"),
        coverage_matrix={"c0": True, "c1": False, "c2": False},
    )
    compiler = ContextCompiler()

    router = compiler.compile(
        AgentRole.QUERY_ROUTER,
        intent(),
        current,
        (candidate(),),
    )
    judge = compiler.compile(
        AgentRole.EVIDENCE_JUDGE,
        intent(),
        current,
        (candidate(),),
    )

    assert "candidates" not in router.payload
    assert "candidates" in judge.payload
    assert judge == compiler.compile(
        AgentRole.EVIDENCE_JUDGE,
        intent(),
        current,
        (candidate(),),
    )


def test_context_truncates_abstract_and_excludes_evaluation_answers() -> None:
    paper = candidate(abstract="x" * 100)
    compiled = ContextCompiler(max_abstract_chars=20).compile(
        AgentRole.EVIDENCE_JUDGE,
        intent(),
        SearchState(original_query=intent().original_query),
        (paper,),
    )
    dumped = compiled.model_dump_json().casefold()

    assert compiled.payload["candidates"][0]["abstract"] == "x" * 20
    assert "abstract" in compiled.trace.truncated_fields[0]
    assert "gold" not in dumped
    assert "offline_oracle_gain" not in dumped
    assert "api_key" not in dumped


def test_final_ranker_context_only_contains_reviewed_pools() -> None:
    included = candidate()
    excluded = candidate(
        candidate_id="00000000-0000-0000-0000-000000000002"
    )
    current = SearchState(
        original_query=intent().original_query,
        related_pool=(included.id,),
    )

    compiled = ContextCompiler().compile(
        AgentRole.FINAL_RANKER,
        intent(),
        current,
        (included, excluded),
    )

    assert [
        item["candidate_id"] for item in compiled.payload["candidates"]
    ] == [str(included.id)]


def test_adaptive_summary_is_bounded_and_reader_safe() -> None:
    summary = ContextCompiler.summarize_state(
        SearchState(original_query=intent().original_query),
        stage="judge",
        enabled_roles=(
            AgentRole.QUERY_ROUTER,
            AgentRole.EVIDENCE_JUDGE,
        ),
    )

    assert summary.stage == "judge"
    assert summary.enabled_roles == (
        "QUERY_ROUTER",
        "EVIDENCE_JUDGE",
    )
    assert summary.action_count == 0
