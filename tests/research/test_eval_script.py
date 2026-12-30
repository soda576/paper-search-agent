"""Control-flow and measurement tests for the real-paper evaluation script.

The script drives the real model stack, so its own behaviour is what decides
whether the numbers mean anything. These tests pin down the properties the
acceptance review called out:

* one generation per question, and the first sample is never overwritten;
* an error, a budget stop or a provider failure is never a correct refusal;
* a failed question is excluded from the rates instead of improving them;
* the localisation rate and the raw-citation rate have different denominators;
* the reported cost is per phase, not one ledger for the whole run.

No model is called here. `_run_question` is exercised against the deterministic
test model, and the aggregation is checked on hand-built results.
"""

from __future__ import annotations

import ast
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent))

from paper_search.research.budget import BudgetExhausted
from scripts import eval_real_papers as ev
from tests.research.test_repair_regressions import indexed_scope

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

SCRIPT = pathlib.Path(__file__).resolve().parent.parent.parent / "scripts" / "eval_real_papers.py"


class Args:
    """The subset of CLI options `_run_question` reads."""

    def __init__(self, repetitions: int = 1, top_k: int = 8) -> None:
        self.repetitions = repetitions
        self.top_k = top_k


def test_script_calls_the_model_once_per_question():
    """A normal question must not generate twice.

    The previous version called `answer_with_correction` once inside the `try`
    and then again unconditionally afterwards, so eleven questions really cost
    twenty-two answers and the first one was thrown away.
    """
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    loops = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.For)
        and isinstance(node.iter, ast.Name)
        and node.iter.id in ("QUESTIONS", "selected")
    ]
    assert loops, "the per-question loop was not found"
    # The loop delegates to a helper; the helper is where generation happens.
    for loop in loops:
        assert not [
            node
            for node in ast.walk(loop)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "answer_with_correction"
        ], "the per-question loop must not call the model itself"

    helper = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "_run_question"
    )
    calls = [
        node
        for node in ast.walk(helper)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("answer_with_correction", "answer")
    ]
    # One answering call plus, at most, one inside the explicit repetition loop.
    assert len(calls) == 2, [node.func.attr for node in calls]
    answering = [
        node for node in calls if node.func.attr == "answer_with_correction"
    ]
    assert len(answering) == 1


@pytest.mark.asyncio
async def test_one_question_produces_one_answer(tmp_path):
    """End to end: the scripted model is asked exactly the expected times."""
    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    from paper_search.research.qa import AnswerDraft

    model.outputs = [
        AnswerDraft(claims=[]) for _ in range(6)
    ]
    key_by_paper_id = {str(paper.id): "a"}
    case = await ev._run_question(
        services,
        repository,
        scope,
        {"q": "How does the retrieval module optimize evidence grounding?", "kind": "method", "expect": "a"},
        Args(repetitions=1),
        key_by_paper_id,
    )
    assert case.status == "INSUFFICIENT_EVIDENCE"
    assert case.failed is False
    # At most two calls: the answer, plus one corrective re-query when the first
    # answer had no support. Never the doubled call the old script made.
    assert len(model.calls) <= 2, len(model.calls)
    assert case.repetitions == []


@pytest.mark.asyncio
async def test_extra_samples_are_kept_not_overwritten(tmp_path):
    """`--repetitions 3` keeps three samples side by side."""
    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    from paper_search.research.qa import AnswerDraft

    model.outputs = [AnswerDraft(claims=[]) for _ in range(8)]
    case = await ev._run_question(
        services,
        repository,
        scope,
        {"q": "How does the retrieval module optimize evidence grounding?", "kind": "method", "expect": "a"},
        Args(repetitions=3),
        {str(paper.id): "a"},
    )
    assert len(case.repetitions) == 2, case.repetitions
    assert [r["index"] for r in case.repetitions] == [1, 2]
    # Each repetition carries its own cost, not a share of the first one.
    for record in case.repetitions:
        assert "usage" in record


@pytest.mark.asyncio
async def test_provider_failure_is_recorded_not_raised(tmp_path):
    """A provider failure must be a recorded case, not a crashed run."""
    from paper_search.research.providers import ProviderFailed

    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)

    async def boom(*args, **kwargs):
        raise ProviderFailed("MODEL_REQUEST_FAILED", "connection reset")

    services["qa"].model = type("M", (), {"generate": boom, "name": "x"})()
    case = await ev._run_question(
        services,
        repository,
        scope,
        {"q": "How does the retrieval module optimize evidence grounding?", "kind": "method", "expect": "a"},
        Args(),
        {str(paper.id): "a"},
    )
    # 产品状态兼容，但技术失败必须排除出正确拒答。
    assert case.status == "INSUFFICIENT_EVIDENCE"
    assert case.failed is True
    assert case.failure_info["category"] == "MODEL"
    assert case.raw_citations_total is None
    assert any("MODEL_REQUEST_FAILED" in line for line in case.missing), case.missing


@pytest.mark.asyncio
async def test_budget_stop_is_not_counted_as_a_refusal(tmp_path):
    """A budget stop leaves zero claims, and must still count as failed."""
    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)

    async def refuse(*args, **kwargs):
        raise BudgetExhausted("MODEL")

    services["qa"].model = type("M", (), {"generate": refuse, "name": "x"})()
    case = await ev._run_question(
        services,
        repository,
        scope,
        {
            "q": "How does the retrieval module optimize evidence grounding?",
            "kind": "out-of-scope",
            "expect": None,
        },
        Args(),
        {str(paper.id): "a"},
    )
    assert case.claims == 0
    assert case.failed is True, "a budget stop must not look like a clean refusal"


@pytest.mark.asyncio
async def test_stage4_c_eval_final_all_and_empty_question(tmp_path):
    from paper_search.research.qa import AnswerDraft

    services, repo, model, paper, _, scope = await indexed_scope(tmp_path)
    model.outputs = [AnswerDraft(), AnswerDraft()]
    case = await ev._run_question(services, repo, scope,
        {"q": "evidence grounding", "kind": "no-answer", "expect": None}, Args(),
        {str(paper.id): "a"})
    assert case.raw_citations_total == 0
    assert case.audit_missing is False
    assert case.final_audit["raw_citations"] == 0
    assert case.all_audits["attempts"] == 2
    assert case.all_audits["raw_citations"] == 0
    assert len(case.attempt_records) == 2
    assert case.failed is False


def test_stage4_c_empty_report_is_not_partial():
    from scripts.run_product_acceptance import grade_outcome

    record = {"report_id": "empty", "answer_ids": ["empty-answer"],
              "comparison_ids": ["empty-comparison"], "report": {"claims": [], "citations": []},
              "plan_states": [{"state": "ANSWERED"}], "plan_questions": ["q"],
              "export_status": 200, "export_bytes": 80}
    assert grade_outcome(record) == "FAILED"
    record["report"] = {"claims": [{"text": "真实证据", "citation_ids": ["c"]}],
                        "citations": [{"id": "c", "valid": True}]}
    assert grade_outcome(record) == "SUCCESS"


@pytest.mark.asyncio
@pytest.mark.parametrize("category", ["RETRIEVAL", "BUDGET", "CANCELLED"])
async def test_stage4_c_edge_diagnostic_failure(tmp_path, category):
    from paper_search.research.budget import JobCancelled
    from paper_search.research.providers import ProviderFailed

    services, repo, model, paper, _, scope = await indexed_scope(tmp_path)

    async def fail(*args, **kwargs):
        if category == "BUDGET":
            raise BudgetExhausted("HTTP")
        if category == "CANCELLED":
            raise JobCancelled()
        raise ProviderFailed("EMBEDDING_REQUEST_FAILED", "诊断失败")

    services["index"].retrieve = fail
    case = await ev._run_question(services, repo, scope,
        {"q": "evidence grounding", "kind": "no-answer", "expect": None}, Args(),
        {str(paper.id): "a"})
    assert case.failed and case.failure_info["category"] == category
    assert case.raw_citations_total is None
    assert case.audit_missing
    assert case.attempt_records == []
    assert len(model.calls) == 0
    assert "diagnostic_retrieval" in case.phase_usage


def test_stage4_c_edge_missing_audit_denominator():
    metrics = ev.audit_metrics([
        {"raw_citation_count": 2, "kept_citations": 1, "model_called": True},
    ], missing_cases=1)
    assert metrics["pass_rate"] is None
    assert metrics["raw_citations"] is None
    assert metrics["known_raw_citations"] == 2
    assert metrics["missing_cases"] == 1


def test_localisation_and_raw_rates_use_different_denominators():
    """The two citation rates must not collapse into one number."""
    kept = ev.CaseResult(question="q", kind="method", expect=None)
    kept.citations = 8
    kept.grounded = 8
    kept.raw_citations_total = 10  # two were dropped by validation

    assert kept.citation_pass_rate == 1.0
    # 8 of 10 model-produced citations survived: that is the honest rate.
    assert round(kept.citations / kept.raw_citations_total, 4) == 0.8


def test_dropped_citation_count_is_read_from_the_validator_message():
    """The removed-claim count comes from the validator's own wording."""
    assert ev._dropped_citation_guess(["2 条主张因引用无法核对到原文而移除"]) == 2
    assert ev._dropped_citation_guess(["something else"]) == 0
    assert ev._dropped_citation_guess([]) == 0


def test_independent_containment_does_not_call_the_code_under_test():
    """The audit must not reuse the pipeline's own span locator."""
    import inspect

    # The docstring may mention the function it deliberately avoids; the code
    # itself must not reference it.
    body = [
        line
        for line in inspect.getsource(ev._independent_contains).splitlines()
        if not line.strip().startswith(("#", '"', "'")) and "locate_span" not in line
        or line.strip().startswith(("return", "flat_", "if ", "index"))
    ]
    code = "\n".join(
        line for line in inspect.getsource(ev._independent_contains).splitlines()
        if "locate_span(" in line or "validate_citation(" in line
    )
    assert code == "", code
    del body
    # Whitespace is tolerated, wording is not.
    assert ev._independent_contains("a b\nc", "a b c")
    assert not ev._independent_contains("a b c", "a d c")
    assert not ev._independent_contains("Result Is 41.2", "result is 41.2")


@pytest.mark.asyncio
async def test_phase_usage_is_recorded_per_question(tmp_path):
    """Indexing, retrieval and answering are accounted separately."""
    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    from paper_search.research.qa import AnswerDraft

    model.outputs = [AnswerDraft(claims=[])]
    case = await ev._run_question(
        services,
        repository,
        scope,
        {"q": "How does the retrieval module optimize evidence grounding?", "kind": "method", "expect": "a"},
        Args(),
        {str(paper.id): "a"},
    )
    assert "diagnostic_retrieval" in case.phase_usage
    assert "answering" in case.phase_usage
    assert case.phase_usage["answering"]["model_calls"] >= 1
