"""C9: invalid review anchors preserve evidence without sending tasks back to retrieval."""

import json
import re

import httpx
import pytest

from paper_search.research.models import DocumentScope, JobKind, PlanTask, ResearchPlan, TopicRead
from paper_search.research.providers import OpenAICompatibleResearchModel
from tests.research import fakes
from tests.research.test_repair_regressions import indexed_scope


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["qa_format", "comparison_format", "qa_fact_gap"])
async def test_pending_review_rotates_other_tasks_and_report_distinguishes_fact_gap(tmp_path, mode):
    services, repo, _, paper, _, scope = await indexed_scope(tmp_path)
    paper_ids = [paper.id]
    if mode == "comparison_format":
        second = repo.register_paper(fakes.fixture_paper("Second method"), ["fixture:second"])
        imported = services["documents"].import_pdf(second.id, fakes.fixture_pdf("a.pdf"), "second.pdf")
        ready = await services["documents"].ingest(imported.id, fakes.job_context(), services["index"])
        scope.append(DocumentScope(document_id=ready.id, index_id=ready.active_index_id))
        paper_ids.append(second.id)
    tasks = [
        PlanTask.model_validate(
            {
                "question": f"Explain method {i}",
                "required_fields": ["METHOD"],
                "answer_requirements": [
                    {
                        "id": "method",
                        "description": "Explain supported method",
                        "paper_ids": [str(p) for p in (paper_ids if i == 0 else [paper.id])],
                    }
                ],
            }
        )
        for i in range(3)
    ]
    topic = TopicRead(
        title="Pending review",
        paper_ids=paper_ids,
        scope=scope,
        plan=ResearchPlan(tasks=tasks, revision=1),
        plan_revision=1,
    )
    repo.save_topic(topic)
    decisions, calls = [], []
    current = [0]

    def respond(request):
        body = json.loads(request.content)
        schema = json.loads(body["messages"][0]["content"].split("\n", 1)[1])["title"]
        prompt = body["messages"][-1]["content"]
        calls.append(schema)
        if schema == "DecisionDraft":
            i = int(re.search(r"Current sub-question: Explain method (\d)", prompt)[1])
            decisions.append(i)
            current[0] = i
            repeated = decisions.count(i) > 1
            if repeated and mode != "qa_fact_gap":
                pytest.fail("Verification-only task was scheduled for another research action")
            action = "ANSWER_QUESTION"
            if i == 0 and mode == "comparison_format":
                action = "COMPARE_PAPERS"
            if repeated:
                action = "RETRIEVE_PASSAGES" if decisions.count(i) == 2 else "STOP"
            output = {
                "action": action,
                "reason": "fixture",
                "args": {"query": "benchmark result"} if action == "RETRIEVE_PASSAGES" else {},
            }
        elif schema in ("AnswerDraft", "ComparisonDraft"):
            blocks = re.findall(
                r"\[(\d+)\] paper=([^ ]+) page=\d+\n(.*?)(?=\n\n\[|\n\nAnswer with|\n\nPaper ids:)",
                prompt,
                re.S,
            )
            from paper_search.research.evidence import quote_is_substring

            refs = {}
            for i, pid, text in blocks:
                if quote_is_substring(fakes.A_PAGE1_METHOD, text):
                    refs.setdefault(pid, {"passage": int(i), "quote": fakes.A_PAGE1_METHOD})
            assert refs
            if schema == "AnswerDraft":
                output = {
                    "claims": [
                        {
                            "text": "The module optimizes evidence grounding",
                            "citations": [refs.get(str(paper.id), next(iter(refs.values())))],
                        }
                    ]
                }
            else:
                output = {
                    "cells": [
                        {
                            "field": "METHOD",
                            "paper_id": pid,
                            "value": "The module optimizes evidence grounding",
                            "references": [ref],
                        }
                        for pid, ref in refs.items()
                    ]
                }
        elif schema == "CompletionReview":
            evidence = json.loads(prompt.split("Evidence:\n", 1)[1])
            false_gap = mode == "qa_fact_gap" and current[0] == 0
            check = {
                "requirement_id": "method",
                "complete": not false_gap,
                "supported": True,
                "claim_ids": [e["id"] for e in evidence],
                "items": [{"subject": "module", "target": "evidence grounding"} for _ in evidence],
                "witnesses": [
                    {
                        "item_index": i,
                        "claim_id": e["id"],
                        "answer_quote": e["text"],
                        "relation": "optimization",
                        "subject_quote": "outside answer" if current[0] == 0 else "module",
                        "target_quote": "evidence grounding",
                        "relation_quote": "optimizes",
                        "mapping": "DIRECT",
                    }
                    for i, e in enumerate(evidence)
                ],
                "missing_evidence": ["Benchmark result not answered"] if false_gap else [],
            }
            context = json.loads(prompt.split("Locked source context:\n", 1)[1].split("\nEvidence:", 1)[0])
            output = {"requirements": [check], "claim_reviews": [
                {"claim_id": e["id"], "supported": True,
                 "context_chunk_ids": [c["chunk_id"] for c in context
                                       if c["chunk_id"] in {s["chunk_id"] for s in e["sources"]}]}
                for e in evidence]}

        else:
            assert schema == "ReportDraft"
            output = {"missing_evidence": []}
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(output)}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 30},
            },
        )

    model = OpenAICompatibleResearchModel(
        "https://offline.invalid", "fixture", None, transport=httpx.MockTransport(respond)
    )
    for key in ["controller", "qa", "comparison", "reports"]:
        services[key].model = model
    job = services["jobs"].submit(JobKind.RESEARCH, {"topic_id": str(topic.id)})
    await services["jobs"].drain(timeout=3)
    final = repo.job(job.id)
    assert final.state == "PARTIAL"
    saved = repo.load_state(job.id)
    assert [t.state for t in saved.plan.tasks] == ["PARTIAL", "ANSWERED", "ANSWERED"]
    review = saved.task_completion_reviews[str(tasks[0].id)]
    report = repo.report(saved.report_id)
    assert report.claims and report.citations
    if mode == "qa_fact_gap":
        assert review["missing_evidence"] == ["method: Benchmark result not answered"]
        assert decisions == [0, 1, 2, 0, 0]
        assert "Benchmark result not answered" in report.markdown
    else:
        assert decisions == [0, 1, 2]
        assert review.get("verification_errors") and review["missing_evidence"] == []
        assert not saved.task_missing_evidence.get(str(tasks[0].id))
        assert "核验待完成" in report.markdown
        assert "Explain supported method" not in " ".join(report.missing_evidence)
        assert final.stop_reason == "VERIFICATION_PENDING"
        assert calls.count("CompletionReview") == 3  # No automatic repair/extra review calls.
    assert final.usage == saved.usage
