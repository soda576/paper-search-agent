"""A plan queued behind an active run must start when that run releases the slot."""

import asyncio

import pytest

from paper_search.research.models import JobKind, PlanTask, ResearchPlan
from tests.research.test_research_api import build_client


@pytest.mark.asyncio
async def test_queued_plan_starts_after_previous_task_finishes(tmp_path):
    _, services = build_client(tmp_path)
    jobs = services["jobs"]
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    second_started = asyncio.Event()
    count = 0

    async def runner(ctx, job):
        nonlocal count
        count += 1
        if count == 1:
            first_started.set()
            await release_first.wait()
        else:
            second_started.set()
        return ResearchPlan(tasks=[PlanTask(question="Queued plan")]), None

    jobs.register(JobKind.PLAN, runner)
    jobs.submit(JobKind.PLAN, {})
    await asyncio.wait_for(first_started.wait(), 1)
    second = jobs.submit(JobKind.PLAN, {})
    release_first.set()
    await asyncio.wait_for(second_started.wait(), 1)
    await asyncio.sleep(0)
    assert jobs.result(second.id)[1].tasks[0].question == "Queued plan"
