"""Topic plan generation.

Adapted from
`advanced_ai_agents/single_agent_apps/research_agent_gemini_interaction_api/research_planner_executor_agent.py`
(task decomposition into an ordered list of typed questions). The provider-specific
request handling and the blocking polling loop from that script are not reused;
this project already has its own model connection and async job model.

A generated plan never marks anything complete: every task starts PENDING because
nothing has been researched yet.
"""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from paper_search.research.budget import JobContext
from paper_search.research.index import PersistentIndex
from paper_search.research.models import (
    MAX_TOPIC_PAPERS,
    AnswerRequirement,
    ComparisonField,
    DocumentScope,
    PlanTask,
    ResearchPlan,
    utcnow,
)
from paper_search.research.providers import ProviderFailed, ResearchModel

MAX_PLAN_TASKS = 8
MAX_GENERATED_TASKS = 3
MAX_GENERATED_REQUIREMENTS = 8
MAX_RESEARCH_PAPERS = MAX_TOPIC_PAPERS

PLANNER_INSTRUCTIONS = f"""
Break a research goal into a small number of concrete sub-questions.

Rules:
1. Produce at most {MAX_GENERATED_TASKS} sub-questions, each answerable from the papers at hand.
   Execution has 12 actions and 30 model calls. Each fresh task needs retrieval,
   answering and completion verification; leave room for the report and necessary corrections.
2. Combine related requested goals into self-contained questions across the selected papers.
   Do not create separate per-paper collection tasks followed by another task comparing the same facts.
3. Give each sub-question a one-sentence purpose explaining what it establishes.
4. Do not state any conclusion and do not mark anything as already answered.
5. Use at most {MAX_GENERATED_REQUIREMENTS} answer_requirements in total across the whole plan
   (stable id, description, selected paper_ids, optional neutral search_query).
   Describe only the minimum facts needed for the user's goal, never answers.
6. Put prohibitions and role distinctions in answer_constraints, not extra research goals.
   Do not drop SAMPLE_COUNT when requested. Keep every requirement within the original question.
7. required_facts carries only the legacy SAMPLE_COUNT marker. Put all descriptive
   fact requirements in answer_requirements, never in required_facts.
8. Do not add research goals the user did not request, including full evaluation-metric
   inventories, dataset comparisons, implementation details or future work unless requested.
   Preserve every explicit user goal, all selected papers, necessary roles and restrictions.
   Merge related goals to fit the limits; never silently omit goals or papers to make a smaller plan.
   If the full goal cannot fit, return an empty tasks list rather than a subset of the goal.
""".strip()


class TaskDraft(BaseModel):
    question: str
    purpose: str = ""
    required_fields: list[ComparisonField] = Field(default_factory=list)
    required_facts: list[Literal["SAMPLE_COUNT"]] = Field(default_factory=list)
    answer_requirements: list[AnswerRequirement] = Field(default_factory=list, max_length=8)
    answer_constraints: list[str] = Field(default_factory=list, max_length=8)

    @model_validator(mode="before")
    @classmethod
    def preserve_legacy_facts(cls, data):
        """Accept bounded old descriptions without widening the advertised schema."""
        if not isinstance(data, dict) or not isinstance(data.get("required_facts"), list):
            return data
        facts = data["required_facts"]
        # At most eight descriptions and the one existing compatibility marker.
        if len(facts) > 9 or any(not isinstance(fact, str) or not fact.strip() for fact in facts):
            raise ValueError("Invalid legacy required_facts")
        raw_requirements = data.get("answer_requirements", [])
        if not isinstance(raw_requirements, list) or len(raw_requirements) > 8:
            raise ValueError("Invalid answer_requirements")
        requirements = [AnswerRequirement.model_validate(item) for item in raw_requirements]
        descriptions = {item.description for item in requirements}
        ids = {item.id for item in requirements}
        for fact in facts:
            if fact == "SAMPLE_COUNT" or fact in descriptions:
                continue
            if len(requirements) == 8:
                raise ValueError("Too many answer_requirements after legacy conversion")
            number = 1
            while f"legacy-fact-{number}" in ids:
                number += 1
            requirement = AnswerRequirement(id=f"legacy-fact-{number}", description=fact)
            requirements.append(requirement)
            descriptions.add(fact)
            ids.add(requirement.id)
        return {**data, "required_facts": ["SAMPLE_COUNT"] if "SAMPLE_COUNT" in facts else [],
                "answer_requirements": requirements}


class PlanDraft(BaseModel):
    """Automatic generation only; existing/manual plans retain MAX_PLAN_TASKS."""

    tasks: list[TaskDraft] = Field(
        default_factory=list, max_length=MAX_GENERATED_TASKS,
        description=f"At most {MAX_GENERATED_TASKS} tasks and at most "
        f"{MAX_GENERATED_REQUIREMENTS} answer_requirements in total across all tasks, "
        "including converted legacy descriptions.",
    )

    @model_validator(mode="after")
    def bound_total_requirements(self):
        if sum(len(task.answer_requirements) for task in self.tasks) > MAX_GENERATED_REQUIREMENTS:
            raise ValueError("Too many answer_requirements in generated plan")
        return self


class PlanConflict(ValueError):
    def __init__(self, current: int) -> None:
        super().__init__(f"PLAN_REVISION_CONFLICT:{current}")
        self.current = current


class ResearchPlanner:
    def __init__(
        self,
        index: PersistentIndex,
        model: ResearchModel | None,
        repository,
    ) -> None:
        self.index = index
        self.model = model
        self.repository = repository

    async def plan(
        self,
        goal: str,
        scope: list[DocumentScope],
        ctx: JobContext,
        *,
        topic_id: UUID,
        paper_ids: list[UUID],
    ) -> ResearchPlan:
        if len(paper_ids) > MAX_RESEARCH_PAPERS:
            raise ValueError("TOO_MANY_PAPERS")
        if self.model is None:
            raise ProviderFailed("CHAT_MODEL_NOT_CONFIGURED")

        # Ground the plan in what the selected corpus can actually support.
        available = []
        for item in scope:
            owner = self.repository.index_owner(item.index_id)
            available.append(str(owner[1]) if owner else str(item.document_id))
        titles = []
        for paper_id in paper_ids:
            paper = self.repository.paper(paper_id)
            titles.append(f"{paper_id} | {paper.candidate.title if paper else paper_id}")

        draft = await self._generate(
            [
                {
                    "role": "user",
                    "content": (
                        f"{PLANNER_INSTRUCTIONS}\nResearch goal: {goal}\n\n"
                        f"Selected papers ({len(titles)}):\n"
                        + "\n".join(f"- {title}" for title in titles)
                        + f"\n\nPapers with full text available: {len(available)}"
                    ),
                }
            ],
            ctx,
        )
        if draft is None or not draft.tasks:
            raise ValueError("PLAN_OUTPUT_INVALID")

        try:
            tasks = [
                PlanTask(
                    question=item.question.strip(),
                    purpose=item.purpose.strip(),
                    required_fields=item.required_fields, required_facts=item.required_facts,
                    answer_requirements=item.answer_requirements,
                    answer_constraints=item.answer_constraints,
                    selected=True,
                )
                for item in draft.tasks
            ]
            for task in tasks:
                if not task.question:
                    raise ValueError("Empty plan question")
                task.validate_requirement_scope(paper_ids)
        except ValueError as error:
            raise ValueError(f"PLAN_OUTPUT_INVALID:{error}") from error
        return ResearchPlan(tasks=tasks, revision=1)

    async def _generate(self, messages: list[dict], ctx: JobContext) -> PlanDraft | None:
        try:
            result = await self.model.generate(messages, PlanDraft, ctx)
        except ProviderFailed:
            return None
        output = result.output
        return output if isinstance(output, PlanDraft) else None

    def save(self, topic, plan: ResearchPlan):
        updated = topic.model_copy(
            update={
                "plan": plan,
                "plan_revision": plan.revision,
                "updated_at": utcnow(),
            }
        )
        return self.repository.save_topic(updated)

    def update(self, topic, tasks: list[PlanTask], revision: int):
        """Apply an edited plan, rejecting a stale client revision."""
        if revision != topic.plan_revision:
            raise PlanConflict(topic.plan_revision)
        plan = ResearchPlan(tasks=tasks, revision=topic.plan_revision + 1)
        return self.repository.save_topic(
            topic.model_copy(
                update={
                    "plan": plan,
                    "plan_revision": plan.revision,
                    "updated_at": utcnow(),
                }
            )
        )
