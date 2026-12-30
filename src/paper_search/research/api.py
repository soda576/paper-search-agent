"""HTTP API for the research stack, mounted under /api/v1/research.

Wiring only: the routes delegate to the research services and never contain
business logic. Long operations return 202 with a job; typed results are read
from `/jobs/{id}/result`.
"""

from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Body, File, HTTPException, Query, Response, UploadFile, status
from pydantic import BaseModel, Field

from paper_search.research.budget import BudgetExhausted
from paper_search.research.catalog import ResearchCatalog
from paper_search.research.dialog import (
    DialogRequest,
    DialogTurn,
    EditSuggestion,
    ManuscriptEdit,
    Source,
    study_budget,
    study_sequence,
)
from paper_search.research.documents import DocumentConflict, DocumentService
from paper_search.research.jobs import JobService
from paper_search.research.latex_preview import compile_tex
from paper_search.research.models import (
    MAX_TOPIC_PAPERS,
    ComparisonField,
    ComparisonRead,
    ConversationRead,
    DocumentRead,
    DocumentScope,
    JobKind,
    JobState,
    Manuscript,
    MessageRead,
    NoteRead,
    PageText,
    PlanTask,
    ReportRead,
    ResearchBudget,
    ResearchCapabilities,
    ResearchEvent,
    ResearchJobRead,
    ResearchPaper,
    ResearchPlan,
    TopicRead,
)
from paper_search.research.open_papers import public_pdf
from paper_search.research.reports import ReportService
from paper_search.research.repository import PaperAliasConflict, ResearchRepository
from paper_search.research.study_export import CONTENT_TYPES, export_sequence, export_study

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class RegisterPaperRequest(BaseModel):
    paper_id: UUID
    search_id: UUID | None = None


class ConversationCreate(BaseModel):
    scope: list[DocumentScope] = Field(default_factory=list)
    topic_id: UUID | None = None


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class ComparisonCreate(BaseModel):
    scope: list[DocumentScope] = Field(default_factory=list)
    fields: list[ComparisonField] = Field(
        default_factory=lambda: list(ComparisonField), min_length=1
    )
    topic_id: UUID | None = None


class TopicCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    goal: str = Field(default="", max_length=2000)
    paper_ids: list[UUID] = Field(default_factory=list, max_length=MAX_TOPIC_PAPERS)
    scope: list[DocumentScope] = Field(default_factory=list)


class TopicPapersAdd(BaseModel):
    paper_ids: list[UUID] = Field(min_length=1, max_length=MAX_TOPIC_PAPERS)
    scope: list[DocumentScope] = Field(default_factory=list)


class PlanUpdate(BaseModel):
    revision: int = Field(ge=1)
    tasks: list[Any] = Field(min_length=1, max_length=8)
    goal: str | None = Field(default=None, max_length=2000)


class PlanGenerate(BaseModel):
    revision: int | None = Field(default=None, ge=1)
    goal: str | None = Field(default=None, max_length=2000)


class RunCreate(BaseModel):
    plan_revision: int = Field(ge=1)
    budget: ResearchBudget | None = None


class NoteCreate(BaseModel):
    text: str = Field(min_length=1, max_length=8000)
    citations: list[Any] = Field(default_factory=list)
    origin: str = Field(default="USER", pattern="^USER$")


class NoteUpdate(BaseModel):
    text: str = Field(min_length=1, max_length=8000)
    citations: list[Any] = Field(default_factory=list)


class ImportSourceRequest(BaseModel):
    source_url: str | None = Field(default=None, max_length=1000)


def _error(code: str, message: str, http_status: int) -> HTTPException:
    return HTTPException(status_code=http_status, detail={"code": code, "message": message})


def build_research_router(services: dict[str, Any]) -> APIRouter:
    """Create the router from the assembled research services."""
    repository: ResearchRepository = services["repository"]
    catalog: ResearchCatalog = services["catalog"]
    documents: DocumentService = services["documents"]
    jobs: JobService = services["jobs"]
    reports: ReportService = services["reports"]

    router = APIRouter(prefix="/api/v1/research", tags=["research"])

    # ------------------------------------------------------------------
    # capabilities
    # ------------------------------------------------------------------
    @router.get("/capabilities", response_model=ResearchCapabilities)
    def get_capabilities() -> ResearchCapabilities:
        return services["capabilities"]()

    # ------------------------------------------------------------------
    # papers and documents
    # ------------------------------------------------------------------
    @router.post("/papers", response_model=ResearchPaper, status_code=status.HTTP_201_CREATED)
    def register_paper(request: RegisterPaperRequest) -> ResearchPaper:
        try:
            return catalog.register_existing_paper(request.paper_id, request.search_id)
        except PaperAliasConflict as error:
            raise _error("PAPER_ALIAS_CONFLICT", "同一标识已属于另一篇论文，请手动选择", 409) from error
        except LookupError as error:
            raise _error("PAPER_NOT_FOUND", str(error), 404) from error

    @router.get("/papers/{paper_id}/documents", response_model=list[DocumentRead])
    def list_documents(paper_id: UUID) -> list[DocumentRead]:
        if repository.paper(paper_id) is None:
            raise _error("PAPER_NOT_FOUND", "论文未注册到研究库", 404)
        return repository.documents_for_paper(paper_id)

    @router.post("/papers/{paper_id}/documents")
    async def upload_document(
        paper_id: UUID, file: Annotated[UploadFile, File()]
    ) -> dict:
        if repository.paper(paper_id) is None:
            raise _error("PAPER_NOT_FOUND", "论文未注册到研究库", 404)
        data = await file.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise _error("PDF_TOO_LARGE", "PDF 超过 20 MiB 上限", 413)
        try:
            document = documents.import_pdf(paper_id, data, file.filename or "document.pdf")
        except DocumentConflict as error:
            raise _error(error.code, "文档关联冲突", 409) from error
        except Exception as error:  # noqa: BLE001 - surfaced with a specific code
            code = str(error.args[0]) if error.args else "PDF_INVALID"
            http_status = 413 if code == "PDF_TOO_LARGE" else 400
            raise _error(code, "PDF 无法导入", http_status) from error

        existing = repository.index(document.active_index_id) if document.active_index_id else None
        if existing is not None:
            # Already indexed: nothing to do, and no fake job.
            return {"document": document, "job": None}
        job = jobs.submit(JobKind.INGEST, {"document_id": str(document.id)})
        return {"document": repository.document(document.id), "job": job}

    @router.post("/papers/{paper_id}/document-imports")
    async def import_from_source(paper_id: UUID, request: ImportSourceRequest) -> dict:
        paper = repository.paper(paper_id)
        url = public_pdf(paper.candidate) if paper else None
        if not url or (request.source_url and request.source_url != url):
            raise _error("WAITING_DOCUMENT", "没有可核对的公开 PDF 链接，可手动添加原文", 409)
        return {"job": jobs.submit(JobKind.IMPORT, {"paper_id": str(paper_id)})}

    @router.get("/documents/{document_id}", response_model=DocumentRead)
    def get_document(document_id: UUID) -> DocumentRead:
        document = repository.document(document_id)
        if document is None:
            raise _error("DOCUMENT_NOT_FOUND", "文档不存在", 404)
        return document

    @router.get("/documents/{document_id}/file")
    def get_document_file(document_id: UUID) -> Response:
        data = documents.document_bytes(document_id)
        if data is None:
            raise _error("DOCUMENT_FILE_MISSING", "本地没有该 PDF 文件", 404)
        return Response(content=data, media_type="application/pdf")

    @router.get("/documents/{document_id}/pages/{page}", response_model=PageText)
    def get_page(document_id: UUID, page: int) -> PageText:
        if repository.document(document_id) is None:
            raise _error("DOCUMENT_NOT_FOUND", "文档不存在", 404)
        value = repository.page(document_id, page)
        if value is None:
            raise _error("PAGE_NOT_FOUND", "页码超出范围", 404)
        return value

    # ------------------------------------------------------------------
    # conversations
    # ------------------------------------------------------------------
    @router.post(
        "/conversations", response_model=ConversationRead, status_code=status.HTTP_201_CREATED
    )
    def create_conversation(request: ConversationCreate) -> ConversationRead:
        scope = _validate_scope(repository, request.scope)
        conversation = ConversationRead(
            id=uuid4(), topic_id=request.topic_id, scope=scope
        )
        return repository.save_conversation(conversation)

    @router.get("/conversations/{conversation_id}/messages", response_model=list[MessageRead])
    def list_messages(conversation_id: UUID) -> list[MessageRead]:
        if repository.conversation(conversation_id) is None:
            raise _error("CONVERSATION_NOT_FOUND", "会话不存在", 404)
        return repository.messages(conversation_id)

    @router.post("/conversations/{conversation_id}/questions")
    async def ask_question(conversation_id: UUID, request: QuestionRequest) -> dict:
        conversation = repository.conversation(conversation_id)
        if conversation is None:
            raise _error("CONVERSATION_NOT_FOUND", "会话不存在", 404)
        scope = _validate_scope(repository, conversation.scope)
        if not scope:
            raise _error(
                "NO_FULL_TEXT",
                "所选论文还没有可用的全文索引，请先导入 PDF",
                409,
            )
        question = repository.append_message(
            MessageRead(
                id=uuid4(), conversation_id=conversation_id, role="user", question=request.question
            )
        )
        job = jobs.submit(
            JobKind.QA,
            {
                "conversation_id": str(conversation_id),
                "question_id": str(question.id),
                "question": request.question,
                "scope": [item.model_dump(mode="json") for item in scope],
            },
        )
        return {"job": job}

    # ------------------------------------------------------------------
    # comparisons
    # ------------------------------------------------------------------
    @router.post("/comparisons", status_code=status.HTTP_202_ACCEPTED)
    async def create_comparison(request: ComparisonCreate) -> dict:
        scope = _validate_scope(repository, request.scope)
        if not 2 <= len({item.document_id for item in scope}) <= 5:
            raise _error("COMPARISON_SCOPE_INVALID", "比较需要 2 到 5 篇已索引论文", 422)
        job = jobs.submit(
            JobKind.COMPARE,
            {
                "scope": [item.model_dump(mode="json") for item in scope],
                "fields": [str(field) for field in request.fields],
                "topic_id": str(request.topic_id) if request.topic_id else None,
            },
        )
        return {"job": job}

    @router.get("/comparisons/{comparison_id}", response_model=ComparisonRead)
    def get_comparison(comparison_id: UUID) -> ComparisonRead:
        value = repository.comparison(comparison_id)
        if value is None:
            raise _error("COMPARISON_NOT_FOUND", "比较结果不存在", 404)
        return value

    # ------------------------------------------------------------------
    # topics and plans
    # ------------------------------------------------------------------
    def canonical_paper_ids(ids: list[UUID]) -> list[UUID]:
        result = []
        for paper_id in ids:
            paper = repository.paper(paper_id) or repository.paper_by_candidate(paper_id)
            if paper is None:
                raise _error("PAPER_NOT_FOUND", f"论文 {paper_id} 未注册", 404)
            if paper.id not in result:
                result.append(paper.id)
        return result

    @router.post("/topics", response_model=TopicRead, status_code=status.HTTP_201_CREATED)
    def create_topic(request: TopicCreate) -> TopicRead:
        paper_ids = canonical_paper_ids(request.paper_ids)
        scope = _validate_scope(repository, request.scope)
        for item in scope:
            owner = repository.index_owner(item.index_id)
            if owner and owner[1] not in paper_ids:
                raise _error("SCOPE_PAPER_MISMATCH", "范围中的文档不属于所选论文", 422)
        topic = repository.save_topic(
            TopicRead(
                id=uuid4(),
                title=request.title,
                goal=request.goal,
                paper_ids=paper_ids,
                scope=scope,
            )
        )
        return topic

    def topic_status(topic: TopicRead) -> TopicRead:
        latest = repository.latest_job_for_topic(topic.id)
        versions, title = repository.dialog_summary(topic.id)
        return topic.model_copy(update={
            "latest_job_state": latest.state if latest else None,
            "report_id": repository.latest_report_for_topic(topic.id),
            "updated_at": max(topic.updated_at, latest.updated_at) if latest else topic.updated_at,
            "dialog_versions": versions, "dialog_title": title,
        })

    @router.get("/topics", response_model=list[TopicRead])
    def list_topics() -> list[TopicRead]:
        topics = map(topic_status, repository.topics())
        return sorted(topics, key=lambda topic: topic.updated_at, reverse=True)

    @router.get("/topics/{topic_id}", response_model=TopicRead)
    def get_topic(topic_id: UUID) -> TopicRead:
        topic = repository.topic(topic_id)
        if topic is None:
            raise _error("TOPIC_NOT_FOUND", "专题不存在", 404)
        return topic_status(topic)

    @router.post("/topics/{topic_id}/papers", response_model=TopicRead)
    async def add_topic_papers(topic_id: UUID, request: TopicPapersAdd) -> TopicRead:
        topic = repository.topic(topic_id)
        if topic is None:
            raise _error("TOPIC_NOT_FOUND", "专题不存在", 404)
        if jobs.get_running_job() is not None:
            raise _error("RESEARCH_BUSY", "任务运行中不能添加论文，请等待或取消后重试", 409)
        paper_ids = list(dict.fromkeys([*topic.paper_ids, *canonical_paper_ids(request.paper_ids)]))
        if len(paper_ids) > MAX_TOPIC_PAPERS:
            raise _error("TOPIC_TOO_MANY_PAPERS", f"专题最多 {MAX_TOPIC_PAPERS} 篇论文", 422)
        scope = _validate_scope(repository, request.scope)
        for item in scope:
            owner = repository.index_owner(item.index_id)
            if owner and owner[1] not in paper_ids:
                raise _error("SCOPE_PAPER_MISMATCH", "范围中的文档不属于专题论文", 422)
        scope = list({item.index_id: item for item in [*topic.scope, *scope]}.values())
        if paper_ids == topic.paper_ids and scope == topic.scope:
            return topic
        return repository.save_topic(topic.model_copy(update={
            "paper_ids": paper_ids, "scope": scope, "plan": None,
            "plan_revision": topic.plan_revision + 1, "updated_at": _now(),
        }))

    @router.get("/topics/{topic_id}/dialog", response_model=list[DialogTurn])
    def dialog_history(topic_id: UUID) -> list[DialogTurn]:
        if repository.topic(topic_id) is None:
            raise _error("TOPIC_NOT_FOUND", "专题不存在", 404)
        return services["dialog"].history(topic_id)

    @router.post("/topics/{topic_id}/dialog", response_model=ResearchJobRead, status_code=202)
    async def ask_research(topic_id: UUID, request: DialogRequest) -> ResearchJobRead:
        topic = repository.topic(topic_id)
        if topic is None:
            raise _error("TOPIC_NOT_FOUND", "专题不存在", 404)
        if not topic.paper_ids:
            raise _error("STUDY_PAPER_UNAVAILABLE", "请先选择本次研究的论文", 422)
        ranks = request.ranks
        if ranks and (len(ranks) != len(topic.paper_ids) or len(set(ranks)) != len(ranks) or min(ranks) < 1):
            raise _error("STUDY_SCOPE_INVALID", "序号与专题内论文不一致", 422)
        current = repository.latest_job_for_topic(topic_id, JobKind.DIALOG)
        if current and current.state in (JobState.RUNNING, JobState.QUEUED):
            raise _error("RESEARCH_BUSY", "本次研究还在进行，可等待或取消", 409)
        previous = None
        if request.parent_id or request.paragraph or request.anchor:
            previous = services["dialog"].previous(topic_id, request.parent_id) if request.parent_id else None
            if not previous or (request.paragraph and request.paragraph > len(previous.paragraphs)):
                raise _error("STUDY_PARENT_MISSING", "所选版本或段落不存在", 409)
            if request.anchor and (request.anchor.paper_id not in topic.paper_ids or
                                   not services["dialog"].valid_anchor(previous, request.anchor)):
                raise _error("STUDY_ANCHOR_INVALID", "所选文字与原文不一致，请在原文中重新选择", 409)
            if not ranks and previous.paper_numbers:
                last = max(previous.paper_numbers.values())
                for pid in topic.paper_ids:
                    if pid not in previous.paper_numbers:
                        last += 1
                    ranks.append(previous.paper_numbers.get(pid, last))
        sequence = [] if request.paragraph or request.anchor else study_sequence(request.question)
        if request.stage:
            parent = repository.job_input(request.parent_id) if request.parent_id else None
            if (not parent or not previous or previous.evidence_start == 0
                    or request.stage >= len(sequence) or parent.get("sequence") != sequence
                    or parent.get("stage") != request.stage - 1 or parent["question"] != request.question
                    or parent["paper_ids"] != list(map(str, topic.paper_ids))
                    or (parent["ranks"] or list(range(1, len(topic.paper_ids) + 1))) != ranks):
                raise _error("STUDY_SCOPE_INVALID", "任务顺序或论文范围已变，请检查上一份成果", 409)
        return jobs.submit(JobKind.DIALOG, {
            **request.model_dump(mode="json"),
            "allow_abstracts": request.accepts_abstracts(),
            "budget": study_budget(len(topic.paper_ids), jobs.default_budget).model_dump(),
            "sequence": sequence,
            "topic_id": str(topic_id), "paper_ids": [str(pid) for pid in topic.paper_ids],
            "scope": [s.model_dump(mode="json") for s in topic.scope],
        })

    @router.post("/topics/{topic_id}/dialog/{job_id}/resume", response_model=ResearchJobRead, status_code=202)
    async def resume_research(topic_id: UUID, job_id: UUID) -> ResearchJobRead:
        topic = repository.topic(topic_id)
        job = repository.job(job_id)
        payload = repository.job_input(job_id)
        if (
            not topic
            or not job
            or job.kind != JobKind.DIALOG
            or not payload
            or payload.get("paragraph")
            or payload.get("topic_id") != str(topic_id)
            or payload["paper_ids"] != list(map(str, topic.paper_ids))
            or payload["scope"] != [s.model_dump(mode="json") for s in topic.scope]
        ):
            raise _error("CHECKPOINT_UNAVAILABLE", "研究范围已变或没有可恢复的批次，请重新发起研究。", 409)
        current = repository.latest_job_for_topic(topic_id, JobKind.DIALOG)
        if current and current.state in (JobState.RUNNING, JobState.QUEUED):
            raise _error("RESEARCH_BUSY", "本次研究还在进行，可等待或取消", 409)
        if job.state == JobState.PARTIAL:
            saved = services["dialog"].previous(topic_id, job_id)
            payload["checkpoint"] = saved.table_checkpoint(payload["question"]) if saved else None
        if not payload.get("checkpoint") or job.state in (
            JobState.QUEUED,
            JobState.RUNNING,
            JobState.COMPLETED,
        ):
            raise _error("CHECKPOINT_UNAVAILABLE", "没有需要继续核对的批次。", 409)
        for row in payload["checkpoint"]["rows"]:
            for citation in row["citations"]:
                if not services["dialog"].valid_quote(Source.model_validate(citation)):
                    raise _error("CHECKPOINT_CHANGED", "引用原文已变，请重新核对全部论文。", 409)
        return jobs.submit(
            JobKind.DIALOG, payload, budget=study_budget(len(topic.paper_ids), jobs.default_budget)
        )

    @router.post("/topics/{topic_id}/plans", status_code=status.HTTP_202_ACCEPTED)
    async def generate_plan(topic_id: UUID, request: PlanGenerate | None = None) -> dict:
        topic = repository.topic(topic_id)
        if topic is None:
            raise _error("TOPIC_NOT_FOUND", "专题不存在", 404)
        if request and request.revision is not None and request.revision != topic.plan_revision:
            raise _error("PLAN_REVISION_CONFLICT", "计划版本已更新，请刷新后重试", 409)
        payload = {"topic_id": str(topic_id), "revision": topic.plan_revision}
        if request and request.goal is not None:
            payload["goal"] = request.goal
        job = jobs.submit(JobKind.PLAN, payload)
        return {"job": job}

    @router.put("/topics/{topic_id}/plan", response_model=TopicRead)
    def update_plan(topic_id: UUID, request: PlanUpdate) -> TopicRead:
        topic = repository.topic(topic_id)
        if topic is None:
            raise _error("TOPIC_NOT_FOUND", "专题不存在", 404)
        if topic.plan_revision != request.revision:
            raise _error(
                "PLAN_REVISION_CONFLICT",
                f"计划版本已更新（当前 {topic.plan_revision}），请刷新后重试",
                409,
            )
        try:
            previous = {str(t.id): t for t in topic.plan.tasks} if topic.plan else {}
            tasks = []
            for item in request.tasks:
                payload = dict(item)
                old = previous.get(str(payload.get("id")))
                payload["state"] = old.state if old else "PENDING"
                for name in (
                    "required_fields", "required_facts", "answer_requirements", "answer_constraints",
                ):
                    if old and payload.get("question") != old.question:
                        payload[name] = []
                    elif old and name not in payload:
                        payload[name] = getattr(old, name)
                task = PlanTask.model_validate(payload)
                task.validate_requirement_scope(topic.paper_ids)
                tasks.append(task)
            if len({t.id for t in tasks}) != len(tasks):
                raise ValueError("Duplicate task id")
        except Exception as error:  # noqa: BLE001 - validation message is user-facing
            raise _error("PLAN_INVALID", f"研究任务格式不正确：{error}", 422) from error
        if not 1 <= len(tasks) <= 8:
            raise _error("PLAN_TOO_LONG", "研究任务数量必须在 1 到 8 之间", 422)
        plan = ResearchPlan(tasks=tasks, revision=topic.plan_revision + 1)
        updated = topic.model_copy(
            update={"plan": plan, "plan_revision": plan.revision, "updated_at": _now(),
                    "goal": request.goal if request.goal is not None else topic.goal}
        )
        return repository.save_topic(updated)

    @router.post("/topics/{topic_id}/runs", status_code=status.HTTP_202_ACCEPTED)
    async def start_run(topic_id: UUID, request: RunCreate) -> dict:
        topic = repository.topic(topic_id)
        if topic is None:
            raise _error("TOPIC_NOT_FOUND", "专题不存在", 404)
        if topic.plan is None:
            raise _error("PLAN_REQUIRED", "请先保存研究计划", 409)
        if topic.plan_revision != request.plan_revision:
            raise _error(
                "PLAN_REVISION_CONFLICT",
                f"计划版本已更新（当前 {topic.plan_revision}），请确认后再运行",
                409,
            )
        active = jobs.get_running_job()
        if active is not None:
            raise _error("RESEARCH_BUSY", "已有一个研究任务在运行，请等待或取消", 409)
        job = jobs.submit(
            JobKind.RESEARCH,
            {"topic_id": str(topic_id), "plan_revision": request.plan_revision},
            budget=request.budget,
        )
        return {"job": job}

    @router.get("/topics/{topic_id}/comparison", response_model=ComparisonRead | None)
    def get_topic_comparison(topic_id: UUID) -> ComparisonRead | None:
        if repository.topic(topic_id) is None:
            raise _error("TOPIC_NOT_FOUND", "专题不存在", 404)
        return repository.latest_comparison_for_topic(topic_id)

    @router.get("/topics/{topic_id}/run", response_model=ResearchJobRead | None)
    def get_topic_run(topic_id: UUID) -> ResearchJobRead | None:
        """The most recent RESEARCH job for this topic, if any.

        The execution page uses this to re-attach after a refresh instead of
        starting a second run.
        """
        if repository.topic(topic_id) is None:
            raise _error("TOPIC_NOT_FOUND", "专题不存在", 404)
        return repository.latest_job_for_topic(topic_id, JobKind.RESEARCH)

    # ------------------------------------------------------------------
    # jobs
    # ------------------------------------------------------------------
    @router.get("/jobs/{job_id}", response_model=ResearchJobRead)
    def get_job(job_id: UUID) -> ResearchJobRead:
        job = jobs.get(job_id)
        if job is None:
            raise _error("JOB_NOT_FOUND", "任务不存在", 404)
        return job

    @router.get("/jobs/{job_id}/result")
    def get_result(job_id: UUID) -> dict:
        job = jobs.get(job_id)
        if job is None:
            raise _error("JOB_NOT_FOUND", "任务不存在", 404)
        if job.state not in _TERMINAL:
            raise _error("RESULT_NOT_READY", "任务尚未结束", 409)
        payload = jobs.result(job_id)
        if payload is None:
            raise _error(
                "RESULT_UNAVAILABLE",
                f"任务结束但没有可用结果（{job.stop_reason or job.state}）",
                409,
            )
        kind, result = payload
        return {"kind": kind, "result": result.model_dump(mode="json")}

    @router.get("/jobs/{job_id}/export")
    def download_study(
        job_id: UUID, format: Literal["md", "bib", "tex", "pdf", "csv", "matrix", "zip"] = "md",
    ) -> Response:
        result = jobs.result(job_id)
        if not result or result[0] != JobKind.DIALOG:
            raise _error("STUDY_NOT_FOUND", "该版本尚无研究成果", 404)
        if format == "matrix" and not result[1].matrix:
            raise _error("TABLE_NOT_FOUND", "该版本没有论文对照表", 422)
        extension = "table.csv" if format == "matrix" else format
        filename = f"ScholarOwl-{job_id.hex[:8]}.{extension}"
        content = (export_sequence(repository, job_id) if format == "zip"
                   else export_study(result[1], repository, format))
        if content is None:
            raise _error("STUDY_INCOMPLETE", "仅支持从最后一份成果导出本次连续研究", 409)
        return Response(
            content, media_type=CONTENT_TYPES[format],
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @router.get("/jobs/{job_id}/events", response_model=list[ResearchEvent])
    def get_events(
        job_id: UUID,
        # -1 means "from the beginning"; sequences start at 0.
        after_seq: int = Query(default=-1, ge=-1),
        limit: int = Query(default=100, ge=1, le=100),
    ) -> list[ResearchEvent]:
        if jobs.get(job_id) is None:
            raise _error("JOB_NOT_FOUND", "任务不存在", 404)
        return repository.events(job_id, after_seq, limit)

    @router.post("/jobs/{job_id}/cancel", response_model=ResearchJobRead)
    async def cancel_job(job_id: UUID) -> ResearchJobRead:
        try:
            return jobs.cancel(job_id)
        except LookupError as error:
            raise _error("JOB_NOT_FOUND", "任务不存在", 404) from error

    # ------------------------------------------------------------------
    # notes and reports
    # ------------------------------------------------------------------
    @router.post("/manuscripts/preview")
    def preview_manuscript(
        tex: Annotated[str, Body(embed=True, min_length=1, max_length=1_000_000)],
    ) -> Response:
        try:
            return Response(
                compile_tex(tex), media_type="application/pdf", headers={"Cache-Control": "no-store"}
            )
        except OSError as exc:
            raise _error("COMPILER_UNAVAILABLE", str(exc), 503) from exc
        except ValueError as exc:
            raise _error("LATEX_ERROR", str(exc), 422) from exc

    def manuscript_source(topic_id: UUID, job_id: UUID | None):
        if repository.topic(topic_id) is None:
            raise _error("TOPIC_NOT_FOUND", "专题不存在", 404)
        if job_id:
            result = services["dialog"].previous(topic_id, job_id)
            if not result:
                raise _error("STUDY_NOT_FOUND", "找不到对应的研究成果", 404)
            return result

    @router.get("/topics/{topic_id}/manuscript")
    def get_manuscript(topic_id: UUID, job_id: UUID | None = None,
                       revision: int | None = Query(None, ge=0)) -> Manuscript:
        source = manuscript_source(topic_id, job_id)
        saved = repository.manuscript(topic_id, job_id, revision)
        if saved:
            return saved
        if revision:
            raise _error("REVISION_NOT_FOUND", "找不到这个草稿版本", 404)
        tex = export_study(source, repository, "tex").decode() if source else (
            "\\documentclass[UTF8]{ctexart}\n\\begin{document}\n\\section*{标题}\n\n\\end{document}\n"
        )
        return Manuscript(revision=0, tex=tex)

    @router.post("/topics/{topic_id}/manuscript/suggestion")
    async def suggest_manuscript_edit(topic_id: UUID, selection: ManuscriptEdit) -> EditSuggestion:
        manuscript_source(topic_id, None)
        try:
            return await services["dialog"].suggest_edit(selection)
        except BudgetExhausted as error:
            raise _error("EDIT_TIMEOUT", "改写超时，请缩短选文后重试。", 504) from error
        except ValueError as error:
            if str(error) == "SELECT_PROSE":
                raise _error(str(error), "请选择纯正文，避开命令、公式和引文标记。", 422) from error
            if str(error) == "EDIT_INVALID":
                raise _error(str(error), "建议改变了数字或格式，已拦截。请调整要求。", 422) from error
            raise _error("EDIT_UNAVAILABLE", "未取得改写建议，请检查模型设置或稍后重试。", 503) from error

    @router.put("/topics/{topic_id}/manuscript")
    def save_manuscript(topic_id: UUID, draft: Manuscript, job_id: UUID | None = None) -> Manuscript:
        manuscript_source(topic_id, job_id)
        saved = repository.save_manuscript(topic_id, job_id, draft)
        if not saved:
            raise _error("REVISION_CONFLICT", "其他窗口已保存新版本。请先下载当前草稿，再重新打开。", 409)
        return saved

    @router.get("/topics/{topic_id}/notes", response_model=list[NoteRead])
    def list_notes(topic_id: UUID) -> list[NoteRead]:
        if repository.topic(topic_id) is None:
            raise _error("TOPIC_NOT_FOUND", "专题不存在", 404)
        return repository.notes(topic_id)

    @router.post(
        "/topics/{topic_id}/notes", response_model=NoteRead, status_code=status.HTTP_201_CREATED
    )
    def create_note(topic_id: UUID, request: NoteCreate) -> NoteRead:
        if repository.topic(topic_id) is None:
            raise _error("TOPIC_NOT_FOUND", "专题不存在", 404)
        return reports.save_note(topic_id, request.text, request.citations, "USER")

    @router.patch("/notes/{note_id}", response_model=NoteRead)
    def update_note(note_id: UUID, request: NoteUpdate) -> NoteRead:
        note = repository.note(note_id)
        if note is None:
            raise _error("NOTE_NOT_FOUND", "笔记不存在", 404)
        return repository.save_note(
            note.model_copy(update={"text": request.text, "updated_at": _now()})
        )

    @router.delete("/notes/{note_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_note(note_id: UUID) -> Response:
        if not repository.delete_note(note_id):
            raise _error("NOTE_NOT_FOUND", "笔记不存在", 404)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @router.get("/reports/{report_id}", response_model=ReportRead)
    def get_report(report_id: UUID) -> ReportRead:
        report = repository.report(report_id)
        if report is None:
            raise _error("REPORT_NOT_FOUND", "报告不存在", 404)
        return report

    @router.get("/reports/{report_id}/export")
    def export_report(report_id: UUID, format: str = Query(default="markdown")) -> Response:
        report = repository.report(report_id)
        if report is None:
            raise _error("REPORT_NOT_FOUND", "报告不存在", 404)
        if format != "markdown":
            raise _error("UNSUPPORTED_FORMAT", "只支持 markdown 导出", 422)
        return Response(
            content=report.markdown,
            media_type="text/markdown; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="report-{report_id}.md"'
            },
        )

    return router


_TERMINAL = {
    JobState.COMPLETED,
    JobState.PARTIAL,
    JobState.WAITING_INPUT,
    JobState.FAILED,
    JobState.CANCELLED,
    JobState.BUDGET_EXHAUSTED,
    JobState.INTERRUPTED,
}


def _validate_scope(
    repository: ResearchRepository, scope: list[DocumentScope]
) -> list[DocumentScope]:
    """Reject a scope whose index is not built or does not match its document."""
    for item in scope:
        document = repository.document(item.document_id)
        if document is None:
            raise _error("DOCUMENT_NOT_FOUND", f"文档 {item.document_id} 不存在", 422)
        owner = repository.index_owner(item.index_id)
        if owner is None or owner[0] != item.document_id:
            raise _error("INVALID_SCOPE", "范围中的索引与文档不匹配", 422)
    # De-duplicate while preserving order so the scope is stable.
    seen: set[tuple[str, str]] = set()
    unique: list[DocumentScope] = []
    for item in scope:
        key = (str(item.document_id), str(item.index_id))
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def _now():
    from paper_search.research.models import utcnow

    return utcnow()
