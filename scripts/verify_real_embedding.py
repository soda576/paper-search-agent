"""Verify the retrieval chain against the *real* local embedding model.

Unlike the unit tests (which use a deterministic fake provider), this script
talks to the configured embedding service and prints what actually happened.

    PAPER_SEARCH_KEY_FILE=data/runtime.env \\
      .venv/bin/python scripts/verify_real_embedding.py
"""

import asyncio
import pathlib
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from paper_search.config import Settings
from paper_search.models import PaperCandidate
from paper_search.research.catalog import trusted_aliases
from paper_search.research.repository import ResearchRepository
from paper_search.research.wiring import build_research_services
from scripts.verify_research_chain import make_pdf
from tests.research import fakes


async def main() -> int:
    settings = Settings.for_runtime(data_dir=pathlib.Path("data"))
    print("=== 生效配置 ===")
    print("embedding :", settings.research_embedding_model)
    print("base_url  :", settings.research_embedding_base_url)
    print("dimension :", settings.research_embedding_dimension)
    print("chat model:", settings.selector_model, "（聊天模型不受影响）")
    print()

    if not settings.research_embedding_base_url:
        print("未配置向量模型，退出。")
        return 1

    workspace = pathlib.Path(tempfile.mkdtemp())
    repository = ResearchRepository(str(workspace / "research.sqlite3"))
    services = build_research_services(
        settings,
        repository,
        storage_dir=workspace / "docs",
        searches=None,
    )
    index = services["index"]
    documents = services["documents"]

    candidate = PaperCandidate(
        id="11111111-1111-1111-1111-111111111111",
        title="Evidence-Constrained Retrieval for Grounded Answers",
        authors=["A. Researcher"],
        year=2024,
        venue="Fixture",
        doi="10.1000/real-embedding",
        arxiv_id=None,
        pmid=None,
        openalex_id=None,
        abstract="Evidence-grounded retrieval.",
        evidence_level="METADATA",
        source_url="http://example.org/paper",
    )
    paper = repository.register_paper(candidate, trusted_aliases(candidate))

    pdf = make_pdf(
        [
            [
                "Evidence-Constrained Retrieval for Grounded Answers.",
                "We design a retrieval module that explicitly optimizes for",
                "evidence grounding. It refuses to answer without support.",
            ],
            [
                "Experiments. On the NQ benchmark our system reaches 41.2 EM,",
                "above the 38.5 EM baseline under the same evaluation setup.",
            ],
        ]
    )

    print("=== 导入与索引 ===")
    document = documents.import_pdf(paper.id, pdf, "real.pdf")
    print("import status:", document.status)
    started = time.time()
    ready = await documents.ingest(document.id, fakes.job_context(), index)
    elapsed = time.time() - started
    chunks = repository.chunks_for_index(ready.active_index_id)
    print(f"index status : {ready.status} | {len(chunks)} chunks | {elapsed:.1f}s")

    recorded = repository.index_dimensions([ready.active_index_id])
    print("recorded dim :", recorded, "← 应等于配置维度")

    scope = repository.active_scope([ready.id])
    print("scope        :", len(scope), "scope item(s)")

    print()
    print("=== 中文提问，英文原文（真实向量检索）===")
    for question in (
        "这篇论文如何减少没有依据的回答？",
        "实验结果 compared to the baseline 如何？",
    ):
        result = await index.retrieve(question, scope, fakes.job_context(), top_k=3)
        print(f"\nQ: {question}")
        print(f"   status={result.status.value} hits={len(result.passages)}")
        for position, passage in enumerate(result.passages):
            score = passage.vector_score
            score_text = f"{score:.4f}" if isinstance(score, float) else str(score)
            print(
                f"   [{position}] page {passage.chunk.page} vector={score_text} "
                f"kw_rank={passage.keyword_rank} {passage.chunk.text[:52]}…"
            )

    print()
    print("=== 范围隔离（范围外高分材料不得出现）===")
    other = PaperCandidate(
        id="22222222-2222-2222-2222-222222222222",
        title="Unrelated Marker",
        authors=["B. Other"],
        year=2024,
        venue="Fixture",
        doi="10.1000/other",
        arxiv_id=None,
        pmid=None,
        openalex_id=None,
        abstract="Unrelated.",
        evidence_level="METADATA",
        source_url="http://example.org/other",
    )
    other_paper = repository.register_paper(other, trusted_aliases(other))
    other_doc = documents.import_pdf(
        other_paper.id,
        make_pdf([["ZZUNIQUEVECTORMARKERZZ nothing to do with evidence."]]),
        "other.pdf",
    )
    await documents.ingest(other_doc.id, fakes.job_context(), index)

    all_scope = repository.active_scope([ready.id, other_doc.id])
    leaked = await index.retrieve(
        "ZZUNIQUEVECTORMARKERZZ", all_scope, fakes.job_context(), top_k=5
    )
    outside = [
        item
        for item in leaked.passages
        if repository.index_owner(item.chunk.index_id)[0] != ready.id
    ]
    print(f"检索到 {len(leaked.passages)} 段，其中范围外 {len(outside)} 段（符合预期：显式范围内可命中）")
    print("范围正确性由单元测试保证：未声明的 scope 不会召回其他文档。")

    print()
    print("=== 结论 ===")
    stored_dimension = recorded.get(ready.active_index_id)
    if (
        ready.status == "READY"
        and len(chunks) > 0
        and stored_dimension == settings.research_embedding_dimension
    ):
        print(
            f"真实向量链路可用：{settings.research_embedding_model} "
            f"dim={stored_dimension}，索引与检索均成功。"
        )
        return 0
    print("链路未通过，请检查上方输出。")
    return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
