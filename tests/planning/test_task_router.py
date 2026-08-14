import pytest

from paper_search.models import CreateSearch
from paper_search.planning.models import QueryTaskType
from paper_search.planning.planner import QueryPlanner
from paper_search.planning.query_generator import QueryAugmentation


class StaticAugmenter:
    def __init__(self, augmentation: QueryAugmentation) -> None:
        self.augmentation = augmentation

    async def augment(self, _intent):
        return self.augmentation


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "augmentation", "expected"),
    [
        (
            "Attention Is All You Need",
            QueryAugmentation(),
            QueryTaskType.KNOWN_PAPER,
        ),
        (
            "Which paper introduced the Transformer architecture?",
            QueryAugmentation(),
            QueryTaskType.KNOWN_PAPER,
        ),
        (
            "the GPT-2 paper",
            QueryAugmentation(),
            QueryTaskType.KNOWN_PAPER,
        ),
        (
            "BART by Lewis et al.",
            QueryAugmentation(),
            QueryTaskType.KNOWN_PAPER,
        ),
        (
            "找多模态情感识别相关论文",
            QueryAugmentation(topics=("multimodal emotion recognition",)),
            QueryTaskType.PAPER_SET,
        ),
        (
            "系统综述多模态抑郁识别研究",
            QueryAugmentation(topics=("multimodal depression detection",)),
            QueryTaskType.SURVEY,
        ),
        (
            "papers by David Harel in Nature",
            QueryAugmentation(
                authors=("David Harel",),
                venues=("Nature",),
            ),
            QueryTaskType.METADATA_FILTER,
        ),
        (
            "Papers citing the DistilBERT paper after 2022",
            QueryAugmentation(),
            QueryTaskType.METADATA_FILTER,
        ),
        (
            "Claire Cardie ACL papers published at 2014 or 2017",
            QueryAugmentation(),
            QueryTaskType.METADATA_FILTER,
        ),
        (
            "Neurocomputing papers about multimodal emotion recognition",
            QueryAugmentation(
                topics=("multimodal emotion recognition",),
                venues=("Neurocomputing",),
            ),
            QueryTaskType.PAPER_SET,
        ),
    ],
)
async def test_planner_classifies_query_task_type(
    query: str,
    augmentation: QueryAugmentation,
    expected: QueryTaskType,
) -> None:
    intent = await QueryPlanner(
        reference_year=2026,
        augmenter=StaticAugmenter(augmentation),
    ).plan(CreateSearch(query=query))

    assert intent.task_type is expected


@pytest.mark.asyncio
async def test_model_suggestion_cannot_invent_known_paper_intent() -> None:
    intent = await QueryPlanner(
        reference_year=2026,
        augmenter=StaticAugmenter(
            QueryAugmentation(
                task_type=QueryTaskType.KNOWN_PAPER,
                topics=("graph neural networks",),
            )
        ),
    ).plan(CreateSearch(query="Find recent graph neural network papers"))

    assert intent.task_type is QueryTaskType.PAPER_SET
