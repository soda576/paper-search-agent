from paper_search.bootstrap import build_default_service
from paper_search.config import Settings


def test_default_agent_selector_uses_long_abstract_funnel(tmp_path) -> None:
    service = build_default_service(
        Settings(
            data_dir=tmp_path,
            selector_base_url="https://model.example/v1",
            selector_api_key="secret",
            selector_model="fast-model",
        )
    )

    assert service.model_selector is not None
    assert service.model_selector.provider.abstract_char_limit == 3_000
    assert service.model_selector.limits.max_candidates == 100
    assert service.p15_final_ranker is not None
    assert service.p15_final_ranker.configuration.model == "deepseek-v4-flash"
    assert service.p15_final_ranker.configuration.temperature == 0
    assert service.p15_final_ranker.configuration.thinking_type == "disabled"
