from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from paper_search.orchestration.search_controller import SearchController
    from paper_search.orchestration.source_router import RouteSelection, SourceRouter

__all__ = ["RouteSelection", "SearchController", "SourceRouter"]


def __getattr__(name: str):
    if name == "SearchController":
        from paper_search.orchestration.search_controller import SearchController

        return SearchController
    if name in {"RouteSelection", "SourceRouter"}:
        from paper_search.orchestration.source_router import (
            RouteSelection,
            SourceRouter,
        )

        return {
            "RouteSelection": RouteSelection,
            "SourceRouter": SourceRouter,
        }[name]
    raise AttributeError(name)
