import httpx
import pytest

from paper_search.api import app


@pytest.mark.asyncio
async def test_default_app_exposes_health() -> None:
    assert app.title == "智能论文搜索推荐系统"
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
