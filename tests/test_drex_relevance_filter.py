"""DrexRelevanceFilter: the request it sends, how it decides, and how it fails."""

import json
import re
from pathlib import Path

import httpx
import pytest

from crawl4ai.async_configs import to_serializable_dict
from crawl4ai.deep_crawling import filters
from crawl4ai.deep_crawling.filters import DrexRelevanceFilter

HEAD = (
    "<head><title>Proxy &amp; Security</title>"
    '<meta name="description" content="Rotate proxies and set SSL options.">'
    '<meta name="viewport" content="width=device-width"></head>'
)


def fake_drex(monkeypatch, *responses, head=HEAD):
    """Serve the given (status, body) responses in order and record each request."""
    sent = []
    queue = list(responses)

    def handler(request):
        sent.append(request)
        status, body = queue.pop(0)
        return httpx.Response(status, json=body, headers={"retry-after-ms": "1"})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        filters.httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
    )

    async def peek_html(url, timeout=0.3):
        return head

    monkeypatch.setattr(filters.HeadPeekr, "peek_html", peek_html)
    return sent


def answer(p):
    return 200, {"answers": {"relevant": {"type": "noul", "noul": p, "confidence": p}}}


def pyproject_version_attr():
    text = (Path(__file__).parents[1] / "pyproject.toml").read_text()
    assert re.search(r'^name = "Crawl4AI"$', text, re.M)
    assert 'version = {attr = "crawl4ai.__version__.__version__"}' in text


@pytest.mark.asyncio
async def test_sends_query_page_and_client_headers(monkeypatch):
    from crawl4ai.__version__ import __version__

    pyproject_version_attr()
    sent = fake_drex(monkeypatch, answer(0.9))
    f = DrexRelevanceFilter(query="rotate proxies", api_key="test-key")

    assert await f.apply("https://docs.example.com/proxy/") is True
    request = sent[0]
    assert str(request.url) == "https://console.nace.ai/v1/systemone"
    assert request.headers["Authorization"] == "Bearer test-key"
    client = f"crawl4ai/{__version__}"
    assert request.headers["X-Nace-Client"] == client
    assert request.headers["User-Agent"] == client
    assert len(client) <= 64 and re.fullmatch(r"[A-Za-z0-9 ._@+\-/]+", client)
    body = json.loads(request.content)
    assert body["model"] == "drex-latest"
    assert body["state"] == {
        "query": "rotate proxies",
        "url": "https://docs.example.com/proxy/",
        "title": "Proxy &amp; Security",
        "description": "Rotate proxies and set SSL options.",
    }
    assert body["questions"]["relevant"]["type"] == "noul"


@pytest.mark.asyncio
async def test_threshold_is_a_probability(monkeypatch):
    fake_drex(monkeypatch, answer(0.59), answer(0.6))
    f = DrexRelevanceFilter(query="q", threshold=0.6, api_key="k")

    assert await f.apply("https://a.example/") is False
    assert await f.apply("https://b.example/") is True
    assert (f.stats.total_urls, f.stats.passed_urls, f.stats.rejected_urls) == (2, 1, 1)


@pytest.mark.asyncio
async def test_retries_rate_limit_then_decides(monkeypatch):
    sent = fake_drex(monkeypatch, (429, {}), (529, {}), answer(0.8))
    f = DrexRelevanceFilter(query="q", api_key="k")

    assert await f.apply("https://a.example/") is True
    assert len(sent) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response", [(500, {}), (401, {"error": {}}), (200, {"answers": {}})]
)
async def test_rejects_when_drex_fails(monkeypatch, response):
    fake_drex(monkeypatch, response)
    f = DrexRelevanceFilter(query="q", api_key="k")

    assert await f.apply("https://a.example/") is False


@pytest.mark.asyncio
async def test_rejects_without_head_and_skips_drex(monkeypatch):
    sent = fake_drex(monkeypatch, head=None)
    f = DrexRelevanceFilter(query="q", api_key="k")

    assert await f.apply("https://a.example/") is False
    assert sent == []


def test_api_key_from_env_and_never_serialized(monkeypatch):
    monkeypatch.delenv("NACE_API_KEY", raising=False)
    with pytest.raises(ValueError):
        DrexRelevanceFilter(query="q")

    monkeypatch.setenv("NACE_API_KEY", "env-key")
    f = DrexRelevanceFilter(query="q", threshold=0.7)
    dumped = json.dumps(to_serializable_dict(f))
    assert "env-key" not in dumped
    assert "DrexRelevanceFilter" in dumped and "0.7" in dumped
