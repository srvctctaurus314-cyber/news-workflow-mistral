"""Tech news digest workflow tests: external effects are mocked, not the engine."""

import asyncio
import base64
import json
from datetime import timedelta
from typing import Any

import pytest
from mistralai.workflows.testing import create_test_worker

import worker.workflows.tech_news_digest as digest_module
from worker.workflows.tech_news_digest import (
    TechNewsDigest,
    _build_email_bodies,
    _slug_to_title,
    fetch_blog_headlines,
    fetch_hn_stories,
    select_and_summarize,
    synthesize_and_send,
    write_podcast_script,
)

FAKE_MP3 = b"FAKE_MP3_BYTES"
HN_PAYLOAD = {
    "hits": [
        {
            "title": "A new open-weights model",
            "url": "https://example.com/model",
            "points": 250,
            "num_comments": 80,
            "objectID": "1",
        },
        {"title": "Show HN: side project", "url": None, "points": 5, "num_comments": 1, "objectID": "2"},
    ]
}
SITEMAP = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>https://pasqualepillitteri.it/fr/news/1/glm-5-4-api-prix-modeles</loc><lastmod>2026-12-02T13:33:54+00:00</lastmod></url>
  <url><loc>https://pasqualepillitteri.it/fr/</loc><lastmod>2026-12-02T13:30:00+00:00</lastmod></url>
</urlset>
"""


class FakeResponse:
    def __init__(self, payload: Any = None, content: bytes = b"") -> None:
        self._payload = payload
        self.content = content
        self.status_code = 200

    def json(self) -> Any:
        return self._payload

    def raise_for_status(self) -> None:
        return None


class FakeAsyncClient:
    def __init__(self, **_kwargs: Any) -> None:
        pass

    async def __aenter__(self) -> "FakeAsyncClient":
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None

    async def get(self, url: str) -> FakeResponse:
        if "hn.algolia.com" in url:
            return FakeResponse(payload=HN_PAYLOAD)
        return FakeResponse(content=SITEMAP.encode())


class FakeSpeech:
    audio_data = base64.b64encode(FAKE_MP3).decode()


def _fake_mistral_client() -> Any:
    class FakeSpeechApi:
        @staticmethod
        async def complete_async(**_kwargs: Any) -> Any:
            return FakeSpeech()

    class FakeAudioApi:
        speech = FakeSpeechApi()

    class FakeMistral:
        audio = FakeAudioApi()

    return FakeMistral()


@pytest.fixture()
def mocked_externals(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []

    monkeypatch.setattr("httpx.AsyncClient", FakeAsyncClient)

    class FakeChoice:
        class message:  # noqa: N801
            content = "Bonjour, voici le brief tech du jour."

    class FakeChatResponse:
        choices = [FakeChoice()]

    async def fake_chat(_request: Any) -> Any:
        return FakeChatResponse()

    async def fake_parse(_model: Any, _request: Any) -> Any:
        return digest_module.SelectedDigest(
            entries=[
                digest_module.DigestCandidate(
                    item_number=1,
                    title="Nouveau modèle open-weights",
                    summary="Un modèle open-weights efficace a été publié.",
                )
            ]
        )

    async def fake_call_tool(self: Any, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        sent.append({"tool_name": tool_name, "arguments": arguments})
        return {"content": [{"type": "text", "text": json.dumps({"id": "msg_1", "threadId": "t_1"})}]}

    monkeypatch.setattr(digest_module, "mistralai_chat_complete", fake_chat)
    monkeypatch.setattr(digest_module, "chat_parse_to_model", fake_parse)
    monkeypatch.setattr(digest_module, "get_mistral_client", lambda: _fake_mistral_client())
    monkeypatch.setattr(digest_module.ToolCallClient, "call_tool", fake_call_tool)
    return sent


def test_slug_to_title() -> None:
    assert _slug_to_title("glm-5-4-api-prix-modeles") == "Glm 5 4 api prix modeles"


def test_build_email_bodies_lists_entries() -> None:
    html, text = _build_email_bodies(
        [
            digest_module.DigestEntry(
                title="Titre", summary="Résumé.", url="https://example.com", source="HackerNews"
            )
        ],
        "02/12/2026",
    )
    assert "Brief tech du 02/12/2026" in html
    assert "Titre" in html and "Résumé." in html
    assert "Titre" in text


async def test_digest_dry_run_does_not_send_email(mocked_externals: list[dict[str, Any]], temporal_env: Any) -> None:
    async with create_test_worker(
        temporal_env,
        workflows=[TechNewsDigest],
        activities=[
            fetch_hn_stories,
            fetch_blog_headlines,
            select_and_summarize,
            write_podcast_script,
            synthesize_and_send,
        ],
    ):
        handle = await temporal_env.client.start_workflow(
            "tech_news_digest",
            {"recipient_email": "test@example.com", "dry_run": True},
            id="test-digest-dry-run",
            task_queue="test-task-queue",
            execution_timeout=timedelta(seconds=30),
        )
        result = await asyncio.wait_for(handle.result(), timeout=35)

    assert len(result["entries"]) == 1
    assert result["entries"][0]["source"] == "HackerNews"
    assert result["entries"][0]["url"] == "https://example.com/model"
    assert result["podcast_script"] == "Bonjour, voici le brief tech du jour."
    assert result["audio_size_bytes"] == len(FAKE_MP3)
    assert result["email_sent"] is False
    assert mocked_externals == []


async def test_digest_sends_email_with_audio(mocked_externals: list[dict[str, Any]], temporal_env: Any) -> None:
    async with create_test_worker(
        temporal_env,
        workflows=[TechNewsDigest],
        activities=[
            fetch_hn_stories,
            fetch_blog_headlines,
            select_and_summarize,
            write_podcast_script,
            synthesize_and_send,
        ],
    ):
        handle = await temporal_env.client.start_workflow(
            "tech_news_digest",
            {"recipient_email": "test@example.com", "dry_run": False},
            id="test-digest-send",
            task_queue="test-task-queue",
            execution_timeout=timedelta(seconds=30),
        )
        result = await asyncio.wait_for(handle.result(), timeout=35)

    assert result["email_sent"] is True
    assert result["email_id"] == "msg_1"
    assert len(mocked_externals) == 1
    call = mocked_externals[0]
    assert call["tool_name"] == "send_email"
    arguments = call["arguments"]
    assert arguments["to"] == ["test@example.com"]
    attachment = arguments["attachments"][0]
    assert attachment["filename"] == "podcast-tech.mp3"
    assert attachment["mimeType"] == "audio/mpeg"
    assert base64.b64decode(attachment["content"]) == FAKE_MP3
