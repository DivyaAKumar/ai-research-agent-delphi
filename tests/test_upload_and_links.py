"""Offline tests for Module 10B: safe URL loading, REST upload routes, and UI paperclip hook."""

import socket
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from agno.media import File as AgnoFile
from fastapi.testclient import TestClient

from research_assistant.config import Settings
from research_assistant.rag import DuckDBStore, load_url
from research_assistant.runner import ResearchAssistant
from research_assistant.ui import create_app, make_retrieved_context_hooks

DUMMY_API_KEY = "sk-or-v1-unit_test_dummy_key_0010b"


class FakeEmbedder:
    """Deterministic local embedder avoiding ONNX downloads in unit tests."""

    embedding_dim = 384

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.2] * 384 for _ in texts]

    def embed_query(self, _query: str) -> list[float]:
        return [0.2] * 384


def _public_resolver(host: str, port: int, **_kwargs: object) -> list[tuple]:
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


def _make_html_client(html: str, status_code: int = 200) -> httpx.Client:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=status_code,
            headers={"content-type": "text/html; charset=utf-8"},
            content=html.encode("utf-8"),
        )

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_load_url_extracts_clean_text_and_strips_scripts() -> None:
    html = (
        "<html><head><title>Doc</title><style>.hidden{display:none}</style></head>"
        "<body><h1>Delphi Release</h1><script>alert('xss')</script>"
        "<noscript>Enable JS</noscript><p>Revenue grew 15% year over year.</p></body></html>"
    )
    with _make_html_client(html) as client:
        loaded = load_url(
            "https://example.com/docs/release-notes",
            client=client,
            resolver=_public_resolver,
        )

    assert loaded.source_filename == "url__example_com_docs_release_notes.txt"
    assert len(loaded.content_hash) == 64
    text = loaded.pages[0].text
    assert "Delphi Release" in text
    assert "Revenue grew 15% year over year." in text
    assert "alert('xss')" not in text
    assert "Enable JS" not in text
    assert "display:none" not in text


@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://127.0.0.1/",
        "http://169.254.169.254/",
        "http://10.0.0.1/",
        "file:///etc/passwd",
    ],
)
def test_load_url_blocks_ssrf_and_non_http_schemes(blocked_url: str) -> None:
    with pytest.raises(ValueError):
        load_url(blocked_url, resolver=_public_resolver)


def test_load_url_blocks_redirects_and_oversized_responses() -> None:
    with _make_html_client("moved", status_code=302) as redirect_client:
        with pytest.raises(ValueError, match="HTTP 302"):
            load_url(
                "https://example.com/redirect",
                client=redirect_client,
                resolver=_public_resolver,
            )

    def oversized_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            headers={"content-type": "text/plain"},
            content=b"a" * (2 * 1024 * 1024 + 10),
        )

    with httpx.Client(transport=httpx.MockTransport(oversized_handler)) as big_client:
        with pytest.raises(ValueError, match="maximum size"):
            load_url(
                "https://example.com/big",
                client=big_client,
                resolver=_public_resolver,
            )


def test_document_rest_routes_upload_url_list_and_delete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        openrouter_api_key=DUMMY_API_KEY,
        session_db_path=tmp_path / "sessions.db",
    )
    html_client = _make_html_client("<html><body><p>Public guide text.</p></body></html>")

    with DuckDBStore(":memory:") as store, html_client:
        assistant = ResearchAssistant(settings=settings, store=store, embedder=FakeEmbedder())
        original_ingest_url = assistant.ingest_url

        def mocked_ingest_url(url: str, **_kwargs: object):
            return original_ingest_url(url, client=html_client, resolver=_public_resolver)

        monkeypatch.setattr(assistant, "ingest_url", mocked_ingest_url)
        app = create_app(settings=settings, assistant=assistant)

        with TestClient(app) as client:
            ok_upload = client.post(
                "/documents/upload",
                files={"file": ("uploaded_notes.txt", b"Uploaded content here.", "text/plain")},
            )
            assert ok_upload.status_code == 200
            assert ok_upload.json()["status"] == "inserted"

            bad_upload = client.post(
                "/documents/upload",
                files={"file": ("malware.exe", b"MZ\x90\x00", "application/octet-stream")},
            )
            assert bad_upload.status_code == 400

            url_upload = client.post(
                "/documents/url",
                json={"url": "https://example.com/guide"},
            )
            assert url_upload.status_code == 200
            url_filename = url_upload.json()["source_filename"]
            assert url_filename == "url__example_com_guide.txt"

            listed = client.get("/documents")
            assert listed.status_code == 200
            names = [doc["source_filename"] for doc in listed.json()["documents"]]
            assert "uploaded_notes.txt" in names
            assert url_filename in names

            deleted = client.delete("/documents/uploaded_notes.txt")
            assert deleted.status_code == 200
            assert deleted.json() == {"deleted": True}

            missing = client.delete("/documents/does_not_exist.txt")
            assert missing.status_code == 404


def test_paperclip_pre_hook_ingests_clears_files_and_updates_dynamic_instructions(
    tmp_path: Path,
) -> None:
    settings = Settings(
        _env_file=None,
        openrouter_api_key=DUMMY_API_KEY,
        session_db_path=tmp_path / "sessions.db",
    )
    with DuckDBStore(tmp_path / "knowledge.duckdb") as store:
        assistant = ResearchAssistant(settings=settings, store=store, embedder=FakeEmbedder())
        team = assistant.build_team()
        assert callable(team.instructions)
        assert "None (knowledge base is currently empty)" in " ".join(team.instructions())

        pre_hook, _post_hook = make_retrieved_context_hooks(
            assistant.chunk_collector,
            settings=settings,
            assistant=assistant,
        )
        attachment = AgnoFile(filename="paperclip_note.txt", content=b"Hello from paperclip.")
        run_input = SimpleNamespace(input_content="Summarize this file.", files=[attachment])

        pre_hook(run_input)

        assert run_input.files == []
        assert "[Uploaded and indexed: paperclip_note.txt]" in run_input.input_content
        assert "paperclip_note.txt" in assistant._current_filenames()
        assert "paperclip_note.txt" in " ".join(team.instructions())
