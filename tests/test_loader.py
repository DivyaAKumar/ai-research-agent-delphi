"""Offline unit tests for validated PDF, TXT, and Markdown document loading."""

from pathlib import Path

import pytest

from research_assistant.rag.loader import MAX_FILE_SIZE_BYTES, load_document

SAMPLE_DOCS_DIR = Path("data/sample_docs")


def test_load_sample_pdf_extracts_both_pages_and_hash() -> None:
    loaded = load_document(SAMPLE_DOCS_DIR / "annual_report.pdf")
    reloaded = load_document(SAMPLE_DOCS_DIR / "annual_report.pdf")

    assert loaded.source_filename == "annual_report.pdf"
    assert len(loaded.content_hash) == 64
    assert loaded.content_hash == reloaded.content_hash
    assert len(loaded.pages) == 2
    assert [page.page_number for page in loaded.pages] == [1, 2]
    assert "$120,000,000" in loaded.pages[0].text
    assert "$22.4 million" in loaded.pages[1].text


def test_load_sample_markdown_and_text_files() -> None:
    policy = load_document(SAMPLE_DOCS_DIR / "company_policy.md")
    notes = load_document(SAMPLE_DOCS_DIR / "project_notes.txt")

    assert len(policy.pages) == 1
    assert policy.pages[0].page_number is None
    assert "30 calendar days" in policy.pages[0].text

    assert len(notes.pages) == 1
    assert notes.pages[0].page_number is None
    assert "DuckDB" in notes.pages[0].text


def test_rejects_unsupported_extension(tmp_path: Path) -> None:
    script = tmp_path / "script.py"
    script.write_text("print('hi')", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file extension"):
        load_document(script)


def test_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "does_not_exist.txt")


def test_rejects_empty_file(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.txt"
    empty_file.write_bytes(b"")

    with pytest.raises(ValueError, match="empty"):
        load_document(empty_file)


def test_rejects_fake_pdf_without_magic_bytes(tmp_path: Path) -> None:
    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_text("not actually a pdf", encoding="utf-8")

    with pytest.raises(ValueError, match="%PDF-"):
        load_document(fake_pdf)


def test_rejects_oversized_file(tmp_path: Path) -> None:
    big_file = tmp_path / "too_big.txt"
    with big_file.open("wb") as handle:
        handle.seek(MAX_FILE_SIZE_BYTES)
        handle.write(b"x")

    with pytest.raises(ValueError, match="maximum size"):
        load_document(big_file)


def test_rejects_invalid_utf8_text_file(tmp_path: Path) -> None:
    bad_utf8 = tmp_path / "binary.txt"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x01")

    with pytest.raises(ValueError, match="UTF-8"):
        load_document(bad_utf8)


def test_rejects_whitespace_only_markdown(tmp_path: Path) -> None:
    blank_md = tmp_path / "blank.md"
    blank_md.write_text("   \n\t\n  ", encoding="utf-8")

    with pytest.raises(ValueError, match="whitespace"):
        load_document(blank_md)


def test_rejects_path_traversal_outside_allowed_root(tmp_path: Path) -> None:
    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    outside_file = tmp_path / "secret.txt"
    outside_file.write_text("private content", encoding="utf-8")

    traversal_path = allowed_dir / ".." / "secret.txt"
    with pytest.raises(ValueError, match="outside allowed root"):
        load_document(traversal_path, allowed_root=allowed_dir)


def test_load_extensionless_readme_case_insensitive(tmp_path: Path) -> None:
    readme = tmp_path / "README"
    readme.write_text("Project setup instructions for local DuckDB.", encoding="utf-8")

    loaded = load_document(readme)

    assert loaded.source_filename == "README"
    assert len(loaded.pages) == 1
    assert "DuckDB" in loaded.pages[0].text


def test_rejects_extensionless_non_readme_file(tmp_path: Path) -> None:
    license_file = tmp_path / "NOTES"
    license_file.write_text("Not an allowed extensionless filename.", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file extension"):
        load_document(license_file)
