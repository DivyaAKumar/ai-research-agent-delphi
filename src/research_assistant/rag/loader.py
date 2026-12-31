"""Validated loader for `.pdf`, `.txt`, `.md`, extensionless `README`, and safe web URLs."""

import hashlib
import io
import ipaddress
import re
import socket
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from pypdf import PdfReader
from pypdf.errors import PdfReadError, PyPdfError

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".txt", ".md"})
ALLOWED_EXTENSIONLESS_FILENAMES = frozenset({"readme"})
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024
MAX_URL_RESPONSE_BYTES = 2 * 1024 * 1024
URL_TIMEOUT_SECONDS = 5.0
MAX_PDF_PAGES = 200
PDF_MAGIC_BYTES = b"%PDF-"

_HORIZONTAL_SPACES = re.compile(r"[ \t]+")
_EXCESS_NEWLINES = re.compile(r"\n{3,}")
_URL_SLUG_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_SKIPPED_HTML_TAGS = frozenset({"script", "style", "noscript"})
_BLOCK_HTML_TAGS = frozenset(
    {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"}
)


@dataclass(frozen=True)
class LoadedPage:
    """Extracted text for a single PDF page (`page_number >= 1`) or plain text file (`None`)."""

    page_number: int | None
    text: str


@dataclass(frozen=True)
class LoadedDocument:
    """Validated document bytes metadata and normalized page contents."""

    source_filename: str
    content_hash: str
    file_size_bytes: int
    pages: list[LoadedPage]


class _VisibleTextExtractor(HTMLParser):
    """Minimal stdlib HTML parser that strips script/style/noscript tags."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_lower = tag.lower()
        if tag_lower in _SKIPPED_HTML_TAGS:
            self._skip_depth += 1
        elif tag_lower in _BLOCK_HTML_TAGS and self._skip_depth == 0:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag_lower = tag.lower()
        if tag_lower in _SKIPPED_HTML_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag_lower in _BLOCK_HTML_TAGS and self._skip_depth == 0:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._parts.append(data)

    def get_text(self) -> str:
        return "".join(self._parts)


def is_supported_filename(path: Path) -> bool:
    """Return True for supported extensions or case-insensitive extensionless `README`."""
    if path.suffix.lower() in SUPPORTED_EXTENSIONS:
        return True
    return not path.suffix and path.name.lower() in ALLOWED_EXTENSIONLESS_FILENAMES


def _normalize_text(text: str) -> str:
    unified = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_HORIZONTAL_SPACES.sub(" ", line).strip() for line in unified.split("\n")]
    collapsed = _EXCESS_NEWLINES.sub("\n\n", "\n".join(lines))
    return collapsed.strip()


def _validate_path(file_path: Path | str, allowed_root: Path | None) -> Path:
    path = Path(file_path)
    if allowed_root is not None:
        resolved_path = path.resolve()
        resolved_root = Path(allowed_root).resolve()
        if not resolved_path.is_relative_to(resolved_root):
            raise ValueError(f"Path '{path}' is outside allowed root '{resolved_root}'.")
        path = resolved_path

    if not path.exists():
        raise FileNotFoundError(f"Document not found: '{path}'.")
    if not path.is_file():
        raise ValueError(f"Path is not a regular file: '{path}'.")
    if not is_supported_filename(path):
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file extension '{path.suffix}'. Allowed: {allowed}, README.")
    return path


def _validate_file_size(path: Path) -> int:
    file_size = path.stat().st_size
    if file_size == 0:
        raise ValueError(f"Document is empty: '{path.name}'.")
    if file_size > MAX_FILE_SIZE_BYTES:
        raise ValueError(
            f"Document '{path.name}' exceeds maximum size of {MAX_FILE_SIZE_BYTES} bytes."
        )
    return file_size


def _extract_pdf_pages(raw_bytes: bytes, source_filename: str) -> list[LoadedPage]:
    if not raw_bytes.startswith(PDF_MAGIC_BYTES):
        raise ValueError(f"Invalid PDF file '{source_filename}': missing %PDF- header.")

    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except (PdfReadError, PyPdfError, ValueError, OSError) as exc:
        raise ValueError(f"Corrupted PDF file '{source_filename}': {exc}") from exc

    if reader.is_encrypted:
        raise ValueError(f"Encrypted PDF files are not supported: '{source_filename}'.")
    if len(reader.pages) > MAX_PDF_PAGES:
        raise ValueError(
            f"PDF '{source_filename}' has {len(reader.pages)} pages; limit is {MAX_PDF_PAGES}."
        )

    pages: list[LoadedPage] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except (PdfReadError, PyPdfError, ValueError) as exc:
            raise ValueError(
                f"Failed to read page {page_number} of '{source_filename}': {exc}"
            ) from exc
        cleaned = _normalize_text(raw_text)
        if cleaned:
            pages.append(LoadedPage(page_number=page_number, text=cleaned))

    if not pages:
        raise ValueError(f"PDF '{source_filename}' contains no extractable text.")
    return pages


def _extract_text_pages(raw_bytes: bytes, source_filename: str) -> list[LoadedPage]:
    try:
        decoded = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(f"File '{source_filename}' is not valid UTF-8 text: {exc}") from exc

    cleaned = _normalize_text(decoded)
    if not cleaned:
        raise ValueError(f"Document '{source_filename}' contains only whitespace.")
    return [LoadedPage(page_number=None, text=cleaned)]


def load_document(file_path: Path | str, allowed_root: Path | None = None) -> LoadedDocument:
    """Validate and load a `.pdf`, `.txt`, `.md`, or `README` file with its SHA-256 hash."""
    path = _validate_path(file_path, allowed_root=allowed_root)
    file_size = _validate_file_size(path)
    raw_bytes = path.read_bytes()
    content_hash = hashlib.sha256(raw_bytes).hexdigest()

    if path.suffix.lower() == ".pdf":
        pages = _extract_pdf_pages(raw_bytes, source_filename=path.name)
    else:
        pages = _extract_text_pages(raw_bytes, source_filename=path.name)

    return LoadedDocument(
        source_filename=path.name,
        content_hash=content_hash,
        file_size_bytes=file_size,
        pages=pages,
    )


def _validate_public_url(url: str, resolver: Callable[..., list[Any]]) -> tuple[str, str]:
    cleaned_url = url.strip() if isinstance(url, str) else ""
    parts = urlsplit(cleaned_url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ValueError("URL must start with http:// or https:// and include a valid hostname.")

    hostname = parts.hostname
    try:
        if not ipaddress.ip_address(hostname).is_global:
            raise ValueError(f"Blocked non-public URL host: '{hostname}'.")
    except ValueError as exc:
        if str(exc).startswith("Blocked non-public"):
            raise

    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        addr_info = resolver(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"Failed to resolve host '{hostname}': {exc}") from exc

    if not addr_info:
        raise ValueError(f"Host '{hostname}' did not resolve to any IP address.")

    for entry in addr_info:
        resolved_ip = str(entry[4][0])
        if not ipaddress.ip_address(resolved_ip).is_global:
            raise ValueError(f"Blocked non-public IP '{resolved_ip}' for host '{hostname}'.")

    return cleaned_url, hostname


def _build_url_source_filename(url: str, hostname: str) -> str:
    safe_host = _URL_SLUG_NON_ALNUM.sub("_", hostname.lower()).strip("_") or "web"
    safe_path = _URL_SLUG_NON_ALNUM.sub("_", urlsplit(url).path.lower()).strip("_")[:60]
    if safe_path:
        return f"url__{safe_host}_{safe_path}.txt"
    return f"url__{safe_host}.txt"


def _read_bounded_response(response: httpx.Response, max_bytes: int) -> bytes:
    content_length = response.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > max_bytes:
        raise ValueError(f"URL response exceeds maximum size of {max_bytes} bytes.")

    buffer = bytearray()
    for chunk in response.iter_bytes():
        buffer.extend(chunk)
        if len(buffer) > max_bytes:
            raise ValueError(f"URL response exceeds maximum size of {max_bytes} bytes.")
    return bytes(buffer)


def load_url(
    url: str,
    *,
    client: httpx.Client | None = None,
    resolver: Callable[..., list[Any]] = socket.getaddrinfo,
) -> LoadedDocument:
    """Safely fetch a public HTTP/HTTPS page (SSRF-guarded, no redirects) and extract text."""
    cleaned_url, hostname = _validate_public_url(url, resolver=resolver)

    def _fetch(http_client: httpx.Client) -> tuple[bytes, str, str]:
        try:
            with http_client.stream(
                "GET",
                cleaned_url,
                follow_redirects=False,
                timeout=URL_TIMEOUT_SECONDS,
            ) as response:
                if response.status_code != 200:
                    raise ValueError(
                        f"URL returned HTTP {response.status_code}; redirects and errors blocked."
                    )
                body = _read_bounded_response(response, MAX_URL_RESPONSE_BYTES)
                content_type = response.headers.get("content-type", "").lower()
                encoding = response.encoding or "utf-8"
                return body, content_type, encoding
        except httpx.HTTPError as exc:
            raise ValueError(f"Failed to fetch URL '{cleaned_url}': {exc}") from exc

    if client is not None:
        raw_bytes, content_type, encoding = _fetch(client)
    else:
        with httpx.Client(follow_redirects=False, timeout=URL_TIMEOUT_SECONDS) as own_client:
            raw_bytes, content_type, encoding = _fetch(own_client)

    decoded = raw_bytes.decode(encoding, errors="replace")
    if "html" in content_type or "<html" in decoded.lower():
        parser = _VisibleTextExtractor()
        parser.feed(decoded)
        extracted = _normalize_text(parser.get_text())
    else:
        extracted = _normalize_text(decoded)

    if not extracted:
        raise ValueError(f"URL '{cleaned_url}' contains no extractable text.")

    content_hash = hashlib.sha256(extracted.encode("utf-8")).hexdigest()
    return LoadedDocument(
        source_filename=_build_url_source_filename(cleaned_url, hostname),
        content_hash=content_hash,
        file_size_bytes=len(raw_bytes),
        pages=[LoadedPage(page_number=None, text=extracted)],
    )
