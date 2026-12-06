import hashlib

import httpx
import pytest

from actqa.source import ChecksumMismatchError, fetch, load_source

URL = "https://example.com/sample.html"
DATA = b"<html>fake act</html>"
DATA_SHA256 = hashlib.sha256(DATA).hexdigest()


class FakeFetch:
    """Stands in for `fetch`: returns fixed bytes and records each URL requested."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.calls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.calls.append(url)
        return self.data


def test_downloads_and_caches_when_no_cache(tmp_path):
    fake = FakeFetch(DATA)
    cache_path = tmp_path / "data" / "act.html"

    result = load_source(URL, cache_path, DATA_SHA256, fetcher=fake)

    assert result == DATA
    assert fake.calls == [URL]
    assert cache_path.read_bytes() == DATA


def test_uses_cache_without_downloading(tmp_path):
    fake = FakeFetch(DATA)
    cache_path = tmp_path / "act.html"
    cache_path.write_bytes(DATA)

    result = load_source(URL, cache_path, DATA_SHA256, fetcher=fake)

    assert result == DATA
    assert fake.calls == []
    assert cache_path.read_bytes() == DATA


def test_mismatched_download_is_not_cached(tmp_path):
    fake = FakeFetch(DATA)
    cache_path = tmp_path / "act.html"
    fake_hash = "0" * 64

    with pytest.raises(ChecksumMismatchError):
        load_source(URL, cache_path, fake_hash, fetcher=fake)

    assert not cache_path.exists()
    assert fake.calls == [URL]


def test_wrong_cached_file_raises_error(tmp_path):
    fake = FakeFetch(DATA)
    cache_path = tmp_path / "act.html"
    cache_path.write_bytes(b"<html>corrupted act</html>")

    with pytest.raises(ChecksumMismatchError):
        load_source(URL, cache_path, DATA_SHA256, fetcher=fake)

    assert fake.calls == []


def _fake_get(status_code: int, content: bytes):
    """Return a stand-in for httpx.get that answers with a fixed response."""

    def get(url: str, **kwargs) -> httpx.Response:
        return httpx.Response(
            status_code, content=content, request=httpx.Request("GET", url)
        )

    return get


def test_fetch_rejects_an_empty_response(monkeypatch):
    monkeypatch.setattr(httpx, "get", _fake_get(200, b""))

    with pytest.raises(ValueError, match="Empty"):
        fetch("https://example.org/act")


def test_fetch_raises_on_http_error(monkeypatch):
    monkeypatch.setattr(httpx, "get", _fake_get(403, b"Forbidden"))

    with pytest.raises(httpx.HTTPStatusError):
        fetch("https://example.org/act")
