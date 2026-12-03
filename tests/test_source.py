import hashlib

import pytest

from actqa.source import ChecksumMismatchError, load_source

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
