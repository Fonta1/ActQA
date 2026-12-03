import hashlib
from collections.abc import Callable
from pathlib import Path

import httpx

AI_ACT_URL = "https://publications.europa.eu/resource/celex/32024R1689"
AI_ACT_SHA256 = "8f0b656302f9864cc87e040c371f209a9d65ae1a6cecc25ca5eb737e872d721a"
_CELLAR_HEADERS = {"Accept": "application/xhtml+xml", "Accept-Language": "eng"}
AI_ACT_CACHE = Path("data/ai_act.html")


class ChecksumMismatchError(Exception):
    """Raised when data does not match its expected SHA-256 hash."""


def sha256_hex(data: bytes) -> str:
    """Return the SHA-256 hash of `data` as a hex string."""
    return hashlib.sha256(data).hexdigest()


def fetch(url) -> bytes:
    """Download `url` as XHTML via content negotiation and return the raw bytes.

    Raise httpx.HTTPStatusError on a 4xx/5xx status and ValueError on an empty body.
    This is the only function that touches the network.
    """
    response = httpx.get(
        url, headers=_CELLAR_HEADERS, follow_redirects=True, timeout=30
    )
    response.raise_for_status()
    if not response.content:
        raise ValueError(f"Empty response from {url}")
    return response.content


def load_source(
    url: str,
    cache_path: Path,
    expected_sha256: str,
    fetcher: Callable[[str], bytes] = fetch,
) -> bytes:
    """Return the source bytes, from the cache if present, else downloaded and cached.

    Raises ChecksumMismatchError if the cached or downloaded bytes do not match
    `expected_sha256`. A mismatched download is not written to the cache.
    """
    if cache_path.exists():
        data = cache_path.read_bytes()
        _verify_sha256(data, expected_sha256)
        return data

    data = fetcher(url)
    _verify_sha256(data, expected_sha256)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(data)
    return data


def _verify_sha256(data: bytes, expected: str) -> None:
    """Raise ChecksumMismatchError if `data` does not hash to `expected`."""
    current_sha = sha256_hex(data)
    if current_sha != expected:
        raise ChecksumMismatchError(f"Expected {expected}, got {current_sha}")
