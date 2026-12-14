import pytest

from actqa.bm25 import tokenize


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Deployer", ["deployer"]),
        ("deployer,", ["deployer"]),
        ("high-risk", ["high", "risk"]),
        ("Article 3(4)", ["article", "3", "4"]),
        ("?!", []),
    ],
    ids=["lowercase", "punctuation", "hyphen", "references", "punctuation-only"],
)
def test_b25_tokenize(text, expected):
    result = tokenize(text)

    assert result == expected
