"""Citations: read them out of a generated answer and check them."""

import re

ABSTAIN = "I don't know"


def extract_citations(answer: str, shortlist: list[str]) -> list[str]:
    """The article ids an answer cites, in the order first cited.

    Answers cite articles by their number in the shortlist, like [1] or [2][4].
    Numbers outside 1..len(shortlist) can't be mapped to an article and are
    kept as "?n" so the citation check can count them as invalid.
    """
    cited = []
    for token in re.findall(r"\[(\d+)\]", answer):
        n = int(token)
        article = shortlist[n - 1] if 1 <= n <= len(shortlist) else f"?{n}"
        if article not in cited:
            cited.append(article)
    return cited


def is_abstention(answer: str) -> bool:
    """True if the answer declines ("I don't know"), ignoring case and surrounding spaces."""
    return answer.strip().lower().startswith(ABSTAIN.lower())


def check_citations(cited: list[str], shortlist: list[str], relevant: set[str]) -> dict:
    """Check one answer's citations.

    Returns {"cited_any": ..., "all_valid": ..., "cites_correct": ...}:
      cited_any:     True if the answer cites at least one article
      all_valid:     True if every cited article is in the shortlist
                     (an answer that cites nothing has nothing invalid, so True)
      cites_correct: True if at least one cited article is a correct one (in relevant)
    """
    return {
        "cited_any": len(cited) > 0,
        "all_valid": all(c in shortlist for c in cited),
        "cites_correct": any(c in relevant for c in cited),
    }
