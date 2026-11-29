"""Tests for citation parsing and the citation check (check_citations is written test-first)."""

from scoreboard.citations import check_citations, extract_citations, is_abstention

SHORTLIST = ["KB0001", "KB0002", "KB0003", "KB0004", "KB0005"]


# --- extract_citations / is_abstention (ready) -------------------------------------

def test_numbers_map_to_shortlist_ids_in_order_first_cited():
    assert extract_citations("Reset it [2]. Then sign in [1][2].", SHORTLIST) == ["KB0002", "KB0001"]


def test_out_of_range_numbers_are_marked_invalid():
    assert extract_citations("See [9].", SHORTLIST) == ["?9"]


def test_no_citations():
    assert extract_citations("Restart the laptop.", SHORTLIST) == []


def test_abstention_is_recognised():
    assert is_abstention("I don't know.")
    assert is_abstention("  i don't know - the articles don't cover this")
    assert not is_abstention("Restart the laptop [1].")


# --- check_citations (boss fight #7) ------------------------------------------------

def test_a_correct_valid_citation():
    assert check_citations(["KB0002"], SHORTLIST, {"KB0002"}) == {
        "cited_any": True, "all_valid": True, "cites_correct": True,
    }


def test_valid_but_wrong_article():
    assert check_citations(["KB0003"], SHORTLIST, {"KB0002"}) == {
        "cited_any": True, "all_valid": True, "cites_correct": False,
    }


def test_one_correct_among_several_is_enough():
    result = check_citations(["KB0004", "KB0002"], SHORTLIST, {"KB0002"})
    assert result["cites_correct"] is True


def test_a_citation_outside_the_shortlist_is_invalid():
    result = check_citations(["KB0002", "?9"], SHORTLIST, {"KB0002"})
    assert result["all_valid"] is False
    assert result["cites_correct"] is True


def test_no_citations_at_all():
    assert check_citations([], SHORTLIST, {"KB0002"}) == {
        "cited_any": False, "all_valid": True, "cites_correct": False,
    }


def test_any_of_several_correct_articles_counts():
    assert check_citations(["KB0005"], SHORTLIST, {"KB0001", "KB0005"})["cites_correct"] is True
