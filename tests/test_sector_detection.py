"""Sector keyword detection must match whole words, not substrings."""

from finbert.signals import _detect_sectors


def test_sector_keywords_match_whole_words_not_substrings():
    # "said" contains "ai" (tech); substring matching used to tag it as tech.
    assert _detect_sectors("The board said nothing about it") == ["general"]


def test_sector_keywords_still_match_plurals_and_phrases():
    assert "tech" in _detect_sectors("New chips and servers shipped")
    assert "tech" in _detect_sectors("AI demand is rising")
    assert "commodities" in _detect_sectors("Iron ore and natural gas rallied")
