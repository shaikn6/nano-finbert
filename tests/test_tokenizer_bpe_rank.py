"""BPE must apply merges by learned rank, not by position."""

from finbert.tokenizer import FinancialTokenizer


def _tokenizer_with_merges(merges):
    tok = FinancialTokenizer()
    for t in ("a", "b", "c", "</w>", "bc", "ab"):
        tok.token_to_id.setdefault(t, len(tok.token_to_id))
    tok.merges = merges  # insertion order is the learned rank
    return tok


def test_bpe_applies_merges_in_learned_rank_order():
    tok = _tokenizer_with_merges({("b", "c"): "bc", ("a", "b"): "ab", ("a", "bc"): "abc"})
    # standard BPE: merge (b,c) first -> a bc </w> -> abc </w>
    assert tok._tokenize_word("abc") == ["abc", "</w>"]


def test_bpe_prefers_lower_rank_pair_even_when_it_is_to_the_right():
    tok = _tokenizer_with_merges({("b", "c"): "bc", ("a", "b"): "ab"})
    assert tok._tokenize_word("abc") == ["a", "bc", "</w>"]


def test_bpe_sees_merges_added_after_first_use():
    tok = _tokenizer_with_merges({("b", "c"): "bc"})
    assert tok._tokenize_word("abc") == ["a", "bc", "</w>"]
    tok.merges[("a", "bc")] = "abc"
    assert tok._tokenize_word("abc") == ["abc", "</w>"]
