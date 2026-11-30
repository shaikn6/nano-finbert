"""Seed vocabulary terms must be reachable from lowercased input text."""

import pytest

from finbert.tokenizer import build_default_tokenizer


@pytest.mark.parametrize(
    ("text", "seed"),
    [("$AAPL rallied", "$AAPL"), ("The Fed cut rates", "Fed"), ("the ecb met", "ECB")],
)
def test_seed_vocab_terms_are_reachable_by_encode(text, seed):
    tok = build_default_tokenizer()
    assert seed in tok.token_to_id
    # encode() lowercases text, so "$aapl" must still resolve to the "$AAPL" seed token
    assert tok.token_to_id[seed] in tok.encode(text, padding=False)["input_ids"]
