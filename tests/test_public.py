"""Public smoke tests for the secure aggregation round."""

from __future__ import annotations

from secagg import (
    advance,
    dropout_correction,
    evaluate_round,
    mask_update,
    new_context,
    pair_seed,
    parse_round,
)

MOD = 65537


def _round(**over):
    raw = {
        "version": "secagg/1",
        "round": 1,
        "modulus": MOD,
        "threshold": 2,
        "clients": [
            {"client": "a", "samples": 1, "vector": [1, 2]},
            {"client": "b", "samples": 1, "vector": [3, 4]},
            {"client": "c", "samples": 1, "vector": [5, 6]},
        ],
        "dropouts": [],
    }
    raw.update(over)
    return raw


def _masked_sum(pairs):
    total = [0, 0]
    for client, peers in pairs:
        masked = mask_update(client, peers, 1, MOD)
        total = [(left + right) % MOD for left, right in zip(total, masked["masked"])]
    return total


def test_public_version_must_match_exactly() -> None:
    assert parse_round(_round()) is not None
    assert parse_round(_round(version="secagg/1x")) is None


def test_public_pair_seed_is_symmetric() -> None:
    assert pair_seed("a", "b", 1) == pair_seed("b", "a", 1)
    assert pair_seed("a", "b", 1) != pair_seed("a", "b", 2)
    assert pair_seed("a", "a", 1) is None


def test_public_masks_cancel_between_two_clients() -> None:
    a = {"client": "a", "samples": 1, "vector": [1, 2]}
    b = {"client": "b", "samples": 1, "vector": [3, 4]}
    assert _masked_sum([(a, ["b"]), (b, ["a"])]) == [4, 6]


def test_public_exact_threshold_is_served() -> None:
    record = parse_round(_round(dropouts=["c"]))
    assert evaluate_round(record)["allowed"] is True
    tight = parse_round(_round(dropouts=["c"], threshold=3))
    assert evaluate_round(tight)["reason"] == "threshold-short"


def test_public_dropout_correction_cancels_leftover_masks() -> None:
    a = {"client": "a", "samples": 1, "vector": [1, 2]}
    b = {"client": "b", "samples": 1, "vector": [3, 4]}
    total = _masked_sum([(a, ["b", "c"]), (b, ["a", "c"])])
    correction = dropout_correction(["c"], ["a", "b"], 1, 2, MOD)
    assert [(left + right) % MOD for left, right in zip(total, correction)] == [4, 6]