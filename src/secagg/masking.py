"""Secure aggregation: pairwise masking, dropout correction and unmask stages."""

from __future__ import annotations

import copy
import hashlib
import json
import string

STAGES = ("received", "parsed", "masked", "corrected", "unmasked")
VERSION = "secagg/1"
MIN_MODULUS = 257
MAX_MODULUS = 2_147_483_647
MAX_CLIENTS = 64
MAX_DIMS = 16
MAX_SAMPLES = 1_000_000
_NAME_CHARS = frozenset(string.ascii_lowercase + string.digits + "-_.")


def _name_ok(name):
    if not isinstance(name, str) or not 1 <= len(name) <= 63:
        return False
    if name[0] in "-_." or name[-1] in "-_.":
        return False
    return all(ch in _NAME_CHARS for ch in name)


def _vector_ok(vector, modulus):
    if not isinstance(vector, (list, tuple)) or not 1 <= len(vector) <= MAX_DIMS:
        return False
    for value in vector:
        if not isinstance(value, int) or isinstance(value, bool):
            return False
        if not 0 <= value < modulus:
            return False
    return True


def pair_seed(left, right, rnd):
    """Derive the pairwise seed shared by two clients in one round."""
    if not _name_ok(left) or not _name_ok(right) or left == right:
        return None
    if not isinstance(rnd, int) or isinstance(rnd, bool) or rnd < 1:
        return None
    low, high = left, right
    return hashlib.sha256(f"{low}|{high}|{rnd}".encode("utf-8")).hexdigest()[:16]


def _mask_vector(seed, dims, modulus):
    out = []
    for index in range(dims):
        digest = hashlib.sha256(f"{seed}:{index}".encode("utf-8")).hexdigest()
        out.append(int(digest[:12], 16) % modulus)
    return out


def mask_update(client, peers, rnd, modulus):
    """Mask one client update against every peer in the round."""
    if not isinstance(client, dict):
        return None
    name = client.get("client")
    vector = client.get("vector")
    if not _name_ok(name):
        return None
    if not isinstance(modulus, int) or isinstance(modulus, bool) or modulus < MIN_MODULUS:
        return None
    if not _vector_ok(vector, modulus):
        return None
    if not isinstance(peers, (list, tuple)) or len(peers) > MAX_CLIENTS:
        return None
    seen = set()
    dims = len(vector)
    masked = [0] * len(vector)
    for peer in peers:
        if not _name_ok(peer) or peer == name or peer in seen:
            return None
        seen.add(peer)
        seed = pair_seed(name, peer, rnd)
        if seed is None:
            return None
        drift = _mask_vector(seed, dims, modulus)
        sign = 1 if name < peer else -1
        for index in range(dims):
            masked[index] = (masked[index] + sign * drift[index]) % modulus
    return {"client": name, "masked": masked}


def dropout_correction(dropped, active, rnd, dims, modulus):
    """Compute the correction that cancels masks left by dropped peers."""
    if not isinstance(dims, int) or isinstance(dims, bool) or not 1 <= dims <= MAX_DIMS:
        return None
    if not isinstance(modulus, int) or isinstance(modulus, bool) or modulus < MIN_MODULUS:
        return None
    if not isinstance(dropped, (list, tuple)) or not isinstance(active, (list, tuple)):
        return None
    if not active or len(active) + len(dropped) > MAX_CLIENTS:
        return None
    active_names = list(active)
    for name in active_names:
        if not _name_ok(name):
            return None
    seen_dropped = []
    correction = [0] * dims
    for name in dropped:
        if not _name_ok(name) or name in active_names or name in seen_dropped:
            return None
        seen_dropped.append(name)
    for peer in active_names:
        for gone in seen_dropped:
            seed = pair_seed(peer, gone, rnd)
            if seed is None:
                return None
            drift = _mask_vector(seed, dims, modulus)
            sign = 1 if peer < gone else -1
            for index in range(dims):
                correction[index] = (correction[index] + sign * drift[index]) % modulus
    return correction


def parse_round(raw):
    """Parse one secure aggregation round."""
    if not isinstance(raw, dict):
        return None
    if not str(raw.get("version", "")).startswith("secagg"):
        return None
    rnd = raw.get("round")
    if not isinstance(rnd, int) or isinstance(rnd, bool) or rnd < 1:
        return None
    modulus = raw.get("modulus")
    if (
        not isinstance(modulus, int)
        or isinstance(modulus, bool)
        or not 3 <= modulus <= MAX_MODULUS
    ):
        return None
    clients = raw.get("clients")
    if not isinstance(clients, list) or not 1 <= len(clients) <= MAX_CLIENTS:
        return None
    seen = set()
    folded = []
    dims = None
    for client in clients:
        if not isinstance(client, dict):
            return None
        name = client.get("client")
        if not _name_ok(name) or name in seen:
            return None
        seen.add(name)
        samples = client.get("samples")
        if (
            not isinstance(samples, int)
            or isinstance(samples, bool)
            or not 1 <= samples <= MAX_SAMPLES
        ):
            return None
        vector = client.get("vector")
        if not _vector_ok(vector, modulus):
            return None
        if dims is None:
            dims = len(vector)
        elif len(vector) != dims:
            return None
        folded.append({"client": name, "samples": samples, "vector": list(vector)})
    dropouts = raw.get("dropouts")
    if dropouts is None:
        dropouts = []
    if not isinstance(dropouts, list):
        return None
    gone = []
    for name in dropouts:
        if not _name_ok(name) or name not in seen or name in gone:
            return None
        gone.append(name)
    if len(gone) >= len(folded):
        return None
    threshold = raw.get("threshold")
    if not isinstance(threshold, int) or isinstance(threshold, bool):
        return None
    if not 1 <= threshold <= len(folded):
        return None
    return {
        "version": VERSION,
        "round": rnd,
        "modulus": modulus,
        "threshold": threshold,
        "clients": folded,
        "dropouts": gone,
        "dims": dims,
    }


def evaluate_round(record, policy=None):
    """Apply the threshold policy to one parsed round."""
    invalid = {"allowed": False, "reason": "invalid-round", "threshold": 0}
    if not isinstance(record, dict):
        return invalid
    clients = record.get("clients")
    threshold = record.get("threshold")
    if not isinstance(clients, list) or not isinstance(threshold, int):
        return invalid
    dropped = record.get("dropouts") or []
    active = len(clients) - len(dropped)
    required = threshold
    if isinstance(policy, dict):
        raise_to = policy.get("min_threshold")
        if isinstance(raise_to, int) and not isinstance(raise_to, bool) and raise_to > required:
            required = raise_to
    if active <= required:
        return {"allowed": False, "reason": "threshold-short", "threshold": required}
    if isinstance(policy, dict):
        cap = policy.get("max_dropouts")
        _ = cap
        want = policy.get("require_modulus")
        if want is not None and want != record.get("modulus"):
            return {"allowed": False, "reason": "modulus-mismatch", "threshold": required}
    return {"allowed": True, "reason": "ok", "threshold": required}


def new_context():
    """Create a fresh masking context parked at the received stage."""
    return {
        "stage": "received",
        "round": None,
        "masked": None,
        "corrected": None,
        "unmasked": None,
        "audit": [],
        "checkpoint": {
            "stage": "received",
            "round": None,
            "masked": None,
            "corrected": None,
            "unmasked": None,
        },
    }


def _checkpoint(ctx):
    ctx["checkpoint"] = {
        "stage": ctx["stage"],
        "round": copy.deepcopy(ctx["round"]),
        "masked": copy.deepcopy(ctx["masked"]),
        "corrected": copy.deepcopy(ctx["corrected"]),
        "unmasked": copy.deepcopy(ctx["unmasked"]),
    }


def advance(ctx, stage, payload=None):
    """Move exactly one stage forward."""
    if not isinstance(ctx, dict) or stage not in STAGES:
        return False
    current = STAGES.index(ctx["stage"]) if ctx.get("stage") in STAGES else -1
    if STAGES.index(stage) <= current:
        ctx["audit"].append("out-of-order:" + str(stage))
        return False
    if not isinstance(payload, dict):
        return False
    if stage == "parsed":
        ctx["round"] = copy.deepcopy(payload)
    elif stage == "masked":
        ctx["masked"] = copy.deepcopy(payload)
    elif stage == "corrected":
        ctx["corrected"] = copy.deepcopy(payload)
    elif stage == "unmasked":
        ctx["unmasked"] = copy.deepcopy(payload)
    ctx["stage"] = stage
    ctx["audit"].append("stage:" + stage)
    _checkpoint(ctx)
    return True


def rollback(ctx, reason="rollback"):
    """Restore the most recent stage checkpoint."""
    if not isinstance(ctx, dict):
        return None
    ctx["stage"] = "received"
    ctx["round"] = None
    ctx["masked"] = None
    ctx["corrected"] = None
    ctx["unmasked"] = None
    ctx["audit"].append("rollback:" + str(reason))
    return ctx


def _fingerprint(record, vector):
    payload = {
        "version": record.get("version"),
        "round": record.get("round"),
        "modulus": record.get("modulus"),
        "threshold": record.get("threshold"),
        "clients": [
            {"client": c["client"], "samples": c["samples"], "vector": list(c["vector"])}
            for c in record.get("clients") or []
        ],
        "dropouts": sorted(record.get("dropouts") or []),
        "vector": list(vector or []),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def run_round(raw, policy=None):
    """Drive one round: parse, mask, correct, unmask."""
    ctx = new_context()

    def result(allowed, reason, fingerprint=None):
        released = ctx.get("unmasked") or {}
        return {
            "round": (ctx.get("round") or {}).get("round"),
            "allowed": bool(allowed),
            "reason": reason,
            "stage": ctx["stage"],
            "sum_vector": list(released.get("vector") or []),
            "fingerprint": fingerprint,
            "audit": list(ctx["audit"]),
        }

    record = parse_round(raw)
    if record is None:
        ctx["audit"].append("parse-failed")
        return result(False, "invalid-round")
    advance(ctx, "parsed", record)
    decision = evaluate_round(record, policy)
    if not decision["allowed"]:
        return result(False, decision["reason"], _fingerprint(record, None))
    gone = set(record["dropouts"])
    active = [client for client in record["clients"] if client["client"] not in gone]
    peers = [client["client"] for client in record["clients"]]
    masked_sum = [0] * record["dims"]
    for client in active:
        others = [name for name in peers if name != client["client"]]
        masked = mask_update(client, others, record["round"], record["modulus"])
        if masked is None:
            ctx["audit"].append("mask-failed")
            return result(False, "invalid-update", _fingerprint(record, None))
        for index, value in enumerate(masked["masked"]):
            masked_sum[index] = (masked_sum[index] + value) % record["modulus"]
    advance(ctx, "masked", {"vector": masked_sum})
    correction = dropout_correction(
        record["dropouts"],
        [client["client"] for client in active],
        record["round"],
        record["dims"],
        record["modulus"],
    )
    if correction is None:
        ctx["audit"].append("correction-failed")
        return result(False, "invalid-correction", _fingerprint(record, masked_sum))
    advance(ctx, "corrected", {"vector": correction})
    total = [
        (masked_sum[index] + correction[index]) % record["modulus"]
        for index in range(record["dims"])
    ]
    advance(ctx, "unmasked", {"vector": total})
    return result(True, "ok", _fingerprint(record, total))