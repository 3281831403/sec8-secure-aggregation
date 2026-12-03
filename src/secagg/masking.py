"""Secure aggregation: pairwise masking, dropout correction and unmask stages.

Acceptance contract for complaint 7714 (the "受理口径"):

* the manifest version must equal the agreed string exactly; round is a
  positive integer; modulus lies in [257, 2_100_000_000]; threshold in
  [1, client count]; client count in [1, 64];
* client names use ``[a-z0-9-_.]``, never start/end with a separator and
  are unique inside one manifest; samples in [1, 1_000_000]; vector dims in
  [1, 16] and every component is an integer residue ``0 <= v < modulus``;
* the dropout list names only manifest clients, is unique and never covers
  every client;
* the pairwise seed depends only on the two names *after sorting* and the
  round, so both directions derive the same seed while a round change
  changes it; equal or invalid names yield no seed;
* masking starts from the client's own update and adds the signed pairwise
  masks in name order (``+`` when the local name sorts first, ``-``
  otherwise); active/active pairs cancel pairwise and only the
  online/dropped residuals remain;
* ``dropout_correction`` returns the additive negation of that residual,
  computed solely from online/dropped pairs;
* screening requires ``max(manifest threshold, policy floor)`` online
  clients: equality passes, fewer rejects; a policy may additionally cap
  dropouts and pin the modulus, any mismatch rejects;
* the pipeline moves received -> parsed -> masked -> corrected -> unmasked
  one step at a time; skips and replays are audited as out-of-order and
  leave the state untouched;
* rollback restores the checkpoint of the most recent successful stage; a
  late rollback after unmasked reinstates (and therefore never rewrites or
  erases) the unmasked result;
* the fingerprint covers exactly version, round, modulus, threshold, the
  client content canonicalised by name, the dropout list and the unmasked
  vector, so submission order and repeated execution do not change it.
"""

from __future__ import annotations

import copy
import hashlib
import json
import string

STAGES = ("received", "parsed", "masked", "corrected", "unmasked")
VERSION = "secagg/1"

MIN_MODULUS = 257
# 二十一亿 = 2,100,000,000 (the agreed upper bound, not INT_MAX).
MAX_MODULUS = 2_100_000_000

MIN_CLIENTS = 1
MAX_CLIENTS = 64
MIN_DIMS = 1
MAX_DIMS = 16
MIN_SAMPLES = 1
MAX_SAMPLES = 1_000_000

REASON_INVALID_ROUND = "invalid-round"
REASON_THRESHOLD_SHORT = "threshold-short"
REASON_DROPOUT_CAP = "dropout-cap"
REASON_MODULUS_MISMATCH = "modulus-mismatch"
REASON_OK = "ok"

_NAME_CHARS = frozenset(string.ascii_lowercase + string.digits + "-_.")
_SEED_SEP = "|"


def _is_real_int(value):
    """True for genuine ints (``bool`` is excluded)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _name_ok(name):
    """Validate a client name against the agreed character/boundary rules."""
    if not isinstance(name, str) or len(name) == 0:
        return False
    if name[0] in "-_." or name[-1] in "-_.":
        return False
    return all(ch in _NAME_CHARS for ch in name)


def _modulus_ok(modulus):
    return _is_real_int(modulus) and MIN_MODULUS <= modulus <= MAX_MODULUS


def _vector_ok(vector, modulus):
    if not isinstance(vector, (list, tuple)) or not MIN_DIMS <= len(vector) <= MAX_DIMS:
        return False
    for value in vector:
        if not _is_real_int(value):
            return False
        if not 0 <= value < modulus:
            return False
    return True


def pair_seed(left, right, rnd):
    """Derive the pairwise seed shared by two clients in one round.

    The seed is a pure function of the two names sorted lexicographically
    and the round, which makes the two directions identical and makes the
    seed change when the round changes.
    """
    if not _name_ok(left) or not _name_ok(right) or left == right:
        return None
    if not _is_real_int(rnd) or rnd < 1:
        return None
    low, high = sorted((left, right))
    material = f"{low}{_SEED_SEP}{high}{_SEED_SEP}{rnd}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def _mask_vector(seed, dims, modulus):
    """Deterministic per-coordinate mask stream for one pairwise seed."""
    out = []
    for index in range(dims):
        digest = hashlib.sha256(f"{seed}:{index}".encode("utf-8")).hexdigest()
        out.append(int(digest[:12], 16) % modulus)
    return out


def _pair_sign(local_name, peer_name):
    """Sign applied to one pairwise drift in ``local_name``'s update.

    The lexicographically smaller name always carries the positive term and
    the larger name the negative one, so the two directions of the same
    pair cancel when their updates are summed.
    """
    return 1 if local_name < peer_name else -1


def mask_update(client, peers, rnd, modulus):
    """Mask one client update against every peer in the round.

    Returns ``{"client": name, "masked": [...]}`` where ``masked`` is the
    client's own vector plus the signed pairwise masks, all reduced modulo
    ``modulus``. Returns ``None`` for any invalid argument.
    """
    if not isinstance(client, dict):
        return None
    name = client.get("client")
    vector = client.get("vector")
    if not _name_ok(name):
        return None
    if not _modulus_ok(modulus):
        return None
    if not _vector_ok(vector, modulus):
        return None
    if not isinstance(peers, (list, tuple)) or len(peers) > MAX_CLIENTS:
        return None

    # Validate the whole peer set first: legal names, no self pair, no
    # duplicates. Iterate in name order so the signed overlay is canonical.
    unique_peers = []
    seen = set()
    for peer in peers:
        if not _name_ok(peer) or peer == name or peer in seen:
            return None
        seen.add(peer)
        unique_peers.append(peer)

    dims = len(vector)
    masked = [value % modulus for value in vector]
    for peer in sorted(unique_peers):
        seed = pair_seed(name, peer, rnd)
        if seed is None:
            return None
        drift = _mask_vector(seed, dims, modulus)
        sign = _pair_sign(name, peer)
        for index in range(dims):
            masked[index] = (masked[index] + sign * drift[index]) % modulus
    return {"client": name, "masked": masked}


def dropout_correction(dropped, active, rnd, dims, modulus):
    """Additive correction cancelling masks left by dropped peers.

    Only online/dropped pairs contribute. The returned vector is the
    negation (modulo ``modulus``) of the residual mask that the active
    clients' masked updates carry from pairs with dropped clients, so that
    ``masked_sum + correction`` equals the sum of the active true vectors.
    """
    if not _is_real_int(dims) or not MIN_DIMS <= dims <= MAX_DIMS:
        return None
    if not _modulus_ok(modulus):
        return None
    if not isinstance(dropped, (list, tuple)) or not isinstance(active, (list, tuple)):
        return None
    if not active or len(active) + len(dropped) > MAX_CLIENTS:
        return None

    for name in active:
        if not _name_ok(name):
            return None

    gone = []
    seen_dropped = set()
    for name in dropped:
        if not _name_ok(name) or name in active or name in seen_dropped:
            return None
        seen_dropped.add(name)
        gone.append(name)

    correction = [0] * dims
    # Opposite sign to the residual term that mask_update put into the
    # active update for the same online/dropped pair.
    for peer in sorted(active):
        for lost in sorted(gone):
            seed = pair_seed(peer, lost, rnd)
            if seed is None:
                return None
            drift = _mask_vector(seed, dims, modulus)
            residual_sign = _pair_sign(peer, lost)
            sign = -residual_sign
            for index in range(dims):
                correction[index] = (correction[index] + sign * drift[index]) % modulus
    return correction


def parse_round(raw):
    """Parse and fully validate one secure aggregation round.

    Returns the canonical record dict, or ``None`` when any acceptance rule
    is violated.
    """
    if not isinstance(raw, dict):
        return None

    # The version must equal the agreed string as a whole (no prefix match).
    if raw.get("version") != VERSION:
        return None

    rnd = raw.get("round")
    if not _is_real_int(rnd) or rnd < 1:
        return None

    modulus = raw.get("modulus")
    if not _modulus_ok(modulus):
        return None

    clients = raw.get("clients")
    if not isinstance(clients, list) or not MIN_CLIENTS <= len(clients) <= MAX_CLIENTS:
        return None

    seen_names = set()
    folded = []
    dims = None
    for client in clients:
        if not isinstance(client, dict):
            return None
        name = client.get("client")
        if not _name_ok(name) or name in seen_names:
            return None
        seen_names.add(name)

        samples = client.get("samples")
        if not _is_real_int(samples) or not MIN_SAMPLES <= samples <= MAX_SAMPLES:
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
    seen_gone = set()
    for name in dropouts:
        if not _name_ok(name) or name not in seen_names or name in seen_gone:
            return None
        seen_gone.add(name)
        gone.append(name)
    # The dropout list must never cover every client.
    if len(gone) >= len(folded):
        return None

    threshold = raw.get("threshold")
    if not _is_real_int(threshold) or not 1 <= threshold <= len(folded):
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
    """Screen a parsed round against the manifest threshold and policy.

    The required online count is the larger of the manifest threshold and
    the policy floor. Exactly the required count is served; one fewer is
    rejected. A policy may additionally impose a dropout cap and a fixed
    modulus; any mismatch rejects the round.
    """
    invalid = {"allowed": False, "reason": REASON_INVALID_ROUND, "threshold": 0}
    if not isinstance(record, dict):
        return invalid
    clients = record.get("clients")
    threshold = record.get("threshold")
    if not isinstance(clients, list) or not _is_real_int(threshold):
        return invalid

    dropped = record.get("dropouts") or []
    if not isinstance(dropped, (list, tuple)):
        dropped = []
    active = len(clients) - len(dropped)

    required = threshold
    if isinstance(policy, dict):
        floor = policy.get("min_threshold")
        if _is_real_int(floor):
            required = max(required, floor)

    # Equality with the required floor must pass; strictly fewer rejects.
    if active < required:
        return {"allowed": False, "reason": REASON_THRESHOLD_SHORT, "threshold": required}

    if isinstance(policy, dict):
        cap = policy.get("max_dropouts")
        if _is_real_int(cap) and len(dropped) > cap:
            return {"allowed": False, "reason": REASON_DROPOUT_CAP, "threshold": required}

        wanted_modulus = policy.get("require_modulus")
        if wanted_modulus is not None and wanted_modulus != record.get("modulus"):
            return {
                "allowed": False,
                "reason": REASON_MODULUS_MISMATCH,
                "threshold": required,
            }

    return {"allowed": True, "reason": REASON_OK, "threshold": required}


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
    """Snapshot the current successful stage into the rollback checkpoint."""
    ctx["checkpoint"] = {
        "stage": ctx["stage"],
        "round": copy.deepcopy(ctx["round"]),
        "masked": copy.deepcopy(ctx["masked"]),
        "corrected": copy.deepcopy(ctx["corrected"]),
        "unmasked": copy.deepcopy(ctx["unmasked"]),
    }


def advance(ctx, stage, payload=None):
    """Move the pipeline exactly one stage forward.

    Only ``current + 1`` is accepted. A forward skip, a replay of the
    current stage or a backward move is recorded as ``out-of-order`` and
    the context state is left untouched.
    """
    if not isinstance(ctx, dict) or stage not in STAGES:
        return False
    current = STAGES.index(ctx["stage"]) if ctx.get("stage") in STAGES else -1
    if current < 0 or STAGES.index(stage) != current + 1:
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
    """Restore the checkpoint of the most recent successful stage.

    The checkpoint holds independent deep copies, so restoring it reinstates
    the last successful stage and its data. After ``unmasked`` the latest
    checkpoint is the unmasked result itself, so a late rollback never
    rewrites or erases the released vector.
    """
    if not isinstance(ctx, dict):
        return None
    checkpoint = ctx.get("checkpoint")
    if isinstance(checkpoint, dict):
        ctx["stage"] = checkpoint.get("stage", "received")
        ctx["round"] = copy.deepcopy(checkpoint.get("round"))
        ctx["masked"] = copy.deepcopy(checkpoint.get("masked"))
        ctx["corrected"] = copy.deepcopy(checkpoint.get("corrected"))
        ctx["unmasked"] = copy.deepcopy(checkpoint.get("unmasked"))
    ctx["audit"].append("rollback:" + str(reason))
    return ctx


def _fingerprint(record, vector):
    """Canonical fingerprint of a round and its unmasked vector.

    Only the contract fields participate; the client content is ordered by
    client name and the dropout list is sorted, so submission order does
    not affect the digest.
    """
    clients = record.get("clients") or []
    payload = {
        "version": record.get("version"),
        "round": record.get("round"),
        "modulus": record.get("modulus"),
        "threshold": record.get("threshold"),
        "clients": [
            {
                "client": client["client"],
                "samples": client["samples"],
                "vector": list(client["vector"]),
            }
            for client in sorted(clients, key=lambda item: item["client"])
        ],
        "dropouts": sorted(record.get("dropouts") or []),
        "vector": list(vector or []),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def run_round(raw, policy=None):
    """Drive one round through parse, mask, correct and unmask stages."""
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
        return result(False, REASON_INVALID_ROUND)

    advance(ctx, "parsed", record)

    decision = evaluate_round(record, policy)
    if not decision["allowed"]:
        return result(False, decision["reason"], _fingerprint(record, None))

    gone = set(record["dropouts"])
    active = [client for client in record["clients"] if client["client"] not in gone]
    all_names = [client["client"] for client in record["clients"]]

    masked_sum = [0] * record["dims"]
    for client in active:
        others = [name for name in all_names if name != client["client"]]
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

    return result(True, REASON_OK, _fingerprint(record, total))
