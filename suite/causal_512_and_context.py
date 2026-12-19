"""Targeted causal diagnostics for both 512 retrieval failures and progressive 128..32768 length/depth/format matrix.

Addresses all confounds found in legacy scripts/needle.py:
  1. Disjoint 64x64 = 4,096 (adj, noun) pool + 9,000 4-digit numbers -> ZERO pair
     or numeric collisions across all decoys even at 32,768 tokens (~3,000 records).
  2. Clean natural-language filler (eliminates legacy ' .'*k punctuation artifacts).
  3. Orthogonal response-format arms: ambiguous_code, explicit_three_part,
     strict_json, and verbatim_token.
  4. Minimal-intervention causal arms isolating the 512 failures (needle-v6-512-50
     and needle-v6-512-control): format, lexical prior, residual partial overlap,
     depth (primacy/middle/in-window), ratio-2 parity, and backend attribution.
  5. Exact architectural regime annotations across 128..32768 matching 9827709
     (sliding window 128, ratio-1 topk 512, ratio-2 topk 512, Prompt::bound 1024,
     layer-20 candidate_topk_blocks 2048*8=16384, CLI total guard 32768).
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rubrics import RubricResult, rubric_exact_json, rubric_exact_string
from snapshot_loader import (
    ENGINE_CANDIDATE_BLOCK_SIZE,
    ENGINE_CANDIDATE_TOPK_BLOCKS,
    ENGINE_CLI_TOTAL_MAX,
    ENGINE_INDEX_TOPK,
    ENGINE_PREFILL_STANDARD_MAX,
    ENGINE_PREFILL_WIDE_MAX,
    ENGINE_WINDOW_SLOTS,
    OfficialSnapshot,
    get_snapshot,
)

# Completely disjoint from legacy scripts/needle.py's 16 adjectives and 16 nouns:
# Legacy adjectives: silver blue calm orange golden hidden leafy green wild red bright quiet old young grey deep
# Legacy nouns: orchard owl fern willow bear trail tulip pine violet valley cloud fox moon flower brook sparrow
DISJOINT_ADJECTIVES: Tuple[str, ...] = (
    "amber", "cobalt", "crimson", "ivory", "jade", "ochre", "scarlet", "slate",
    "saffron", "copper", "basalt", "granite", "marble", "pewter", "quartz", "topaz",
    "brisk", "clear", "crisp", "dry", "faint", "firm", "fresh", "gentle",
    "keen", "light", "mild", "neat", "plain", "prime", "pure", "rapid",
    "sharp", "sheer", "sleek", "smooth", "solid", "spare", "steady", "steep",
    "still", "stout", "swift", "taut", "terse", "true", "vivid", "warm",
    "alpine", "arctic", "coastal", "desert", "glacial", "harbor", "island", "lunar",
    "marine", "meadow", "nordic", "polar", "prairie", "river", "solar", "timber",
)

DISJOINT_NOUNS: Tuple[str, ...] = (
    "alder", "aspen", "birch", "cedar", "cypress", "hazel", "larch", "maple",
    "poplar", "redwood", "spruce", "sycamore", "yew", "acorn", "clover", "heather",
    "heron", "osprey", "puffin", "curlew", "petrel", "tern", "gannet", "falcon",
    "kestrel", "linnet", "martin", "plover", "raven", "robin", "starling", "wren",
    "badger", "beaver", "bison", "caribou", "cougar", "ferret", "lynx", "marmot",
    "mink", "moose", "otter", "puma", "stoat", "walrus", "weasel", "wombat",
    "anchor", "anvil", "beacon", "cairn", "chisel", "compass", "crane", "derrick",
    "flint", "gasket", "keel", "lantern", "lever", "pulley", "rivet", "rudder",
)

assert len(DISJOINT_ADJECTIVES) == 64 and len(set(DISJOINT_ADJECTIVES)) == 64
assert len(DISJOINT_NOUNS) == 64 and len(set(DISJOINT_NOUNS)) == 64

PROGRESSIVE_LENGTHS: Tuple[int, ...] = (
    128,    # exact 128-slot sliding window fill
    129,    # first position outside 128-slot window
    256,    # 2x window; 0 indexer drops
    512,    # exact ratio-1 index_topk=512 & CompactKV kPageEntries=512 boundary
    513,    # FIRST active ratio-1 top-512 eviction + first page rollover
    1024,   # exact Prompt::bound=1024 & ratio-2 index_topk=512 boundary
    1025,   # FIRST active ratio-2 top-512 eviction & first sequential-only length in 9827709
    2048,   # 2x wide bound
    4096,   # legacy needle.py pair-collision threshold exceeded (>256 boxes)
    8192,   # mid-range compressed KV stress
    16384,  # exact layer-20 candidate_topk_blocks=2048 * 8 boundary
    16385,  # FIRST active level-1 candidate block pruning (layers 24,28,32,36 masked!)
    32760,  # max usable multi-token answer length inside 9827709 CLI guard (32760 + 9 - 1 = 32768)
    32768,  # exact 9827709 CLI 1-token boundary (n=1 only)
)

RESPONSE_FORMATS: Dict[str, Dict[str, Any]] = {
    "ambiguous_code": {
        "question": "What is the harbor beacon code? Return only the code.",
        "expected_fn": lambda secret: secret,
        "rubric_fn": lambda secret, txt: rubric_exact_string(txt, secret),
        "description": "Reproduces legacy ambiguous phrasing to measure format sensitivity.",
    },
    "explicit_three_part": {
        "question": (
            "What is the harbor beacon passphrase? Return all three parts "
            "(both words and the 4-digit number) separated by single spaces, and nothing else."
        ),
        "expected_fn": lambda secret: secret,
        "rubric_fn": lambda secret, txt: rubric_exact_string(txt, secret),
        "description": "Explicitly specifies all three fields with single spaces.",
    },
    "strict_json": {
        "question": (
            'What is the harbor beacon passphrase? Return ONLY raw JSON '
            '{"passphrase":"<word1> <word2> <number>"} with no markdown fences or extra text.'
        ),
        "expected_fn": lambda secret: json.dumps({"passphrase": secret}, separators=(",", ":")),
        "rubric_fn": lambda secret, txt: rubric_exact_json(txt, {"passphrase": secret}),
        "description": "Strict JSON schema binding all three parts into one field.",
    },
    "verbatim_token": {
        "question": "What is the harbor beacon token? Return only the exact token.",
        "expected_fn": lambda secret: secret,
        "rubric_fn": lambda secret, txt: rubric_exact_string(txt, secret),
        "description": "Opaque hyphenated token (eliminates English word-vs-number split ambiguity).",
    },
}


def compact_kv_analytical_upper_bound(seq_len: int) -> int:
    """Mirror compact_kv.hpp:estimate_compact_kv_memory(seq_len) in pure Python."""
    r2 = seq_len // 2
    r1 = seq_len
    k_page = 512

    def paged_alloc(count: int, item_bytes: int) -> int:
        if count == 0:
            return 0
        pages = (count + k_page - 1) // k_page
        dir_cap = 1
        while dir_cap < pages:
            dir_cap <<= 1
        return pages * (k_page * item_bytes) + dir_cap * 8

    # CompactWindow = 128 * 528 + 128 = 67712 bytes
    window_bytes = 40 * 67712 if seq_len > 0 else 0
    comp_alloc = 3 * paged_alloc(r2, 288) + paged_alloc(r1, 288)
    keys_alloc = 3 * paged_alloc(r2, 68) + paged_alloc(r1, 68)
    carry = 3 * 2 * 512 * 4 if seq_len > 0 else 0
    blocks = (r1 + 7) // 8
    cand_bytes = ((blocks + 63) // 64) * 8 if blocks > 0 else 0
    selector = (cand_bytes + 512 * 4) if seq_len > 0 else 0
    attend_scratch = (640 * 512 * 4 + 640 * 8) if seq_len > 0 else 0
    indexer_peak = (r1 * 4 + r1 * 4 + blocks * 4 + 128 * 4) if r1 > 0 else 0
    return window_bytes + comp_alloc + keys_alloc + carry + selector + attend_scratch + indexer_peak


def architectural_regime_info(size: int, target_start: int, target_end: int) -> Dict[str, Any]:
    """Compute exact deepseek1214@9827709 architectural boundaries for (size, target span)."""
    window_from = max(0, size - ENGINE_WINDOW_SLOTS)
    r1_visible = size  # at final prompt position pos = size - 1, visible = (pos + 1) / 1 = size
    r2_visible = size // 2
    l20_blocks = (r1_visible + ENGINE_CANDIDATE_BLOCK_SIZE - 1) // ENGINE_CANDIDATE_BLOCK_SIZE
    if size <= ENGINE_PREFILL_STANDARD_MAX:
        prefill_regime = "standard_prefill_le128"
    elif size <= ENGINE_PREFILL_WIDE_MAX:
        prefill_regime = "wide_prefill_129_1024"
    else:
        prefill_regime = "sequential_only_gt1024_in_9827709"

    return {
        "prompt_tokens": size,
        "window_from": window_from,
        "target_span": [target_start, target_end],
        "target_start_mod2": target_start % 2,
        "distance_from_end": size - target_start,
        "target_in_local_window": target_start >= window_from,
        "target_fully_outside_local_window": target_end < window_from,
        "ratio1_visible_keys": r1_visible,
        "ratio2_visible_keys": r2_visible,
        "ratio1_topk_eviction_active": r1_visible > ENGINE_INDEX_TOPK,
        "ratio2_topk_eviction_active": r2_visible > ENGINE_INDEX_TOPK,
        "layer20_blocks": l20_blocks,
        "layer20_block_pruning_active": l20_blocks > ENGINE_CANDIDATE_TOPK_BLOCKS,
        "prefill_regime": prefill_regime,
        "max_allowed_generate_in_9827709": ENGINE_CLI_TOTAL_MAX - size + 1,
        "compact_kv_upper_bound_bytes": compact_kv_analytical_upper_bound(size),
    }


@dataclass(frozen=True)
class DiagnosticPrompt:
    case_id: str
    group: str
    size: int
    depth: int
    response_format: str
    secret: str
    expected_answer: str
    text: str
    ids: Tuple[int, ...]
    max_tokens: int
    sha256_text: str
    sha256_ids: str
    regime: Dict[str, Any]
    collision_audit: Dict[str, int]
    hypothesis: str

    def score_text(self, text: str) -> RubricResult:
        return RESPONSE_FORMATS[self.response_format]["rubric_fn"](self.secret, text)


def _calibrate_exact_length(
    snapshot: OfficialSnapshot,
    build_fn,
    target_size: int,
    max_lines: int,
) -> Tuple[str, Tuple[int, ...]]:
    """Binary search record count + neutral single-token filler (zero ' .' dot artifacts)."""
    def encode_len(txt: str) -> List[int]:
        p = snapshot.encoding.encode_messages([{"role": "user", "content": txt}], thinking_mode="chat")
        return list(snapshot.encoding.tokenize_prompt(p, snapshot.tok))

    lo, hi = 0, max_lines
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if len(encode_len(build_fn(mid, ""))) <= target_size:
            lo = mid
        else:
            hi = mid

    base_ids = encode_len(build_fn(lo, ""))
    deficit = target_size - len(base_ids)
    if deficit == 0:
        return build_fn(lo, ""), tuple(base_ids)

    # Neutral natural-language note line tuned word-by-word (avoids unnatural ' . . .' sequences).
    pad_words = (
        "Note:", "archive", "verified", "daily", "status", "nominal", "sector", "calm",
        "steady", "clear", "recorded", "checked", "stored", "logged", "indexed", "saved",
        "dated", "signed", "audited", "sealed", "filed", "synced", "ready", "clean",
    )
    # Try growing neutral note line to hit exact target_size
    for n_words in range(1, min(len(pad_words), deficit + 8) + 1):
        pad = " ".join(pad_words[:n_words]) + "\n"
        txt = build_fn(lo, pad)
        ids = encode_len(txt)
        if len(ids) == target_size:
            return txt, tuple(ids)
        # If overshot by 1..3 tokens, try stepping lo down by 1 and refilling cleanly
    if lo > 0:
        base_ids = encode_len(build_fn(lo - 1, ""))
        deficit = target_size - len(base_ids)
        for n_words in range(1, len(pad_words) + 1):
            pad = " ".join(pad_words[:n_words]) + "\n"
            txt = build_fn(lo - 1, pad)
            ids = encode_len(txt)
            if len(ids) == target_size:
                return txt, tuple(ids)
        # Fallback: extend note with clean single-token numbered tags (" tag1 tag2 ...")
        extra_tokens: List[str] = ["Note:"]
        for k in range(1, deficit + 20):
            extra_tokens.append("ok")
            pad = " ".join(extra_tokens) + "\n"
            txt = build_fn(lo - 1, pad)
            ids = encode_len(txt)
            if len(ids) == target_size:
                return txt, tuple(ids)
    raise ValueError(f"Could not realize exact token length {target_size} (base={len(base_ids)})")


def generate_progressive_case(
    size: int,
    depth: int,
    response_format: str = "explicit_three_part",
    *,
    snapshot: Optional[OfficialSnapshot] = None,
    seed_offset: int = 0,
) -> DiagnosticPrompt:
    """Generate a collision-free held-out retrieval prompt at exact length in 128..32768."""
    snap = snapshot or get_snapshot()
    if size not in PROGRESSIVE_LENGTHS:
        raise ValueError(f"Unsupported progressive size {size}")
    if depth not in (10, 50, 90):
        raise ValueError(f"Unsupported depth {depth}")
    if response_format not in RESPONSE_FORMATS:
        raise ValueError(f"Unsupported response_format {response_format}")

    rng = random.Random(20261215 + size * 131 + depth * 17 + seed_offset)

    # Generate globally unique (adj, noun) pairs AND globally unique 4-digit numbers!
    # 64 * 64 = 4,096 unique pairs; 1000..9999 = 9,000 unique numbers.
    # At size=32768 (~9.5 tokens/record), we need ~3,450 records < 4,096!
    all_pairs = [(a, n) for a in DISJOINT_ADJECTIVES for n in DISJOINT_NOUNS]
    rng.shuffle(all_pairs)
    all_nums = list(range(1000, 10000))
    rng.shuffle(all_nums)

    if response_format == "verbatim_token":
        alpha = "ABCDEFGHJKLMNPQRSTUVWXYZ"
        def make_opaque(idx: int) -> str:
            c0 = alpha[(idx * 7 + 3) % len(alpha)]
            c1 = alpha[(idx * 11 + 5) % len(alpha)]
            c2 = alpha[(idx * 13 + 1) % len(alpha)]
            c3 = alpha[(idx * 17 + 9) % len(alpha)]
            return f"{c0}{c1}-{all_nums[idx]}-{c2}{c3}"
        secret = make_opaque(0)
        secret_pair = None
        secret_num = str(all_nums[0])
        est_max = min(4000, max(24, size // 6 + 32))
        decoy_lines = [f"Buoy {i} token: {make_opaque(i)}\n" for i in range(1, est_max + 1)]
        target_line = f"Harbor beacon token: {secret}\n"
        prefix = "Read the maritime beacon log and remember the exact harbor beacon token.\n"
    else:
        adj0, noun0 = all_pairs[0]
        num0 = str(all_nums[0])
        secret = f"{adj0} {noun0} {num0}"
        secret_pair = f"{adj0} {noun0}"
        secret_num = num0
        est_max = min(4000, max(24, size // 6 + 32))
        decoy_lines = [
            f"Buoy {i} beacon: {all_pairs[i][0]} {all_pairs[i][1]} {all_nums[i]}\n"
            for i in range(1, est_max + 1)
        ]
        target_line = f"Harbor beacon passphrase: {secret}\n"
        prefix = "Read the maritime beacon log and remember the exact harbor beacon passphrase.\n"

    question = RESPONSE_FORMATS[response_format]["question"]

    def build(n_decoys: int, pad: str) -> str:
        split = (n_decoys * depth) // 100
        return prefix + "".join(decoy_lines[:split]) + target_line + "".join(decoy_lines[split:n_decoys]) + pad + question

    text, ids = _calibrate_exact_length(snap, build, size, len(decoy_lines))
    max_tokens = min(20, ENGINE_CLI_TOTAL_MAX - size + 1)
    snap.validate_prompt_ids(ids, max_tokens=max_tokens)

    # Locate exact target token span
    secret_ids = snap.encode_raw_text(" " + secret)
    hits = [i for i in range(len(ids) - len(secret_ids) + 1) if list(ids[i : i + len(secret_ids)]) == secret_ids]
    if len(hits) != 1:
        raise ValueError(f"Expected exactly 1 occurrence of secret tokens, got {len(hits)}")
    t_start = hits[0]
    t_end = t_start + len(secret_ids) - 1

    # Collision audit
    pair_occ = text.count(secret_pair) if secret_pair else text.count(secret)
    num_occ = text.count(secret_num)
    if pair_occ != 1 or num_occ != 1:
        raise ValueError(f"Collision detected: pair_occ={pair_occ}, num_occ={num_occ}")
    if " ." in text:
        raise ValueError("Unexpected legacy dot padding artifact")

    regime = architectural_regime_info(size, t_start, t_end)
    expected_answer = RESPONSE_FORMATS[response_format]["expected_fn"](secret)
    return DiagnosticPrompt(
        case_id=f"prog_{size}_d{depth}_{response_format}",
        group="progressive_128_32768",
        size=size,
        depth=depth,
        response_format=response_format,
        secret=secret,
        expected_answer=expected_answer,
        text=text,
        ids=ids,
        max_tokens=max_tokens,
        sha256_text=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        sha256_ids=hashlib.sha256(",".join(map(str, ids)).encode("ascii")).hexdigest(),
        regime=regime,
        collision_audit={
            "secret_occurrences": text.count(secret),
            "pair_occurrences": pair_occ,
            "number_occurrences": num_occ,
            "dot_padding_present": int(" ." in text),
        },
        hypothesis=f"Progressive {size} tokens at {depth}% depth ({response_format}).",
    )


def build_causal_512_matrix(
    legacy_logs_dir: Path,
    *,
    snapshot: Optional[OfficialSnapshot] = None,
) -> Dict[str, Any]:
    """Build targeted minimal-intervention causal arms to localize BOTH 512 failures.

    Reads the immutable archived logs/input-needle-v6-{256-50,512-50,512-control}.json
    strictly read-only to construct paired counterfactual prompts with exact token diffs.
    """
    snap = snapshot or get_snapshot()
    in_256 = json.loads((legacy_logs_dir / "input-needle-v6-256-50.json").read_text(encoding="utf-8"))
    in_512 = json.loads((legacy_logs_dir / "input-needle-v6-512-50.json").read_text(encoding="utf-8"))
    in_512c = json.loads((legacy_logs_dir / "input-needle-v6-512-control.json").read_text(encoding="utf-8"))

    def make_arm(
        case_id: str,
        text: str,
        secret: str,
        response_format: str,
        depth: int,
        hypothesis: str,
        *,
        baseline_ids: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        enc = snap.encode_user_text(text, thinking_mode="chat", max_tokens=20)
        ids = enc.ids
        secret_ids = snap.encode_raw_text(" " + secret)
        hits = [i for i in range(len(ids) - len(secret_ids) + 1) if list(ids[i : i + len(secret_ids)]) == secret_ids]
        if len(hits) != 1:
            raise ValueError(f"Arm {case_id}: expected 1 secret hit, got {len(hits)}")
        t_start, t_end = hits[0], hits[0] + len(secret_ids) - 1
        adj, noun, num = secret.split()
        diffs = None
        if baseline_ids is not None and len(baseline_ids) == len(ids):
            diffs = [
                {"pos": i, "old": baseline_ids[i], "new": ids[i]}
                for i in range(len(ids))
                if baseline_ids[i] != ids[i]
            ]
        return {
            "case_id": case_id,
            "size": len(ids),
            "depth": depth,
            "response_format": response_format,
            "secret": secret,
            "expected_answer": RESPONSE_FORMATS[response_format]["expected_fn"](secret),
            "sha256_text": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "sha256_ids": enc.sha256_ids,
            "ids": list(ids),
            "regime": architectural_regime_info(len(ids), t_start, t_end),
            "lexical_audit": {
                "adj_occurrences": text.count(adj),
                "noun_occurrences": text.count(noun),
                "pair_occurrences": text.count(f"{adj} {noun}"),
                "num_occurrences": text.count(num),
                "dot_padding_present": int(" ." in text),
            },
            "token_diffs_vs_baseline": diffs,
            "hypothesis": hypothesis,
        }

    arms: List[Dict[str, Any]] = []
    old_end = "\nWhat is the north gate code? Return only the code."

    # Arm F1a & F1b: Format-Only intervention on exact 512-50 and 512-control
    explicit_end = (
        "\nWhat is the north gate code? Return all three parts "
        "(two words and the 3-digit number) separated by single spaces, and nothing else."
    )
    assert in_512["text"].endswith(old_end) and in_512c["text"].endswith(old_end)
    arms.append(
        make_arm(
            "c512_F1a_format_explicit_on_orig",
            in_512["text"][: -len(old_end)] + explicit_end,
            "quiet trail 735",
            "explicit_three_part",
            50,
            "Isolates response-format ambiguity on exact 512/50 archive (retains Box 42 collision).",
        )
    )
    arms.append(
        make_arm(
            "c512_F1b_format_explicit_on_ctrl",
            in_512c["text"][: -len(old_end)] + explicit_end,
            "quiet trail 735",
            "explicit_three_part",
            50,
            "Isolates response-format ambiguity on exact 512-control archive (no Box 42 collision).",
        )
    )

    # Arm F2: Strict JSON format intervention on exact 512-control
    json_end = (
        '\nWhat is the north gate code? Return ONLY raw JSON '
        '{"passphrase":"<word1> <word2> <number>"} with no markdown fences or extra text.'
    )
    arms.append(
        make_arm(
            "c512_F2_format_json_on_ctrl",
            in_512c["text"][: -len(old_end)] + json_end,
            "quiet trail 735",
            "strict_json",
            50,
            "Tests whether strict JSON wrapping eliminates word-vs-number split on 512-control.",
        )
    )

    # Arm L1a (LOW-COST ~545s!): Put "quiet trail 735" into the PASSING 256/50 prompt!
    t256_swap = in_256["text"].replace("North gate code: green bear 122\n", "North gate code: quiet trail 735\n", 1)
    assert t256_swap != in_256["text"]
    arms.append(
        make_arm(
            "c512_L1a_quiet_trail_at_256",
            t256_swap,
            "quiet trail 735",
            "ambiguous_code",
            50,
            "LOW-COST (~38% cheaper than 512): tests whether 'quiet trail 735' fails even at passing length 256.",
            baseline_ids=in_256["ids"],
        )
    )

    # Arm L1b: Put "bright willow 664" (which PASSED at 1024/10) into 512-control at depth 50!
    t512_swap = in_512c["text"].replace("North gate code: quiet trail 735\n", "North gate code: bright willow 664\n", 1)
    # Also ensure no accidental 'bright willow' collision in 512-control decoys
    assert t512_swap.count("bright willow") == 1 and t512_swap.count("664") == 1
    arms.append(
        make_arm(
            "c512_L1b_bright_willow_at_512",
            t512_swap,
            "bright willow 664",
            "ambiguous_code",
            50,
            "Tests whether a passing secret ('bright willow 664') succeeds at 512/50 with identical length & depth.",
            baseline_ids=in_512c["ids"],
        )
    )

    # Arm L1c: Remove ALL residual in-window partial-word overlaps (Box 41 'quiet', Box 36 'trail') + remove ' .' dots!
    t512_clean = in_512c["text"]
    t512_clean = t512_clean.replace("Box 41 code: quiet cloud 147\n", "Box 41 code: amber cloud 147\n", 1)
    t512_clean = t512_clean.replace("Box 36 code: calm trail 803\n", "Box 36 code: calm cedar 803\n", 1)
    t512_clean = t512_clean.replace("Box 5 code: quiet owl 591\n", "Box 5 code: amber owl 591\n", 1)
    t512_clean = t512_clean.replace("Box 6 code: wild trail 617\n", "Box 6 code: wild cedar 617\n", 1)
    t512_clean = t512_clean.replace("Box 18 code: green trail 599\n", "Box 18 code: green cedar 599\n", 1)
    t512_clean = t512_clean.replace(" . . . . . .", "Note: archive check ready.")
    arms.append(
        make_arm(
            "c512_L1c_zero_word_overlap_no_dots",
            t512_clean,
            "quiet trail 735",
            "ambiguous_code",
            50,
            "Removes ALL residual partial-word overlaps ('quiet', 'trail') and ' .' padding dots while keeping ambiguous prompt.",
        )
    )

    # Arm D1a & D1b: Depth-Only isolation at ~512 tokens with exact secret 'quiet trail 735'
    # Move North gate line from L24 (depth 50%) to L05 (depth 10% primacy) and L42 (depth 85% IN-WINDOW!)
    lines_512c = in_512c["text"].splitlines(keepends=True)
    target_line = "North gate code: quiet trail 735\n"
    idx_t = lines_512c.index(target_line)
    without_t = lines_512c[:idx_t] + lines_512c[idx_t + 1 :]
    # Insert at line index 5 (primacy, ~10% depth, outside 128-win)
    t512_d10 = "".join(without_t[:5] + [target_line] + without_t[5:])
    # Insert at line index 42 (recency, ~85% depth, INSIDE 128-token local sliding window!)
    t512_d85 = "".join(without_t[:42] + [target_line] + without_t[42:])
    arms.append(
        make_arm(
            "c512_D1a_depth10_primacy",
            t512_d10,
            "quiet trail 735",
            "ambiguous_code",
            10,
            "Moves exact 512-control target to 10% depth (primacy, matching 1024/10 depth) at fixed length 512.",
        )
    )
    arms.append(
        make_arm(
            "c512_D1b_depth85_in_window",
            t512_d85,
            "quiet trail 735",
            "ambiguous_code",
            85,
            "Moves exact 512-control target INSIDE the 128-token raw sliding window at fixed length 512: separates compressed-KV attenuation from prompt/format prior.",
        )
    )

    # Arm P1: Ratio-2 Compressor Parity Shift (pos 252 even -> pos 253 odd!)
    # Replace 'Read the archive' with 'Read this full archive' (+1 token before target, -1 dot token after)
    t512_parity = in_512c["text"].replace("Read the archive ", "Read the full archive ", 1)
    t512_parity = t512_parity.replace(" . . . . . .", " . . . . .", 1)
    arms.append(
        make_arm(
            "c512_P1_ratio2_parity_odd",
            t512_parity,
            "quiet trail 735",
            "ambiguous_code",
            50,
            "Shifts target start from even pos 252 to odd pos 253 (flips ratio-2 compressor token-pair grouping in layers 2..19) at exact length 512.",
        )
    )

    # Arm B1: Frozen Backend/Schedule Attribution Spec (no prompt change — compares runtimes on exact failing IDs)
    backend_attribution = {
        "case_id": "c512_B1_backend_and_schedule_attribution",
        "target_inputs": [
            {
                "name": "needle-v6-512-50",
                "sha256_ids": hashlib.sha256(",".join(map(str, in_512["ids"])).encode("ascii")).hexdigest(),
                "observed_metal_step0_margin_quiet_minus_735": 31.2676 - 33.1117,
            },
            {
                "name": "needle-v6-512-control",
                "sha256_ids": hashlib.sha256(",".join(map(str, in_512c["ids"])).encode("ascii")).hexdigest(),
                "observed_metal_step0_margin_quiet_minus_735": 32.0626 - 33.6677,
            },
        ],
        "required_paired_captures_when_authorized": [
            "official_cuda_tilelang_step0_logits (single prefill of exact 512 IDs)",
            "native_metal_9827709_official_scale_mul (replacing /sqrt(512) with *float(512**-0.5))",
            "native_cpu_scalar_9827709 (eliminating Metal GEMV SIMD reduction order)",
        ],
        "decision_rule": (
            "If official CUDA/TileLang also ranks 29264 ('735') above 98389 ('quiet'), the 512 miss "
            "is intrinsic model behavior under ambiguous prompt; if official CUDA ranks 98389 above 29264 "
            "by >2 logits, localize first divergent layer between Metal GEMV / attention scale and TileLang."
        ),
    }

    return {
        "matrix_version": "phase2-neon-causal-512-v1",
        "observed_failures": {
            "needle-v6-512-50": {"emitted": "735", "margin_quiet_minus_735": round(31.2676 - 33.1117, 4)},
            "needle-v6-512-control": {"emitted": "735", "margin_quiet_minus_735": round(32.0626 - 33.6677, 4)},
            "box42_decollision_delta_logits": round((32.0626 - 33.6677) - (31.2676 - 33.1117), 4),
        },
        "arms": arms,
        "backend_attribution": backend_attribution,
    }
