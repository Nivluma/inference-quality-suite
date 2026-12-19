"""Independent deterministic answer rubrics & hardened log validator.

SAFETY INVARIANT:
  This module NEVER executes, compiles-for-exec, or spawns generated code.
  All Python checks use static ast.parse inspection only; all C++ checks use
  deterministic lexical/structural tokenization only; all tool checks use the
  official V4.1 DSML parser on text only.
"""
from __future__ import annotations

import ast
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from snapshot_loader import (
    DSML_ID,
    EOS_ID,
    FORBIDDEN_VISIBLE_CHAT_IDS,
    IMAGE_ID,
    OfficialSnapshot,
    VOCAB_SIZE,
)


@dataclass(frozen=True)
class RubricResult:
    passed: bool
    reason: str
    details: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Token / EOS / Control-Token / Repetition Hygiene Checks
# ---------------------------------------------------------------------------

def check_token_hygiene(
    ids: Sequence[int],
    *,
    max_tokens: int,
    require_eos: bool = True,
    allow_dsml: bool = False,
    allow_think_end: bool = False,
) -> RubricResult:
    """Validate token IDs, EOS placement, budget compliance, and leaked specials."""
    if not ids:
        return RubricResult(False, "empty_output")
    if len(ids) > max_tokens:
        return RubricResult(False, "exceeded_max_tokens", {"len": len(ids), "max": max_tokens})
    for idx, tid in enumerate(ids):
        if type(tid) is not int or not (0 <= tid < VOCAB_SIZE):
            return RubricResult(False, "token_out_of_vocab", {"index": idx, "id": tid})
        if tid == IMAGE_ID:
            return RubricResult(False, "leaked_image_token", {"index": idx})

    eos = ids[-1] == EOS_ID
    if EOS_ID in ids[:-1]:
        return RubricResult(False, "in_band_eos_before_end")
    if require_eos and not eos:
        return RubricResult(False, "missing_eos", {"len": len(ids), "max": max_tokens})

    visible = list(ids[:-1]) if eos else list(ids)
    allowed = set()
    if allow_dsml:
        allowed.add(DSML_ID)
    if allow_think_end:
        allowed.add(128822)  # </think>
    forbidden = FORBIDDEN_VISIBLE_CHAT_IDS - allowed
    leaked = [(i, t) for i, t in enumerate(visible) if t in forbidden]
    if leaked:
        return RubricResult(False, "leaked_control_token", {"leaked": leaked[:5]})

    return RubricResult(True, "ok", {"eos": eos, "visible_len": len(visible)})


def detect_repetition(
    text: str,
    visible_ids: Optional[Sequence[int]] = None,
    *,
    max_token_4gram_repeats: int = 1,
    max_word_4gram_repeats: int = 1,
    max_tail_cycle_repeats: int = 3,
) -> RubricResult:
    """Detect degenerate token/word n-gram loops and periodic tail cycling."""
    details: Dict[str, Any] = {}
    if visible_ids is not None and len(visible_ids) >= 4:
        grams = [tuple(visible_ids[i : i + 4]) for i in range(len(visible_ids) - 3)]
        top_gram, top_cnt = Counter(grams).most_common(1)[0]
        details["max_token_4gram_count"] = top_cnt
        if top_cnt > max_token_4gram_repeats:
            return RubricResult(
                False,
                "token_4gram_repetition",
                {**details, "repeated_gram": list(top_gram)},
            )
        # Periodic tail cycle check (periods 1..8)
        n = len(visible_ids)
        for period in range(1, min(9, n // max_tail_cycle_repeats + 1)):
            unit = tuple(visible_ids[n - period :])
            reps = 1
            pos = n - 2 * period
            while pos >= 0 and tuple(visible_ids[pos : pos + period]) == unit:
                reps += 1
                pos -= period
            if reps >= max_tail_cycle_repeats:
                return RubricResult(
                    False,
                    "tail_token_cycle",
                    {**details, "period": period, "repeats": reps},
                )

    words = re.findall(r"[A-Za-z0-9']+", text.lower())
    if len(words) >= 4:
        wgrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        top_w, top_wcnt = Counter(wgrams).most_common(1)[0]
        details["max_word_4gram_count"] = top_wcnt
        if top_wcnt > max_word_4gram_repeats:
            return RubricResult(
                False,
                "word_4gram_repetition",
                {**details, "repeated_word_4gram": " ".join(top_w)},
            )

    # Check extreme character runs (e.g., "aaaaaaaaaa")
    if re.search(r"(.)\1{9,}", text):
        return RubricResult(False, "char_run_repetition", details)

    return RubricResult(True, "ok", details)


# ---------------------------------------------------------------------------
# Strict Scalar / Exact / Numeric / JSON / Structure Rubrics
# ---------------------------------------------------------------------------

def rubric_exact_string(text: str, expected: str, *, strip: bool = False) -> RubricResult:
    cand = text.strip() if strip else text
    if cand == expected:
        return RubricResult(True, "ok")
    return RubricResult(False, "exact_mismatch", {"expected": expected, "got": cand})


def rubric_exact_integer(text: str, expected: int) -> RubricResult:
    if not re.fullmatch(r"-?(?:0|[1-9][0-9]*)", text):
        return RubricResult(False, "not_strict_integer", {"got": text})
    val = int(text)
    if val != expected:
        return RubricResult(False, "wrong_integer", {"expected": expected, "got": val})
    return RubricResult(True, "ok", {"value": val})


def rubric_exact_json(
    text: str,
    expected_obj: Dict[str, Any],
    *,
    require_exact_key_order: bool = False,
) -> RubricResult:
    """Parse strict JSON rejecting markdown fences, extra prose, and duplicate keys."""
    if text != text.strip() or "```" in text:
        return RubricResult(False, "unwanted_wrapper_or_whitespace", {"got": text})

    def no_dups(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate_key:{k}")
            out[k] = v
        return out

    try:
        parsed = json.loads(text, object_pairs_hook=no_dups)
    except ValueError as exc:
        return RubricResult(False, "invalid_json", {"error": str(exc), "got": text})

    if type(parsed) is not dict:
        return RubricResult(False, "not_json_object", {"type": type(parsed).__name__})

    # Strict type + value comparison (distinguish bool from int: True != 1!)
    if set(parsed.keys()) != set(expected_obj.keys()):
        return RubricResult(
            False,
            "key_mismatch",
            {"expected_keys": list(expected_obj.keys()), "got_keys": list(parsed.keys())},
        )
    if require_exact_key_order and list(parsed.keys()) != list(expected_obj.keys()):
        return RubricResult(False, "key_order_mismatch")

    def strict_eq(a: Any, b: Any) -> bool:
        if type(a) is not type(b):
            return False
        if isinstance(a, dict):
            return set(a.keys()) == set(b.keys()) and all(strict_eq(a[k], b[k]) for k in a)
        if isinstance(a, list):
            return len(a) == len(b) and all(strict_eq(x, y) for x, y in zip(a, b))
        return a == b

    if not strict_eq(parsed, expected_obj):
        return RubricResult(False, "value_or_type_mismatch", {"expected": expected_obj, "got": parsed})
    return RubricResult(True, "ok", {"parsed": parsed})


def rubric_csv_table(
    text: str,
    expected_header: Sequence[str],
    expected_rows: Sequence[Sequence[str]],
) -> RubricResult:
    if "```" in text:
        return RubricResult(False, "markdown_fence_forbidden")
    lines = text.strip().splitlines()
    if len(lines) != 1 + len(expected_rows):
        return RubricResult(
            False, "row_count_mismatch", {"expected": 1 + len(expected_rows), "got": len(lines)}
        )
    header = [c.strip() for c in lines[0].split(",")]
    if header != list(expected_header):
        return RubricResult(False, "header_mismatch", {"expected": list(expected_header), "got": header})
    for idx, (raw_row, exp) in enumerate(zip(lines[1:], expected_rows)):
        cols = [c.strip() for c in raw_row.split(",")]
        if cols != list(exp):
            return RubricResult(False, "cell_mismatch", {"row": idx, "expected": list(exp), "got": cols})
    return RubricResult(True, "ok")


def rubric_markdown_table(
    text: str,
    expected_headers: Sequence[str],
    expected_rows: Sequence[Sequence[str]],
) -> RubricResult:
    if "```" in text:
        return RubricResult(False, "markdown_fence_forbidden")
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) != 2 + len(expected_rows):
        return RubricResult(
            False, "table_line_count", {"expected": 2 + len(expected_rows), "got": len(lines)}
        )

    def split_pipe(line: str) -> Optional[List[str]]:
        if not (line.startswith("|") and line.endswith("|")):
            return None
        return [cell.strip() for cell in line[1:-1].split("|")]

    hdr = split_pipe(lines[0])
    sep = split_pipe(lines[1])
    if hdr != list(expected_headers):
        return RubricResult(False, "header_mismatch", {"expected": list(expected_headers), "got": hdr})
    if sep is None or len(sep) != len(expected_headers) or not all(
        re.fullmatch(r":?-{3,}:?", c) for c in sep
    ):
        return RubricResult(False, "separator_invalid", {"got": sep})
    for idx, (ln, exp) in enumerate(zip(lines[2:], expected_rows)):
        row = split_pipe(ln)
        if row != list(exp):
            return RubricResult(False, "row_mismatch", {"row": idx, "expected": list(exp), "got": row})
    return RubricResult(True, "ok")


# ---------------------------------------------------------------------------
# Static Python AST Rubric (ZERO code execution!)
# ---------------------------------------------------------------------------

def _ast_has_forbidden_nodes(tree: ast.AST) -> Optional[str]:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Lambda)):
            return type(node).__name__
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in {
                "eval", "exec", "compile", "__import__", "open", "input", "print"
            }:
                return f"forbidden_call:{node.func.id}"
    return None


def rubric_python_return_line(
    text: str,
    allowed_exprs: Sequence[str],
    *,
    forbid_fences: bool = True,
) -> RubricResult:
    """Statically parse a bare Python return statement and match canonical AST forms."""
    if forbid_fences and "```" in text:
        return RubricResult(False, "markdown_fence_forbidden")
    stripped = text.strip()
    if "\n" in stripped:
        return RubricResult(False, "multiline_forbidden")
    try:
        mod = ast.parse(stripped)
    except SyntaxError as exc:
        return RubricResult(False, "python_syntax_error", {"error": str(exc)})
    bad = _ast_has_forbidden_nodes(mod)
    if bad:
        return RubricResult(False, "forbidden_ast", {"node": bad})
    if len(mod.body) != 1 or not isinstance(mod.body[0], ast.Return) or mod.body[0].value is None:
        return RubricResult(False, "not_single_return")
    got_dump = ast.dump(mod.body[0].value)
    allowed_dumps = [ast.dump(ast.parse(expr, mode="eval").body) for expr in allowed_exprs]
    if got_dump in allowed_dumps:
        return RubricResult(True, "ok", {"ast": got_dump})
    return RubricResult(False, "ast_mismatch", {"got_ast": got_dump})


# ---------------------------------------------------------------------------
# Static C++ Lexical/Structural Rubric (ZERO compilation or execution!)
# ---------------------------------------------------------------------------

_CPP_TOKEN_RE = re.compile(
    r"//[^\n]*|/\*.*?\*/|[A-Za-z_][A-Za-z0-9_]*|::|<=|>=|==|!=|&&|\|\||\d+|[(){};?:+\-*/%<>!,=]",
    re.S,
)


def _cpp_tokenize(code: str) -> Tuple[List[str], bool]:
    """Tokenize C++ snippet without executing or invoking any compiler."""
    pos = 0
    tokens: List[str] = []
    n = len(code)
    while pos < n:
        if code[pos].isspace():
            pos += 1
            continue
        m = _CPP_TOKEN_RE.match(code, pos)
        if not m:
            return tokens, False
        tok = m.group(0)
        if not tok.startswith("//") and not tok.startswith("/*"):
            tokens.append(tok)
        pos = m.end()
    return tokens, True


def _balanced_delims(tokens: Sequence[str]) -> bool:
    pairs = {")": "(", "}": "{", "]": "["}
    stack: List[str] = []
    for t in tokens:
        if t in "({[":
            stack.append(t)
        elif t in pairs:
            if not stack or stack[-1] != pairs[t]:
                return False
            stack.pop()
    return not stack


def rubric_cpp_return_statement(
    text: str,
    allowed_token_patterns: Sequence[Tuple[str, ...]],
    *,
    forbid_fences: bool = True,
) -> RubricResult:
    """Statically verify a single C++ return statement via exact token matching."""
    if forbid_fences and "```" in text:
        return RubricResult(False, "markdown_fence_forbidden")
    stripped = text.strip()
    if "\n" in stripped:
        return RubricResult(False, "multiline_forbidden")
    if any(kw in stripped for kw in ("#include", "system(", "popen(", "asm")):
        return RubricResult(False, "forbidden_cpp_construct")
    tokens, clean = _cpp_tokenize(stripped)
    if not clean or not tokens:
        return RubricResult(False, "cpp_lex_error")
    if not _balanced_delims(tokens):
        return RubricResult(False, "unbalanced_delimiters")
    if tokens[0] != "return" or tokens[-1] != ";":
        return RubricResult(False, "not_single_cpp_return", {"tokens": tokens})
    # Normalize optional outer parens around simple subexpressions by comparing
    # against curated canonical token sequences (and parenthesized variants).
    tup = tuple(tokens)
    if tup in allowed_token_patterns:
        return RubricResult(True, "ok", {"tokens": tokens})
    # Also allow stripping outer parens directly wrapping the return expression: return (...);
    if len(tup) >= 4 and tup[1] == "(" and tup[-2] == ")":
        inner = ("return",) + tup[2:-2] + (";",)
        if _balanced_delims(inner) and inner in allowed_token_patterns:
            return RubricResult(True, "ok", {"tokens": tokens})
    return RubricResult(False, "cpp_pattern_mismatch", {"tokens": tokens})


# ---------------------------------------------------------------------------
# Multi-Constraint Instruction & Long-Form Prose Rubrics
# ---------------------------------------------------------------------------

def rubric_constrained_lines(
    text: str,
    *,
    exact_lines: int,
    max_words_per_line: int,
    numbered: bool = False,
    required_last_line: Optional[str] = None,
    forbidden_chars: str = "",
    required_keywords: Sequence[str] = (),
) -> RubricResult:
    if "```" in text:
        return RubricResult(False, "markdown_fence_forbidden")
    lines = [ln for ln in text.strip().splitlines()]
    if len(lines) != exact_lines:
        return RubricResult(False, "line_count_mismatch", {"expected": exact_lines, "got": len(lines)})
    for idx, ln in enumerate(lines):
        if not ln.strip():
            return RubricResult(False, "blank_line", {"line": idx})
        if numbered and (required_last_line is None or idx < exact_lines - 1):
            if not re.match(rf"^{idx + 1}\.\s+\S", ln):
                return RubricResult(False, "numbering_mismatch", {"line": idx, "got": ln})
        words = ln.split()
        if len(words) > max_words_per_line:
            return RubricResult(
                False, "line_too_long", {"line": idx, "words": len(words), "max": max_words_per_line}
            )
    if required_last_line is not None and lines[-1].strip() != required_last_line:
        return RubricResult(
            False, "last_line_mismatch", {"expected": required_last_line, "got": lines[-1].strip()}
        )
    lower = text.lower()
    for ch in forbidden_chars.lower():
        if ch in lower:
            return RubricResult(False, "forbidden_char_present", {"char": ch})
    for kw in required_keywords:
        if kw.lower() not in lower:
            return RubricResult(False, "missing_keyword", {"keyword": kw})
    return RubricResult(True, "ok", {"lines": len(lines)})


def rubric_long_form_prose(
    text: str,
    visible_ids: Optional[Sequence[int]],
    *,
    min_words: int,
    max_words: int,
    min_sentences: int,
    max_sentences: int,
    required_keywords: Sequence[str],
) -> RubricResult:
    if "```" in text:
        return RubricResult(False, "markdown_fence_forbidden")
    words = text.strip().split()
    n_words = len(words)
    if not (min_words <= n_words <= max_words):
        return RubricResult(
            False, "word_count_out_of_range", {"words": n_words, "range": [min_words, max_words]}
        )
    # Split on sentence-ending punctuation
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if not (min_sentences <= len(sentences) <= max_sentences):
        return RubricResult(
            False,
            "sentence_count_out_of_range",
            {"sentences": len(sentences), "range": [min_sentences, max_sentences]},
        )
    if not re.search(r"[.!?]$", text.strip()):
        return RubricResult(False, "unterminated_final_sentence")
    lower = text.lower()
    missing = [kw for kw in required_keywords if kw.lower() not in lower]
    if missing:
        return RubricResult(False, "missing_keywords", {"missing": missing})
    rep = detect_repetition(text, visible_ids, max_token_4gram_repeats=1, max_word_4gram_repeats=1)
    if not rep.passed:
        return rep
    return RubricResult(
        True,
        "ok",
        {"words": n_words, "sentences": len(sentences), **rep.details},
    )


# ---------------------------------------------------------------------------
# Official V4.1 DSML Tool-Call Rubric
# ---------------------------------------------------------------------------

def rubric_v41_tool_call(
    snapshot: OfficialSnapshot,
    completion_with_eos: str,
    *,
    expected_name: str,
    expected_args: Dict[str, Any],
    thinking_mode: str = "chat",
) -> RubricResult:
    """Validate native V4.1 DSML tool call using the pinned official parser."""
    try:
        parsed = snapshot.parse_completion(completion_with_eos, thinking_mode=thinking_mode)
    except (AssertionError, ValueError) as exc:
        return RubricResult(False, "dsml_parse_error", {"error": str(exc)})
    calls = parsed.get("tool_calls", [])
    if len(calls) != 1:
        return RubricResult(False, "expected_single_tool_call", {"count": len(calls)})
    fn = calls[0].get("function", {})
    if fn.get("name") != expected_name:
        return RubricResult(
            False, "wrong_tool_name", {"expected": expected_name, "got": fn.get("name")}
        )
    try:
        args_obj = json.loads(fn.get("arguments", ""))
    except ValueError as exc:
        return RubricResult(False, "invalid_tool_args_json", {"error": str(exc)})
    if args_obj != expected_args:
        return RubricResult(
            False, "tool_args_mismatch", {"expected": expected_args, "got": args_obj}
        )
    # Also enforce type equality (bool vs int)
    for k, v in expected_args.items():
        if type(args_obj.get(k)) is not type(v):
            return RubricResult(False, "tool_arg_type_mismatch", {"key": k})
    return RubricResult(True, "ok", {"tool_call": fn})


# ---------------------------------------------------------------------------
# Hardened Hardware Log Validator (fixes score_chat.py & needle.py gaps)
# ---------------------------------------------------------------------------

_GUARD_RE = re.compile(
    r"^guard exit=(-?\d+) sampled_peak_KiB=(\d+) swap_start_MiB=([\d.]+) "
    r"end_MiB=([\d.]+) node=([12]) peak_sampled_MiB=([\d.]+) thermal_peak=(-?\d+)$",
    re.M,
)
_OUTPUT_RE = re.compile(r"^output (\d+) id=(\d+) seconds=(\S+)\b", re.M)
_HASH_RE = re.compile(r"^logits_sha256 (\d+) ([0-9a-f]{64})$", re.M)


@dataclass(frozen=True)
class ValidatedLog:
    prompt_ids: Tuple[int, ...]
    output_ids: Tuple[int, ...]
    seconds: Tuple[float, ...]
    logit_hashes: Tuple[str, ...]
    eos: bool
    visible_gaps: int
    visible_tps: Optional[float]
    guard_nodes: Tuple[str, ...]


def validate_run_log(
    raw: str,
    *,
    expected_prompt_ids: Sequence[int],
    max_tokens: int,
    expected_nodes: int = 2,
    require_logit_hashes: bool = True,
    max_rss_kib: int = 5500 * 1024,
    max_swap_delta_mib: float = 32.0,
    max_thermal_level: int = 1,
) -> ValidatedLog:
    """Strictly validate a deepseek1214 run log before scoring any benchmark result."""
    if "failed:" in raw:
        raise ValueError("log contains runtime failure")

    # Guard verification: distinct nodes, exit=0, bounded RSS/swap/thermal
    guards = _GUARD_RE.findall(raw)
    if len(guards) != expected_nodes:
        raise ValueError(f"expected {expected_nodes} guard records, got {len(guards)}")
    seen_nodes: List[str] = []
    for exit_s, rss_s, sw_start_s, sw_end_s, node, sw_peak_s, therm_s in guards:
        if exit_s != "0":
            raise ValueError(f"non-zero guard exit {exit_s} on node {node}")
        if int(rss_s) > max_rss_kib:
            raise ValueError(f"RSS {rss_s} KiB exceeds cap {max_rss_kib} on node {node}")
        sw_delta = float(sw_end_s) - float(sw_start_s)
        sw_peak_delta = float(sw_peak_s) - float(sw_start_s)
        if sw_delta >= max_swap_delta_mib or sw_peak_delta >= max_swap_delta_mib:
            raise ValueError(f"swap growth {sw_delta:.2f}/{sw_peak_delta:.2f} MiB on node {node}")
        if int(therm_s) > max_thermal_level:
            raise ValueError(f"thermal level {therm_s} exceeds {max_thermal_level} on node {node}")
        seen_nodes.append(node)
    if expected_nodes == 2 and set(seen_nodes) != {"1", "2"}:
        raise ValueError(f"expected distinct nodes 1 and 2, got {seen_nodes}")

    # Exact prompt ID match (no silent truncation)
    m_prompt = re.search(r"prompt=([0-9,]+) greedy n=(\d+)", raw)
    if not m_prompt:
        raise ValueError("missing prompt header")
    prompt_ids = tuple(int(x) for x in m_prompt.group(1).strip(",").split(","))
    if prompt_ids != tuple(expected_prompt_ids):
        raise ValueError("prompt IDs do not match expected input")
    logged_n = int(m_prompt.group(2))
    if logged_n != max_tokens:
        raise ValueError(f"logged max_tokens {logged_n} != expected {max_tokens}")

    # Output rows: monotonic 0..k-1, finite positive durations, valid vocab, EOS only last
    rows = _OUTPUT_RE.findall(raw)
    if not rows:
        raise ValueError("missing output rows")
    idxs = [int(i) for i, _, _ in rows]
    if idxs != list(range(len(rows))):
        raise ValueError(f"non-monotonic or duplicate output indices: {idxs}")
    output_ids = tuple(int(t) for _, t, _ in rows)
    seconds = tuple(float(s) for _, _, s in rows)
    if len(output_ids) > max_tokens:
        raise ValueError("more outputs than max_tokens")
    if any(not (0 <= t < VOCAB_SIZE) or t == IMAGE_ID for t in output_ids):
        raise ValueError("invalid output token ID")
    if EOS_ID in output_ids[:-1]:
        raise ValueError("EOS emitted before final output row")
    eos = output_ids[-1] == EOS_ID
    if not eos and len(output_ids) != max_tokens:
        raise ValueError("truncated generation without EOS before max_tokens")
    if any(not math.isfinite(s) or s <= 0.0 for s in seconds):
        raise ValueError("non-finite or non-positive step duration")

    # Logit hashes: monotonic 0..k-1 when required
    hashes = _HASH_RE.findall(raw)
    if require_logit_hashes:
        if [int(i) for i, _ in hashes] != list(range(len(output_ids))):
            raise ValueError("missing or misaligned logits_sha256 rows")
    logit_hashes = tuple(h for _, h in hashes)

    # Visible inter-token gaps (exclude step 0 TTFT and final EOS step)
    visible_count = len(output_ids) - (1 if eos else 0)
    visible_gaps = max(0, visible_count - 1)
    if visible_gaps > 0:
        gap_durations = seconds[1 : 1 + visible_gaps]
        visible_tps: Optional[float] = visible_gaps / sum(gap_durations)
    else:
        visible_tps = None

    return ValidatedLog(
        prompt_ids=prompt_ids,
        output_ids=output_ids,
        seconds=seconds,
        logit_hashes=logit_hashes,
        eos=eos,
        visible_gaps=visible_gaps,
        visible_tps=visible_tps,
        guard_nodes=tuple(seen_nodes),
    )
