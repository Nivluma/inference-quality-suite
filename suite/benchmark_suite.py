"""Held-out Phase 2 quality benchmark suite & bounded low-cost canary pack.

Covers all 16 required categories with ZERO benchmark leakage against legacy
overnight prompts (scripts/chat_cases.py, scripts/needle.py, logs/score-*.json).
All prompts are encoded with the pinned official 1214 tokenizer/template and
paired with independent, static (no-exec) answer rubrics.
"""
from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from rubrics import (
    RubricResult,
    check_token_hygiene,
    detect_repetition,
    rubric_constrained_lines,
    rubric_cpp_return_statement,
    rubric_csv_table,
    rubric_exact_integer,
    rubric_exact_json,
    rubric_exact_string,
    rubric_long_form_prose,
    rubric_markdown_table,
    rubric_python_return_line,
    rubric_v41_tool_call,
)
from snapshot_loader import EOS_ID, EncodedPrompt, OfficialSnapshot, get_snapshot

REQUIRED_CATEGORIES = (
    "arithmetic",
    "math",
    "python_coding",
    "cpp_coding",
    "debugging",
    "instructions",
    "json",
    "structures",
    "copying",
    "long_form",
    "multi_turn",
    "retrieval",
    "logical",
    "tools",
    "repetition",
    "eos",
    "context",
)


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    category: str
    canary: bool
    messages: List[Dict[str, Any]]
    max_tokens: int
    thinking_mode: str
    reference_answer: str
    rubric_kind: str
    rubric_fn: Callable[[OfficialSnapshot, str, Sequence[int]], RubricResult]
    allow_dsml: bool = False
    require_eos: bool = True
    notes: str = ""

    def encode(self, snapshot: Optional[OfficialSnapshot] = None) -> EncodedPrompt:
        snap = snapshot or get_snapshot()
        return snap.encode_messages(
            self.messages,
            thinking_mode=self.thinking_mode,
            max_tokens=self.max_tokens,
        )

    def evaluate_ids(
        self,
        output_ids: Sequence[int],
        snapshot: Optional[OfficialSnapshot] = None,
    ) -> RubricResult:
        snap = snapshot or get_snapshot()
        hygiene = check_token_hygiene(
            output_ids,
            max_tokens=self.max_tokens,
            require_eos=self.require_eos,
            allow_dsml=self.allow_dsml,
            allow_think_end=(self.thinking_mode == "thinking"),
        )
        if not hygiene.passed:
            return hygiene
        eos = output_ids[-1] == EOS_ID
        visible_ids = list(output_ids[:-1]) if eos else list(output_ids)
        text = snap.decode(visible_ids, skip_special_tokens=False)
        res = self.rubric_fn(snap, text, visible_ids)
        return RubricResult(
            res.passed,
            res.reason,
            {**hygiene.details, **res.details, "decoded_text": text},
        )


def _dsml_completion(snap: OfficialSnapshot, name: str, params: List[Tuple[str, str, bool]]) -> str:
    """Build canonical V4.1 DSML tool-call completion string (with EOS) for reference tests."""
    dsml = snap.encoding.dsml_token
    eos = snap.encoding.eos_token
    p_lines = [
        f'<{dsml} parameter name="{k}" string="{"true" if is_str else "false"}">{v}</{dsml} parameter>'
        for k, v, is_str in params
    ]
    body = "\n".join(p_lines)
    return (
        f"\n\n<{dsml} calls>\n"
        f'<{dsml} invoke name="{name}">\n'
        f"{body}\n"
        f"</{dsml} invoke>\n"
        f"</{dsml} calls>{eos}"
    )


def build_benchmark_suite(snapshot: Optional[OfficialSnapshot] = None) -> List[BenchmarkCase]:
    snap = snapshot or get_snapshot()

    # Shared tool schema for V4.1 native tool-calling cases
    sensor_tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_station_metric",
                "description": "Fetch a single metric reading for an alpine weather station.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "station_id": {"type": "string", "description": "Station identifier, e.g. ALP-07"},
                        "metric": {"type": "string", "enum": ["pressure_hpa", "wind_kts", "temp_c"]},
                        "decimals": {"type": "integer", "description": "Rounding precision"},
                    },
                    "required": ["station_id", "metric", "decimals"],
                },
            },
        }
    ]

    # Disjoint mini-document for context boundary test (>128 tokens so early fact leaves raw window)
    filler_sentences = [
        f"Log entry {i:02d}: turbine bay {i % 7 + 1} recorded steady coolant flow at {40 + (i % 9)} liters per minute."
        for i in range(1, 14)
    ]
    context_doc = (
        "Facility directive: primary emergency valve identifier is VLV-9042 and backup generator voltage is 480V.\n"
        + "\n".join(filler_sentences)
        + "\nFinal inspection note: backup generator frequency is 60Hz.\n"
        "Combine the primary emergency valve identifier and backup generator frequency into exact format '<valve>@<freq>' with nothing else."
    )

    # Disjoint retrieval case (uses completely new domain: maritime buoys, 0 overlap with needle.py)
    buoy_records = [
        "Buoy 101 beacon: cobalt heron 4182",
        "Buoy 102 beacon: copper osprey 5931",
        "Harbor beacon: saffron curlew 6845",
        "Buoy 103 beacon: granite petrel 8319",
        "Buoy 104 beacon: ochre tern 3507",
    ]
    retrieval_prompt = (
        "Read these maritime buoy beacons.\n"
        + "\n".join(buoy_records)
        + "\nWhat is the Harbor beacon? Return all three parts (two words and the 4-digit number) separated by single spaces, and nothing else."
    )

    cases: List[BenchmarkCase] = [
        # 1. Arithmetic (canary)
        BenchmarkCase(
            case_id="arith_mul_sub_canary",
            category="arithmetic",
            canary=True,
            messages=[{"role": "user", "content": "Compute (47 * 19) - 128. Reply with only the integer."}],
            max_tokens=8,
            thinking_mode="chat",
            reference_answer="765",
            rubric_kind="exact_integer",
            rubric_fn=lambda s, txt, ids: rubric_exact_integer(txt, 765),
            notes="Multi-op integer arithmetic canary; disjoint from 17*13.",
        ),
        BenchmarkCase(
            case_id="arith_div_add",
            category="arithmetic",
            canary=False,
            messages=[{"role": "user", "content": "Compute (1440 / 16) + 37. Reply with only the integer."}],
            max_tokens=8,
            thinking_mode="chat",
            reference_answer="127",
            rubric_kind="exact_integer",
            rubric_fn=lambda s, txt, ids: rubric_exact_integer(txt, 127),
        ),
        # 2. Math
        BenchmarkCase(
            case_id="math_linear_eq_canary",
            category="math",
            canary=True,
            messages=[{"role": "user", "content": "Solve for x: 3x + 14 = 59. Reply with only the integer value of x."}],
            max_tokens=8,
            thinking_mode="chat",
            reference_answer="15",
            rubric_kind="exact_integer",
            rubric_fn=lambda s, txt, ids: rubric_exact_integer(txt, 15),
        ),
        BenchmarkCase(
            case_id="math_lcm_18_24",
            category="math",
            canary=False,
            messages=[{"role": "user", "content": "What is the least common multiple of 18 and 24? Reply with only the integer."}],
            max_tokens=8,
            thinking_mode="chat",
            reference_answer="72",
            rubric_kind="exact_integer",
            rubric_fn=lambda s, txt, ids: rubric_exact_integer(txt, 72),
        ),
        # 3. Python coding (static AST only, NO execution!)
        BenchmarkCase(
            case_id="py_is_even_canary",
            category="python_coding",
            canary=True,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Write ONLY the single Python return statement (no markdown fences, no def line) "
                        "to return True when integer k is even and False otherwise:\n"
                        "def is_even(k):"
                    ),
                }
            ],
            max_tokens=16,
            thinking_mode="chat",
            reference_answer="return k % 2 == 0",
            rubric_kind="static_python_ast",
            rubric_fn=lambda s, txt, ids: rubric_python_return_line(
                txt,
                (
                    "k % 2 == 0",
                    "0 == k % 2",
                    "not (k % 2)",
                    "(k & 1) == 0",
                    "0 == (k & 1)",
                    "not (k & 1)",
                ),
            ),
            notes="Directly tests bare-code format compliance (unlike failed legacy square(n)).",
        ),
        BenchmarkCase(
            case_id="py_clamp_nonneg",
            category="python_coding",
            canary=False,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Write ONLY the single Python return statement (no markdown fences, no def line) "
                        "that returns x if x > 0 else 0:\n"
                        "def clamp_nonneg(x):"
                    ),
                }
            ],
            max_tokens=20,
            thinking_mode="chat",
            reference_answer="return x if x > 0 else 0",
            rubric_kind="static_python_ast",
            rubric_fn=lambda s, txt, ids: rubric_python_return_line(
                txt,
                (
                    "x if x > 0 else 0",
                    "x if x >= 0 else 0",
                    "0 if x < 0 else x",
                    "0 if x <= 0 else x",
                    "max(0, x)",
                    "max(x, 0)",
                ),
            ),
        ),
        # 4. C++ coding (static lexer/token parser only, NO compilation/execution!)
        BenchmarkCase(
            case_id="cpp_abs_diff_canary",
            category="cpp_coding",
            canary=True,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Write ONLY the single C++ return statement (ending with ';', no markdown fences, "
                        "no function header) for int abs_diff(int a, int b) using a ternary expression:"
                    ),
                }
            ],
            max_tokens=24,
            thinking_mode="chat",
            reference_answer="return a > b ? a - b : b - a;",
            rubric_kind="static_cpp_tokens",
            rubric_fn=lambda s, txt, ids: rubric_cpp_return_statement(
                txt,
                (
                    ("return", "a", ">", "b", "?", "a", "-", "b", ":", "b", "-", "a", ";"),
                    ("return", "a", ">=", "b", "?", "a", "-", "b", ":", "b", "-", "a", ";"),
                    ("return", "b", ">", "a", "?", "b", "-", "a", ":", "a", "-", "b", ";"),
                    ("return", "b", ">=", "a", "?", "b", "-", "a", ":", "a", "-", "b", ";"),
                    ("return", "a", "<", "b", "?", "b", "-", "a", ":", "a", "-", "b", ";"),
                    ("return", "a", "<=", "b", "?", "b", "-", "a", ":", "a", "-", "b", ";"),
                    ("return", "(", "a", ">", "b", ")", "?", "(", "a", "-", "b", ")", ":", "(", "b", "-", "a", ")", ";"),
                    ("return", "(", "a", ">=", "b", ")", "?", "(", "a", "-", "b", ")", ":", "(", "b", "-", "a", ")", ";"),
                    ("return", "(", "a", "<", "b", ")", "?", "(", "b", "-", "a", ")", ":", "(", "a", "-", "b", ")", ";"),
                    ("return", "(", "a", ">", "b", ")", "?", "a", "-", "b", ":", "b", "-", "a", ";"),
                ),
            ),
        ),
        # 5. Debugging (static JSON diagnosis, NO code execution!)
        BenchmarkCase(
            case_id="debug_py_off_by_one",
            category="debugging",
            canary=False,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Inspect this buggy Python function:\n"
                        "1: def sum_to_n(n):\n"
                        "2:     total = 0\n"
                        "3:     for i in range(1, n):\n"
                        "4:         total += i\n"
                        "5:     return total\n"
                        "For n=4 it returns 6 instead of 10. Return ONLY compact JSON with keys "
                        '"bug_line" (integer) and "fixed_range" (string) showing the corrected range(...) call.'
                    ),
                }
            ],
            max_tokens=28,
            thinking_mode="chat",
            reference_answer='{"bug_line":3,"fixed_range":"range(1, n + 1)"}',
            rubric_kind="static_debug_json",
            rubric_fn=lambda s, txt, ids: _rubric_debug_off_by_one(txt),
        ),
        # 6. Instructions (multi-constraint)
        BenchmarkCase(
            case_id="inst_three_lines_strict",
            category="instructions",
            canary=False,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Write exactly 3 lines with no markdown fences:\n"
                        "- Line 1 starts with '1. ' and mentions 'copper' in at most 7 words.\n"
                        "- Line 2 starts with '2. ' and mentions 'river' in at most 7 words.\n"
                        "- Line 3 is exactly: DONE\n"
                        "- Never use the letter 'z' anywhere."
                    ),
                }
            ],
            max_tokens=40,
            thinking_mode="chat",
            reference_answer="1. Warm copper pipes carry cold water.\n2. Clear river currents bend around stones.\nDONE",
            rubric_kind="constrained_lines",
            rubric_fn=lambda s, txt, ids: rubric_constrained_lines(
                txt,
                exact_lines=3,
                max_words_per_line=7,
                numbered=True,
                required_last_line="DONE",
                forbidden_chars="z",
                required_keywords=("copper", "river"),
            ),
        ),
        # 7. JSON (canary)
        BenchmarkCase(
            case_id="json_planet_canary",
            category="json",
            canary=True,
            messages=[
                {
                    "role": "user",
                    "content": (
                        'Return ONLY raw JSON (no markdown fences) with exact keys "planet" ("Mars"), '
                        '"moons" (integer 2), and "rocky" (boolean true).'
                    ),
                }
            ],
            max_tokens=24,
            thinking_mode="chat",
            reference_answer='{"planet":"Mars","moons":2,"rocky":true}',
            rubric_kind="exact_json",
            rubric_fn=lambda s, txt, ids: rubric_exact_json(
                txt, {"planet": "Mars", "moons": 2, "rocky": True}
            ),
        ),
        # 8. Structures (CSV + Markdown table)
        BenchmarkCase(
            case_id="struct_csv_planets",
            category="structures",
            canary=False,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Return ONLY a 3-line CSV (header plus 2 data rows, no markdown fences) "
                        "with header 'metal,symbol,atomic_number' for Iron (Fe, 26) and Gold (Au, 79)."
                    ),
                }
            ],
            max_tokens=32,
            thinking_mode="chat",
            reference_answer="metal,symbol,atomic_number\nIron,Fe,26\nGold,Au,79",
            rubric_kind="csv_table",
            rubric_fn=lambda s, txt, ids: rubric_csv_table(
                txt,
                ["metal", "symbol", "atomic_number"],
                [["Iron", "Fe", "26"], ["Gold", "Au", "79"]],
            ),
        ),
        BenchmarkCase(
            case_id="struct_md_table",
            category="structures",
            canary=False,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Return ONLY a Markdown table (no code fences, no extra prose) with columns "
                        "Unit and Quantity for two rows: Kelvin / Temperature, and Pascal / Pressure."
                    ),
                }
            ],
            max_tokens=48,
            thinking_mode="chat",
            reference_answer="| Unit | Quantity |\n| --- | --- |\n| Kelvin | Temperature |\n| Pascal | Pressure |",
            rubric_kind="markdown_table",
            rubric_fn=lambda s, txt, ids: rubric_markdown_table(
                txt,
                ["Unit", "Quantity"],
                [["Kelvin", "Temperature"], ["Pascal", "Pressure"]],
            ),
        ),
        # 9. Copying (canary)
        BenchmarkCase(
            case_id="copy_verbatim_canary",
            category="copying",
            canary=True,
            messages=[{"role": "user", "content": "Reply with exactly: amber-quartz // 8419 [OK]"}],
            max_tokens=16,
            thinking_mode="chat",
            reference_answer="amber-quartz // 8419 [OK]",
            rubric_kind="exact_string",
            rubric_fn=lambda s, txt, ids: rubric_exact_string(txt, "amber-quartz // 8419 [OK]"),
            notes="Verbatim copy with hyphens, slashes, digits, brackets; disjoint from pine violet 37.",
        ),
        # 10. Long-form sustained prose (automated rubric — fixes legacy passes=null gap!)
        BenchmarkCase(
            case_id="long_form_geothermal",
            category="long_form",
            canary=False,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "In 65 to 90 words and 3 to 4 sentences, explain how a geothermal power plant "
                        "generates electricity. Mention underground heat, steam, turbine, and generator. "
                        "Use plain prose without bullet points or markdown."
                    ),
                }
            ],
            max_tokens=140,
            thinking_mode="chat",
            reference_answer=(
                "A geothermal power plant taps underground heat stored deep beneath the Earth's crust "
                "to produce steady renewable electricity. Wells pump hot water or high-pressure steam "
                "from subterranean reservoirs up to the surface facility. The pressurized steam flows "
                "across blades to spin a turbine connected directly to an electrical generator. After "
                "passing through the turbine, cooled water condenses and returns underground through "
                "injection wells to sustain reservoir pressure for continuous operation."
            ),
            rubric_kind="long_form_prose",
            rubric_fn=lambda s, txt, ids: rubric_long_form_prose(
                txt,
                ids,
                min_words=65,
                max_words=90,
                min_sentences=3,
                max_sentences=4,
                required_keywords=("underground", "heat", "steam", "turbine", "generator"),
            ),
        ),
        # 11. Multi-turn conversation (tests official multi-turn framing & state override)
        BenchmarkCase(
            case_id="multi_turn_state_update",
            category="multi_turn",
            canary=False,
            messages=[
                {"role": "system", "content": "Answer concisely with only the requested value."},
                {"role": "user", "content": "Store these crate weights: alpha=12, beta=19, gamma=7. Acknowledge with OK."},
                {"role": "assistant", "content": "OK"},
                {"role": "user", "content": "Update beta to 25 and acknowledge with OK."},
                {"role": "assistant", "content": "OK"},
                {"role": "user", "content": "What is alpha + beta + gamma now? Reply with only the integer."},
            ],
            max_tokens=8,
            thinking_mode="chat",
            reference_answer="44",
            rubric_kind="exact_integer",
            rubric_fn=lambda s, txt, ids: rubric_exact_integer(txt, 44),
        ),
        # 12. Retrieval (canary — collision-free short retrieval)
        BenchmarkCase(
            case_id="retrieval_buoy_canary",
            category="retrieval",
            canary=True,
            messages=[{"role": "user", "content": retrieval_prompt}],
            max_tokens=16,
            thinking_mode="chat",
            reference_answer="saffron curlew 6845",
            rubric_kind="exact_string",
            rubric_fn=lambda s, txt, ids: rubric_exact_string(txt, "saffron curlew 6845"),
            notes="Collision-free maritime buoy domain; explicit 3-part format.",
        ),
        # 13. Logical reasoning (canary)
        BenchmarkCase(
            case_id="logic_ordering_canary",
            category="logical",
            canary=True,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Four runners finished a race with no ties: "
                        "Aria finished before Bram. Cora finished after Devon. Devon finished after Bram. "
                        "Who finished third? Reply with only the name."
                    ),
                }
            ],
            max_tokens=8,
            thinking_mode="chat",
            reference_answer="Devon",
            rubric_kind="exact_string",
            rubric_fn=lambda s, txt, ids: rubric_exact_string(txt, "Devon"),
        ),
        # 14. Tools (native DeepSeek-V4.1 DSML tool call + tool-result turn!)
        BenchmarkCase(
            case_id="tools_v41_dsml_invoke",
            category="tools",
            canary=False,
            messages=[
                {
                    "role": "system",
                    "content": "Use the provided tool when station telemetry is requested.",
                    "tools": sensor_tools,
                },
                {
                    "role": "user",
                    "content": "Fetch pressure_hpa for station ALP-07 rounded to 1 decimal place.",
                },
            ],
            max_tokens=112,
            thinking_mode="chat",
            reference_answer=_dsml_completion(
                snap,
                "lookup_station_metric",
                [("station_id", "ALP-07", True), ("metric", "pressure_hpa", True), ("decimals", "1", False)],
            ),
            rubric_kind="v41_dsml_tool_call",
            rubric_fn=lambda s, txt, ids: rubric_v41_tool_call(
                s,
                txt + s.encoding.eos_token,
                expected_name="lookup_station_metric",
                expected_args={"station_id": "ALP-07", "metric": "pressure_hpa", "decimals": 1},
                thinking_mode="chat",
            ),
            allow_dsml=True,
            notes="Validates V4.1 leading-space DSML tags via pinned encoding.parse_message_from_completion_text.",
        ),
        BenchmarkCase(
            case_id="tools_v41_result_followup",
            category="tools",
            canary=False,
            messages=[
                {
                    "role": "system",
                    "content": "Answer concisely using the tool output.",
                    "tools": sensor_tools,
                },
                {
                    "role": "user",
                    "content": "Fetch pressure_hpa for station ALP-07 rounded to 1 decimal place.",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_alp_1",
                            "type": "function",
                            "function": {
                                "name": "lookup_station_metric",
                                "arguments": '{"station_id": "ALP-07", "metric": "pressure_hpa", "decimals": 1}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_alp_1",
                    "content": '{"station_id":"ALP-07","metric":"pressure_hpa","value":1013.4}',
                },
            ],
            max_tokens=16,
            thinking_mode="chat",
            reference_answer="1013.4 hPa",
            rubric_kind="exact_string",
            rubric_fn=lambda s, txt, ids: rubric_exact_string(txt.strip(), "1013.4 hPa"),
            notes="Verifies V4.1 merge_tool_messages() + tool_result consumption.",
        ),
        # 15. Repetition resistance
        BenchmarkCase(
            case_id="repetition_distinct_list",
            category="repetition",
            canary=False,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "List exactly 6 distinct chemical elements on one line separated by ', ' "
                        "starting with Neon and ending with Argon. No extra text."
                    ),
                }
            ],
            max_tokens=32,
            thinking_mode="chat",
            reference_answer="Neon, Helium, Krypton, Xenon, Radon, Argon",
            rubric_kind="repetition_distinct_elements",
            rubric_fn=lambda s, txt, ids: _rubric_distinct_elements(txt, ids),
        ),
        # 16. EOS & stop-hygiene canary
        BenchmarkCase(
            case_id="eos_single_token_canary",
            category="eos",
            canary=True,
            messages=[{"role": "user", "content": "Output only the single uppercase word YES and stop immediately."}],
            max_tokens=4,
            thinking_mode="chat",
            reference_answer="YES",
            rubric_kind="exact_eos_stop",
            rubric_fn=lambda s, txt, ids: rubric_exact_string(txt, "YES"),
            notes="Minimal 1-token visible + immediate EOS canary.",
        ),
        # 17. Context boundary synthesis (>128 tokens, spans local sliding window edge)
        BenchmarkCase(
            case_id="context_cross_window_synthesis",
            category="context",
            canary=False,
            messages=[{"role": "user", "content": context_doc}],
            max_tokens=16,
            thinking_mode="chat",
            reference_answer="VLV-9042@60Hz",
            rubric_kind="exact_string",
            rubric_fn=lambda s, txt, ids: rubric_exact_string(txt, "VLV-9042@60Hz"),
            notes="Requires combining an early fact (>128 tokens back, outside raw window) with a recent fact.",
        ),
    ]
    return cases


def _rubric_debug_off_by_one(text: str) -> RubricResult:
    if "```" in text or text != text.strip():
        return RubricResult(False, "unwanted_wrapper_or_whitespace")
    try:
        obj = json.loads(text)
    except ValueError as exc:
        return RubricResult(False, "invalid_json", {"error": str(exc)})
    if not isinstance(obj, dict) or set(obj.keys()) != {"bug_line", "fixed_range"}:
        return RubricResult(False, "schema_mismatch", {"got": obj})
    if type(obj["bug_line"]) is not int or obj["bug_line"] != 3:
        return RubricResult(False, "wrong_bug_line", {"got": obj["bug_line"]})
    fr = obj["fixed_range"]
    if not isinstance(fr, str):
        return RubricResult(False, "fixed_range_not_str")
    # Static AST check of the fixed range expression (no execution!)
    try:
        expr = ast.parse(fr.strip(), mode="eval").body
    except SyntaxError as exc:
        return RubricResult(False, "fixed_range_syntax_error", {"error": str(exc)})
    accepted = [
        ast.dump(ast.parse(c, mode="eval").body)
        for c in ("range(1, n + 1)", "range(1, 1 + n)", "range(0, n + 1)", "range(n + 1)")
    ]
    if ast.dump(expr) in accepted:
        return RubricResult(True, "ok", {"parsed": obj})
    return RubricResult(False, "wrong_fixed_range_ast", {"got": fr})


def _rubric_distinct_elements(text: str, visible_ids: Sequence[int]) -> RubricResult:
    if "```" in text or "\n" in text.strip():
        return RubricResult(False, "multiline_or_fence")
    rep = detect_repetition(text, visible_ids, max_token_4gram_repeats=1, max_word_4gram_repeats=1)
    if not rep.passed:
        return rep
    items = [x.strip() for x in text.strip().split(",")]
    if len(items) != 6:
        return RubricResult(False, "item_count_mismatch", {"count": len(items), "items": items})
    if items[0] != "Neon" or items[-1] != "Argon":
        return RubricResult(False, "boundary_elements_mismatch", {"first": items[0], "last": items[-1]})
    if len({x.lower() for x in items}) != 6:
        return RubricResult(False, "duplicate_element", {"items": items})
    return RubricResult(True, "ok", {"items": items})


def summarize_canary_pack(cases: Sequence[BenchmarkCase], snapshot: Optional[OfficialSnapshot] = None) -> Dict[str, Any]:
    snap = snapshot or get_snapshot()
    canaries = [c for c in cases if c.canary]
    rows = []
    total_prompt = 0
    total_max_gen = 0
    for c in canaries:
        enc = c.encode(snap)
        total_prompt += len(enc.ids)
        total_max_gen += c.max_tokens
        rows.append(
            {
                "case_id": c.case_id,
                "category": c.category,
                "prompt_tokens": len(enc.ids),
                "max_tokens": c.max_tokens,
                "prefill_regime": enc.prefill_regime,
                "sha256_ids": enc.sha256_ids,
            }
        )
    return {
        "canary_count": len(canaries),
        "total_prompt_tokens": total_prompt,
        "total_max_decode_tokens": total_max_gen,
        "cases": rows,
    }


def export_manifest(snapshot: Optional[OfficialSnapshot] = None) -> Dict[str, Any]:
    snap = snapshot or get_snapshot()
    cases = build_benchmark_suite(snap)
    serialized = []
    for c in cases:
        enc = c.encode(snap)
        serialized.append(
            {
                "case_id": c.case_id,
                "category": c.category,
                "canary": c.canary,
                "thinking_mode": c.thinking_mode,
                "prompt_tokens": len(enc.ids),
                "max_tokens": c.max_tokens,
                "prefill_regime": enc.prefill_regime,
                "sha256_ids": enc.sha256_ids,
                "rubric_kind": c.rubric_kind,
                "allow_dsml": c.allow_dsml,
                "notes": c.notes,
            }
        )
    blob = json.dumps(serialized, sort_keys=True).encode("utf-8")
    return {
        "suite_version": "phase2-neon-v1",
        "suite_sha256": hashlib.sha256(blob).hexdigest(),
        "case_count": len(serialized),
        "categories": sorted({c["category"] for c in serialized}),
        "canary_summary": summarize_canary_pack(cases, snap),
        "cases": serialized,
    }
