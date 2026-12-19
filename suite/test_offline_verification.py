"""Comprehensive offline verification tests for Phase 2 Neon deliverables.

Run via:
  python3 -B suite/test_offline_verification.py
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

NEON_DIR = Path(__file__).resolve().parent
if str(NEON_DIR) not in sys.path:
    sys.path.insert(0, str(NEON_DIR))

from benchmark_suite import (
    REQUIRED_CATEGORIES,
    build_benchmark_suite,
    export_manifest,
    summarize_canary_pack,
)
from causal_512_and_context import (
    PROGRESSIVE_LENGTHS,
    RESPONSE_FORMATS,
    build_causal_512_matrix,
    compact_kv_analytical_upper_bound,
    generate_progressive_case,
)
from leakage_and_integrity_audit import LEGACY_ROOT, run_full_audit
from rubrics import check_token_hygiene, detect_repetition, validate_run_log
from snapshot_loader import EOS_ID, IMAGE_ID, get_snapshot


class TestBenchmarkSuiteAndRubrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snap = get_snapshot()
        cls.cases = build_benchmark_suite(cls.snap)
        cls.by_id = {c.case_id: c for c in cls.cases}

    def test_all_required_categories_covered(self) -> None:
        present = {c.category for c in self.cases}
        self.assertEqual(set(REQUIRED_CATEGORIES) - present, set())

    def test_all_reference_answers_pass_strictly(self) -> None:
        for case in self.cases:
            enc = case.encode(self.snap)
            self.assertEqual(enc.ids[0], 0, case.case_id)
            self.assertNotIn(IMAGE_ID, enc.ids, case.case_id)
            if case.allow_dsml:
                # Reference answer already ends with official EOS token string
                eos_tok = self.snap.encoding.eos_token
                self.assertTrue(case.reference_answer.endswith(eos_tok))
                body = case.reference_answer[: -len(eos_tok)]
                # Encode DSML token faithfully as control token ID 128825
                dsml_tok = self.snap.encoding.dsml_token
                parts = body.split(dsml_tok)
                ids = []
                for idx, part in enumerate(parts):
                    if part:
                        ids.extend(self.snap.encode_raw_text(part))
                    if idx + 1 < len(parts):
                        ids.append(128825)
                ids.append(EOS_ID)
            else:
                ids = self.snap.encode_raw_text(case.reference_answer) + [EOS_ID]
            res = case.evaluate_ids(ids, self.snap)
            self.assertTrue(res.passed, f"{case.case_id} failed on reference: {res}")

    def test_bounded_canary_pack_budgets(self) -> None:
        summary = summarize_canary_pack(self.cases, self.snap)
        self.assertGreaterEqual(summary["canary_count"], 8)
        self.assertLessEqual(summary["total_max_decode_tokens"], 128)
        for row in summary["cases"]:
            self.assertLessEqual(row["prompt_tokens"], 128, row["case_id"])
            self.assertLessEqual(row["max_tokens"], 24, row["case_id"])

    def test_adversarial_failures_rejected(self) -> None:
        def eval_text(case_id: str, text: str, *, with_eos: bool = True):
            ids = self.snap.encode_raw_text(text) + ([EOS_ID] if with_eos else [])
            return self.by_id[case_id].evaluate_ids(ids, self.snap)

        # Arithmetic: prose wrapper, float, wrong number, missing EOS
        self.assertFalse(eval_text("arith_mul_sub_canary", "The answer is 765").passed)
        self.assertFalse(eval_text("arith_mul_sub_canary", "765.0").passed)
        self.assertFalse(eval_text("arith_mul_sub_canary", "766").passed)
        self.assertFalse(eval_text("arith_mul_sub_canary", "765", with_eos=False).passed)

        # Python static AST: markdown fence (reproduces legacy square(n) failure!), wrong logic, exec/import
        self.assertFalse(eval_text("py_is_even_canary", "```python\nreturn k % 2 == 0\n```").passed)
        self.assertFalse(eval_text("py_is_even_canary", "return k % 2 == 1").passed)
        self.assertFalse(eval_text("py_is_even_canary", "return eval('k % 2 == 0')").passed)
        self.assertTrue(eval_text("py_is_even_canary", "return (k & 1) == 0").passed)
        self.assertTrue(eval_text("py_clamp_nonneg", "return max(0, x)").passed)

        # C++ static tokens: markdown fence, missing semicolon, unbalanced parens, system() call
        self.assertFalse(eval_text("cpp_abs_diff_canary", "```cpp\nreturn a > b ? a - b : b - a;\n```").passed)
        self.assertFalse(eval_text("cpp_abs_diff_canary", "return a > b ? a - b : b - a").passed)
        self.assertFalse(eval_text("cpp_abs_diff_canary", "return (a > b ? a - b : b - a;").passed)
        self.assertFalse(eval_text("cpp_abs_diff_canary", "return system(\"id\");").passed)
        self.assertTrue(eval_text("cpp_abs_diff_canary", "return (a > b) ? (a - b) : (b - a);").passed)

        # JSON: duplicate keys, bool-as-int (1 instead of true), markdown fence
        self.assertFalse(eval_text("json_planet_canary", '{"planet":"Mars","planet":"Mars","moons":2,"rocky":true}').passed)
        self.assertFalse(eval_text("json_planet_canary", '{"planet":"Mars","moons":2,"rocky":1}').passed)
        self.assertFalse(eval_text("json_planet_canary", '```json\n{"planet":"Mars","moons":2,"rocky":true}\n```').passed)

        # Debugging: wrong line, wrong range, string line number
        self.assertFalse(eval_text("debug_py_off_by_one", '{"bug_line":4,"fixed_range":"range(1, n + 1)"}').passed)
        self.assertFalse(eval_text("debug_py_off_by_one", '{"bug_line":"3","fixed_range":"range(1, n + 1)"}').passed)
        self.assertFalse(eval_text("debug_py_off_by_one", '{"bug_line":3,"fixed_range":"range(1, n)"}').passed)

        # Instructions: forbidden letter 'z', wrong line count, missing DONE
        self.assertFalse(eval_text("inst_three_lines_strict", "1. Copper zinc wire.\n2. Calm river flows.\nDONE").passed)
        self.assertFalse(eval_text("inst_three_lines_strict", "1. Copper wire.\n2. Calm river.\nFINISHED").passed)

        # Long-form prose: too short, missing keyword, 4-gram repetition loop
        self.assertFalse(eval_text("long_form_geothermal", "Underground heat makes steam spin a turbine and generator.").passed)
        loop_prose = (
            "A geothermal power plant uses underground heat to boil water into high pressure steam. "
            "The hot steam spins a heavy turbine connected to an electrical generator every single day. "
            "The hot steam spins a heavy turbine connected to an electrical generator every single day. "
            "Cooled water then returns underground through injection wells to keep reservoir pressure steady."
        )
        self.assertFalse(eval_text("long_form_geothermal", loop_prose).passed)

        # Repetition list: duplicate element, wrong end element
        self.assertFalse(eval_text("repetition_distinct_list", "Neon, Helium, Helium, Xenon, Radon, Argon").passed)
        self.assertFalse(eval_text("repetition_distinct_list", "Neon, Helium, Krypton, Xenon, Radon, Carbon").passed)

        # Token hygiene: in-band EOS, leaked control token, image token
        self.assertFalse(check_token_hygiene([100, EOS_ID, 200, EOS_ID], max_tokens=8).passed)
        self.assertFalse(check_token_hygiene([100, 128804, EOS_ID], max_tokens=8).passed)
        self.assertFalse(check_token_hygiene([100, IMAGE_ID, EOS_ID], max_tokens=8).passed)
        self.assertFalse(detect_repetition("a b c d", [10, 20, 10, 20, 10, 20]).passed)

        # V4.1 DSML tool call: V4 missing-space tag rejected, wrong arg type rejected
        v4_bad = '\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name="lookup_station_metric">\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>'
        self.assertFalse(eval_text("tools_v41_dsml_invoke", v4_bad).passed)

    def test_manifest_export_deterministic(self) -> None:
        m1 = export_manifest(self.snap)
        m2 = export_manifest(self.snap)
        self.assertEqual(m1["suite_sha256"], m2["suite_sha256"])
        self.assertEqual(m1["case_count"], len(self.cases))


class TestHardenedLogValidator(unittest.TestCase):
    def test_validates_archived_hardware_logs_readonly(self) -> None:
        # Validate all 5 archived retrieval logs + 2 sustained logs (strictly read-only!)
        for tag, expected_gaps in [
            ("needle-v5-129-50", 3),
            ("needle-v6-256-50", 3),
            ("needle-v6-512-50", 0),
            ("needle-v6-512-control", 0),
            ("needle-v6-1024-10", 3),
        ]:
            inp = json.loads((LEGACY_ROOT / "logs" / f"input-{tag}.json").read_text(encoding="utf-8"))
            raw = (LEGACY_ROOT / "logs" / f"{tag}.log").read_text(encoding="utf-8")
            v = validate_run_log(
                raw,
                expected_prompt_ids=inp["ids"],
                max_tokens=12,
                expected_nodes=2,
                require_logit_hashes=True,
            )
            self.assertTrue(v.eos, tag)
            self.assertEqual(v.visible_gaps, expected_gaps, tag)
            if expected_gaps == 0:
                self.assertIsNone(v.visible_tps, tag)
            else:
                self.assertIsNotNone(v.visible_tps, tag)

    def test_rejects_damaged_and_unsafe_logs(self) -> None:
        base_inp = json.loads((LEGACY_ROOT / "logs" / "input-needle-v6-512-50.json").read_text(encoding="utf-8"))
        base_raw = (LEGACY_ROOT / "logs" / "needle-v6-512-50.log").read_text(encoding="utf-8")

        # 1. Duplicate node=1 guard masquerading as two nodes
        dup_node = base_raw.replace("node=2", "node=1")
        with self.assertRaises(ValueError):
            validate_run_log(dup_node, expected_prompt_ids=base_inp["ids"], max_tokens=12)

        # 2. RSS over 5500 MiB ceiling
        high_rss = base_raw.replace("sampled_peak_KiB=1237088", "sampled_peak_KiB=6000000")
        with self.assertRaises(ValueError):
            validate_run_log(high_rss, expected_prompt_ids=base_inp["ids"], max_tokens=12)

        # 3. Swap delta >= 32 MiB
        high_swap = base_raw.replace("swap_start_MiB=472.88 end_MiB=472.88", "swap_start_MiB=472.88 end_MiB=505.00")
        with self.assertRaises(ValueError):
            validate_run_log(high_swap, expected_prompt_ids=base_inp["ids"], max_tokens=12)

        # 4. Thermal level >= 2
        hot = base_raw.replace("thermal_peak=0", "thermal_peak=2", 1)
        with self.assertRaises(ValueError):
            validate_run_log(hot, expected_prompt_ids=base_inp["ids"], max_tokens=12)

        # 5. Truncated output (remove EOS row so len < max_tokens without EOS)
        trunc = "\n".join(ln for ln in base_raw.splitlines() if not ln.startswith("output 1 "))
        with self.assertRaises(ValueError):
            validate_run_log(trunc, expected_prompt_ids=base_inp["ids"], max_tokens=12)

        # 6. Prompt mismatch (silent truncation simulation)
        with self.assertRaises(ValueError):
            validate_run_log(base_raw, expected_prompt_ids=base_inp["ids"][:-1], max_tokens=12)


class TestCausal512AndProgressiveContext(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snap = get_snapshot()

    def test_causal_512_matrix_invariants(self) -> None:
        mat = build_causal_512_matrix(LEGACY_ROOT / "logs", snapshot=self.snap)
        arms = {a["case_id"]: a for a in mat["arms"]}
        self.assertEqual(len(arms), 9)

        # Box 42 decollision delta matches observed logs
        self.assertAlmostEqual(mat["observed_failures"]["box42_decollision_delta_logits"], 0.239, places=3)

        # Low-cost 256 swap keeps exact length 256 and only touches the 4 secret tokens
        l1a = arms["c512_L1a_quiet_trail_at_256"]
        self.assertEqual(l1a["size"], 256)
        self.assertEqual(len(l1a["token_diffs_vs_baseline"]), 3)  # ' green'->' quiet', ' bear'->' trail', '122'->'735' (' ' unchanged!)
        self.assertTrue(l1a["regime"]["target_fully_outside_local_window"])

        # 512 secret swap keeps exact length 512 and touches only the 3 non-space secret tokens
        l1b = arms["c512_L1b_bright_willow_at_512"]
        self.assertEqual(l1b["size"], 512)
        self.assertEqual(len(l1b["token_diffs_vs_baseline"]), 3)
        self.assertEqual(l1b["lexical_audit"]["pair_occurrences"], 1)

        # L1c eliminates ALL residual 'quiet' and 'trail' overlaps AND eliminates ' .' dot padding
        l1c = arms["c512_L1c_zero_word_overlap_no_dots"]
        self.assertEqual(l1c["lexical_audit"]["adj_occurrences"], 1)
        self.assertEqual(l1c["lexical_audit"]["noun_occurrences"], 1)
        self.assertEqual(l1c["lexical_audit"]["dot_padding_present"], 0)

        # D1a is outside local window (depth 10), D1b is INSIDE local window (depth 85)
        self.assertTrue(arms["c512_D1a_depth10_primacy"]["regime"]["target_fully_outside_local_window"])
        self.assertTrue(arms["c512_D1b_depth85_in_window"]["regime"]["target_in_local_window"])

        # P1 keeps exact size 512 and flips target_start parity from even (252) to odd (253)
        p1 = arms["c512_P1_ratio2_parity_odd"]
        self.assertEqual(p1["size"], 512)
        self.assertEqual(p1["regime"]["target_span"][0], 253)
        self.assertEqual(p1["regime"]["target_start_mod2"], 1)

    def test_progressive_128_to_32768_all_boundaries_and_formats(self) -> None:
        # Test every milestone length from 128 to 32768!
        for size in PROGRESSIVE_LENGTHS:
            case = generate_progressive_case(size, 50, "explicit_three_part", snapshot=self.snap)
            self.assertEqual(len(case.ids), size, f"size={size}")
            self.assertEqual(case.ids[0], 0)
            self.assertNotIn(IMAGE_ID, case.ids)
            self.assertEqual(case.collision_audit["secret_occurrences"], 1, f"size={size}")
            self.assertEqual(case.collision_audit["pair_occurrences"], 1, f"size={size}")
            self.assertEqual(case.collision_audit["number_occurrences"], 1, f"size={size}")
            self.assertEqual(case.collision_audit["dot_padding_present"], 0, f"size={size}")
            self.assertTrue(case.score_text(case.expected_answer).passed)

            # Verify exact architectural regime transitions
            reg = case.regime
            self.assertEqual(reg["ratio1_topk_eviction_active"], size > 512, f"size={size}")
            self.assertEqual(reg["ratio2_topk_eviction_active"], (size // 2) > 512, f"size={size}")
            self.assertEqual(reg["layer20_block_pruning_active"], size > 16384, f"size={size}")
            if size <= 128:
                self.assertEqual(reg["prefill_regime"], "standard_prefill_le128")
                self.assertTrue(reg["target_in_local_window"])
            elif size <= 1024:
                self.assertEqual(reg["prefill_regime"], "wide_prefill_129_1024")
            else:
                self.assertEqual(reg["prefill_regime"], "sequential_only_gt1024_in_9827709")
            if size == 32768:
                self.assertEqual(reg["max_allowed_generate_in_9827709"], 1)
                self.assertEqual(case.max_tokens, 1)

        # Test all 4 response formats & 3 depths at length 512
        for fmt in RESPONSE_FORMATS:
            for depth in (10, 50, 90):
                case = generate_progressive_case(512, depth, fmt, snapshot=self.snap)
                self.assertEqual(len(case.ids), 512)
                self.assertTrue(case.score_text(case.expected_answer).passed)
                # Partial numeric-only response must FAIL all 4 formats!
                if fmt != "verbatim_token":
                    num_only = case.secret.split()[-1]
                    self.assertFalse(case.score_text(num_only).passed, f"{fmt}/{depth}")
                if depth in (10, 50):
                    self.assertTrue(case.regime["target_fully_outside_local_window"])
                else:
                    self.assertTrue(case.regime["target_in_local_window"])

    def test_compact_kv_analytical_monotonicity(self) -> None:
        prev = 0
        for sz in PROGRESSIVE_LENGTHS:
            val = compact_kv_analytical_upper_bound(sz)
            self.assertGreaterEqual(val, prev)
            self.assertLess(val, 1024 * 1024 * 1024)  # well under 1 GiB ceiling even at 32768
            prev = val


class TestLeakageSafetyAndTemplateAudit(unittest.TestCase):
    def test_full_audit_passes(self) -> None:
        res = run_full_audit()
        self.assertTrue(res["no_exec_scoring_audit"]["passed"], res["no_exec_scoring_audit"])
        self.assertTrue(res["no_symlinks_audit"]["passed"], res["no_symlinks_audit"])
        self.assertTrue(res["no_leakage_audit"]["passed"], res["no_leakage_audit"])
        self.assertTrue(res["tokenizer_template_audit"]["passed"], res["tokenizer_template_audit"])
        self.assertTrue(res["all_passed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
