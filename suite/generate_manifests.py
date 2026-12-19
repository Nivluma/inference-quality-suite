"""Generate deterministic Phase 2 Neon manifests and cross-check C++ vs Python CompactKV bounds."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

NEON_DIR = Path(__file__).resolve().parent
if str(NEON_DIR) not in sys.path:
    sys.path.insert(0, str(NEON_DIR))

from benchmark_suite import export_manifest
from causal_512_and_context import (
    PROGRESSIVE_LENGTHS,
    RESPONSE_FORMATS,
    build_causal_512_matrix,
    compact_kv_analytical_upper_bound,
    generate_progressive_case,
)
from leakage_and_integrity_audit import LEGACY_ROOT, run_full_audit
from snapshot_loader import get_snapshot


def main() -> None:
    snap = get_snapshot()

    # 1. Held-out benchmark manifest
    bench = export_manifest(snap)
    (NEON_DIR / "benchmark_manifest.json").write_text(
        json.dumps(bench, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )

    # 2. Causal 512 failure localization matrix
    c512 = build_causal_512_matrix(LEGACY_ROOT / "logs", snapshot=snap)
    # Strip full 512-int arrays into summary view? Keep sha256_ids + diffs + regime + metadata;
    # keep ids too (512 ints is tiny, ~3 KB per arm, great for exact downstream reproducibility!)
    (NEON_DIR / "causal_512_manifest.json").write_text(
        json.dumps(c512, indent=2) + "\n", encoding="utf-8"
    )

    # 3. Progressive 128..32768 length/depth/format matrix summary (compact metadata + digests)
    prog_rows = []
    for sz in PROGRESSIVE_LENGTHS:
        case = generate_progressive_case(sz, 50, "explicit_three_part", snapshot=snap)
        prog_rows.append(
            {
                "case_id": case.case_id,
                "size": case.size,
                "depth": case.depth,
                "response_format": case.response_format,
                "secret": case.secret,
                "max_tokens": case.max_tokens,
                "sha256_text": case.sha256_text,
                "sha256_ids": case.sha256_ids,
                "regime": case.regime,
                "collision_audit": case.collision_audit,
            }
        )
    fmt_512_rows = []
    for fmt in RESPONSE_FORMATS:
        for depth in (10, 50, 90):
            c = generate_progressive_case(512, depth, fmt, snapshot=snap)
            fmt_512_rows.append(
                {
                    "case_id": c.case_id,
                    "size": c.size,
                    "depth": c.depth,
                    "response_format": c.response_format,
                    "secret": c.secret,
                    "expected_answer": c.expected_answer,
                    "sha256_ids": c.sha256_ids,
                    "target_in_local_window": c.regime["target_in_local_window"],
                    "collision_audit": c.collision_audit,
                }
            )
    prog_manifest = {
        "matrix_version": "phase2-neon-progressive-128-32768-v1",
        "lengths": list(PROGRESSIVE_LENGTHS),
        "formats": list(RESPONSE_FORMATS.keys()),
        "progressive_depth50": prog_rows,
        "length512_depth_x_format": fmt_512_rows,
    }
    (NEON_DIR / "progressive_128_32768_summary.json").write_text(
        json.dumps(prog_manifest, indent=2) + "\n", encoding="utf-8"
    )

    # 4. Full offline audit + C++ CompactKV parity cross-check (if C++ output file provided)
    audit = run_full_audit()
    cpp_log = NEON_DIR / "cpp_boundary_test.out"
    if cpp_log.is_file():
        mismatches = []
        checked = 0
        for m in re.finditer(r"COMPACT_EST seq=(\d+) upper_bound_bytes=(\d+)", cpp_log.read_text(encoding="utf-8")):
            seq = int(m.group(1))
            cpp_bytes = int(m.group(2))
            py_bytes = compact_kv_analytical_upper_bound(seq)
            checked += 1
            if cpp_bytes != py_bytes:
                mismatches.append({"seq": seq, "cpp": cpp_bytes, "python": py_bytes})
        audit["cpp_vs_python_compact_kv_estimate"] = {
            "passed": checked == len(PROGRESSIVE_LENGTHS) and not mismatches,
            "lengths_checked": checked,
            "mismatches": mismatches,
        }
        audit["all_passed"] = audit["all_passed"] and audit["cpp_vs_python_compact_kv_estimate"]["passed"]

    (NEON_DIR / "offline_audit_results.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "MANIFESTS GENERATED:",
        f"cases={bench['case_count']}",
        f"canaries={bench['canary_summary']['canary_count']}",
        f"canary_prompt_toks={bench['canary_summary']['total_prompt_tokens']}",
        f"canary_max_gen={bench['canary_summary']['total_max_decode_tokens']}",
        f"c512_arms={len(c512['arms'])}",
        f"prog_lengths={len(prog_rows)}",
        f"all_passed={audit['all_passed']}",
    )
    if not audit["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
