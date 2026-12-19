# inference-quality-suite

Held-out inference-quality evaluation and offline-verification suite from
Nivluma Research: a 16-category static-rubric benchmark suite plus a hardened
run-log validator, leakage/integrity auditor and needle-retrieval tooling.

## Components

| Path | Component |
| --- | --- |
| `suite/benchmark_suite.py` | 768-line held-out quality suite — 16 categories, static rubrics, zero leakage vs legacy prompts. |
| `suite/rubrics.py` | Scoring rubrics + hardened run-log validator (`validate_run_log`) with node-count, RSS, swap, thermal and truncation guards. |
| `suite/causal_512_and_context.py` | Causal-512 and progressive-context (128→32768) case generators. |
| `suite/snapshot_loader.py` | Loads a pinned tokenizer snapshot (`NIVLUMA_SNAPSHOT_1214`). |
| `suite/leakage_and_integrity_audit.py` | Full leakage/safety/template audit over the archived corpus. |
| `suite/generate_manifests.py` | Manifest export with suite SHA-256. |
| `suite/test_engine_boundaries.cpp` | Offline C++ boundary checks vs deepseek1214@9827709 (needs a private warpgrid checkout for headers; see Limitations). |
| `scripts/needle.py` | Needle-in-haystack retrieval case generator + scorer. |
| `scripts/{chat_cases,check_chat_metrics,logit_metrics,score_chat,score_prefix,validate_metrics}.py` | Chat-case builders and metric validators. |
| `data/` | Sanitized archived run logs + score JSON + chat fixtures. |

## Requirements

- Python ≥ 3.10.
- `tokenizers` (HuggingFace, `< 1.0`) for `snapshot_loader`; `numpy` for
  `logit_metrics`/`score_prefix` (see `requirements.txt`).
- `NIVLUMA_SNAPSHOT_1214` — path to a tokenizer snapshot directory
  (the official DeepSeek-V4.1-1214 tokenizer files; **not vendored** —
  see Limitations). Required by `test_offline_verification.py`.
- `INFERENCE_QUALITY_DATA` — fixture root (default `./data`).
- `OFFICIAL1214` — official reference checkout, used by `chat_cases.py`.

## Running the tests

```bash
export NIVLUMA_SNAPSHOT_1214=/path/to/tokenizer-snapshot
python3 suite/test_offline_verification.py
```

Covers: rubric/token-hygiene checks, causal-512 + progressive-context
boundary/format cases, manifest determinism, archived-log validation
(5 needle logs + sustained logs, strictly read-only), damaged-log rejection,
and the full leakage/integrity audit.

## Script usage

```bash
# Scored chat metrics over the shipped chat-*/verify-compare-* fixtures
python3 scripts/check_chat_metrics.py code copy math json
python3 scripts/validate_metrics.py data/experiments/chat-math.json data/logs/verify-compare-math.log

# Held-out case builders and needle generator (need OFFICIAL1214 + NIVLUMA_SNAPSHOT_1214)
python3 scripts/chat_cases.py [case]
python3 scripts/needle.py 512 50

# Score an archived chat run log
python3 scripts/score_chat.py math data/logs/math-m6-r1.log
```

## Limitations

- The tokenizer snapshot is **not redistributed** (third-party artifact,
  SHA-pinned by `snapshot_loader`). Point `NIVLUMA_SNAPSHOT_1214` at a local
  copy of the official `deepseek-ai/DeepSeek-V4.1-Flash-1214` checkout at
  revision `1589ebaad349c28fa53ee02584ff0b48c1728522`. Keep `encoding/encoding.py`
  in its upstream location alongside the three root JSON files. A physical flat
  snapshot with the same pinned bytes remains supported.
- `suite/test_engine_boundaries.cpp` requires `prompt.hpp`/`attention.hpp`
  from a warpgrid deepseek1214 checkout at commit `98277090652b...` to
  compile. That commit is currently unpublished (private Nivluma research
  branch), so this check is not externally reproducible today; it is not
  part of the default Python test run.
- `scripts/logit_metrics.py` and `scripts/score_prefix.py` analyze raw fp32
  logits dumps (`teacher-*.f32`/`native-*.f32`, ~1.5 GB each); those dumps
  are not shipped. The tools work on user-supplied dumps.
- The suite scores archived/instrumented runs — it does not serve a model.

## License

Apache-2.0. Copyright 2026 Nivluma Research. See `LICENSE`.
