"""Physical-snapshot loader for pinned DeepSeek-V4.1-Flash-1214 tokenizer/template.

Always loads from verified physical copies under phase2/neon/snapshots/official1214
(no symlinks, no writes to shared directories, SHA-256 checked on every load).
"""
from __future__ import annotations
import os

import hashlib
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tokenizers import Tokenizer

VOCAB_SIZE = 129280
BOS_ID = 0
EOS_ID = 1
PAD_ID = 2
SYSTEM_ID = 128799
USER_ID = 128803
ASSISTANT_ID = 128804
THINK_START_ID = 128821
THINK_END_ID = 128822
DSML_ID = 128825
IMAGE_ID = 129264

# Control/special token IDs that must never appear inside normal chat visible output
# (DSML_ID is allowed strictly inside tool-calling completions parsed by official parser).
FORBIDDEN_VISIBLE_CHAT_IDS = frozenset({
    BOS_ID,
    EOS_ID,
    PAD_ID,
    SYSTEM_ID,
    USER_ID,
    ASSISTANT_ID,
    128805,  # <|EOT|>
    THINK_START_ID,
    THINK_END_ID,
    DSML_ID,
    128826,
    128827,
    128828,
    IMAGE_ID,
})

# Official DeepSeek-V4.1-Flash-1214 revision 1589ebaad349c28fa53ee02584ff0b48c1728522
PINNED_OFFICIAL_SHA256 = {
    "encoding.py": "bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f",
    "tokenizer.json": "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
    "config.json": "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
    "tokenizer_config.json": "6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547",
}

NEON_DIR = Path(__file__).resolve().parent
SNAPSHOT_DIR = Path(os.environ.get("NIVLUMA_SNAPSHOT_1214", NEON_DIR / "snapshots" / "official1214"))

# Engine 9827709 limits (prompt.hpp, run.cpp, compact_kv.hpp, attention.hpp)
ENGINE_PREFILL_STANDARD_MAX = 128
ENGINE_PREFILL_WIDE_MAX = 1024
ENGINE_CLI_TOTAL_MAX = 32768
ENGINE_WINDOW_SLOTS = 128
ENGINE_INDEX_TOPK = 512
ENGINE_CANDIDATE_BLOCK_SIZE = 8
ENGINE_CANDIDATE_TOPK_BLOCKS = 2048  # 16,384 compressed ratio-1 keys


def verify_physical_file(path: Path, expected_sha256: str) -> str:
    if not path.exists():
        raise ValueError(
            f"Tokenizer snapshot file missing: {path}. Set NIVLUMA_SNAPSHOT_1214 "
            "to a directory containing the pinned official1214 files (see README)")
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular physical file (not symlink): {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual} != {expected_sha256}")
    return actual


@dataclass(frozen=True)
class EncodedPrompt:
    prompt_str: Any  # encoding._PromptStr (carries special-token spans)
    ids: Tuple[int, ...]
    thinking_mode: str
    sha256_ids: str
    prefill_regime: str
    max_allowed_generate: int


class OfficialSnapshot:
    """Verified offline interface to DeepSeek-V4.1-Flash-1214 encoding & tokenizer."""

    def __init__(self, snapshot_dir: Path = SNAPSHOT_DIR) -> None:
        self.snapshot_dir = snapshot_dir
        self.digests: Dict[str, str] = {}
        # The public checkout nests encoding.py; older physical snapshots are flat.
        encoding_dir = snapshot_dir / "encoding"
        if encoding_dir.is_symlink():
            raise ValueError(f"Expected physical encoding directory: {encoding_dir}")
        enc_path = (encoding_dir if encoding_dir.is_dir() else snapshot_dir) / "encoding.py"
        for fname, expected in PINNED_OFFICIAL_SHA256.items():
            path = enc_path if fname == "encoding.py" else snapshot_dir / fname
            self.digests[fname] = verify_physical_file(path, expected)

        spec = importlib.util.spec_from_file_location("_ds1214_official_encoding", str(enc_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to create module spec for {enc_path}")
        mod = importlib.util.module_from_spec(spec)
        # Do not write bytecode; caller should also run with -B.
        prev = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.dont_write_bytecode = prev
        self.encoding = mod
        self.backend_tokenizer = Tokenizer.from_file(str(snapshot_dir / "tokenizer.json"))
        self.tok = SimpleNamespace(backend_tokenizer=self.backend_tokenizer)
        self.config = json.loads((snapshot_dir / "config.json").read_text(encoding="utf-8"))
        self.tokenizer_config = json.loads(
            (snapshot_dir / "tokenizer_config.json").read_text(encoding="utf-8")
        )

    def encode_messages(
        self,
        messages: List[Dict[str, Any]],
        *,
        thinking_mode: str = "chat",
        reasoning_effort: Optional[Any] = None,
        max_tokens: int = 16,
    ) -> EncodedPrompt:
        if thinking_mode not in ("chat", "thinking"):
            raise ValueError(f"Unsupported thinking_mode: {thinking_mode}")
        prompt = self.encoding.encode_messages(
            messages,
            thinking_mode=thinking_mode,
            reasoning_effort=reasoning_effort,
        )
        ids = list(self.encoding.tokenize_prompt(prompt, self.tok))
        self.validate_prompt_ids(ids, max_tokens=max_tokens)
        n = len(ids)
        if n <= ENGINE_PREFILL_STANDARD_MAX:
            regime = "standard_prefill_le128"
        elif n <= ENGINE_PREFILL_WIDE_MAX:
            regime = "wide_prefill_129_1024"
        else:
            regime = "sequential_only_gt1024_in_9827709"
        digest = hashlib.sha256(",".join(map(str, ids)).encode("ascii")).hexdigest()
        return EncodedPrompt(
            prompt_str=prompt,
            ids=tuple(ids),
            thinking_mode=thinking_mode,
            sha256_ids=digest,
            prefill_regime=regime,
            max_allowed_generate=ENGINE_CLI_TOTAL_MAX - n + 1,
        )

    def encode_user_text(
        self,
        text: str,
        *,
        system: Optional[str] = None,
        thinking_mode: str = "chat",
        max_tokens: int = 16,
    ) -> EncodedPrompt:
        msgs: List[Dict[str, Any]] = []
        if system is not None:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": text})
        return self.encode_messages(msgs, thinking_mode=thinking_mode, max_tokens=max_tokens)

    def encode_raw_text(self, text: str) -> List[int]:
        return list(self.backend_tokenizer.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        return self.backend_tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def parse_completion(self, completion_with_eos: str, *, thinking_mode: str = "chat") -> Dict[str, Any]:
        return self.encoding.parse_message_from_completion_text(
            completion_with_eos, thinking_mode=thinking_mode
        )

    @staticmethod
    def validate_prompt_ids(ids: Sequence[int], *, max_tokens: int = 1) -> None:
        if not ids:
            raise ValueError("Empty prompt IDs")
        if ids[0] != BOS_ID:
            raise ValueError(f"Expected BOS token 0 at index 0, got {ids[0]}")
        for idx, tid in enumerate(ids):
            if type(tid) is not int or not (0 <= tid < VOCAB_SIZE) or tid == IMAGE_ID:
                raise ValueError(f"Invalid text token id {tid!r} at index {idx}")
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        if len(ids) + max_tokens - 1 > ENGINE_CLI_TOTAL_MAX:
            raise ValueError(
                f"Prompt length {len(ids)} + max_tokens {max_tokens} - 1 exceeds "
                f"9827709 CLI guard {ENGINE_CLI_TOTAL_MAX}"
            )


_CACHED_SNAPSHOT: Optional[OfficialSnapshot] = None


def get_snapshot() -> OfficialSnapshot:
    global _CACHED_SNAPSHOT
    if _CACHED_SNAPSHOT is None:
        _CACHED_SNAPSHOT = OfficialSnapshot()
    return _CACHED_SNAPSHOT
