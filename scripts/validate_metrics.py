"""Validate completed chat comparison reports against their frozen case specs."""

import argparse
import ast
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re


VOCAB = 129280
EOS = 1
IMAGE = 129264
HEADER = re.compile(
    r"case (\w+) prompt (\[[^\n]*?\]) gold (\[[^\n]*?\]) "
    r"live_first_hash_equal (True|False)"
)
GUARD_EXIT = re.compile(r"\bguard exit=(-?\d+)\b")


@dataclass(frozen=True)
class Result:
    case: str
    first_hash_equal: bool
    visible: int
    hits: tuple[int, int]
    argmax_matches: int
    nll: tuple[float, float]
    eos_hits: tuple[bool, bool]


def read_case(path):
    rule = json.loads(path.read_text())
    case, prompt, answer = (rule[key] for key in ("case", "prompt", "answer"))
    if case not in {"math", "copy", "json", "code"}:
        raise ValueError(f"{path}: unknown case")
    if type(prompt) is not list or type(answer) is not list or not prompt or not answer:
        raise ValueError(f"{path}: expected a nonempty prompt and answer")
    if len(prompt) + len(answer) > 32 or EOS in answer:
        raise ValueError(f"{path}: invalid prefix length or EOS in the answer")
    if any(type(t) is not int or not 0 <= t < VOCAB or t == IMAGE for t in prompt + answer):
        raise ValueError(f"{path}: invalid text token")
    if not re.fullmatch(r"[0-9a-f]{64}", rule["first"]):
        raise ValueError(f"{path}: invalid live first-row SHA-256")
    return case, prompt, answer


def validate(spec, report, *, require_first_hash=False):
    case, prompt, answer = read_case(spec)
    raw = report.read_text()
    if GUARD_EXIT.findall(raw) != ["0"]:
        raise ValueError(f"{report}: expected one successful guard exit")
    lines = raw.splitlines()
    headers = [HEADER.fullmatch(line) for line in lines if line.startswith("case ")]
    if len(headers) != 1 or headers[0] is None:
        raise ValueError(f"{report}: expected one comparison header")
    reported_case, reported_prompt, reported_answer, hash_flag = headers[0].groups()
    if (reported_case, ast.literal_eval(reported_prompt), ast.literal_eval(reported_answer)) != (
        case, prompt, answer
    ):
        raise ValueError(f"{report}: case, prompt, or answer does not match the spec")
    first_hash_equal = hash_flag == "True"
    if require_first_hash and not first_hash_equal:
        raise ValueError(f"{report}: live first-row hash differs")

    rows = [line.split() for line in lines if line.startswith("decision ")]
    if len(rows) != len(answer) + 1:
        raise ValueError(f"{report}: expected {len(answer) + 1} decision rows, got {len(rows)}")
    hits = [0, 0]
    nll = [0.0, 0.0]
    argmax_matches = 0
    for j, (row, gold) in enumerate(zip(rows, answer + [EOS])):
        if (len(row) != 12 or row[2] != "gold" or row[4] != "argmax"
                or row[7] != "nll" or row[10] != "kl"):
            raise ValueError(f"{report}: invalid decision row {j}")
        if (int(row[1]), int(row[3])) != (j, gold):
            raise ValueError(f"{report}: decision index or gold token differs at row {j}")
        tops = int(row[5]), int(row[6])
        if any(not 0 <= token < VOCAB for token in tops):
            raise ValueError(f"{report}: invalid argmax token at row {j}")
        losses = float(row[8]), float(row[9])
        kl = float(row[11])
        if any(not math.isfinite(loss) or loss < 0 for loss in losses):
            raise ValueError(f"{report}: invalid NLL at row {j}")
        if not math.isfinite(kl) or kl < -1e-10:
            raise ValueError(f"{report}: invalid KL at row {j}")
        if j < len(answer):
            argmax_matches += tops[0] == tops[1]
            for i, (token, loss) in enumerate(zip(tops, losses)):
                hits[i] += token == gold
                nll[i] += loss
    eos_hits = tops[0] == EOS, tops[1] == EOS
    return Result(case, first_hash_equal, len(answer), tuple(hits), argmax_matches, tuple(nll), eos_hits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+", metavar="SPEC REPORT")
    parser.add_argument("--require-first-hash", action="store_true")
    args = parser.parse_args()
    if len(args.paths) % 2:
        parser.error("provide a spec and completed report path for each case")
    results = [
        validate(spec, report, require_first_hash=args.require_first_hash)
        for spec, report in zip(args.paths[::2], args.paths[1::2])
    ]
    if len({r.case for r in results}) != len(results):
        parser.error("duplicate case")
    for result in results:
        print(result.case, "first_hash_equal", result.first_hash_equal, "visible_hits",
              *result.hits, "of", result.visible, "eos_hits", *result.eos_hits)
    count = sum(result.visible for result in results)
    print("visible_decisions", count,
          "argmax_matches", sum(result.argmax_matches for result in results),
          "answer_ppl_teacher_metal",
          *(math.exp(math.fsum(result.nll[i] for result in results) / count) for i in range(2)))


if __name__ == "__main__":
    main()
