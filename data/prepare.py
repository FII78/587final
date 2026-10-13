import ast
import bisect
import hashlib
import json
import re
from collections import Counter

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from stopping.paths import DATA

RUN = re.compile(r"[0-9()+*\- \t]+")
EQUALITY = re.compile(r"[ \t]*=[ \t]*([0-9]+)(?![0-9.])")
MATH_TRANS = str.maketrans({"×": "*", "−": "-", "–": "-"})
LIMIT = 32768


def check(source, numbers):

    expr = source.strip()
    if not expr or len(expr) > 160 or not any(c in expr for c in "+*-"):
        return None
    if not re.fullmatch(r"[0-9()+*\- \t]+", expr):
        return None
    leaves = Counter()

    def value(node):
        if (
            isinstance(node, ast.Constant)
            and type(node.value) is int
            and node.value >= 0
        ):
            leaves[node.value] += 1
            if leaves[node.value] > numbers[node.value]:
                raise ValueError
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in (
            ast.Add,
            ast.Sub,
            ast.Mult,
        ):
            a, b = value(node.left), value(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            return a - b if isinstance(node.op, ast.Sub) else a * b
        raise ValueError

    try:
        return value(ast.parse(expr, mode="eval").body)
    except (ValueError, SyntaxError, RecursionError):
        return None


def events(text, numbers, target):
    text = text.translate(MATH_TRANS)
    seen, explicit_seen = set(), set()
    for m in RUN.finditer(text):
        if m.end() == len(text):
            continue
        expr = m.group().strip()
        val = check(expr, numbers)
        if val is None:
            continue
        norm = "".join(expr.split())

        if norm not in seen:
            seen.add(norm)
            yield "all", m.end() + 1, val == target, expr
        eq = EQUALITY.match(text, m.end())

        if (
            eq
            and eq.end() < len(text)
            and int(eq[1]) == target
            and norm not in explicit_seen
        ):
            explicit_seen.add(norm)
            yield "rhs", eq.end() + 1, val == target, expr


def main():
    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    out, seen = [], set()
    for row in pq.read_table(DATA / "baseline.parquet").to_pylist():
        msgs = {m["role"]: m["content"] for m in row["messages"]}
        q, reply = msgs["user"], msgs["assistant"]
        nums = sorted(
            map(int, re.search(r"Numbers:\s*\[([0-9, ]+)\]", q)[1].split(","))
        )
        goal = int(re.search(r"Target:\s*(\d+)", q)[1])
        key = json.dumps([nums, goal], separators=(",", ":"))
        if key in seen:
            continue
        seen.add(key)
        original, marker, _ = reply.partition("</think>")
        if not original.startswith("<think>"):
            raise ValueError("Unknown reasoning format")

        enc = tok.encode(original, add_special_tokens=False)
        ends = [b for a, b in enc.offsets][:LIMIT]
        length = len(ends)
        streams = {"all": [], "rhs": []}
        witness = None
        for mode, end, ok, expr in events(original, Counter(nums), goal):
            t = bisect.bisect_left(ends, end) + 1
            if t < length:
                streams[mode].append([t, int(ok)])
                if mode == "all" and ok and witness is None:
                    witness = expr
        out.append(
            dict(
                key=key,
                numbers=nums,
                target=goal,
                length=length,
                has_close_tag=bool(marker),
                streams=streams,
                witness=witness,
            )
        )
    out.sort(key=lambda r: hashlib.sha256(("check-v1" + r["key"]).encode()).hexdigest())
    (DATA / "events.json").write_text(json.dumps(out, separators=(",", ":")))
    print(
        "unique", len(out), "closed", sum(r["has_close_tag"] for r in out), flush=True
    )


if __name__ == "__main__":
    main()
