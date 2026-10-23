import ast
import bisect
import hashlib
import json
import operator
import re
from fractions import Fraction

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from data.fetch import fetch
from stopping.paths import DATA, RESULTS
from stopping.policy import H, execute, interval

RELEASES = {
    "qwen3_32b": (
        "countdown_qwen3-32b_full",
        "a09e2647ab9cb5152cf932a25967b075a4857e2d",
        "b2aa1d312d010986d15173de3e5b5df2b13d9e4cb89068095ffd65031dd48b5c",
        "<thinking>",
        "</thinking>",
    ),
    "qwq": (
        "countdown_qwq_full_v2",
        "23be01b4652c535a55dfd9d17570e32b8fdac9b1",
        "7083435a65dbd90328128eaf3b4125134adcfce1d231848a3da45dd1f469194b",
        "<|im_start|>thinking\n",
        "<|im_start|>answer",
    ),
}
CHECKABLE = re.compile(r"[0-9()+*/\- \t]+")
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
NORMALIZE = str.maketrans({"×": "*", "−": "-", "–": "-", "÷": "/"})


def exact(expr, nums, target):

    if len(expr) > 160 or sorted(map(int, re.findall(r"\d+", expr))) != nums:
        return False

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return Fraction(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](evaluate(node.left), evaluate(node.right))
        raise ValueError

    try:
        return evaluate(ast.parse(expr, mode="eval").body) == target
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
        return False


def trace(row, start, end, tokenizer):
    assistant = row["text"].split("<|im_start|>assistant\n", 1)[1]
    if not assistant.startswith(start):
        raise ValueError("Release assistant reasoning marker changed")
    body, closed, _ = assistant[len(start) :].partition(end)
    if not closed:
        raise ValueError("Missing reasoning boundary")
    tokens = tokenizer.encode(body, add_special_tokens=False)
    offsets = [b for _, b in tokens.offsets[:H]]
    length = len(offsets)
    nums = sorted(row["numbers"])
    first, witness = H + 1, None
    for m in CHECKABLE.finditer(body.translate(NORMALIZE)):
        if m.end() == len(body):
            continue
        s = m.group().strip()
        if exact(s, nums, row["target"]):
            t = bisect.bisect_left(offsets, m.end() + 1) + 1
            if t < length:
                first, witness = t, s
            break
    return length, first, witness


def main():
    from data.fetch import INPUTS

    fetch(*INPUTS[1])
    tokenizer = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    primary = json.loads((RESULTS / "primary.json").read_text())["costs"]["16"][
        "methods"
    ]
    schedules = {
        k: primary[k]["schedule"] for k in ["learned_sparse", "periodic_sparse"]
    }
    schedules["current_status"] = json.loads(
        (RESULTS / "survival_control.json").read_text()
    )[0]["current_status"]["schedule"]
    original = {r["key"] for r in json.loads((DATA / "events.json").read_text())}
    all_results = {}
    for model, (name, rev, sha, start, end) in RELEASES.items():
        filename = model + ".parquet"
        fetch(
            filename,
            f"https://huggingface.co/datasets/tianzhechu/{name}/resolve/{rev}/data/train-00000-of-00001.parquet",
            sha,
        )
        unique = {}
        table = pq.read_table(DATA / filename, columns=["numbers", "target", "text"])
        for batch in table.to_batches(max_chunksize=256):
            for row in batch.to_pylist():
                key = json.dumps(
                    [sorted(row["numbers"]), row["target"]], separators=(",", ":")
                )
                if key not in original and key not in unique:
                    unique[key] = row
        keys = sorted(
            unique,
            key=lambda k: hashlib.sha256(("transfer-dec18" + k).encode()).digest(),
        )[:512]
        obs = [trace(unique[k], start, end, tokenizer) for k in keys]
        length, arrival = np.array([o[:2] for o in obs]).T
        methods, cost = {}, {}
        for method, s in schedules.items():
            stop, calls, hit = execute(length, arrival, s)
            cost[method] = stop + 16 * calls
            methods[method] = dict(
                schedule=s,
                early=int(hit.sum()),
                calls=float(calls.mean()),
                net=float((length - cost[method]).sum() / length.sum()),
                saved=float((length - cost[method]).mean()),
            )
        diffs = {}
        for method in ["periodic_sparse", "current_status"]:
            diff = cost[method] - cost["learned_sparse"]
            diffs[method] = dict(mean=float(diff.mean()), ci=interval(diff))
        all_results[model] = dict(
            revision=rev,
            released_rows=table.num_rows,
            eligible_unique=len(unique),
            n=len(keys),
            observations=[
                dict(key=k, length=int(l), first=int(t), witness=x)
                for k, (l, t, x) in zip(keys, obs)
            ],
            methods=methods,
            direct_advantage=diffs,
        )
        print(model, methods, diffs, flush=True)
    a, b = all_results.values()
    overlap = len(
        {r["key"] for r in a["observations"]} & {r["key"] for r in b["observations"]}
    )
    out = dict(common_external_keys=overlap, models=all_results)
    dest = RESULTS / "transfer.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n")
    tmp.replace(dest)


if __name__ == "__main__":
    main()
