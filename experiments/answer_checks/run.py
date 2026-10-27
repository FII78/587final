import argparse
import bisect
import hashlib
import itertools
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from data.prepare import events
from eval.transfer import CHECKABLE, NORMALIZE, RELEASES, exact
from stopping.paths import DATA, RESULTS
from stopping.policy import GRID, H

HERE = Path(__file__).resolve().parent
PRICE = 16
NEVER = H + 1
DIGITS = re.compile(r"\d+")
TOKENIZER = None


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def init_tokenizer():
    global TOKENIZER
    TOKENIZER = Tokenizer.from_file(str(DATA / "tokenizer.json"))


def key_for(numbers, target):
    return json.dumps([sorted(numbers), target], separators=(",", ":"))


def cue_steps(body, pattern, offsets, delimiter):
    found = []
    for m in re.finditer(pattern, body):
        pos = m.end() + int(delimiter)
        step = bisect.bisect_left(offsets, pos) + 1
        if step >= len(offsets):
            break
        if not found or found[-1] != step:
            found.append(step)
        if len(found) == 3:
            break
    return found


def parse(job):
    model, key, body, expected = job
    numbers, target = json.loads(key)
    enc = TOKENIZER.encode(body, add_special_tokens=False)
    offsets = [b for _, b in enc.offsets[:H]]
    length = len(offsets)
    cues = cue_steps(body, rf"=[ \t]*{target}(?=[^0-9])", offsets, True)
    blind = cue_steps(body, "=", offsets, False)
    first = NEVER
    expression = None
    if model == "source":
        from collections import Counter

        for kind, end, valid, expr in events(body, Counter(numbers), target):
            if kind == "all" and valid:
                t = bisect.bisect_left(offsets, end) + 1
                if t < length:
                    first, expression = t, expr
                break
        if [length, first] != expected:
            raise ValueError(
                ("Source verifier disagrees", key, expected, length, first)
            )
    else:
        for m in CHECKABLE.finditer(body.translate(NORMALIZE)):
            if m.end() == len(body):
                continue
            expr = m.group().strip()
            if exact(expr, numbers, target):
                t = bisect.bisect_left(offsets, m.end() + 1) + 1
                if t < length:
                    first, expression = t, expr
                break
    return dict(
        model=model,
        key=key,
        length=length,
        first=first,
        cues=cues,
        blind=blind,
        witness=expression,
    )


def source_jobs(rows):
    requests = {}
    for row in pq.read_table(
        DATA / "baseline.parquet", columns=["messages"]
    ).to_pylist():
        msgs = {m["role"]: m["content"] for m in row["messages"]}
        q = msgs["user"]
        numbers = list(
            map(int, DIGITS.findall(re.search(r"Numbers:\s*\[([^\]]+)\]", q)[1]))
        )
        key = key_for(numbers, int(re.search(r"Target:\s*(\d+)", q)[1]))
        requests.setdefault(key, msgs["assistant"].partition("</think>")[0])
    return [
        (
            "source",
            r["key"],
            requests[r["key"]],
            [r["length"], next((s for s, good in r["streams"]["all"] if good), NEVER)],
        )
        for r in rows
    ]


def target_jobs(source, start_index=0, size=512):
    previous = read(RESULTS / "transfer.json")["models"]
    exclude = {r["key"] for r in source}
    for group in previous.values():
        exclude.update(r["key"] for r in group["observations"])
    tables = {}
    for model in RELEASES:
        rows = pq.read_table(
            DATA / (model + ".parquet"), columns=["numbers", "target", "text"]
        )
        table = {}
        for r in rows.to_pylist():
            key = key_for(r["numbers"], r["target"])
            if key not in exclude:
                table.setdefault(key, r["text"])
        tables[model] = table
    common = set.intersection(*(set(v) for v in tables.values()))
    keys = sorted(
        common,
        key=lambda k: hashlib.sha256(("eq-budget-2026-v1" + k).encode()).digest(),
    )[start_index : start_index + size]
    if (
        not keys
        or (start_index == 0 and len(keys) != size)
        or exclude.intersection(keys)
    ):
        raise ValueError("Unexpected matched puzzle IDs")
    jobs = []
    for model, table in tables.items():
        start, end = RELEASES[model][-2:]
        for k in keys:
            assistant = table[k].split("<|im_start|>assistant\n", 1)[1]
            if not assistant.startswith(start) or end not in assistant[len(start) :]:
                raise ValueError("Changed reasoning delimiters")
            body = assistant[len(start) :].partition(end)[0]
            jobs.append((model, k, body, None))
    return jobs


def measurements(jobs):
    with ProcessPoolExecutor(6, initializer=init_tokenizer) as pool:
        return list(pool.map(parse, jobs, chunksize=8))


class Workload:
    def __init__(self, rows):
        self.length = np.array([r["length"] for r in rows])
        self.first = np.array([r["first"] for r in rows])
        self.cues = {
            kind: np.array([(r[kind] + [NEVER] * 3)[:3] for r in rows], dtype=int)
            for kind in ["cues", "blind"]
        }

    def run(self, kind, quota, times):
        n = len(self.length)
        fixed = np.broadcast_to(times, (n, len(times)))
        checks = np.concatenate([self.cues[kind][:, :quota], fixed], axis=1).astype(int)
        checks.sort(axis=1)
        end = self.length.copy()
        calls = np.zeros(n, dtype=int)
        for j, t in enumerate(checks.T):
            active = (t < end) & ((checks[:, j - 1] != t) if j else True)
            calls += active
            hit = active & (self.first <= t)
            end[hit] = t[hit]
        return end, calls, self.length - end - PRICE * calls


def search(work, kind, quotas):
    best = None
    for q in quotas:
        for n in range(4 - q):
            for times in itertools.combinations(GRID, n):
                args = (kind, q, times)
                score = int(work.run(*args)[2].sum())
                if best is None or score > best[0]:
                    best = (score, args)
    return best[1]


def fit():
    rows = read(DATA / "events.json")
    train = measurements(source_jobs(rows[:800]))
    work = Workload(train)
    old = read(HERE.parent / "transfer/design.json")["schedules"]
    chosen = {k: ("cues", 0, s) for k, s in old.items()}
    chosen.update(
        fit_clock=search(work, "cues", [0]),
        target_cue=search(work, "cues", [1, 2, 3]),
        blind_cue=search(work, "blind", [1, 2, 3]),
        first_three=("cues", 3, []),
    )
    save(
        HERE / "selection.json",
        dict(
            policies=chosen,
            n=len(train),
            protocol_sha256=hashlib.sha256(
                (HERE / "README.md").read_bytes()
            ).hexdigest(),
            fit_keys_sha256=hashlib.sha256(
                "\n".join(r["key"] for r in train).encode()
            ).hexdigest(),
        ),
    )
    print(chosen, flush=True)


def paired(rows, methods):
    v = rows.pivot(
        index="key", columns=["model", "method"], values="saved"
    ).sort_index()
    lengths = (
        rows.drop_duplicates(["key", "model"])
        .pivot(index="key", columns="model", values="length")
        .reindex(v.index)
        .sum(axis=1)
        .to_numpy()
    )
    rng = np.random.default_rng(716)
    indices = rng.integers(0, len(v), (5000, len(v)))
    out = {}
    for other in methods:
        diffs = v.xs("target_cue", level=1, axis=1) - v.xs(other, level=1, axis=1)
        delta = diffs.sum(axis=1).to_numpy()
        sampled = delta[indices].sum(axis=1)
        out[other] = dict(
            net_gain_points=100 * float(delta.sum() / lengths.sum()),
            interval_points=(
                100
                * np.quantile(sampled / lengths[indices].sum(axis=1), [0.025, 0.975])
            ).tolist(),
            mean_gain_tokens=float(delta.mean() / diffs.shape[1]),
            interval_tokens=np.quantile(
                sampled / (diffs.shape[1] * len(v)), [0.025, 0.975]
            ).tolist(),
            mean_tokens_by_model=diffs.mean().to_dict(),
        )
    return out


def test():
    source = read(DATA / "events.json")
    freeze = read(HERE / "selection.json")
    if (
        freeze["protocol_sha256"]
        != hashlib.sha256((HERE / "README.md").read_bytes()).hexdigest()
    ):
        raise ValueError("Protocol changed after selection")
    if (
        freeze["fit_keys_sha256"]
        != hashlib.sha256(
            "\n".join(r["key"] for r in source[:800]).encode()
        ).hexdigest()
    ):
        raise ValueError("Training keys changed")
    methods = freeze["policies"]
    items = measurements(source_jobs(source[800:]) + target_jobs(source))
    save(HERE / "items.json", items)
    output = []
    for model in sorted({r["model"] for r in items}):
        group = [r for r in items if r["model"] == model]
        w = Workload(group)
        for name, args in methods.items():
            end, calls, saved = w.run(*args)
            if (calls > 3).any() or np.any((end < w.length) & (end < w.first)):
                raise ValueError("Invalid early return or exceeded call budget")
            output.append(
                pd.DataFrame(
                    dict(
                        model=model,
                        method=name,
                        key=[r["key"] for r in group],
                        length=w.length,
                        end=end,
                        calls=calls,
                        saved=saved,
                    )
                )
            )
    data = pd.concat(output, ignore_index=True)
    data.to_parquet(HERE / "outcomes.parquet", index=False)
    summaries = []
    for (model, method), g in data.groupby(["model", "method"]):
        summaries.append(
            dict(
                model=model,
                method=method,
                n=len(g),
                net_pct=100 * g.saved.sum() / g.length.sum(),
                returns=int((g.end < g.length).sum()),
                mean_calls=g.calls.mean(),
            )
        )
    pd.DataFrame(summaries).to_csv(HERE / "metrics.csv", index=False)
    result = {
        k: paired(v, methods)
        for k, v in [
            ("source", data[data.model == "source"]),
            ("external", data[data.model != "source"]),
        ]
    }
    primary = result["external"]["fit_clock"]
    result["passed"] = bool(
        primary["net_gain_points"] >= 2
        and primary["interval_points"][0] > 0
        and min(primary["mean_tokens_by_model"].values()) > 0
    )
    save(HERE / "contrasts.json", result)
    print(json.dumps(dict(primary=primary, passed=result["passed"]), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["fit", "test"])
    if parser.parse_args().phase == "fit":
        fit()
    else:
        test()
