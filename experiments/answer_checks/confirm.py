import argparse
import bisect
import hashlib
import json
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from eval.transfer import CHECKABLE, NORMALIZE, RELEASES, exact

from . import run as cfg


def terminal_steps(steps):
    return sorted(set(steps))


def guarded(cues, candidates):
    previous = 0
    checks = []
    for cue in cues:
        seen = bisect.bisect_right(candidates, cue)
        if seen > previous:
            checks.append(cue)
            previous = seen
            if len(checks) == 3:
                break
    return checks


def inspect(job):
    model, key, body, _ = job
    numbers, target = json.loads(key)
    offsets = [
        b
        for _, b in cfg.TOKENIZER.encode(body, add_special_tokens=False).offsets[
            : cfg.H
        ]
    ]
    length = len(offsets)

    def token(pos):
        return bisect.bisect_left(offsets, pos) + 1

    all_cues = terminal_steps(
        t
        for m in re.finditer(rf"=[ \t]*{target}(?=[^0-9])", body)
        if (t := token(m.end() + 1)) < length
    )
    equals = terminal_steps(
        t for m in re.finditer("=", body) if (t := token(m.end())) < length
    )
    candidates = []
    first = cfg.NEVER
    witness = None
    for m in CHECKABLE.finditer(body.translate(NORMALIZE)):
        if m.end() == len(body):
            break
        t = token(m.end() + 1)
        if t >= length:
            break
        expr = m.group().strip()
        if len(expr) > 160 or not any(c in expr for c in "+-*/"):
            continue
        if sorted(map(int, cfg.DIGITS.findall(expr))) != numbers:
            continue
        candidates.append(t)
        if t < first and exact(expr, numbers, target):
            first, witness = t, expr
    return dict(
        model=model,
        key=key,
        length=length,
        first=first,
        witness=witness,
        cues=all_cues,
        candidates=terminal_steps(candidates),
        equals=equals,
    )


def lock():
    train = cfg.read(cfg.HERE / "items.json")
    fits = {}
    for model in RELEASES:
        rows = [r for r in train if r["model"] == model]
        if len(rows) != 512:
            raise ValueError("Expected 512 previous development items per model")
        fits[model] = cfg.search(cfg.Workload(rows), "cues", [0])[2]
    out = dict(
        clocks=fits,
        protocol_sha256=hashlib.sha256(
            (cfg.HERE / "confirmation.md").read_bytes()
        ).hexdigest(),
        development_sha256=hashlib.sha256(
            (cfg.HERE / "items.json").read_bytes()
        ).hexdigest(),
    )
    cfg.save(cfg.HERE / "confirmation-fit.json", out)
    print(fits, flush=True)


def measure(r, clock, hybrid):
    candidates, cues = r["candidates"], r["cues"]
    checks = dict(
        target_clock=clock,
        first_three=cues[:3],
        guarded=guarded(cues, candidates),
        candidate_only=candidates[:3],
        blind_guarded=guarded(r["equals"], candidates),
        source_hybrid=terminal_steps(list(hybrid[2]) + cues[: hybrid[1]]),
        oracle=[r["first"]] if r["first"] < r["length"] else [],
    )
    rows = []
    for method, times in checks.items():
        end = r["length"]
        calls = 0
        for step in times:
            if step >= end:
                break
            calls += 1
            if r["first"] <= step:
                end = step
                break
        if calls > 3:
            raise ValueError("Check cap exceeded")
        rows.append(
            dict(
                key=r["key"],
                model=r["model"],
                method=method,
                length=r["length"],
                end=end,
                calls=calls,
                saved=r["length"] - end - cfg.PRICE * calls,
            )
        )
    by_name = {v["method"]: v for v in rows}
    for metric in ["end", "calls"]:
        if by_name["guarded"][metric] > by_name["first_three"][metric]:
            raise ValueError("Guard violated pathwise dominance")
    return rows


def contrasts(rows):
    v = rows.pivot(
        index="key", columns=["model", "method"], values="saved"
    ).sort_index()
    lens = (
        rows.drop_duplicates(["key", "model"])
        .pivot(index="key", columns="model", values="length")
        .reindex(v.index)
    )
    if lens.isna().any().any():
        raise ValueError("Unpaired puzzles")
    lengths = lens.sum(axis=1).to_numpy()
    rng = np.random.default_rng(716)
    weights = rng.multinomial(len(v), np.full(len(v), 1 / len(v)), size=5000)
    den = weights @ lengths
    out = []
    for focal in ["first_three", "guarded"]:
        for other in sorted(set(rows.method) - {focal}):
            d = v.xs(focal, level=1, axis=1) - v.xs(other, level=1, axis=1)
            delta = d.sum(axis=1).to_numpy()
            pct = 100 * delta.sum() / lengths.sum()
            draws = 100 * (weights @ delta) / den
            lo, hi = np.quantile(draws, [0.025, 0.975])
            adj_lo, adj_hi = np.quantile(draws, [0.0125, 0.9875])
            out.append(
                dict(
                    policy=focal,
                    control=other,
                    points=pct,
                    low=lo,
                    high=hi,
                    adjusted_low=adj_lo,
                    adjusted_high=adj_hi,
                    mean_tokens=d.mean().mean(),
                    both_positive=bool(d.mean().min() > 0),
                    meets_clock_criterion=bool(
                        pct >= 2 and adj_lo > 0 and d.mean().min() > 0
                    )
                    if other == "target_clock"
                    else None,
                )
            )
    return pd.DataFrame(out)


def test():
    spec = cfg.read(cfg.HERE / "confirmation-fit.json")
    for file, field in [
        ("confirmation.md", "protocol_sha256"),
        ("items.json", "development_sha256"),
    ]:
        if spec[field] != hashlib.sha256((cfg.HERE / file).read_bytes()).hexdigest():
            raise ValueError("Frozen inputs changed")
    jobs = cfg.target_jobs(
        cfg.read(cfg.DATA / "events.json"), start_index=512, size=2048
    )
    old = {r["key"] for r in cfg.read(cfg.HERE / "items.json")}
    if old.intersection(r[1] for r in jobs):
        raise ValueError("Development and test overlap")
    with ProcessPoolExecutor(6, initializer=cfg.init_tokenizer) as pool:
        items = list(pool.map(inspect, jobs, chunksize=8))
    cfg.save(cfg.HERE / "confirmation-items.json", items)
    hybrid = cfg.read(cfg.HERE / "selection.json")["policies"]["target_cue"]
    data = pd.DataFrame(
        v for r in items for v in measure(r, spec["clocks"][r["model"]], hybrid)
    )
    data.to_parquet(cfg.HERE / "confirmation-outcomes.parquet", index=False)
    summary = []
    for (model, method), g in data.groupby(["model", "method"]):
        summary.append(
            dict(
                model=model,
                method=method,
                n=len(g),
                net_pct=100 * g.saved.sum() / g.length.sum(),
                early=int((g.end < g.length).sum()),
                mean_calls=g.calls.mean(),
            )
        )
    pd.DataFrame(summary).to_csv(cfg.HERE / "confirmation-metrics.csv", index=False)
    results = contrasts(data)
    results.to_csv(cfg.HERE / "confirmation-contrasts.csv", index=False)
    print(
        results[
            results.control.isin(["target_clock", "first_three", "candidate_only"])
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["lock", "test"])
    if p.parse_args().phase == "lock":
        lock()
    else:
        test()
