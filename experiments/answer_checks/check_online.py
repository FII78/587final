import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from . import run as cfg
from .online import AnswerChecks


def check(job):
    model, key, body, _ = job
    numbers, target = json.loads(key)
    rule = AnswerChecks(numbers, target)
    offsets = cfg.TOKENIZER.encode(body, add_special_tokens=False).offsets[: cfg.H]
    prev = 0
    end = len(offsets)
    for step, (_, right) in enumerate(offsets[:-1], 1):
        answer = rule.observe(body[prev:right])
        if answer is not None:
            end = step
            break
        if rule.calls == 3:
            break
        prev = right
    return model, key, end, rule.calls


def main():
    jobs = cfg.target_jobs(
        cfg.read(cfg.DATA / "events.json"), start_index=512, size=2048
    )
    data = pd.read_parquet(cfg.HERE / "confirmation-outcomes.parquet")
    expected = {
        (r.model, r.key): (r.end, r.calls)
        for r in data[data.method == "guarded"].itertuples()
    }
    with ProcessPoolExecutor(6, initializer=cfg.init_tokenizer) as pool:
        actual = {
            (m, k): (end, calls)
            for m, k, end, calls in pool.map(check, jobs, chunksize=8)
        }
    diffs = [k for k, v in expected.items() if actual.get(k) != v]
    if diffs or set(expected) != set(actual):
        raise ValueError((diffs[:3], [(expected[k], actual.get(k)) for k in diffs[:3]]))
    cfg.save(
        cfg.HERE / "stream-check.json",
        dict(
            requests=len(actual),
            returns=int(
                (
                    data[data.method == "guarded"].end
                    < data[data.method == "guarded"].length
                ).sum()
            ),
            calls=sum(c for _, c in actual.values()),
            mismatches=0,
        ),
    )
    print(len(actual), "request costs and decisions match")


if __name__ == "__main__":
    main()
