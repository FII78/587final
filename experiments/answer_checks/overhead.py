import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

from . import run as study
from .online import AnswerChecks


class Batches(list):
    def __init__(self):
        super().__init__()
        self.sizes = []

    def clear(self):
        self.sizes.append(len(self))
        super().clear()


def replay(rule, pieces):
    for step, piece in enumerate(pieces, 1):
        if rule.observe(piece) is not None:
            return step
        if rule.calls == 3:
            break
    return len(pieces) + 1


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    study.init_tokenizer()
    data = pd.read_parquet(study.HERE / "confirmation-outcomes.parquet")
    expected = data[data.method == "guarded"].set_index(["model", "key"])
    keys = sorted(
        set(data.key),
        key=lambda k: hashlib.sha256(("overhead-v1" + k).encode()).digest(),
    )
    chosen = set(keys[:256])
    jobs = study.target_jobs(
        study.read(study.DATA / "events.json"), start_index=512, size=2048
    )
    rows, sizes = [], []
    for model, key, text, _ in jobs:
        if key not in chosen:
            continue
        numbers, target = json.loads(key)
        offsets = study.TOKENIZER.encode(text, add_special_tokens=False).offsets[
            : study.H
        ]
        ends = [0] + [end for _, end in offsets[:-1]]
        pieces = [text[left:right] for left, right in zip(ends, ends[1:])]
        rule = AnswerChecks(numbers, target)
        batches = Batches()
        rule.pending = batches
        end = replay(rule, pieces)
        ref = expected.loc[(model, key)]
        if (end, rule.calls) != (ref.end, ref.calls) or len(
            batches.sizes
        ) != rule.calls:
            raise ValueError("Online decisions differ from frozen replay")
        sizes.extend(batches.sizes)
        times = []
        for _ in range(3):
            start = time.thread_time_ns()
            replay(AnswerChecks(numbers, target), pieces)
            times.append((time.thread_time_ns() - start) / 1e6)
        rows.append(
            dict(
                model=model,
                key=key,
                thread_ms=float(np.median(times)),
                calls=rule.calls,
                batch_sizes=json.dumps(batches.sizes),
            )
        )
    df = pd.DataFrame(rows)
    if len(df) != 512:
        raise ValueError("Incomplete timing cohort")
    df.to_csv(study.HERE / "verifier-overhead.csv", index=False)
    summary = dict(
        requests=len(df),
        calls=len(sizes),
        median_ms=df.thread_ms.median(),
        p95_ms=df.thread_ms.quantile(0.95),
        median_batch=float(np.median(sizes)),
        p95_batch=float(np.quantile(sizes, 0.95)),
        max_batch=int(max(sizes)),
        cpu=next(
            line.split(":", 1)[1].strip()
            for line in open("/proc/cpuinfo")
            if line.startswith("model name")
        ),
        python=sys.version.split()[0],
        os=platform.system(),
    )
    study.save(study.HERE / "verifier-overhead.json", summary)


if __name__ == "__main__":
    main()
