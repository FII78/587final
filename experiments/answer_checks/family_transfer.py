import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from data.fetch import fetch
from . import run as study
from .confirm import inspect, measure
from .check_online import check

REPO = "reasoning-degeneration-dev/t1-full-l3p1-8b-it-4arg-s1-base"
REV = "713c47ec30f9d68057553779602b4b1ceb244f4f"
SHA = "613cdf58d03a7ee8307ce18142f50080cc6ec53ef99967e7294a3e8d04976e6c"


def main():
    filename = "llama_countdown.parquet"
    fetch(
        filename,
        f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/data/train-00000-of-00001.parquet",
        SHA,
    )
    archived = pq.read_table(
        study.DATA / filename, columns=["metadata", "response"]
    ).to_pylist()
    prior = {r["key"] for r in study.read(study.DATA / "events.json")}
    for fname in ["items.json", "confirmation-items.json"]:
        prior.update(r["key"] for r in study.read(study.HERE / fname))
    for group in study.read(study.RESULTS / "transfer.json")["models"].values():
        prior.update(r["key"] for r in group["observations"])
    clocks = study.read(study.HERE / "confirmation-fit.json")["clocks"]
    hybrid = study.read(study.HERE / "selection.json")["policies"]["target_cue"]
    study.init_tokenizer()
    seen, overlaps, records = set(), set(), []
    for row in archived:
        problem = json.loads(row["metadata"])
        key = study.key_for(problem["numbers"], problem["target"])
        if key in seen or len(row["response"]) != 4:
            raise ValueError("Expected unique puzzles with four samples per puzzle")
        seen.add(key)
        if key in prior:
            overlaps.add(key)
            continue
        for j, completion in enumerate(row["response"]):
            body, tag, _ = completion.partition("<answer>")
            job = ("llama3_1_8b", key, body, None)
            item = inspect(job)
            policies = measure(item, clocks["qwen3_32b"], hybrid)
            qwq = next(
                r
                for r in measure(item, clocks["qwq"], hybrid)
                if r["method"] == "target_clock"
            )
            qwq["method"] = "qwq_clock"
            _, _, end, calls = check(job)
            guarded = next(r for r in policies if r["method"] == "guarded")
            if (end, calls) != (guarded["end"], guarded["calls"]):
                raise ValueError("Streaming and replay differ")
            for result in [*policies, qwq]:
                records.append(
                    dict(
                        **result,
                        sample=j,
                        has_answer_tag=bool(tag),
                        candidate_available=bool(item["candidates"]),
                    )
                )
    df = pd.DataFrame(records)
    df.to_csv(study.HERE / "llama-transfer.csv", index=False)
    lengths = df[df.method == "guarded"].groupby("key").length.sum().sort_index()
    weights = np.random.default_rng(716).multinomial(
        len(lengths), np.full(len(lengths), 1 / len(lengths)), size=5000
    )
    denom = weights @ lengths.to_numpy()
    gains = df.pivot_table(
        index="key", columns="method", values="saved", aggfunc="sum"
    ).reindex(lengths.index)
    metrics = {}
    for m, g in df.groupby("method"):
        delta = gains.guarded - gains[m]
        ci = np.quantile(100 * (weights @ delta.to_numpy()) / denom, [0.025, 0.975])
        metrics[m] = dict(
            saved_pct=100 * g.saved.sum() / lengths.sum(),
            early=int((g.end < g.length).sum()),
            calls=int(g.calls.sum()),
            gap_points=100 * delta.sum() / lengths.sum(),
            gap_ci=ci.tolist(),
        )
    g = df[df.method == "guarded"]
    summary = dict(
        repo=REPO,
        revision=REV,
        sha256=SHA,
        prior_overlap=sorted(overlaps),
        puzzles=len(lengths),
        traces=len(g),
        with_candidates=int(g.candidate_available.sum()),
        with_answer_tag=int(g.has_answer_tag.sum()),
        total_tokens=int(g.length.sum()),
        metrics=metrics,
    )
    study.save(study.HERE / "llama-transfer-summary.json", summary)


if __name__ == "__main__":
    main()
