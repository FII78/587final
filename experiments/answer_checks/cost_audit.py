import itertools
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from data.fetch import digest
from eval.transfer import NORMALIZE, RELEASES, exact
from . import run as study

PRICES = (0, 8, 16, 64, 128)


def clock_outcome(length, first, times):
    end = length.copy()
    calls = np.zeros_like(length)
    for t in times:
        active = t < end
        calls += active
        end[active & (first <= t)] = t
    return end, calls


def price_audit(outcomes):
    items = pd.DataFrame(study.read(study.HERE / "confirmation-items.json"))
    train = pd.DataFrame(study.read(study.HERE / "items.json"))
    fits = study.read(study.HERE / "confirmation-fit.json")["clocks"]
    augmented = {}
    for model in fits:
        data = train[train.model == model]
        test = items[items.model == model].set_index("key").sort_index()
        schedules = [s for k in range(4) for s in itertools.combinations(study.GRID, k)]
        totals = np.array(
            [
                [
                    v.sum()
                    for v in clock_outcome(
                        data.length.to_numpy(), data["first"].to_numpy(), s
                    )
                ]
                for s in schedules
            ]
        )
        for c in PRICES:
            times = schedules[np.argmin(totals[:, 0] + c * totals[:, 1])]
            if c == study.PRICE and list(times) != fits[model]:
                raise ValueError("Original clock fit differs")
            end, calls = clock_outcome(
                test.length.to_numpy(), test["first"].to_numpy(), times
            )
            augmented[model, c] = (times, pd.Series(end + c * calls, index=test.index))
    length = (
        outcomes.drop_duplicates(["key", "model"])
        .groupby("key")
        .length.sum()
        .sort_index()
    )
    weights = np.random.default_rng(716).multinomial(
        len(length), np.full(len(length), 1 / len(length)), size=5000
    )
    boot_length = weights @ length.to_numpy()

    def costs(method, c):
        m = outcomes[outcomes.method == method]
        return (m.end + c * m.calls).groupby(m.key).sum().reindex(length.index)

    out = []
    for c in PRICES:
        g, i = costs("guarded", c), costs("candidate_only", c)
        refit = sum(augmented[m, c][1] for m in fits).reindex(length.index)
        frozen = costs("target_clock", c)
        if c == 16 and not refit.equals(frozen):
            raise ValueError("Original test clock differs")
        diff = (i - g).to_numpy()
        low, high = np.quantile(100 * (weights @ diff) / boot_length, [0.025, 0.975])
        results = {
            k: 100 * (1 - v.sum() / length.sum())
            for k, v in [
                ("guarded", g),
                ("immediate", i),
                ("clock_at_16", frozen),
                ("refit_clock", refit),
            ]
        }
        out.append(
            dict(
                price=c,
                **results,
                gain_points=100 * diff.sum() / length.sum(),
                low=low,
                high=high,
                clocks={m: augmented[m, c][0] for m in fits},
            )
        )
    totals = outcomes.groupby("method")[["end", "calls"]].sum()
    delay, call_delta = totals.loc["guarded"] - totals.loc["candidate_only"]
    ret = (
        outcomes.assign(hit=(outcomes.end < outcomes.length).astype(int))
        .pivot_table(index="key", columns="method", values="hit", aggfunc="sum")
        .reindex(length.index)
    )
    return_diff = ret.guarded - ret.candidate_only
    early_ci = np.quantile(
        100
        * (weights @ return_diff.to_numpy())
        / len(outcomes[outcomes.method == "guarded"]),
        [0.025, 0.975],
    )
    summary = dict(
        early_difference_ci=early_ci.tolist(),
        extra_tokens=int(delay),
        calls_avoided=int(-call_delta),
        crossover=float(delay / -call_delta),
        prices=out,
    )
    return summary


def final_grade(model, suffix, nums, target):
    if model == "qwen3_32b":
        fields = re.findall(r"<answer>(.*?)</answer>", suffix, flags=re.S)
    else:
        fields = [
            m[1]
            for m in re.findall(
                r"""["']formula["']\s*:\s*(["'])(.*?)\1""", suffix, flags=re.S
            )
        ]
    if not fields:
        return "unparsed", ""
    value = fields[-1].strip().translate(NORMALIZE)
    parts = [v.strip() for v in value.split("=")]
    if len(parts) == 2 and parts[0] == str(target):
        parts.reverse()
    if any(not re.fullmatch(r"[0-9() \t*/+\-]+", part) for part in parts):
        return "unparsed", value
    if len(parts) > 2 or (len(parts) == 2 and parts[1] != str(target)):
        return "rejected", value
    return ("accepted" if exact(parts[0], nums, target) else "rejected"), value


def answer_audit(outcomes):
    items = pd.DataFrame(study.read(study.HERE / "confirmation-items.json"))
    policies = outcomes.assign(early=outcomes.end < outcomes.length).pivot(
        index=["model", "key"], columns="method", values="early"
    )
    rows = []
    for model, (_, _, expected_hash, start, end) in RELEASES.items():
        path = study.DATA / (model + ".parquet")
        if digest(path) != expected_hash:
            raise ValueError("Release checksum mismatch")
        keys = set(items.loc[items.model == model, "key"])
        for row in pq.read_table(
            path, columns=["numbers", "target", "text"]
        ).to_pylist():
            key = study.key_for(row["numbers"], row["target"])
            if key not in keys:
                continue
            keys.remove(key)
            assistant = row["text"].split("<|im_start|>assistant\n", 1)[1]
            if not assistant.startswith(start) or end not in assistant:
                raise ValueError("Unexpected transcript boundary")
            suffix = assistant.partition(end)[2]
            grade, expr = final_grade(
                model, suffix, sorted(row["numbers"]), row["target"]
            )
            rows.append(
                dict(
                    key=key,
                    model=model,
                    grade=grade,
                    formula=expr,
                    second_block=model == "qwen3_32b"
                    and start in suffix
                    and end in suffix,
                )
            )
        if keys:
            raise ValueError("Unmatched confirmation keys")
    scores = (
        pd.DataFrame(rows)
        .set_index(["model", "key"])
        .join(policies, validate="one_to_one")
    )
    if len(scores) != 4096 or scores.isna().any().any():
        raise ValueError("Incomplete answer audit")
    scores.to_csv(study.HERE / "final-answer-audit.csv")
    result = {}
    for name, data in [*scores.groupby(level="model"), ("pooled", scores)]:
        accepted = data.grade == "accepted"
        result[name] = dict(
            n=len(data),
            grades=data.grade.value_counts().to_dict(),
            second_blocks=int(data.second_block.sum()),
            policies={
                m: dict(
                    early=int(data[m].sum()),
                    early_rejected=int((data[m] & (data.grade == "rejected")).sum()),
                    early_unparsed=int((data[m] & (data.grade == "unparsed")).sum()),
                    accepted_or_verified=int((accepted | data[m]).sum()),
                )
                for m in ("guarded", "candidate_only", "target_clock", "oracle")
            },
        )
    single = scores.xs("qwen3_32b").index[~scores.xs("qwen3_32b").second_block]
    subset = outcomes[outcomes.key.isin(single)].groupby("method")
    result["single_block_pairs"] = {
        "puzzles": len(single),
        "net_pct_at_16": {m: 100 * g.saved.sum() / g.length.sum() for m, g in subset},
    }
    return result


def main():
    data = pd.read_parquet(study.HERE / "confirmation-outcomes.parquet")
    prices = price_audit(data)
    study.save(study.HERE / "price-audit.json", prices)
    study.save(study.HERE / "final-answer-summary.json", answer_audit(data))
    header = [
        r"\begin{tabular}{rrrrr}\toprule",
        r"$c$ & Clock & Immediate & Filtered & Difference [95\% CI] \\ \midrule",
    ]
    rows = [
        f"{v['price']} & {v['refit_clock']:.2f} & {v['immediate']:.2f} & {v['guarded']:.2f} & "
        f"${v['gain_points']:+.2f}\\;[{v['low']:+.3f}, {v['high']:+.3f}]$ " + r"\\"
        for v in prices["prices"]
    ]
    (study.HERE.parents[1] / "paper/tables/verifier-prices.tex").write_text(
        "\n".join(header + rows + [r"\bottomrule\end{tabular}"]) + "\n"
    )


if __name__ == "__main__":
    main()
