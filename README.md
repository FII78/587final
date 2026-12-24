# early stopping for countdown reasoning traces

How soon can we stop reading a model's reasoning and still return a correct
arithmetic expression? 

This project replays saved Countdown solutions and
compares policies that can call a verifier up to three times.

For example, when the target is 24, the **filtered target cue** policy looks
for text like `= 24`. It calls the verifier only if a new candidate expression
has appeared. The verifier checks the arithmetic before returning an answer.

The experiments run offline on a CPU. You don't need a GPU, model weights, or an API key.

## Set up

Use Git and Python 3.12. These commands were tested on Linux with Bash.
Run all commands from the repository root after cloning.

```bash
git clone https://github.com/FII78/587final.git
cd 587final
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Quick check — rebuild the figure and table

```bash
python -m figures.answer_checks
```

This reads the saved results and writes `build/answer-checks.pdf` and
`build/answer-checks-table.tex`. The **Filtered target cue** row should show
**21.54%** net savings and **3,469** early returns. 

## Rerun the experiments from my saved traces

Run these commands in order. They rewrite `data/events.json` and reports in
[experiments/answer_checks/](experiments/answer_checks/), so start from a fresh
clone if you want to keep local changes.  

```bash
# Verify the baseline and tokenizer, then extract events from the traces.
python -m data.fetch
python -m data.prepare

# Fit policies on 800 source puzzles and evaluate them on the first split.
python -m experiments.answer_checks.run fit
python -m experiments.answer_checks.run test

# Fit fixed schedules on 512 matched puzzles, then test on 2,048 new puzzles.
python -m experiments.answer_checks.confirm lock
python -m experiments.answer_checks.confirm test

# Check streaming decisions against replay and regenerate the figure and table.
python -m experiments.answer_checks.check_online
python -m figures.answer_checks
```

### What to expect

- `data.prepare` prints `unique 1200 closed 1198`.
- `run test` reports `"passed": false`. This is the expected [first experiment result](experiments/answer_checks/contrasts.json).
  The gain of 0.41 percentage points fell short of the [two-point threshold](experiments/answer_checks/README.md).
  Continue with `confirm lock`.
- `confirm test` evaluates one Qwen3-32B trace and one QwQ trace per puzzle.
  See [per-model metrics](experiments/answer_checks/confirmation-metrics.csv)
  and [paired comparisons](experiments/answer_checks/confirmation-contrasts.csv).
  The filtered policy (`guarded`) gains 5.24 percentage points over the fitted schedule (`target_clock`).
- `check_online` prints `4096 request costs and decisions match`.
  [stream-check.json](experiments/answer_checks/stream-check.json) should show zero mismatches.

To compare your rerun with the saved results, run
`git diff --stat -- data/events.json experiments/answer_checks/` before the
optional analyses. 

An empty result means all tracked files in those paths match.

## other analyses

Run these from the same environment. The reports go to `experiments/answer_checks/`.

```bash
# Evaluate 200 Llama traces and write llama-transfer-summary.json.
python -m experiments.answer_checks.family_transfer

# Audit verifier costs and final answers. The script also writes a LaTeX table.
mkdir -p paper/tables
python -m experiments.answer_checks.cost_audit

# Linux only. CPU timings in verifier-overhead.json will vary by machine.
python -m experiments.answer_checks.overhead
```

## Troubleshooting