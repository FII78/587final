import numpy as np

GRID = [
    128, 256, 384, 512, 640, 768, 896, 1024,
    1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048,
    2304, 2560, 3072, 4096, 6144, 8192, 12288, 16384,
    24576,
]
H = 32768
MAX_CALLS = 3


def prepare(rows):
    lengths = np.array([row["length"] for row in rows])
    arrivals = np.array(
        [
            next((step for step, valid in row["streams"]["all"] if valid), H + 1)
            for row in rows
        ]
    )
    return lengths, arrivals


def observe_prefixes(lengths, arrivals, seed=187):
    rng = np.random.default_rng(seed)
    grid = np.asarray(GRID)
    index = np.full(len(lengths), -1)
    bits = np.zeros(len(lengths), dtype=bool)
    reached = np.searchsorted(grid, lengths)
    for row in np.flatnonzero(reached):
        index[row] = rng.choice(reached[row])
        bits[row] = arrivals[row] <= grid[index[row]]
    return index, bits, reached


def log_audits(lengths, arrivals, seed=187):
    index, bits, reached = observe_prefixes(lengths, arrivals, seed)
    rows = np.flatnonzero(index >= 0)
    pseudo = np.zeros((len(lengths), len(GRID)))
    pseudo[rows, index[rows]] = bits[rows] * reached[rows]
    return pseudo


def fit_edges(lengths, pseudo, cost):
    edges = {}
    for index, step in enumerate(GRID):
        for following in [point for point in GRID if point > step] + [H]:
            credit = np.maximum(0, np.minimum(following, lengths) - step) + cost * (
                lengths > following
            )
            edges[step, following] = float(
                np.mean(pseudo[:, index] * credit - cost * (lengths > step))
            )
    return edges


def optimize(edges):
    best = {(step, 1): edges[step, H] for step in GRID}
    successor = {}
    for count in range(2, MAX_CALLS + 1):
        for step in reversed(GRID):
            for following in GRID:
                if following <= step or (following, count - 1) not in best:
                    continue
                candidate = edges[step, following] + best[following, count - 1]
                if (step, count) not in best or candidate > best[step, count]:
                    best[step, count] = candidate
                    successor[step, count] = following
    step, count = max(best, key=best.get)
    if best[step, count] <= 0:
        return ()
    path = [step]
    while count > 1:
        step = successor[step, count]
        count -= 1
        path.append(step)
    return tuple(path)


def periodic(edges):
    allowed = [()]
    for spacing in GRID:
        for count in range(1, MAX_CALLS + 1):
            schedule = tuple(spacing * index for index in range(1, count + 1))
            if all(step in GRID for step in schedule):
                allowed.append(schedule)
    return max(
        allowed,
        key=lambda schedule: sum(
            edges[a, b] for a, b in zip(schedule, schedule[1:] + (H,))
        ),
    )


def execute(lengths, arrivals, schedule):
    end = lengths.copy()
    calls = np.zeros(len(lengths), dtype=int)
    hit = np.zeros(len(lengths), dtype=bool)
    for step in schedule:
        active = (lengths > step) & ~hit
        calls += active
        found = active & (arrivals <= step)
        end[found] = step
        hit |= found
    return end, calls, hit


def event_trigger(rows, kind):
    out = []
    for row in rows:
        end, calls, hit = row["length"], 0, False
        for step, valid in row["streams"][kind]:
            calls += 1
            if valid:
                end, hit = step, True
                break
        out.append((end, calls, hit))
    ends, checks, hits = zip(*out)
    return np.array(ends), np.array(checks), np.array(hits)


def interval(x):
    ix = np.random.default_rng(490).integers(0, len(x), size=(5000, len(x)))
    return np.quantile(x[ix].mean(1), [0.025, 0.975]).tolist()
