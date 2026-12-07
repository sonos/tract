#!/usr/bin/env python3
"""Report mid-term drift in the nightly bench-data as markdown.

Two lists: eval time (`evaltime`, LLM `ppN`/`tgN`) and secondary metrics
(`time_to_*`, `rsz_at_*`, `active_at_*`). Each series (metric on one board)
compares the median of its last `--new` nightlies with the median of nightlies
`--old A:B` days back; it regresses (or improves) when the change exceeds both
1 % and 2.5 robust sigmas of the old window. Each list is then read two ways:

- per model: how many boards regress vs improve, ranked by agreement, with the
  step nightlies found on the cross-board curve (median over boards of each
  nightly divided by its old median) and their commit ranges;
- per board: how many models regress vs improve, and the worst regressions that
  at most two boards share.

Check single-board items against the raw series before acting on them: some
boards have bimodal readings, and `active_at_*` is exact, so a constant step on
every model is fixed per-process overhead.

    python3 doc/bench/drift.py [--data <bench-data checkout or URL>] [--end YYYY-MM-DD]
                               [--old 30:21] [--new 5] [--git <tract checkout>]
"""

import argparse
import collections
import datetime
import json
import re
import statistics
import subprocess
import urllib.request

SECONDARY = ("time_to_before_optimize", "time_to_model_ready", "rsz_at_model_ready",
             "rsz_at_before_optimize", "active_at_model_ready", "active_at_before_optimize")


def load(data, path):
    src = f"{data}/{path}"
    if src.startswith("http"):
        with urllib.request.urlopen(src) as r:
            return json.load(r)
    with open(src) as f:
        return json.load(f)


def reading(metric):
    parts = metric.split(".")
    return parts[2] if len(parts) > 3 else ""


def family(metric):
    r = reading(metric)
    if r == "evaltime" or (metric.startswith("llm.") and re.fullmatch(r"(pp|tg)\d+", r)):
        return "eval"
    if r.startswith(("time_to_", "rsz_at_", "active_at_")):
        return "secondary"
    return None


def higher_is_better(metric):
    return metric.startswith("llm.") and re.fullmatch(r"(pp|tg)\d+", reading(metric)) is not None


def board_name(path):
    triple, device = path.split("/")
    name = device.replace("i9-11900kb_rtx-4060", "4060").replace("cortex-", "")
    return name + "-musl" if "musl" in triple and "riscv" not in triple else name


class Series:
    def __init__(self, board, metric, values, offset, args):
        self.board, self.metric = board, metric
        self.sign = -1 if higher_is_better(metric) else 1
        at = lambda lo, hi: [v for v in values[max(0, offset + lo):max(0, offset + hi)] if v]
        old = at(-args.old[0] + 1, -args.old[1] + 1)
        new = at(-args.new + 1, 1)
        self.valid = len(old) >= 5 and len(new) >= 3
        if not self.valid:
            return
        self.base = statistics.median(old)
        self.change = self.sign * (statistics.median(new) / self.base - 1)
        self.sigma = max(1.4826 * statistics.median(abs(v / self.base - 1) for v in old), 0.003)
        days = args.old[0]
        self.curve = [values[i] / self.base if 0 <= i < len(values) and values[i] else None
                      for i in range(offset - days + 1, offset + 1)]

    def verdict(self):
        if abs(self.change) > max(0.01, 2.5 * self.sigma):
            return 1 if self.change > 0 else -1
        return 0


def collect(args):
    index = load(args.data, "index.json")
    docs = {path: load(args.data, f"{path}.json") for path in index}
    end = args.end or max(datetime.date.fromisoformat(d["start_day"]) + datetime.timedelta(len(d["commits"]) - 1)
                          for d in docs.values())
    series, commits = [], collections.defaultdict(collections.Counter)
    for path, doc in docs.items():
        start = datetime.date.fromisoformat(doc["start_day"])
        offset = (end - start).days
        for i, c in enumerate(doc["commits"]):
            if c:
                commits[start + datetime.timedelta(i)][c] += 1
        for metric, values in doc["metrics"].items():
            if family(metric):
                s = Series(board_name(path), metric, values, offset, args)
                if s.valid:
                    series.append(s)
    return end, series, {day: c.most_common(1)[0][0] for day, c in commits.items()}


def pct(x):
    return f"{100 * x:+.1f}%"


def steps(curve, first):
    pts = [statistics.median(c) - 1 if len(c) >= 3 else None for c in curve]
    jumps = []
    for i in range(max(3, first), len(pts)):
        before = [p for p in pts[max(0, i - 3):i] if p is not None]
        after = [p for p in pts[i:i + 3] if p is not None]
        if len(before) >= 2 and len(after) >= 2:
            jumps.append((i, statistics.median(after) - statistics.median(before)))
    total = max(abs(pts[-1] or 0), 0.01)
    found = []
    for k, (i, jump) in enumerate(jumps):
        neighbours = [j for _, j in jumps[max(0, k - 2):k + 3]]
        if jump >= max(0.005, 0.25 * total) and jump == max(neighbours):
            found.append((i, jump))
    return pts, found


def per_model(series, days, first, end, step_nights, top):
    by_metric = collections.defaultdict(list)
    for s in series:
        by_metric[s.metric].append(s)
    rows = []
    for metric, ss in by_metric.items():
        reg = sorted((s for s in ss if s.verdict() > 0), key=lambda s: -s.change)
        imp = [s for s in ss if s.verdict() < 0]
        if len(reg) >= 2:
            rows.append((len(reg) - len(imp), statistics.median(s.change for s in ss), metric, ss, reg, imp))
    rows.sort(key=lambda r: (-r[0], -r[1]))
    print("| metric | boards regressed / with data | improved | median | step nightlies | worst boards |")
    print("|---|---|---|---|---|---|")
    for rank, (_, med, metric, ss, reg, imp) in enumerate(rows[:top]):
        curve = [[s.curve[i] for s in ss if s.curve[i] is not None] for i in range(days)]
        _, found = steps(curve, first)
        nights = []
        for i, jump in found:
            day = end - datetime.timedelta(days - 1 - i)
            step_nights[day].append(metric)
            nights.append(f"{day:%m-%d} {pct(jump)}")
        worst = ", ".join(f"{s.board} {pct(s.change)}" for s in reg[:4])
        print(f"| `{metric}` | {len(reg)}/{len(ss)} | {len(imp)} | {pct(med)} | {', '.join(nights)} | {worst} |")


def per_board(series):
    by_metric = collections.defaultdict(list)
    for s in series:
        by_metric[s.metric].append(s)
    agree = {m: sum(s.verdict() > 0 for s in ss) for m, ss in by_metric.items()}
    by_board = collections.defaultdict(list)
    for s in series:
        by_board[s.board].append(s)
    print("| board | models regressed | improved | worst regressions shared by at most 2 boards |")
    print("|---|---|---|---|")
    for board in sorted(by_board):
        ss = by_board[board]
        reg = [s for s in ss if s.verdict() > 0]
        imp = [s for s in ss if s.verdict() < 0]
        own = sorted((s for s in reg if agree[s.metric] <= 2), key=lambda s: -s.change)[:6]
        print(f"| {board} | {len(reg)} | {len(imp)} | " + "; ".join(f"`{s.metric}` {pct(s.change)}" for s in own) + " |")


def commit_ranges(step_nights, commits, git):
    print("| nightly | models stepping | range | commits |")
    print("|---|---|---|---|")
    for day in sorted(step_nights):
        prev, cur = commits.get(day - datetime.timedelta(1)), commits.get(day)
        rng = f"{prev[:9]}..{cur[:9]}" if prev and cur else "?"
        if prev and prev == cur:
            rng += " (same commit: host noise)"
        log = ""
        if git and prev and cur and prev != cur:
            out = subprocess.run(["git", "-C", git, "log", "--format=%h %s", f"{prev}..{cur}"],
                                 capture_output=True, text=True).stdout.splitlines()
            log = "<br>".join(line[:90].replace("|", "/") for line in out[:12])
            if len(out) > 12:
                log += f"<br>… {len(out) - 12} more"
        print(f"| {day:%m-%d} | {len(step_nights[day])} | {rng} | {log} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="https://raw.githubusercontent.com/sonos/tract/bench-data")
    ap.add_argument("--end", type=datetime.date.fromisoformat)
    ap.add_argument("--old", default="30:21", type=lambda s: tuple(int(x) for x in s.split(":")))
    ap.add_argument("--new", default=5, type=int)
    ap.add_argument("--top", default=40, type=int)
    ap.add_argument("--git", help="tract checkout holding the benched commits, to list each step's range")
    args = ap.parse_args()
    end, series, commits = collect(args)
    days = args.old[0]
    first = args.old[0] - args.old[1] + 1
    print(f"# Bench drift up to {end}\n")
    print(f"Last {args.new} nightlies vs nightlies -{args.old[0]}..-{args.old[1]}; "
          f"a series moves when the change exceeds 1 % and 2.5 robust sigmas. Positive = worse.\n")
    step_nights = collections.defaultdict(list)
    for fam, title in [("eval", "List 1 - eval time"), ("secondary", "List 2 - secondary metrics")]:
        fs = [s for s in series if family(s.metric) == fam]
        print(f"## {title}\n\n### Per model, across boards\n")
        if fam == "eval":
            per_model(fs, days, first, end, step_nights, args.top)
        else:
            for r in SECONDARY:
                print(f"\n#### {r}\n")
                per_model([s for s in fs if reading(s.metric) == r], days, first, end, step_nights, args.top // 2)
        print("\n### Per board, across models\n")
        per_board(fs)
        print()
    print("## Step nightlies\n")
    commit_ranges(step_nights, commits, args.git)


if __name__ == "__main__":
    main()
