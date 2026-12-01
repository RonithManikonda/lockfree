#!/usr/bin/env python3
"""Run the benchmarks and turn their JSON into markdown tables and PNG charts.

    scripts/plot_bench.py                       # run every bench, write docs/results/
    scripts/plot_bench.py bench_mpmc bench_reference
    scripts/plot_bench.py --from-json docs/results/raw   # re-plot, don't run anything
    scripts/plot_bench.py --repetitions 5       # median of 5 runs per point

Each bench binary writes docs/results/raw/<bench>.json (Google Benchmark's own
format, kept so numbers can be re-plotted or diffed later), and the script
writes docs/results/<bench>.md with one table and docs/results/<bench>.png
with one chart.

How a benchmark name becomes a table: Google Benchmark names runs like
`BM_Mpmc/real_time/threads:4`, `BM_MutexQueue/1024/real_time` or
`BM_SpscRingBuffer<1024>/real_time`. The part before the first `/` (minus a
numeric template argument) is the series, a row; the x value, a column, is
the thread count when a series was run at more than one, otherwise the
numeric arguments (template ones included). Runs that report
items_per_second go in a throughput table (millions per second); runs that
don't, like the ping-pong latency benches, go in a second table of real time
per iteration in ns. Each table gets its own chart, so one chart never mixes
two units.

Charts need matplotlib; without it the tables are still written.
Benches want a Release build: configure build-release/ with
`cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
-DLOCKFREE_BUILD_TESTS=OFF -DLOCKFREE_BUILD_TOOLS=OFF`.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BENCHES = [
    "bench_spsc",
    "bench_mpsc",
    "bench_mpmc",
    "bench_atomic_stack",
    "bench_reclamation",
    "bench_msq",
    "bench_locks",
    "bench_reference",
]

# Categorical hues in a fixed order, so a series keeps its color whatever
# else is on the chart. Past eight, series fold into small multiples rather
# than get made-up colors (no bench has that many yet).
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
           "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"


def run_bench(build: Path, bench: str, raw_dir: Path, min_time: str, repetitions: int) -> Path:
    exe = build / "bench" / bench
    if not exe.exists():
        sys.exit(f"{exe} not found; build it first (see --help)")
    out = raw_dir / f"{bench}.json"
    cmd = [str(exe), "--benchmark_format=console", "--benchmark_out_format=json",
           f"--benchmark_out={out}", f"--benchmark_min_time={min_time}"]
    if repetitions > 1:
        cmd += [f"--benchmark_repetitions={repetitions}",
                "--benchmark_report_aggregates_only=true"]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    scrub(out)
    return out


def scrub(path: Path) -> None:
    """Drops the machine name and the local build path from a raw JSON file.

    The files get committed; neither field is needed to read the numbers.
    """
    data = json.loads(path.read_text())
    ctx = data.get("context", {})
    ctx.pop("host_name", None)
    if "executable" in ctx:
        ctx["executable"] = Path(ctx["executable"]).name
    path.write_text(json.dumps(data, indent=2) + "\n")


def parse_name(name: str) -> tuple[str, list[str], int | None]:
    """'BM_X/1024/real_time/threads:4' -> ('BM_X', ['1024'], 4)."""
    parts = name.split("/")
    series, args, threads = parts[0], [], None
    m = re.fullmatch(r"(.*)<(\d+)>", series)
    if m:
        series = m.group(1)
        args.append(m.group(2))
    for p in parts[1:]:
        if p.startswith("threads:"):
            threads = int(p.split(":", 1)[1])
        elif re.fullmatch(r"-?\d+", p):
            args.append(p)
        # real_time, min_time:..., repeats:... and aggregate suffixes are
        # run settings, not data.
    return series, args, threads


def load_rows(path: Path) -> tuple[dict, list[dict]]:
    data = json.loads(path.read_text())
    rows = []
    for b in data.get("benchmarks", []):
        if b.get("run_type") == "aggregate" and b.get("aggregate_name") != "median":
            continue
        if b.get("error_occurred"):
            print(f"warning: {path.name}: {b['name']}: {b.get('error_message')}", file=sys.stderr)
            continue
        series, args, threads = parse_name(b.get("run_name", b["name"]))
        if threads is None:
            threads = b.get("threads", 1)
        rows.append({"series": series, "args": args, "threads": threads, "raw": b})
    return data.get("context", {}), rows


def tabulate(rows: list[dict], per_second: bool):
    """Returns (metric label, x label, ordered x values, {series: {x: value}})."""
    thread_counts: dict[str, set] = {}
    for r in rows:
        thread_counts.setdefault(r["series"], set()).add(r["threads"])
    by_threads = any(len(t) > 1 for t in thread_counts.values())

    table: "OrderedDict[str, dict]" = OrderedDict()
    xs: list = []
    for r in rows:
        x = r["threads"] if by_threads else ("/".join(r["args"]) or "-")
        if per_second:
            value = r["raw"]["items_per_second"] / 1e6
        else:
            # Times are reported in each benchmark's own unit.
            scale = {"ns": 1, "us": 1e3, "ms": 1e6, "s": 1e9}[r["raw"].get("time_unit", "ns")]
            value = r["raw"]["real_time"] * scale
        table.setdefault(r["series"], {})[x] = value
        if x not in xs:
            xs.append(x)
    if by_threads or all(str(x).isdigit() for x in xs):
        xs.sort(key=int)
    metric = "M items/s (higher is better)" if per_second else "ns per iteration (lower is better)"
    return metric, ("threads" if by_threads else "argument"), xs, table


def fmt(v: float) -> str:
    if v >= 100:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def write_markdown(bench: str, context: dict, tables, out: Path) -> None:
    """tables: [(metric, xlabel, xs, table, chart file name or None)]."""
    lines = [f"# {bench}", ""]
    lines.append(f"{context.get('num_cpus', '?')} CPUs, {context.get('date', '')}, "
                 f"benchmark library build: {context.get('library_build_type', '?')}. "
                 f"Raw data: [raw/{bench}.json](raw/{bench}.json).")
    lines.append("")
    for metric, xlabel, xs, table, chart in tables:
        lines += [f"**{metric}**", ""]
        header = "| " + " | ".join([f"series \\ {xlabel}"] + [str(x) for x in xs]) + " |"
        lines += [header, "|" + "---|" * (len(xs) + 1)]
        for series, values in table.items():
            cells = [fmt(values[x]) if x in values else "" for x in xs]
            lines.append("| " + " | ".join([f"`{series}`"] + cells) + " |")
        lines.append("")
        if chart:
            lines += [f"![{bench}: {metric}]({chart})", ""]
    out.write_text("\n".join(lines))


def write_chart(bench: str, metric: str, xlabel: str, xs, table, out: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not found: skipping charts", file=sys.stderr)
        return False
    if len(table) > len(PALETTE):
        print(f"{bench}: {len(table)} series, only {len(PALETTE)} colors; skipping chart",
              file=sys.stderr)
        return False

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    numeric_x = xlabel == "threads"

    if numeric_x:
        for color, (series, values) in zip(PALETTE, table.items()):
            pts = [(x, values[x]) for x in xs if x in values]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=2,
                    marker="o", markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.5,
                    label=series)
            # Direct labels at the line ends while there are few series.
            if len(table) <= 4 and pts:
                ax.annotate(series, pts[-1], xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=8, color=INK_SECONDARY)
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(x) for x in xs])
    else:
        width = 0.8 / max(len(table), 1)
        for i, (color, (series, values)) in enumerate(zip(PALETTE, table.items())):
            pos = [j + (i - (len(table) - 1) / 2) * width for j, x in enumerate(xs) if x in values]
            ax.bar(pos, [values[x] for x in xs if x in values], width=width * 0.9,
                   color=color, edgecolor=SURFACE, linewidth=1, label=series)
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels([str(x) for x in xs])

    # Rates here span 0.01 to 500 M/s; a linear axis would flatten everything
    # but the fastest series.
    values = [v for vals in table.values() for v in vals.values() if v > 0]
    if values and max(values) / min(values) > 50:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel, color=INK_SECONDARY)
    ax.set_ylabel(metric, color=INK_SECONDARY)
    ax.set_title(bench, color=INK, loc="left", fontsize=11)
    ax.grid(True, axis="y", which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    if len(table) > 1:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK_SECONDARY)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("benches", nargs="*", help=f"default: all of {', '.join(BENCHES)}")
    ap.add_argument("--build", type=Path, default=ROOT / "build-release")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "results")
    ap.add_argument("--min-time", default="0.5s")
    ap.add_argument("--repetitions", type=int, default=1)
    ap.add_argument("--from-json", type=Path, help="plot existing <bench>.json files from this folder")
    args = ap.parse_args()

    benches = args.benches or BENCHES
    raw_dir = args.out / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for bench in benches:
        if args.from_json:
            path = args.from_json / f"{bench}.json"
            if not path.exists():
                print(f"skipping {bench}: no {path}", file=sys.stderr)
                continue
        else:
            path = run_bench(args.build, bench, raw_dir, args.min_time, args.repetitions)
        context, rows = load_rows(path)
        if not rows:
            print(f"skipping {bench}: no successful runs", file=sys.stderr)
            continue
        tables = []
        for per_second, suffix in ((True, ""), (False, "-time")):
            group = [r for r in rows if ("items_per_second" in r["raw"]) == per_second]
            if not group:
                continue
            metric, xlabel, xs, table = tabulate(group, per_second)
            chart = f"{bench}{suffix}.png"
            if not write_chart(bench, metric, xlabel, xs, table, args.out / chart):
                chart = None
            tables.append((metric, xlabel, xs, table, chart))
        write_markdown(bench, context, tables, args.out / f"{bench}.md")
        print(f"wrote {args.out / bench}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
