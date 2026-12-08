"""Print the bench results in results/*.json as Markdown tables.

    python summarise_results.py [results folder]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ORDER = [
    "pyqtgraph", "pyqtgraph-pyramid", "pyqtgraph-pyramid-blocks", "pyqtgraph-regions",
    "vispy", "vispy-no-lod", "vispy-naive",
    "pyqtgraph-overlay", "pyqtgraph-pyramid-overlay", "pyqtgraph-pyramid-blocks-overlay", "vispy-overlay",
    "pyqtgraph-baseline", "vispy-baseline",
]
SEQUENCES = ["overview_pan", "zoom", "minutes_pan", "seconds_pan", "deep_pan"]
EDITS = ["add_interval", "remove_interval", "pan_200_intervals"]


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "results")
    results = {p.stem: json.loads(p.read_text()) for p in folder.glob("*.json")}
    names = [n for n in ORDER if n in results] + sorted(set(results) - set(ORDER))
    if not names:
        print("no results")
        return
    env = results[names[0]]["environment"]
    print(f"Python {env['python']}, {env['platform']}, GPU {env.get('gpu')}, "
          f"screen {env.get('refresh_hz')} Hz at scale {env.get('device_pixel_ratio')}, "
          f"plot {env.get('plot_width_px')} px wide\n")
    print("Frame time, median (95th percentile) in ms; a frame is a view change processed and painted, GPU included\n")
    print("| run | " + " | ".join(SEQUENCES + EDITS) + " |")
    print("|---" * (1 + len(SEQUENCES) + len(EDITS)) + "|")
    for n in names:
        r = results[n]
        cells = [f"{r['sequences'][s]['median_ms']:.1f} ({r['sequences'][s]['p95_ms']:.0f})" for s in SEQUENCES]
        cells += [f"{r['edits'][e]['median_ms']:.1f} ({r['edits'][e]['p95_ms']:.0f})" for e in EDITS]
        print(f"| {n} | " + " | ".join(cells) + " |")
    print("\nMemory in MiB (working set) and start-up\n")
    print("| run | data only | after first frame | added by the plot | most during bench | GPU memory added | first frame (s) |")
    print("|---|---|---|---|---|---|---|")
    for n in names:
        r = results[n]
        m = r["memory"]
        d, f = m["data_only"]["rss_mb"], m["first_frame"]["rss_mb"]
        gpu = r.get("gpu_mb_first_frame_delta")
        print(f"| {n} | {d:.0f} | {f:.0f} | {f - d:.0f} | {m.get('max_rss_during_bench_mb', 0):.0f} | "
              f"{'' if gpu is None else f'{gpu:.0f}'} | {r['first_frame_s']:.2f} |")


if __name__ == "__main__":
    main()
