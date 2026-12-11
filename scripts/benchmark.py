"""Headless benchmark comparing Dijkstra and A* across N random weighted maps."""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

from tabulate import tabulate

# Ensure `src/` is importable when running `python scripts/benchmark.py` directly.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from pathfinding_lab.algorithms import a_star, dijkstra
from pathfinding_lab.grid import Grid


@dataclass(frozen=True)
class BenchmarkRow:
    """Measured comparison results for a single random map."""

    map_index: int
    seed: int
    rows: int
    cols: int
    found: bool
    dijkstra_cost: int | None
    astar_cost: int | None
    dijkstra_path_len: int
    astar_path_len: int
    dijkstra_nodes: int
    astar_nodes: int
    node_reduction_pct: float
    dijkstra_ms: float
    astar_ms: float


def run_benchmark(maps: int, rows: int, cols: int, seed: int) -> list[BenchmarkRow]:
    """Generate `maps` seeded grids and run both Dijkstra and A* on each."""
    results: list[BenchmarkRow] = []

    for idx in range(maps):
        map_seed = seed + idx
        grid = Grid.random_map(rows=rows, cols=cols, seed=map_seed)

        d_res = dijkstra(grid)
        a_res = a_star(grid)

        if d_res.found != a_res.found:
            raise AssertionError(
                f"Map {idx} (seed {map_seed}) solvability mismatch: "
                f"Dijkstra found={d_res.found}, A* found={a_res.found}"
            )
        if d_res.found and d_res.cost != a_res.cost:
            raise AssertionError(
                f"Map {idx} (seed {map_seed}) optimal cost mismatch: "
                f"Dijkstra={d_res.cost}, A*={a_res.cost}"
            )

        reduction_pct = (
            ((d_res.nodes_expanded - a_res.nodes_expanded) / d_res.nodes_expanded) * 100.0
            if d_res.nodes_expanded > 0
            else 0.0
        )

        results.append(
            BenchmarkRow(
                map_index=idx + 1,
                seed=map_seed,
                rows=rows,
                cols=cols,
                found=d_res.found,
                dijkstra_cost=d_res.cost,
                astar_cost=a_res.cost,
                dijkstra_path_len=d_res.path_length,
                astar_path_len=a_res.path_length,
                dijkstra_nodes=d_res.nodes_expanded,
                astar_nodes=a_res.nodes_expanded,
                node_reduction_pct=reduction_pct,
                dijkstra_ms=d_res.runtime_ms,
                astar_ms=a_res.runtime_ms,
            )
        )

    return results


def write_csv(rows: list[BenchmarkRow], out_path: Path) -> None:
    """Write per-map benchmark measurements to a CSV file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "map_index",
        "seed",
        "rows",
        "cols",
        "found",
        "dijkstra_cost",
        "astar_cost",
        "dijkstra_path_len",
        "astar_path_len",
        "dijkstra_nodes",
        "astar_nodes",
        "node_reduction_pct",
        "dijkstra_ms",
        "astar_ms",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "map_index": r.map_index,
                    "seed": r.seed,
                    "rows": r.rows,
                    "cols": r.cols,
                    "found": r.found,
                    "dijkstra_cost": "" if r.dijkstra_cost is None else r.dijkstra_cost,
                    "astar_cost": "" if r.astar_cost is None else r.astar_cost,
                    "dijkstra_path_len": r.dijkstra_path_len,
                    "astar_path_len": r.astar_path_len,
                    "dijkstra_nodes": r.dijkstra_nodes,
                    "astar_nodes": r.astar_nodes,
                    "node_reduction_pct": f"{r.node_reduction_pct:.2f}",
                    "dijkstra_ms": f"{r.dijkstra_ms:.4f}",
                    "astar_ms": f"{r.astar_ms:.4f}",
                }
            )


def print_summary(rows: list[BenchmarkRow], out_path: Path) -> None:
    """Print per-map table (when concise) and aggregate comparison summary."""
    if not rows:
        print("No maps benchmarked.")
        return

    per_map_table = [
        [
            r.map_index,
            r.seed,
            "Yes" if r.found else "No",
            r.dijkstra_cost if r.dijkstra_cost is not None else "-",
            r.dijkstra_nodes,
            r.astar_nodes,
            f"{r.node_reduction_pct:.1f}%",
            f"{r.dijkstra_ms:.3f}",
            f"{r.astar_ms:.3f}",
        ]
        for r in rows
    ]
    print("\nPer-Map Results:")
    print(
        tabulate(
            per_map_table,
            headers=[
                "Map",
                "Seed",
                "Solved",
                "Opt Cost",
                "Dijkstra Nodes",
                "A* Nodes",
                "Node Reduction",
                "Dijkstra (ms)",
                "A* (ms)",
            ],
            tablefmt="github",
        )
    )

    n = len(rows)
    solved = sum(1 for r in rows if r.found)
    avg_d_nodes = sum(r.dijkstra_nodes for r in rows) / n
    avg_a_nodes = sum(r.astar_nodes for r in rows) / n
    avg_d_ms = sum(r.dijkstra_ms for r in rows) / n
    avg_a_ms = sum(r.astar_ms for r in rows) / n
    avg_reduction = sum(r.node_reduction_pct for r in rows) / n
    speedup = (avg_d_ms / avg_a_ms) if avg_a_ms > 0 else 0.0

    summary_table = [
        ["Dijkstra", f"{avg_d_nodes:.1f}", f"{avg_d_ms:.3f}", "baseline", f"{solved}/{n}"],
        ["A* (Manhattan)", f"{avg_a_nodes:.1f}", f"{avg_a_ms:.3f}", f"{avg_reduction:.1f}% fewer nodes", f"{solved}/{n}"],
    ]
    print("\nAggregate Summary:")
    print(
        tabulate(
            summary_table,
            headers=["Algorithm", "Avg Nodes Expanded", "Avg Runtime (ms)", "Efficiency vs Dijkstra", "Solved"],
            tablefmt="github",
        )
    )
    print(f"\nAverage runtime speedup (Dijkstra / A*): {speedup:.2f}x")
    print(f"CSV written to: {out_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the headless benchmark."""
    parser = argparse.ArgumentParser(
        description="Headless benchmark comparing Dijkstra and A* on random weighted grids."
    )
    parser.add_argument("--maps", type=int, default=20, help="Number of random maps (default: 20)")
    parser.add_argument("--rows", type=int, default=20, help="Grid height in rows (default: 20)")
    parser.add_argument("--cols", type=int, default=30, help="Grid width in cols (default: 30)")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed (default: 42)")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("benchmark_results.csv"),
        help="Output CSV path (default: benchmark_results.csv)",
    )
    args = parser.parse_args(argv)
    if args.maps < 1 or args.rows < 1 or args.cols < 1:
        parser.error("--maps, --rows, and --cols must all be positive integers.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rows = run_benchmark(maps=args.maps, rows=args.rows, cols=args.cols, seed=args.seed)
    write_csv(rows, args.out)
    print_summary(rows, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
