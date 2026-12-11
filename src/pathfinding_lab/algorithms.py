"""Dijkstra and A* shortest-path algorithms implemented with heapq."""

from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass, field

from pathfinding_lab.grid import Coord, Grid, MIN_STEP_COST


@dataclass(slots=True)
class SearchResult:
    """Outcome and telemetry returned by a pathfinding run."""

    algorithm: str
    found: bool
    path: list[Coord]
    cost: int | None
    nodes_expanded: int
    expansion_order: list[Coord]
    runtime_ms: float
    # Optional per-expansion frontier additions recorded when record_frontier=True.
    frontier_events: list[tuple[Coord, list[Coord]]] = field(default_factory=list)

    @property
    def path_length(self) -> int:
        """Number of movement steps along the path (0 if unreachable or start == goal)."""
        if not self.found or len(self.path) <= 1:
            return 0
        return len(self.path) - 1


def manhattan_distance(a: Coord, b: Coord) -> int:
    """Compute the L1 (Manhattan) distance between two grid coordinates.

    Admissibility proof:
    With 4-directional movement, every transition changes either row or col by 1,
    so reaching `b` from `a` requires at least `|a_r - b_r| + |a_c - b_c|` steps.
    Since the minimum cost of entering any passable cell is `MIN_STEP_COST = 1`
    (Grass), the true remaining path cost is always >= `1 * manhattan_distance(a, b)`.
    Thus `h(n) <= h*(n)` for every cell `n`, making Manhattan distance both
    admissible and consistent on this weighted grid.
    """
    return MIN_STEP_COST * (abs(a[0] - b[0]) + abs(a[1] - b[1]))


def _reconstruct_path(came_from: dict[Coord, Coord], start: Coord, goal: Coord) -> list[Coord]:
    """Walk parent pointers backward from goal to start and reverse."""
    path: list[Coord] = [goal]
    current = goal
    while current != start:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def _best_first_search(
    grid: Grid,
    *,
    algorithm_name: str,
    use_heuristic: bool,
    record_frontier: bool = False,
) -> SearchResult:
    """Run heapq best-first search (Dijkstra when use_heuristic=False, else A*)."""
    t0 = time.perf_counter()
    start = grid.start
    goal = grid.goal

    if not (grid.is_passable(start) and grid.is_passable(goal)):
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SearchResult(
            algorithm=algorithm_name,
            found=False,
            path=[],
            cost=None,
            nodes_expanded=0,
            expansion_order=[],
            runtime_ms=elapsed_ms,
        )

    counter = itertools.count()
    start_h = manhattan_distance(start, goal) if use_heuristic else 0

    # Heap entries: (f_score, h_score, tie_breaker, coord).
    # Secondary ordering by smaller h_score breaks equal-f ties in favor of nodes
    # closer to the goal (higher g), reducing wasted plateau expansions in A*
    # while remaining 0 for Dijkstra (pure FIFO tie-breaking).
    open_heap: list[tuple[int, int, int, Coord]] = [(start_h, start_h, next(counter), start)]
    g_scores: dict[Coord, int] = {start: 0}
    came_from: dict[Coord, Coord] = {}
    closed: set[Coord] = set()
    expansion_order: list[Coord] = []
    frontier_events: list[tuple[Coord, list[Coord]]] = []

    found = False
    while open_heap:
        _, _, _, current = heapq.heappop(open_heap)
        if current in closed:
            # Skip stale heap entries superseded by a cheaper path.
            continue

        closed.add(current)
        expansion_order.append(current)

        if current == goal:
            if record_frontier:
                frontier_events.append((current, []))
            found = True
            break

        current_g = g_scores[current]
        pushed_neighbors: list[Coord] = []

        for nxt in grid.neighbors(current):
            if nxt in closed:
                continue

            tentative_g = current_g + grid.move_cost(nxt)
            best_known = g_scores.get(nxt)
            if best_known is None or tentative_g < best_known:
                g_scores[nxt] = tentative_g
                came_from[nxt] = current
                h = manhattan_distance(nxt, goal) if use_heuristic else 0
                heapq.heappush(open_heap, (tentative_g + h, h, next(counter), nxt))
                if record_frontier:
                    pushed_neighbors.append(nxt)

        if record_frontier:
            frontier_events.append((current, pushed_neighbors))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if not found:
        return SearchResult(
            algorithm=algorithm_name,
            found=False,
            path=[],
            cost=None,
            nodes_expanded=len(expansion_order),
            expansion_order=expansion_order,
            runtime_ms=elapsed_ms,
            frontier_events=frontier_events,
        )

    path = _reconstruct_path(came_from, start, goal)
    return SearchResult(
        algorithm=algorithm_name,
        found=True,
        path=path,
        cost=g_scores[goal],
        nodes_expanded=len(expansion_order),
        expansion_order=expansion_order,
        runtime_ms=elapsed_ms,
        frontier_events=frontier_events,
    )


def dijkstra(grid: Grid, *, record_frontier: bool = False) -> SearchResult:
    """Find the lowest-cost 4-directional path using Dijkstra's algorithm."""
    return _best_first_search(
        grid,
        algorithm_name="Dijkstra",
        use_heuristic=False,
        record_frontier=record_frontier,
    )


def a_star(grid: Grid, *, record_frontier: bool = False) -> SearchResult:
    """Find the lowest-cost 4-directional path using A* with Manhattan heuristic."""
    return _best_first_search(
        grid,
        algorithm_name="A*",
        use_heuristic=True,
        record_frontier=record_frontier,
    )
