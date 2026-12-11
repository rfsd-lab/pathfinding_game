"""Pytest suite for grid mechanics, terrain costs, Dijkstra, and A*."""

from __future__ import annotations

import pytest

from pathfinding_lab.algorithms import SearchResult, a_star, dijkstra, manhattan_distance
from pathfinding_lab.grid import Coord, Grid, Terrain


def _assert_valid_path(grid: Grid, result: SearchResult) -> None:
    """Verify structural and cost validity of a returned path."""
    assert result.found is True
    assert result.cost is not None
    assert len(result.path) >= 1
    assert result.path[0] == grid.start
    assert result.path[-1] == grid.goal

    for prev_cell, next_cell in zip(result.path, result.path[1:]):
        assert grid.is_passable(prev_cell)
        assert grid.is_passable(next_cell)
        dr = abs(prev_cell[0] - next_cell[0])
        dc = abs(prev_cell[1] - next_cell[1])
        # 4-directional movement means each step moves exactly 1 cell orthogonally.
        assert dr + dc == 1

    assert grid.is_passable(result.path[0])
    assert grid.path_cost(result.path) == result.cost


def test_equal_optimal_costs_and_valid_paths_on_random_maps() -> None:
    """Dijkstra and A* must agree on solvability and optimal cost across random maps."""
    for seed in range(100, 130):
        grid = Grid.random_map(rows=20, cols=30, seed=seed)
        d_res = dijkstra(grid)
        a_res = a_star(grid)

        assert d_res.found == a_res.found
        assert d_res.nodes_expanded == len(d_res.expansion_order)
        assert a_res.nodes_expanded == len(a_res.expansion_order)

        if d_res.found:
            _assert_valid_path(grid, d_res)
            _assert_valid_path(grid, a_res)
            assert d_res.cost == a_res.cost
        else:
            assert d_res.path == []
            assert a_res.path == []
            assert d_res.cost is None
            assert a_res.cost is None


def test_unreachable_goal() -> None:
    """Walls enclosing the goal must return found=False with empty path and cost=None."""
    grid = Grid(rows=6, cols=6, start=(1, 1), goal=(4, 4))
    for r in range(6):
        grid.set_terrain((r, 2), Terrain.WALL)

    for algo in (dijkstra, a_star):
        res = algo(grid)
        assert res.found is False
        assert res.path == []
        assert res.cost is None
        assert res.path_length == 0
        assert res.nodes_expanded == len(res.expansion_order)
        assert res.runtime_ms >= 0.0


def test_start_equals_goal() -> None:
    """When start == goal, path is [start], cost is 0, and length is 0 steps."""
    grid = Grid(rows=5, cols=5, start=(2, 3), goal=(2, 3))
    grid.set_terrain((2, 3), Terrain.MOUNTAIN)

    for algo in (dijkstra, a_star):
        res = algo(grid)
        assert res.found is True
        assert res.path == [(2, 3)]
        assert res.cost == 0
        assert res.path_length == 0
        assert res.nodes_expanded == 1


def test_handmade_map_known_optimal_cost() -> None:
    """Hand-crafted 3x4 grid where detouring around water beats the direct route.

    Layout (S=(0,0), G=(0,3)):
      Row 0: Grass(1), Water(5), Water(5), Grass(1)   -> direct cost = 5 + 5 + 1 = 11
      Row 1: Grass(1), Sand(3),  Sand(3),  Grass(1)   -> detour cost = 1 + 3 + 3 + 1 + 1 = 9
      Row 2: Mtn(8),   Mtn(8),   Mtn(8),   Mtn(8)
    """
    grid = Grid(rows=3, cols=4, start=(0, 0), goal=(0, 3))
    grid.set_terrain((0, 1), Terrain.WATER)
    grid.set_terrain((0, 2), Terrain.WATER)

    grid.set_terrain((1, 0), Terrain.GRASS)
    grid.set_terrain((1, 1), Terrain.SAND)
    grid.set_terrain((1, 2), Terrain.SAND)
    grid.set_terrain((1, 3), Terrain.GRASS)

    for c in range(4):
        grid.set_terrain((2, c), Terrain.MOUNTAIN)

    expected_path: list[Coord] = [(0, 0), (1, 0), (1, 1), (1, 2), (1, 3), (0, 3)]

    for algo in (dijkstra, a_star):
        res = algo(grid)
        _assert_valid_path(grid, res)
        assert res.cost == 9
        assert res.path == expected_path
        assert res.path_length == 5


@pytest.mark.parametrize(
    ("terrain", "expected_cost"),
    [
        (Terrain.GRASS, 1),
        (Terrain.SAND, 3),
        (Terrain.WATER, 5),
        (Terrain.MOUNTAIN, 8),
    ],
)
def test_terrain_costs_entered_cell_only(terrain: Terrain, expected_cost: int) -> None:
    """Moving from a high-cost start onto an adjacent cell charges only the entered cell."""
    grid = Grid(rows=1, cols=2, start=(0, 0), goal=(0, 1))
    # Stand on Mountain (cost 8) so any bug charging the start cell would add 8.
    grid.set_terrain((0, 0), Terrain.MOUNTAIN)
    grid.set_terrain((0, 1), terrain)

    for algo in (dijkstra, a_star):
        res = algo(grid)
        _assert_valid_path(grid, res)
        assert res.path == [(0, 0), (0, 1)]
        assert res.cost == expected_cost


def test_wall_cannot_overwrite_start_or_goal() -> None:
    """Grid.set_terrain refuses to place walls on start or goal."""
    grid = Grid(rows=4, cols=4, start=(0, 0), goal=(3, 3))
    assert grid.set_terrain((0, 0), Terrain.WALL) is False
    assert grid.set_terrain((3, 3), Terrain.WALL) is False
    assert grid.is_passable((0, 0))
    assert grid.is_passable((3, 3))


def test_manhattan_heuristic_admissibility() -> None:
    """Manhattan distance must never exceed the true optimal path cost."""
    grid = Grid.random_map(rows=15, cols=20, seed=7)
    res = dijkstra(grid)
    if res.found and res.cost is not None:
        assert manhattan_distance(grid.start, grid.goal) <= res.cost
