"""Grid and weighted terrain definitions for Pathfinding Lab."""

from __future__ import annotations

import random
from collections.abc import Sequence
from enum import Enum
from typing import TypeAlias

Coord: TypeAlias = tuple[int, int]

# Minimum movement cost across all passable terrain types (Grass = 1).
# Used by A* to guarantee Manhattan distance remains an admissible heuristic.
MIN_STEP_COST: int = 1

# 4-directional cardinal offsets: North, East, South, West.
CARDINAL_DIRECTIONS: tuple[Coord, ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))


class Terrain(Enum):
    """Terrain types with their associated entry movement costs."""

    GRASS = ("Grass", 1)
    SAND = ("Sand", 3)
    WATER = ("Water", 5)
    MOUNTAIN = ("Mountain", 8)
    WALL = ("Wall", None)

    def __init__(self, label: str, cost: int | None) -> None:
        self.label: str = label
        self.cost: int | None = cost

    @property
    def passable(self) -> bool:
        """Return True if an agent can move onto this terrain."""
        return self.cost is not None


class Grid:
    """2D weighted terrain grid with start/goal positions and 4-way neighbors."""

    def __init__(
        self,
        rows: int = 20,
        cols: int = 30,
        *,
        start: Coord | None = None,
        goal: Coord | None = None,
        seed: int | None = None,
    ) -> None:
        if rows < 1 or cols < 1:
            raise ValueError(f"Grid dimensions must be positive, got {rows}x{cols}.")

        self.rows: int = rows
        self.cols: int = cols
        self.seed: int | None = seed
        self.cells: list[list[Terrain]] = [
            [Terrain.GRASS for _ in range(cols)] for _ in range(rows)
        ]

        default_start: Coord = (rows // 2, min(2, cols - 1))
        default_goal: Coord = (rows // 2, max(0, cols - 3))
        if default_start == default_goal and cols > 1:
            default_goal = (rows // 2, cols - 1)

        self.start: Coord = start if start is not None else default_start
        self.goal: Coord = goal if goal is not None else default_goal

        if not self.in_bounds(self.start):
            raise ValueError(f"Start coordinate {self.start} is out of bounds.")
        if not self.in_bounds(self.goal):
            raise ValueError(f"Goal coordinate {self.goal} is out of bounds.")

    def in_bounds(self, coord: Coord) -> bool:
        """Return True if (row, col) lies within the grid."""
        r, c = coord
        return 0 <= r < self.rows and 0 <= c < self.cols

    def get_terrain(self, coord: Coord) -> Terrain:
        """Return the terrain at the given coordinate."""
        r, c = coord
        return self.cells[r][c]

    def set_terrain(self, coord: Coord, terrain: Terrain) -> bool:
        """Set terrain at coord; refuses to turn start or goal into a wall."""
        if not self.in_bounds(coord):
            return False
        if terrain is Terrain.WALL and coord in (self.start, self.goal):
            return False
        r, c = coord
        self.cells[r][c] = terrain
        return True

    def is_passable(self, coord: Coord) -> bool:
        """Return True if coord is in bounds and not a wall."""
        return self.in_bounds(coord) and self.get_terrain(coord).passable

    def move_cost(self, coord: Coord) -> int:
        """Return the cost of entering coord (raises ValueError if impassable)."""
        if not self.in_bounds(coord):
            raise ValueError(f"Coordinate {coord} is out of bounds.")
        cost = self.get_terrain(coord).cost
        if cost is None:
            raise ValueError(f"Coordinate {coord} is an impassable wall.")
        return cost

    def neighbors(self, coord: Coord) -> list[Coord]:
        """Return passable 4-directional neighbors of coord."""
        r, c = coord
        result: list[Coord] = []
        for dr, dc in CARDINAL_DIRECTIONS:
            nxt = (r + dr, c + dc)
            if self.is_passable(nxt):
                result.append(nxt)
        return result

    def set_start(self, coord: Coord) -> bool:
        """Move start to coord, clearing any wall at that cell."""
        if not self.in_bounds(coord):
            return False
        if not self.get_terrain(coord).passable:
            self.set_terrain(coord, Terrain.GRASS)
        self.start = coord
        return True

    def set_goal(self, coord: Coord) -> bool:
        """Move goal to coord, clearing any wall at that cell."""
        if not self.in_bounds(coord):
            return False
        if not self.get_terrain(coord).passable:
            self.set_terrain(coord, Terrain.GRASS)
        self.goal = coord
        return True

    def clear_terrain(self) -> None:
        """Reset all cells to Grass while keeping start and goal positions."""
        for r in range(self.rows):
            for c in range(self.cols):
                self.cells[r][c] = Terrain.GRASS

    def path_cost(self, path: Sequence[Coord]) -> int:
        """Compute total cost of a path as the sum of costs of entered cells."""
        if not path:
            return 0
        # The starting cell is already occupied; movement cost applies only to entered cells.
        return sum(self.move_cost(coord) for coord in path[1:])

    def clone(self) -> Grid:
        """Return an independent deep copy of this grid."""
        copy = Grid(
            self.rows,
            self.cols,
            start=self.start,
            goal=self.goal,
            seed=self.seed,
        )
        copy.cells = [row.copy() for row in self.cells]
        return copy

    @classmethod
    def random_map(
        cls,
        rows: int = 20,
        cols: int = 30,
        seed: int | None = None,
    ) -> Grid:
        """Generate a deterministic weighted-terrain map from a random seed.

        Builds organic patches of sand, water, and mountain over grass, then
        places wall obstacles while keeping start and goal passable.
        """
        rng = random.Random(seed)
        grid = cls(rows=rows, cols=cols, seed=seed)

        # Place start on the left side and goal on the right side for meaningful routes.
        start_col = rng.randint(0, max(0, min(3, cols - 1)))
        goal_col = rng.randint(max(0, cols - 4), cols - 1)
        if cols > 1 and start_col == goal_col:
            start_col, goal_col = 0, cols - 1

        grid.start = (rng.randint(0, rows - 1), start_col)
        grid.goal = (rng.randint(0, rows - 1), goal_col)

        # Seed coherent terrain blobs via weighted random selection + smoothing pass.
        terrain_choices = [
            Terrain.GRASS,
            Terrain.SAND,
            Terrain.WATER,
            Terrain.MOUNTAIN,
        ]
        terrain_weights = [0.46, 0.24, 0.18, 0.12]

        raw: list[list[Terrain]] = [
            [
                rng.choices(terrain_choices, weights=terrain_weights, k=1)[0]
                for _ in range(cols)
            ]
            for _ in range(rows)
        ]

        # Single majority-neighbor smoothing pass produces natural-looking terrain zones.
        for r in range(rows):
            for c in range(cols):
                if rng.random() < 0.65:
                    nbr_terrains = [
                        raw[r + dr][c + dc]
                        for dr in (-1, 0, 1)
                        for dc in (-1, 0, 1)
                        if 0 <= r + dr < rows and 0 <= c + dc < cols
                    ]
                    grid.cells[r][c] = rng.choice(nbr_terrains)
                else:
                    grid.cells[r][c] = raw[r][c]

        # Add scattered walls (plus occasional short wall segments) for maze-like detours.
        wall_prob = 0.16
        for r in range(rows):
            for c in range(cols):
                if (r, c) in (grid.start, grid.goal):
                    continue
                if rng.random() < wall_prob:
                    grid.cells[r][c] = Terrain.WALL

        # Ensure start and goal cells are passable Grass.
        grid.cells[grid.start[0]][grid.start[1]] = Terrain.GRASS
        grid.cells[grid.goal[0]][grid.goal[1]] = Terrain.GRASS
        return grid
