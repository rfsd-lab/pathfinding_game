"""Entry point for the Pathfinding Lab Pygame visualizer."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running `python main.py` directly without installing the package first.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from pathfinding_lab.game import PathfindingGame


def main() -> None:
    """Launch the interactive 30x20 pathfinding visualizer."""
    game = PathfindingGame(rows=20, cols=30, initial_seed=42)
    game.run()


if __name__ == "__main__":
    main()
