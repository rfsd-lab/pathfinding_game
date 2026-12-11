# Pathfinding Lab

An interactive **Pygame** visualizer and headless benchmarking suite comparing **Dijkstra's algorithm** and **A\*** on a 2D grid with weighted terrain.

![Pathfinding Lab Screenshot Placeholder](docs/screenshot_placeholder.png)
*(Screenshot placeholder: replace with an actual capture of single-algorithm or side-by-side comparison mode.)*

---

## How It Works

An agent navigates a **30 × 20** grid (30 columns, 20 rows) from a **Start** cell to a **Goal** cell using **4-directional movement** (North, South, East, West). Moving into an adjacent cell incurs the terrain cost of the **cell entered**; walls are impassable.

### Algorithms

Both **Dijkstra** and **A\*** are implemented from scratch using Python's `heapq` binary min-heap:

- **Dijkstra's Algorithm** expands nodes in order of lowest cumulative path cost $g(n)$ from the start cell. It explores uniformly across equal-cost contours and guarantees an optimal path whenever one exists.
- **A\* Search** prioritizes nodes by $f(n) = g(n) + h(n)$, where $h(n)$ is the **Manhattan distance** $|r_n - r_{\text{goal}}| + |c_n - c_{\text{goal}}|$ to the goal.
  - **Why Manhattan distance is admissible here:** Each 4-directional step changes $|r - r_{\text{goal}}| + |c - c_{\text{goal}}|$ by at most $1$, and the cheapest passable terrain (**Grass**) has a movement cost of **$1$**. Therefore, the true minimum cost to reach the goal from any cell $n$ is always $\ge 1 \times \text{Manhattan}(n, \text{goal})$, meaning $h(n)$ never overestimates the remaining cost. Both algorithms are guaranteed to find paths with the exact same optimal cost, while A\* typically expands far fewer nodes by steering search toward the goal.

---

## Terrain Cost Table

| Key | Terrain  | Cost to Enter | Passable |
| --- | -------- | ------------- | -------- |
| `1` | Grass    | `1`           | Yes      |
| `2` | Sand     | `3`           | Yes      |
| `3` | Water    | `5`           | Yes      |
| `4` | Mountain | `8`           | Yes      |
| `W` | Wall     | `∞`           | No       |

---

## Controls

| Input | Action |
| ----- | ------ |
| `S` | Select **Start** placement tool (left-click grid to move Start) |
| `G` | Select **Goal** placement tool (left-click grid to move Goal) |
| `W` | Select **Wall** brush |
| `1` – `4` | Select terrain brush (`1` Grass, `2` Sand, `3` Water, `4` Mountain) |
| Left-click / Drag | Paint active brush or place Start/Goal |
| Right-click / Drag | Erase cell back to Grass (`cost = 1`) |
| `R` | Generate a new seeded random weighted map |
| `D` | Run **Dijkstra** and animate search + agent traversal |
| `A` | Run **A\*** and animate search + agent traversal |
| `B` | Run **Both** algorithms side by side on synchronized grids |
| `Space` | Pause / resume animation |
| `+` / `-` | Increase / decrease animation speed |
| `H` | Toggle the in-app help overlay |
| `Esc` | Close help overlay (or quit when overlay is closed) |

---

## Project Structure

```text
pathfinding-lab/
├── main.py                     # Pygame application entry point
├── pyproject.toml              # Package & pytest configuration
├── requirements.txt            # Runtime & test dependencies
├── LICENSE                     # MIT License (Rufus Drummond, 2026)
├── scripts/
│   └── benchmark.py            # Headless CLI benchmark & CSV exporter
├── src/
│   └── pathfinding_lab/
│       ├── __init__.py
│       ├── grid.py             # Terrain types, weighted Grid model, seeded generator
│       ├── algorithms.py       # heapq Dijkstra & A* with Manhattan heuristic
│       ├── render.py           # Pygame rendering, side panel, side-by-side & help overlay
│       └── game.py             # Interactive game loop, input & animation controller
└── tests/
    └── test_pathfinding.py     # Unit and property tests via pytest
```

---

## How to Run

### 1. Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch the Interactive Visualizer

```bash
python main.py
```

### 3. Run the Headless Benchmark

```bash
python scripts/benchmark.py --maps 10 --rows 20 --cols 30 --seed 42 --out benchmark_results.csv
```

Options:
- `--maps`: Number of random maps to evaluate (default: `20`)
- `--rows`: Grid height in rows (default: `20`)
- `--cols`: Grid width in columns (default: `30`)
- `--seed`: Base random seed for reproducible map generation (default: `42`)
- `--out`: Output CSV file path (default: `benchmark_results.csv`)

### 4. Run Tests

```bash
pytest
```

---

## License

Released under the [MIT License](LICENSE).
