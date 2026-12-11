"""Pygame rendering for the weighted grid, animations, side panel, and help overlay."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import pygame

from pathfinding_lab.algorithms import SearchResult
from pathfinding_lab.grid import Coord, Grid, Terrain

WINDOW_WIDTH = 1360
WINDOW_HEIGHT = 720

# Dark slate theme palette
BG_COLOR = (17, 22, 29)
PANEL_BG = (25, 33, 44)
CARD_BG = (31, 41, 55)
CARD_BORDER = (55, 68, 86)
GRID_BORDER = (42, 53, 68)
TEXT_PRIMARY = (238, 242, 246)
TEXT_MUTED = (152, 166, 184)
ACCENT_BLUE = (56, 189, 248)
ACCENT_GREEN = (34, 197, 94)
ACCENT_AMBER = (250, 204, 21)
ACCENT_RED = (239, 68, 68)
ACCENT_ROSE = (255, 59, 127)
EFFICIENCY_BG = (20, 54, 42)
EFFICIENCY_BORDER = (34, 197, 94)

TERRAIN_COLORS: dict[Terrain, tuple[int, int, int]] = {
    Terrain.GRASS: (88, 143, 73),
    Terrain.SAND: (217, 184, 108),
    Terrain.WATER: (52, 120, 181),
    Terrain.MOUNTAIN: (122, 112, 103),
    Terrain.WALL: (24, 29, 36),
}

EXPLORED_RGBA = (56, 189, 248, 105)
FRONTIER_RGBA = (250, 204, 21, 165)


class BrushTool(Enum):
    """Active left-click editing tool."""

    START = ("S", "Start")
    GOAL = ("G", "Goal")
    WALL = ("W", "Wall")
    GRASS = ("1", "Grass (1)")
    SAND = ("2", "Sand (3)")
    WATER = ("3", "Water (5)")
    MOUNTAIN = ("4", "Mtn (8)")

    def __init__(self, hotkey: str, label: str) -> None:
        self.hotkey = hotkey
        self.label = label

    def to_terrain(self) -> Terrain | None:
        """Return the Terrain associated with this brush, if any."""
        mapping: dict[BrushTool, Terrain] = {
            BrushTool.WALL: Terrain.WALL,
            BrushTool.GRASS: Terrain.GRASS,
            BrushTool.SAND: Terrain.SAND,
            BrushTool.WATER: Terrain.WATER,
            BrushTool.MOUNTAIN: Terrain.MOUNTAIN,
        }
        return mapping.get(self)


class ViewMode(Enum):
    """Visualization mode for the main canvas."""

    EDIT = "Edit Mode"
    DIJKSTRA = "Dijkstra"
    ASTAR = "A* (Manhattan)"
    BOTH = "Side-by-Side: Dijkstra vs A*"


@dataclass
class AlgorithmPlayback:
    """Tracks animated reveal of explored cells, frontier, and final path."""

    result: SearchResult
    step_index: int = 0
    explored: set[Coord] = field(default_factory=set)
    frontier: set[Coord] = field(default_factory=set)
    path_progress: int = 0
    done: bool = False
    _step_accum: float = 0.0
    _path_accum: float = 0.0

    def advance(self, dt_seconds: float, steps_per_second: float) -> None:
        """Advance search expansion and agent path traversal smoothly."""
        if self.done:
            return

        total_steps = len(self.result.expansion_order)
        if self.step_index < total_steps:
            self._step_accum += dt_seconds * steps_per_second
            steps_to_run = int(self._step_accum)
            if steps_to_run > 0:
                self._step_accum -= steps_to_run
                target_idx = min(total_steps, self.step_index + steps_to_run)
                while self.step_index < target_idx:
                    node, pushed = self.result.frontier_events[self.step_index]
                    self.frontier.discard(node)
                    self.explored.add(node)
                    for nbr in pushed:
                        if nbr not in self.explored:
                            self.frontier.add(nbr)
                    self.step_index += 1

        if self.step_index >= total_steps:
            if not self.result.found:
                self.done = True
                return

            # Animate the final path and agent traversal once search completes.
            path_len = len(self.result.path)
            if self.path_progress < path_len:
                path_speed = max(14.0, steps_per_second * 0.55)
                self._path_accum += dt_seconds * path_speed
                delta = int(self._path_accum)
                if delta > 0:
                    self._path_accum -= delta
                    self.path_progress = min(path_len, self.path_progress + delta)

            if self.path_progress >= path_len:
                self.done = True

    @property
    def search_finished(self) -> bool:
        """Return True once all search expansions have been animated."""
        return self.step_index >= len(self.result.expansion_order)

    @property
    def agent_coord(self) -> Coord | None:
        """Current coordinate of the traversing agent along the final path."""
        if not self.search_finished or not self.result.found or not self.result.path:
            return None
        idx = min(max(0, self.path_progress - 1), len(self.result.path) - 1)
        return self.result.path[idx]


@dataclass(frozen=True)
class GridViewport:
    """Pixel geometry for rendering a grid and mapping mouse coordinates."""

    rect: pygame.Rect
    cell_size: int
    rows: int
    cols: int

    def cell_at_pixel(self, pos: tuple[int, int]) -> Coord | None:
        """Map a screen (x, y) position to a grid (row, col), or None if outside."""
        x, y = pos
        if not self.rect.collidepoint(x, y):
            return None
        col = (x - self.rect.x) // self.cell_size
        row = (y - self.rect.y) // self.cell_size
        if 0 <= row < self.rows and 0 <= col < self.cols:
            return (row, col)
        return None


@dataclass
class RenderState:
    """Snapshot of application state passed to the renderer each frame."""

    grid: Grid
    view_mode: ViewMode
    active_tool: BrushTool
    paused: bool
    steps_per_second: float
    show_help: bool
    hovered_cell: Coord | None
    dijkstra_result: SearchResult | None
    astar_result: SearchResult | None
    dijkstra_playback: AlgorithmPlayback | None
    astar_playback: AlgorithmPlayback | None
    status_message: str


class Renderer:
    """Draws the Pathfinding Lab interface and returns clickable hitboxes."""

    def __init__(self) -> None:
        pygame.font.init()
        self.font_title = pygame.font.SysFont("menubar,menlo,consolas,arial", 22, bold=True)
        self.font_heading = pygame.font.SysFont("menubar,menlo,consolas,arial", 15, bold=True)
        self.font_body = pygame.font.SysFont("menubar,menlo,consolas,arial", 13)
        self.font_small = pygame.font.SysFont("menubar,menlo,consolas,arial", 11)
        self.font_badge = pygame.font.SysFont("menubar,menlo,consolas,arial", 11, bold=True)

        # Reusable translucent tile surfaces keyed by cell size.
        self._explored_surfs: dict[int, pygame.Surface] = {}
        self._frontier_surfs: dict[int, pygame.Surface] = {}

        # Clickable UI hitboxes populated on every draw().
        self.tool_buttons: dict[BrushTool, pygame.Rect] = {}
        self.action_buttons: dict[str, pygame.Rect] = {}
        self.grid_viewports: list[GridViewport] = []

    def compute_viewports(self, grid: Grid, mode: ViewMode) -> list[GridViewport]:
        """Compute one (single) or two (side-by-side) centered GridViewports."""
        canvas_x, canvas_y, canvas_w, canvas_h = 20, 62, 940, 608

        if mode is ViewMode.BOTH:
            gap = 28
            max_w = (canvas_w - gap) // 2
            cell_size = min(max_w // grid.cols, (canvas_h - 80) // grid.rows)
            cell_size = max(8, cell_size)
            grid_w = cell_size * grid.cols
            grid_h = cell_size * grid.rows
            total_w = grid_w * 2 + gap
            start_x = canvas_x + (canvas_w - total_w) // 2
            top_y = canvas_y + (canvas_h - grid_h) // 2
            return [
                GridViewport(pygame.Rect(start_x, top_y, grid_w, grid_h), cell_size, grid.rows, grid.cols),
                GridViewport(
                    pygame.Rect(start_x + grid_w + gap, top_y, grid_w, grid_h),
                    cell_size,
                    grid.rows,
                    grid.cols,
                ),
            ]

        cell_size = min(canvas_w // grid.cols, canvas_h // grid.rows)
        cell_size = max(10, cell_size)
        grid_w = cell_size * grid.cols
        grid_h = cell_size * grid.rows
        start_x = canvas_x + (canvas_w - grid_w) // 2
        top_y = canvas_y + (canvas_h - grid_h) // 2
        return [GridViewport(pygame.Rect(start_x, top_y, grid_w, grid_h), cell_size, grid.rows, grid.cols)]

    def _get_overlay_surface(self, cache: dict[int, pygame.Surface], size: int, rgba: tuple[int, int, int, int]) -> pygame.Surface:
        surf = cache.get(size)
        if surf is None:
            surf = pygame.Surface((size, size), pygame.SRCALPHA)
            surf.fill(rgba)
            cache[size] = surf
        return surf

    def draw(self, screen: pygame.Surface, state: RenderState) -> None:
        """Render the complete frame."""
        screen.fill(BG_COLOR)
        self.tool_buttons.clear()
        self.action_buttons.clear()
        self.grid_viewports = self.compute_viewports(state.grid, state.view_mode)

        self._draw_header(screen, state)
        self._draw_grids(screen, state)
        self._draw_footer(screen, state)
        self._draw_side_panel(screen, state)

        if state.show_help:
            self._draw_help_overlay(screen)

    def _draw_header(self, screen: pygame.Surface, state: RenderState) -> None:
        title = self.font_title.render("Pathfinding Lab", True, TEXT_PRIMARY)
        screen.blit(title, (22, 16))

        mode_pill = self.font_badge.render(f"  {state.view_mode.value}  ", True, BG_COLOR)
        mode_rect = mode_pill.get_rect(topleft=(225, 21))
        mode_rect.inflate_ip(8, 8)
        pygame.draw.rect(screen, ACCENT_BLUE, mode_rect, border_radius=6)
        screen.blit(mode_pill, mode_pill.get_rect(center=mode_rect.center))

        status_text = self.font_body.render(state.status_message, True, TEXT_MUTED)
        screen.blit(status_text, (mode_rect.right + 16, 22))

        help_rect = pygame.Rect(872, 16, 86, 30)
        self.action_buttons["help"] = help_rect
        pygame.draw.rect(screen, CARD_BG, help_rect, border_radius=6)
        pygame.draw.rect(screen, CARD_BORDER, help_rect, width=1, border_radius=6)
        help_lbl = self.font_body.render("[H] Help", True, TEXT_PRIMARY)
        screen.blit(help_lbl, help_lbl.get_rect(center=help_rect.center))

    def _draw_grids(self, screen: pygame.Surface, state: RenderState) -> None:
        if state.view_mode is ViewMode.BOTH and len(self.grid_viewports) == 2:
            left_vp, right_vp = self.grid_viewports
            self._draw_single_grid(
                screen,
                state.grid,
                left_vp,
                state.dijkstra_playback,
                state.hovered_cell,
                title="Dijkstra (h = 0)",
            )
            self._draw_single_grid(
                screen,
                state.grid,
                right_vp,
                state.astar_playback,
                state.hovered_cell,
                title="A* (Manhattan h)",
            )
            self._draw_side_by_side_banner(screen, left_vp, right_vp, state)
        else:
            vp = self.grid_viewports[0]
            playback: AlgorithmPlayback | None = None
            if state.view_mode is ViewMode.DIJKSTRA:
                playback = state.dijkstra_playback
            elif state.view_mode is ViewMode.ASTAR:
                playback = state.astar_playback
            self._draw_single_grid(screen, state.grid, vp, playback, state.hovered_cell)

    def _draw_single_grid(
        self,
        screen: pygame.Surface,
        grid: Grid,
        vp: GridViewport,
        playback: AlgorithmPlayback | None,
        hovered: Coord | None,
        *,
        title: str | None = None,
    ) -> None:
        if title is not None:
            header = self.font_heading.render(title, True, TEXT_PRIMARY)
            screen.blit(header, (vp.rect.x, vp.rect.y - 26))
            if playback is not None:
                progress_txt = (
                    f"Expanded: {len(playback.explored)}/{playback.result.nodes_expanded}"
                    if not playback.search_finished
                    else (
                        f"Done • Cost {playback.result.cost}"
                        if playback.result.found
                        else "No Path"
                    )
                )
                color = ACCENT_GREEN if playback.result.found and playback.search_finished else TEXT_MUTED
                if playback.search_finished and not playback.result.found:
                    color = ACCENT_RED
                stat = self.font_body.render(progress_txt, True, color)
                screen.blit(stat, (vp.rect.right - stat.get_width(), vp.rect.y - 25))

        cs = vp.cell_size
        explored_surf = self._get_overlay_surface(self._explored_surfs, cs, EXPLORED_RGBA)
        frontier_surf = self._get_overlay_surface(self._frontier_surfs, cs, FRONTIER_RGBA)

        explored = playback.explored if playback is not None else set()
        frontier = playback.frontier if playback is not None else set()

        for r in range(grid.rows):
            y = vp.rect.y + r * cs
            for c in range(grid.cols):
                x = vp.rect.x + c * cs
                coord = (r, c)
                terrain = grid.cells[r][c]
                pygame.draw.rect(screen, TERRAIN_COLORS[terrain], (x, y, cs, cs))

                # Subtle mountain ridge triangle so mountains read clearly even without color.
                if terrain is Terrain.MOUNTAIN and cs >= 14:
                    pad = max(2, cs // 5)
                    pts = [
                        (x + cs // 2, y + pad),
                        (x + cs - pad, y + cs - pad),
                        (x + pad, y + cs - pad),
                    ]
                    pygame.draw.polygon(screen, (96, 87, 79), pts)

                if coord in explored:
                    screen.blit(explored_surf, (x, y))
                elif coord in frontier:
                    screen.blit(frontier_surf, (x, y))

                pygame.draw.rect(screen, GRID_BORDER, (x, y, cs, cs), width=1)

        # Draw revealed final path polyline + subtle cell highlight.
        if playback is not None and playback.search_finished and playback.result.found:
            visible_count = max(1, playback.path_progress)
            visible_path = playback.result.path[:visible_count]
            if len(visible_path) >= 2:
                centers = [
                    (vp.rect.x + c * cs + cs // 2, vp.rect.y + r * cs + cs // 2)
                    for r, c in visible_path
                ]
                pygame.draw.lines(
                    screen,
                    ACCENT_ROSE,
                    False,
                    centers,
                    width=max(3, cs // 5),
                )
                for cx, cy in centers:
                    pygame.draw.circle(screen, (255, 230, 238), (cx, cy), max(2, cs // 8))

        # Start and Goal markers.
        self._draw_endpoint_marker(screen, vp, grid.start, ACCENT_GREEN, "S")
        self._draw_endpoint_marker(screen, vp, grid.goal, ACCENT_RED, "G")

        # Animated agent circle traversing from start to goal.
        if playback is not None:
            agent = playback.agent_coord
            if agent is not None:
                ar, ac = agent
                ax = vp.rect.x + ac * cs + cs // 2
                ay = vp.rect.y + ar * cs + cs // 2
                radius = max(4, int(cs * 0.34))
                pygame.draw.circle(screen, ACCENT_ROSE, (ax, ay), radius + 2)
                pygame.draw.circle(screen, (255, 255, 255), (ax, ay), max(3, radius - 1))

        # Hover cell outline.
        if hovered is not None and grid.in_bounds(hovered):
            hr, hc = hovered
            hx = vp.rect.x + hc * cs
            hy = vp.rect.y + hr * cs
            pygame.draw.rect(screen, (255, 255, 255), (hx, hy, cs, cs), width=2)

        pygame.draw.rect(screen, CARD_BORDER, vp.rect, width=2)

    def _draw_endpoint_marker(
        self,
        screen: pygame.Surface,
        vp: GridViewport,
        coord: Coord,
        color: tuple[int, int, int],
        letter: str,
    ) -> None:
        r, c = coord
        cs = vp.cell_size
        cx = vp.rect.x + c * cs + cs // 2
        cy = vp.rect.y + r * cs + cs // 2
        radius = max(5, int(cs * 0.38))
        pygame.draw.circle(screen, (15, 20, 26), (cx, cy), radius + 1)
        pygame.draw.circle(screen, color, (cx, cy), radius)
        if cs >= 15:
            lbl = self.font_badge.render(letter, True, (255, 255, 255))
            screen.blit(lbl, lbl.get_rect(center=(cx, cy)))

    def _draw_side_by_side_banner(
        self,
        screen: pygame.Surface,
        left_vp: GridViewport,
        right_vp: GridViewport,
        state: RenderState,
    ) -> None:
        banner_rect = pygame.Rect(left_vp.rect.x, left_vp.rect.bottom + 24, right_vp.rect.right - left_vp.rect.x, 54)
        pygame.draw.rect(screen, CARD_BG, banner_rect, border_radius=8)
        pygame.draw.rect(screen, CARD_BORDER, banner_rect, width=1, border_radius=8)

        d_res = state.dijkstra_result
        a_res = state.astar_result
        if d_res and a_res:
            if not d_res.found:
                msg = "Both algorithms agree: Goal is unreachable from Start on this map."
            elif d_res.nodes_expanded > a_res.nodes_expanded:
                saved = d_res.nodes_expanded - a_res.nodes_expanded
                pct = (saved / d_res.nodes_expanded) * 100.0
                msg = (
                    f"Optimal cost = {a_res.cost}  |  A* expanded {saved} fewer nodes "
                    f"({pct:.1f}% reduction vs Dijkstra)"
                )
            elif a_res.nodes_expanded > d_res.nodes_expanded:
                msg = f"Optimal cost = {d_res.cost}  |  Dijkstra expanded fewer nodes on this layout."
            else:
                msg = f"Optimal cost = {d_res.cost}  |  Both expanded {d_res.nodes_expanded} nodes."
        else:
            msg = "Press B to run Dijkstra and A* side by side."

        txt = self.font_body.render(msg, True, TEXT_PRIMARY)
        screen.blit(txt, txt.get_rect(center=banner_rect.center))

    def _draw_footer(self, screen: pygame.Surface, state: RenderState) -> None:
        legend_items: list[tuple[str, tuple[int, int, int]]] = [
            ("Grass (1)", TERRAIN_COLORS[Terrain.GRASS]),
            ("Sand (3)", TERRAIN_COLORS[Terrain.SAND]),
            ("Water (5)", TERRAIN_COLORS[Terrain.WATER]),
            ("Mtn (8)", TERRAIN_COLORS[Terrain.MOUNTAIN]),
            ("Wall", TERRAIN_COLORS[Terrain.WALL]),
            ("Explored", (56, 189, 248)),
            ("Frontier", (250, 204, 21)),
            ("Path", ACCENT_ROSE),
        ]
        x = 22
        y = 684
        for label, color in legend_items:
            pygame.draw.rect(screen, color, (x, y + 2, 12, 12), border_radius=2)
            pygame.draw.rect(screen, CARD_BORDER, (x, y + 2, 12, 12), width=1, border_radius=2)
            txt = self.font_small.render(label, True, TEXT_MUTED)
            screen.blit(txt, (x + 17, y + 1))
            x += 17 + txt.get_width() + 14

        if state.hovered_cell is not None and state.grid.in_bounds(state.hovered_cell):
            r, c = state.hovered_cell
            t = state.grid.get_terrain((r, c))
            cost_str = str(t.cost) if t.cost is not None else "impassable"
            hover_str = f"Cell ({r}, {c}): {t.label} [{cost_str}]"
        else:
            hover_str = "Drag to paint • Right-click to erase"
        hover_lbl = self.font_small.render(hover_str, True, TEXT_PRIMARY)
        screen.blit(hover_lbl, (958 - hover_lbl.get_width(), y + 1))

    def _draw_side_panel(self, screen: pygame.Surface, state: RenderState) -> None:
        panel_rect = pygame.Rect(978, 12, WINDOW_WIDTH - 990, WINDOW_HEIGHT - 24)
        pygame.draw.rect(screen, PANEL_BG, panel_rect, border_radius=10)
        pygame.draw.rect(screen, CARD_BORDER, panel_rect, width=1, border_radius=10)

        px = panel_rect.x + 14
        pw = panel_rect.width - 28
        y = panel_rect.y + 14

        # Section 1: Brush Tools
        lbl = self.font_heading.render("Map Brushes", True, TEXT_PRIMARY)
        screen.blit(lbl, (px, y))
        seed_txt = self.font_small.render(f"Seed: {state.grid.seed}", True, TEXT_MUTED)
        screen.blit(seed_txt, (px + pw - seed_txt.get_width(), y + 2))
        y += 24

        tools = list(BrushTool)
        cols = 2
        btn_w = (pw - 8) // cols
        btn_h = 28
        for idx, tool in enumerate(tools):
            col = idx % cols
            row = idx // cols
            rect = pygame.Rect(px + col * (btn_w + 8), y + row * (btn_h + 6), btn_w, btn_h)
            self.tool_buttons[tool] = rect
            active = state.active_tool is tool
            fill = (44, 66, 94) if active else CARD_BG
            border = ACCENT_BLUE if active else CARD_BORDER
            pygame.draw.rect(screen, fill, rect, border_radius=6)
            pygame.draw.rect(screen, border, rect, width=2 if active else 1, border_radius=6)
            text = self.font_small.render(f"[{tool.hotkey}] {tool.label}", True, TEXT_PRIMARY)
            screen.blit(text, text.get_rect(center=rect.center))

        y += ((len(tools) + 1) // 2) * (btn_h + 6) + 8

        # Section 2: Run & Playback Controls
        lbl_run = self.font_heading.render("Run & Playback", True, TEXT_PRIMARY)
        screen.blit(lbl_run, (px, y))
        y += 22

        run_defs = [
            ("run_dijkstra", "[D] Dijkstra", ViewMode.DIJKSTRA),
            ("run_astar", "[A] A*", ViewMode.ASTAR),
            ("run_both", "[B] Both", ViewMode.BOTH),
        ]
        r_btn_w = (pw - 12) // 3
        for i, (key, caption, mode) in enumerate(run_defs):
            rect = pygame.Rect(px + i * (r_btn_w + 6), y, r_btn_w, 30)
            self.action_buttons[key] = rect
            active = state.view_mode is mode
            pygame.draw.rect(screen, (36, 70, 96) if active else CARD_BG, rect, border_radius=6)
            pygame.draw.rect(screen, ACCENT_BLUE if active else CARD_BORDER, rect, width=1, border_radius=6)
            txt = self.font_small.render(caption, True, TEXT_PRIMARY)
            screen.blit(txt, txt.get_rect(center=rect.center))
        y += 38

        pb_defs = [
            ("random_map", "[R] Random"),
            ("toggle_pause", "[Space] Resume" if state.paused else "[Space] Pause"),
            ("speed_down", "[-]"),
            ("speed_up", "[+]"),
        ]
        widths = [104, 134, 42, 42]
        cur_x = px
        for (key, caption), w in zip(pb_defs, widths):
            rect = pygame.Rect(cur_x, y, w, 28)
            self.action_buttons[key] = rect
            pygame.draw.rect(screen, CARD_BG, rect, border_radius=6)
            pygame.draw.rect(screen, CARD_BORDER, rect, width=1, border_radius=6)
            txt = self.font_small.render(caption, True, TEXT_PRIMARY)
            screen.blit(txt, txt.get_rect(center=rect.center))
            cur_x += w + 4
        y += 34

        speed_lbl = self.font_small.render(
            f"Animation Speed: {int(state.steps_per_second)} nodes/sec  •  {'PAUSED' if state.paused else 'LIVE'}",
            True,
            ACCENT_AMBER if state.paused else TEXT_MUTED,
        )
        screen.blit(speed_lbl, (px, y))
        y += 24

        # Section 3: Algorithm Comparison Cards
        lbl_cmp = self.font_heading.render("Comparison Metrics", True, TEXT_PRIMARY)
        screen.blit(lbl_cmp, (px, y))
        y += 24

        winner = self._determine_more_efficient(state.dijkstra_result, state.astar_result)
        card_h = 128
        self._draw_metric_card(
            screen,
            pygame.Rect(px, y, pw, card_h),
            "Dijkstra's Algorithm",
            state.dijkstra_result,
            is_winner=(winner == "Dijkstra"),
        )
        y += card_h + 10
        self._draw_metric_card(
            screen,
            pygame.Rect(px, y, pw, card_h),
            "A* (Manhattan Heuristic)",
            state.astar_result,
            is_winner=(winner == "A*"),
        )

    @staticmethod
    def _determine_more_efficient(
        d_res: SearchResult | None,
        a_res: SearchResult | None,
    ) -> str | None:
        """Return 'Dijkstra' or 'A*' for the algorithm expanding fewer nodes (tie-break: ms)."""
        if d_res is None or a_res is None:
            return None
        if d_res.nodes_expanded < a_res.nodes_expanded:
            return "Dijkstra"
        if a_res.nodes_expanded < d_res.nodes_expanded:
            return "A*"
        if d_res.runtime_ms < a_res.runtime_ms:
            return "Dijkstra"
        if a_res.runtime_ms < d_res.runtime_ms:
            return "A*"
        return None

    def _draw_metric_card(
        self,
        screen: pygame.Surface,
        rect: pygame.Rect,
        title: str,
        result: SearchResult | None,
        *,
        is_winner: bool,
    ) -> None:
        bg = EFFICIENCY_BG if is_winner else CARD_BG
        border = EFFICIENCY_BORDER if is_winner else CARD_BORDER
        pygame.draw.rect(screen, bg, rect, border_radius=8)
        pygame.draw.rect(screen, border, rect, width=2 if is_winner else 1, border_radius=8)

        x = rect.x + 12
        y = rect.y + 10
        title_surf = self.font_heading.render(title, True, TEXT_PRIMARY)
        screen.blit(title_surf, (x, y))

        if is_winner:
            badge = self.font_badge.render(" MORE EFFICIENT ", True, BG_COLOR)
            b_rect = badge.get_rect(topright=(rect.right - 10, y + 1))
            b_rect.inflate_ip(6, 4)
            pygame.draw.rect(screen, ACCENT_GREEN, b_rect, border_radius=4)
            screen.blit(badge, badge.get_rect(center=b_rect.center))

        y += 26
        if result is None:
            placeholder = self.font_body.render("Not run yet on current map.", True, TEXT_MUTED)
            screen.blit(placeholder, (x, y + 14))
            return

        if result.found:
            rows = [
                ("Nodes Expanded", f"{result.nodes_expanded}"),
                ("Path Length", f"{result.path_length} steps"),
                ("Path Cost", f"{result.cost}"),
                ("Runtime", f"{result.runtime_ms:.3f} ms"),
            ]
        else:
            rows = [
                ("Nodes Expanded", f"{result.nodes_expanded}"),
                ("Path Length", "No path"),
                ("Path Cost", "Unreachable"),
                ("Runtime", f"{result.runtime_ms:.3f} ms"),
            ]

        for label, val in rows:
            lbl_s = self.font_body.render(label, True, TEXT_MUTED)
            val_color = ACCENT_RED if (not result.found and label in ("Path Length", "Path Cost")) else TEXT_PRIMARY
            val_s = self.font_body.render(val, True, val_color)
            screen.blit(lbl_s, (x, y))
            screen.blit(val_s, (rect.right - 12 - val_s.get_width(), y))
            y += 22

    def _draw_help_overlay(self, screen: pygame.Surface) -> None:
        dim = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        dim.fill((8, 12, 18, 205))
        screen.blit(dim, (0, 0))

        modal = pygame.Rect(0, 0, 760, 560)
        modal.center = (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2)
        pygame.draw.rect(screen, PANEL_BG, modal, border_radius=12)
        pygame.draw.rect(screen, ACCENT_BLUE, modal, width=2, border_radius=12)

        x = modal.x + 28
        y = modal.y + 24
        heading = self.font_title.render("Pathfinding Lab — Controls & Guide", True, TEXT_PRIMARY)
        screen.blit(heading, (x, y))
        y += 38

        sections = [
            ("Weighted Terrain (4-directional moves, cost = cell entered)", [
                "[1] Grass = 1    [2] Sand = 3    [3] Water = 5    [4] Mountain = 8    [W] Wall = Impassable",
            ]),
            ("Editing Tools", [
                "S / G            Select Start / Goal placement tool (left-click grid to move)",
                "W, 1 - 4         Select Wall or Terrain brush (left-click & drag to paint)",
                "Right-click      Erase cells back to Grass (cost 1) while dragging",
                "R                Generate a new seeded random terrain map",
            ]),
            ("Algorithms & Animation", [
                "D                Run Dijkstra's algorithm (explores uniformly by lowest g-cost)",
                "A                Run A* search (uses admissible Manhattan heuristic, min step cost = 1)",
                "B                Run both side by side on synchronized grids and compare efficiency",
                "Space            Pause / resume animation",
                "+ / -            Increase / decrease search animation speed",
                "H / Esc          Toggle or close this help overlay",
            ]),
        ]

        for sec_title, lines in sections:
            sec_lbl = self.font_heading.render(sec_title, True, ACCENT_BLUE)
            screen.blit(sec_lbl, (x, y))
            y += 24
            for line in lines:
                line_surf = self.font_body.render(line, True, TEXT_PRIMARY)
                screen.blit(line_surf, (x + 8, y))
                y += 22
            y += 14

        footer = self.font_heading.render("Press H or Esc to close", True, ACCENT_AMBER)
        screen.blit(footer, footer.get_rect(centerx=modal.centerx, bottom=modal.bottom - 22))
