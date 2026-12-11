"""Interactive Pygame application loop, input handling, and animation controller."""

from __future__ import annotations

import pygame

from pathfinding_lab.algorithms import a_star, dijkstra
from pathfinding_lab.grid import Coord, Grid, Terrain
from pathfinding_lab.render import (
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
    AlgorithmPlayback,
    BrushTool,
    RenderState,
    Renderer,
    ViewMode,
)


class PathfindingGame:
    """Manages state, user input, algorithm execution, and rendering."""

    def __init__(self, rows: int = 20, cols: int = 30, initial_seed: int = 42) -> None:
        self.rows = rows
        self.cols = cols
        self._seed_counter = initial_seed
        self.grid: Grid = Grid.random_map(rows=rows, cols=cols, seed=self._seed_counter)

        self.view_mode: ViewMode = ViewMode.EDIT
        self.active_tool: BrushTool = BrushTool.WALL
        self.paused: bool = False
        self.steps_per_second: float = 45.0
        self.show_help: bool = False
        self.hovered_cell: Coord | None = None
        self.status_message: str = "Paint terrain or press D / A / B to run pathfinding"

        self.dijkstra_result = None
        self.astar_result = None
        self.dijkstra_playback: AlgorithmPlayback | None = None
        self.astar_playback: AlgorithmPlayback | None = None

        self._dragging_button: int | None = None
        self._last_painted_cell: Coord | None = None

    def run(self) -> None:
        """Start the Pygame event and render loop."""
        pygame.init()
        pygame.display.set_caption("Pathfinding Lab — Dijkstra vs A*")
        screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        clock = pygame.time.Clock()
        renderer = Renderer()

        running = True
        while running:
            dt = min(clock.tick(60) / 1000.0, 0.1)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if not self._handle_keydown(event):
                        running = False
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    self._handle_mouse_down(event, renderer)
                elif event.type == pygame.MOUSEBUTTONUP:
                    if event.button == self._dragging_button:
                        self._dragging_button = None
                        self._last_painted_cell = None
                elif event.type == pygame.MOUSEMOTION:
                    self._handle_mouse_motion(event, renderer)

            if not self.paused and not self.show_help:
                self._update_animations(dt)

            state = RenderState(
                grid=self.grid,
                view_mode=self.view_mode,
                active_tool=self.active_tool,
                paused=self.paused,
                steps_per_second=self.steps_per_second,
                show_help=self.show_help,
                hovered_cell=self.hovered_cell,
                dijkstra_result=self.dijkstra_result,
                astar_result=self.astar_result,
                dijkstra_playback=self.dijkstra_playback,
                astar_playback=self.astar_playback,
                status_message=self.status_message,
            )
            renderer.draw(screen, state)
            pygame.display.flip()

        pygame.quit()

    def _update_animations(self, dt: float) -> None:
        if self.view_mode is ViewMode.DIJKSTRA and self.dijkstra_playback is not None:
            self.dijkstra_playback.advance(dt, self.steps_per_second)
            if self.dijkstra_playback.done:
                self.status_message = (
                    f"Dijkstra finished (cost {self.dijkstra_result.cost})"
                    if self.dijkstra_result and self.dijkstra_result.found
                    else "Dijkstra finished: No path exists"
                )
        elif self.view_mode is ViewMode.ASTAR and self.astar_playback is not None:
            self.astar_playback.advance(dt, self.steps_per_second)
            if self.astar_playback.done:
                self.status_message = (
                    f"A* finished (cost {self.astar_result.cost})"
                    if self.astar_result and self.astar_result.found
                    else "A* finished: No path exists"
                )
        elif self.view_mode is ViewMode.BOTH:
            if self.dijkstra_playback is not None:
                self.dijkstra_playback.advance(dt, self.steps_per_second)
            if self.astar_playback is not None:
                self.astar_playback.advance(dt, self.steps_per_second)
            if (
                self.dijkstra_playback is not None
                and self.astar_playback is not None
                and self.dijkstra_playback.done
                and self.astar_playback.done
            ):
                self.status_message = (
                    f"Comparison complete (cost {self.astar_result.cost})"
                    if self.astar_result and self.astar_result.found
                    else "Comparison complete: No path exists"
                )

    def _handle_keydown(self, event: pygame.event.Event) -> bool:
        key = event.key

        if key == pygame.K_h:
            self.show_help = not self.show_help
            return True

        if key == pygame.K_ESCAPE:
            if self.show_help:
                self.show_help = False
                return True
            return False

        # While help modal is open, ignore grid/algorithm hotkeys until dismissed.
        if self.show_help:
            return True

        tool_keys: dict[int, BrushTool] = {
            pygame.K_s: BrushTool.START,
            pygame.K_g: BrushTool.GOAL,
            pygame.K_w: BrushTool.WALL,
            pygame.K_1: BrushTool.GRASS,
            pygame.K_KP1: BrushTool.GRASS,
            pygame.K_2: BrushTool.SAND,
            pygame.K_KP2: BrushTool.SAND,
            pygame.K_3: BrushTool.WATER,
            pygame.K_KP3: BrushTool.WATER,
            pygame.K_4: BrushTool.MOUNTAIN,
            pygame.K_KP4: BrushTool.MOUNTAIN,
        }
        if key in tool_keys:
            self.active_tool = tool_keys[key]
            self.status_message = f"Tool: {self.active_tool.label}"
            return True

        if key == pygame.K_r:
            self._generate_random_map()
        elif key == pygame.K_d:
            self._run_dijkstra()
        elif key == pygame.K_a:
            self._run_astar()
        elif key == pygame.K_b:
            self._run_both()
        elif key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
            self._adjust_speed(1.5)
        elif key in (pygame.K_MINUS, pygame.K_UNDERSCORE, pygame.K_KP_MINUS):
            self._adjust_speed(1.0 / 1.5)

        return True

    def _handle_mouse_down(self, event: pygame.event.Event, renderer: Renderer) -> None:
        if self.show_help:
            # Clicking outside or anywhere dismisses help if left click on modal close isn't needed.
            if event.button == 1:
                self.show_help = False
            return

        pos = event.pos
        if event.button == 1:
            for tool, rect in renderer.tool_buttons.items():
                if rect.collidepoint(pos):
                    self.active_tool = tool
                    self.status_message = f"Tool: {tool.label}"
                    return

            for action, rect in renderer.action_buttons.items():
                if rect.collidepoint(pos):
                    self._trigger_action(action)
                    return

        if event.button in (1, 3):
            coord = self._coord_from_pos(pos, renderer)
            if coord is not None:
                self._dragging_button = event.button
                self._apply_paint(coord, erase=(event.button == 3))

    def _handle_mouse_motion(self, event: pygame.event.Event, renderer: Renderer) -> None:
        coord = self._coord_from_pos(event.pos, renderer)
        self.hovered_cell = coord
        if self._dragging_button in (1, 3) and coord is not None and coord != self._last_painted_cell:
            self._apply_paint(coord, erase=(self._dragging_button == 3))

    @staticmethod
    def _coord_from_pos(pos: tuple[int, int], renderer: Renderer) -> Coord | None:
        for vp in renderer.grid_viewports:
            cell = vp.cell_at_pixel(pos)
            if cell is not None:
                return cell
        return None

    def _apply_paint(self, coord: Coord, *, erase: bool) -> None:
        self._last_painted_cell = coord
        changed = False

        if erase:
            if self.grid.get_terrain(coord) is not Terrain.GRASS:
                self.grid.set_terrain(coord, Terrain.GRASS)
                changed = True
        elif self.active_tool is BrushTool.START:
            if coord != self.grid.goal and coord != self.grid.start:
                self.grid.set_start(coord)
                changed = True
        elif self.active_tool is BrushTool.GOAL:
            if coord != self.grid.start and coord != self.grid.goal:
                self.grid.set_goal(coord)
                changed = True
        else:
            terrain = self.active_tool.to_terrain()
            if terrain is not None and self.grid.set_terrain(coord, terrain):
                changed = True

        if changed:
            self._invalidate_results()

    def _invalidate_results(self) -> None:
        self.dijkstra_result = None
        self.astar_result = None
        self.dijkstra_playback = None
        self.astar_playback = None
        self.view_mode = ViewMode.EDIT
        self.status_message = "Map edited — press D, A, or B to run"

    def _trigger_action(self, action: str) -> None:
        if action == "help":
            self.show_help = not self.show_help
        elif action == "run_dijkstra":
            self._run_dijkstra()
        elif action == "run_astar":
            self._run_astar()
        elif action == "run_both":
            self._run_both()
        elif action == "random_map":
            self._generate_random_map()
        elif action == "toggle_pause":
            self.paused = not self.paused
        elif action == "speed_up":
            self._adjust_speed(1.5)
        elif action == "speed_down":
            self._adjust_speed(1.0 / 1.5)

    def _adjust_speed(self, factor: float) -> None:
        self.steps_per_second = max(5.0, min(600.0, round(self.steps_per_second * factor)))

    def _generate_random_map(self) -> None:
        self._seed_counter += 1
        self.grid = Grid.random_map(rows=self.rows, cols=self.cols, seed=self._seed_counter)
        self._invalidate_results()
        self.status_message = f"Generated random map (seed {self._seed_counter})"

    def _run_dijkstra(self) -> None:
        self.dijkstra_result = dijkstra(self.grid, record_frontier=True)
        self.dijkstra_playback = AlgorithmPlayback(result=self.dijkstra_result)
        self.view_mode = ViewMode.DIJKSTRA
        self.paused = False
        self.status_message = "Animating Dijkstra's algorithm..."

    def _run_astar(self) -> None:
        self.astar_result = a_star(self.grid, record_frontier=True)
        self.astar_playback = AlgorithmPlayback(result=self.astar_result)
        self.view_mode = ViewMode.ASTAR
        self.paused = False
        self.status_message = "Animating A* (Manhattan heuristic)..."

    def _run_both(self) -> None:
        self.dijkstra_result = dijkstra(self.grid, record_frontier=True)
        self.astar_result = a_star(self.grid, record_frontier=True)
        self.dijkstra_playback = AlgorithmPlayback(result=self.dijkstra_result)
        self.astar_playback = AlgorithmPlayback(result=self.astar_result)
        self.view_mode = ViewMode.BOTH
        self.paused = False
        self.status_message = "Animating Dijkstra vs A* side by side..."
