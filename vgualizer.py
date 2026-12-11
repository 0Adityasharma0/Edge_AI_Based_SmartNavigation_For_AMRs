"""Live 2D visualiser for the SIH26123 warehouse simulation.

Put this file next to main.py (inside the sih26123 folder), then run from the
folder that CONTAINS sih26123:

    pip install pygame
    python -m sih26123.visualize

Controls:
    SPACE  pause / resume          RIGHT  step one tick (when paused)
    UP     faster                  DOWN   slower
    R      restart                 Q/ESC  quit
"""

from __future__ import annotations

import sys
from collections import deque
from typing import Deque, Dict, List, Tuple

import pygame

from main import (
    build_bus_and_robots,
    build_dynamic_schedule,
    build_tasks,
    build_warehouse,
)
from sih26123.planning.astar import astar
from sih26123.simulation.events import EventType
from sih26123.simulation.simulator import Simulator
from sih26123.simulation.warehouse import CellType

CELL = 60
MARGIN = 20
PANEL_W = 380
MAX_TICKS = 80
SEED = 7
TICK_MS_OPTIONS = [1200, 800, 500, 250, 120]

ROBOT_COLORS = {"A": (230, 120, 40), "B": (50, 120, 200), "C": (140, 80, 190)}
BG = (30, 34, 40)
FREE = (245, 243, 236)
WALL = (70, 75, 85)
PICKUP = (190, 230, 190)
DROPOFF = (190, 215, 245)
CHARGING = (250, 232, 160)
TEXT = (235, 235, 235)
DIM = (150, 155, 165)


def new_sim():
    warehouse = build_warehouse()
    robots, bus = build_bus_and_robots(warehouse)
    tasks = build_tasks()
    sim = Simulator(
        warehouse, robots, tasks,
        dynamic_schedule=build_dynamic_schedule(), seed=SEED, message_bus=bus,
    )

    def planner(_robot, start, goal):
        return astar(start, goal, warehouse.width, warehouse.height, warehouse.is_traversable)

    sim.set_path_planner(planner)
    for task_id, robot_id in (("T1", "A"), ("T2", "B"), ("T3", "C")):
        sim.assign_task(task_id, robot_id)
    return sim, warehouse, robots, tasks


def describe(event):
    """Return a short feed line for interesting events, else None."""
    t, d = event.event_type, event.data
    rid = d.get("robot_id")
    if t is EventType.ROBOT_REROUTED:
        return f"{rid} rerouted (peer {d.get('peer_id')})"
    if t is EventType.ROBOT_WAITING:
        return f"{rid} waiting ({d.get('reason', 'blocked')})"
    if t is EventType.TASK_PICKED_UP:
        return f"{rid} picked up {d.get('task_id')}"
    if t is EventType.TASK_COMPLETED:
        return f"{rid} completed {d.get('task_id')}"
    if t is EventType.OBSTACLE_ADDED:
        return f"obstacle appeared at {tuple(d.get('position', ()))}"
    if t is EventType.OBSTACLE_REMOVED:
        return f"obstacle cleared at {tuple(d.get('position', ()))}"
    if t is EventType.ROBOT_ARRIVED:
        return f"{rid} arrived at {tuple(d.get('position', ()))}"
    return None


def main() -> None:
    pygame.init()
    sim, warehouse, robots, tasks = new_sim()
    grid_w, grid_h = warehouse.width * CELL, warehouse.height * CELL
    width = MARGIN * 2 + grid_w + PANEL_W
    height = max(MARGIN * 2 + grid_h, 640)
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("SIH26123 warehouse simulation")
    font = pygame.font.SysFont("consolas", 18)
    small = pygame.font.SysFont("consolas", 15)
    big = pygame.font.SysFont("consolas", 26, bold=True)
    clock = pygame.time.Clock()

    def cell_rect(x, y):
        return pygame.Rect(MARGIN + x * CELL, MARGIN + y * CELL, CELL, CELL)

    def center(pos):
        return (MARGIN + pos[0] * CELL + CELL // 2, MARGIN + pos[1] * CELL + CELL // 2)

    def reset_state():
        return {
            "prev": {r.robot_id: r.position for r in robots},
            "trail": {r.robot_id: deque(maxlen=6) for r in robots},
            "feed": deque(maxlen=14),
            "waiting": set(),
            "conflict_cells": {},
            "flash": {},
            "finished": False,
        }

    st = reset_state()
    paused = False
    speed_idx = 2
    tick_start = pygame.time.get_ticks()

    def do_tick():
        nonlocal tick_start
        st["prev"] = {r.robot_id: r.position for r in robots}
        for r in robots:
            st["trail"][r.robot_id].append(r.position)
        events = sim.tick()
        now = pygame.time.get_ticks()
        st["waiting"] = set()
        for e in events:
            if e.event_type is EventType.ROBOT_WAITING:
                st["waiting"].add(e.data.get("robot_id"))
            elif e.event_type is EventType.CONFLICT_PREDICTED and e.data.get("cell"):
                st["conflict_cells"][tuple(e.data["cell"])] = now + 900
            elif e.event_type is EventType.ROBOT_REROUTED:
                st["flash"][e.data.get("robot_id")] = now + 700
            line = describe(e)
            if line:
                st["feed"].appendleft(f"[{e.tick:03d}] {line}")
        if sim._should_stop() or sim.tick_count >= MAX_TICKS:
            st["finished"] = True
        tick_start = now

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif ev.key == pygame.K_SPACE:
                    paused = not paused
                elif ev.key == pygame.K_UP:
                    speed_idx = min(len(TICK_MS_OPTIONS) - 1, speed_idx + 1)
                elif ev.key == pygame.K_DOWN:
                    speed_idx = max(0, speed_idx - 1)
                elif ev.key == pygame.K_RIGHT and paused and not st["finished"]:
                    do_tick()
                elif ev.key == pygame.K_r:
                    sim, warehouse, robots, tasks = new_sim()
                    st = reset_state()
                    paused = False
                    tick_start = pygame.time.get_ticks()

        now = pygame.time.get_ticks()
        tick_ms = TICK_MS_OPTIONS[speed_idx]
        if not paused and not st["finished"] and now - tick_start >= tick_ms:
            do_tick()
        progress = 1.0 if (paused or st["finished"]) else min(1.0, (now - tick_start) / tick_ms)

        screen.fill(BG)

        # --- grid ---
        obstacles = warehouse.dynamic_obstacle_positions()
        for y in range(warehouse.height):
            for x in range(warehouse.width):
                ct = warehouse.get_cell_type(x, y)
                color, label = FREE, ""
                if ct is CellType.OBSTACLE:
                    color = WALL
                elif ct is CellType.PICKUP:
                    color, label = PICKUP, "P"
                elif ct is CellType.DROPOFF:
                    color, label = DROPOFF, "D"
                elif ct is CellType.CHARGING:
                    color, label = CHARGING, "C"
                rect = cell_rect(x, y)
                pygame.draw.rect(screen, color, rect)
                pygame.draw.rect(screen, (200, 198, 190), rect, 1)
                if label:
                    img = font.render(label, True, (80, 90, 80))
                    screen.blit(img, (rect.x + 5, rect.y + 3))
                if (x, y) in obstacles:
                    pygame.draw.rect(screen, (200, 60, 60), rect.inflate(-10, -10))
                    pygame.draw.line(screen, (255, 255, 255), rect.inflate(-20, -20).topleft, rect.inflate(-20, -20).bottomright, 3)
                    pygame.draw.line(screen, (255, 255, 255), rect.inflate(-20, -20).topright, rect.inflate(-20, -20).bottomleft, 3)

        # predicted-conflict highlights
        for cell, until in list(st["conflict_cells"].items()):
            if until < now:
                del st["conflict_cells"][cell]
            else:
                pygame.draw.rect(screen, (230, 60, 60), cell_rect(*cell), 4)

        # --- robots ---
        for r in robots:
            color = ROBOT_COLORS.get(r.robot_id, (100, 100, 100))
            for tpos in st["trail"][r.robot_id]:
                pygame.draw.circle(screen, color, center(tpos), 6)
            p0, p1 = st["prev"].get(r.robot_id, r.position), r.position
            cx = center(p0)[0] + (center(p1)[0] - center(p0)[0]) * progress
            cy = center(p0)[1] + (center(p1)[1] - center(p0)[1]) * progress
            if st["flash"].get(r.robot_id, 0) > now:
                pygame.draw.circle(screen, (255, 230, 80), (int(cx), int(cy)), 31, 4)
            pygame.draw.circle(screen, color, (int(cx), int(cy)), 23)
            pygame.draw.circle(screen, (255, 255, 255), (int(cx), int(cy)), 23, 2)
            letter = big.render(r.robot_id, True, (255, 255, 255))
            screen.blit(letter, letter.get_rect(center=(int(cx), int(cy))))
            if r.robot_id in st["waiting"]:
                wt = small.render("waiting", True, (200, 40, 40))
                screen.blit(wt, wt.get_rect(center=(int(cx), int(cy) + 36)))

        # --- side panel ---
        x0 = MARGIN * 2 + grid_w
        y = MARGIN

        def line(text, color=TEXT, f=font, gap=24):
            nonlocal y
            screen.blit(f.render(text, True, color), (x0, y))
            y += gap

        line("SIH26123 simulation", f=big, gap=38)
        state = "FINISHED" if st["finished"] else ("PAUSED" if paused else "RUNNING")
        line(f"tick {sim.tick_count:03d}   {state}")
        line(f"speed {speed_idx + 1}/{len(TICK_MS_OPTIONS)}", DIM, gap=30)
        line("Tasks", (230, 190, 90))
        for t in tasks:
            line(f"{t.task_id} {t.status.value:10s} {t.phase.value:8s} {t.assigned_robot}", TEXT, small, 20)
        y += 10
        line("Robots", (230, 190, 90))
        for r in robots:
            line(f"{r.robot_id} {str(r.position):9s} {r.status.value:8s} {r.battery:5.0f}", TEXT, small, 20)
        y += 10
        line("Recent events", (230, 190, 90))
        for text in st["feed"]:
            line(text[:44], DIM, small, 19)
        hint = "SPACE pause  RIGHT step  UP/DOWN speed  R restart"
        screen.blit(small.render(hint, True, DIM), (x0, height - 28))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
