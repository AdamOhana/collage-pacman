"""Pacman-style map, 30x30 cells (300x300 px). 1 cell = 10 px.
# = brick, . = open floor. Outer edge is fully closed.
"""

from collections import deque

CELL = 10

MAP = [
    "##############################",
    "#.............##.............#",
    "#.####.#####..##..#####.####.#",
    "#.####.#####..##..#####.####.#",
    "#.####.#####..##..#####.####.#",
    "#............................#",
    "#.####.##.##########.##.####.#",
    "#.####.##.##########.##.####.#",
    "#......##.....##.....##......#",
    "#.####.##.....##.....##.####.#",
    "#.####.##.....##.....##.####.#",
    "#............................#",
    "#.####.##.####..####.##.####.#",
    "#.####.##.#........#.##.####.#",
    "#.####.##.#........#.##.####.#",
    "#.####.##.#........#.##.####.#",
    "#.####.##.#........#.##.####.#",
    "#.####.##.####..####.##.####.#",
    "#............................#",
    "#.####.##.....##.....##.####.#",
    "#.####.##.....##.....##.####.#",
    "#......##.....##.....##......#",
    "#.####.##.##########.##.####.#",
    "#.####.##.##########.##.####.#",
    "#............................#",
    "#.####.#####..##..#####.####.#",
    "#.####.#####..##..#####.####.#",
    "#.####.#####..##..#####.####.#",
    "#.............##.............#",
    "##############################",
]

GRID = len(MAP)                  # cells per side
assert all(len(r) == GRID for r in MAP), "map must be square"
MAP_SIZE = GRID * CELL           # world size in pixels (300 for a 30x30 map)
MAX_DIST = 2 * MAP_SIZE          # larger than any Manhattan distance on the map
MAX_DIST_NORM = MAX_DIST / CELL         # normal distance

# All positions below are in pixels (cell * 10)
BRICKS = [(x * CELL, y * CELL) for y, row in enumerate(MAP) for x, c in enumerate(row) if c == "#"]

BOT_START = (140, 240)


ENEMY_STARTS = [  # inside the center box
    (120, 140, "up"),
    (170, 140, "down"),
    (120, 150, "left"),
    (170, 150, "right"),
]

APPLE_STARTS = [
    (10, 10),
    (280, 10),
    (10, 280),
    (280, 280),
    (60, 110),
    (230, 110),
    (60, 180),
    (230, 180),
]

# Fail fast if an edited map leaves a spawn on a wall or out of bounds
_walls = set(BRICKS)

for _p in [BOT_START] + [(x, y) for x, y, _ in ENEMY_STARTS] + APPLE_STARTS:
    assert _p not in _walls and 0 <= _p[0] < MAP_SIZE and 0 <= _p[1] < MAP_SIZE, f"bad spawn {_p}"


OPEN = [(x, y) for y in range(0, MAP_SIZE, CELL)
               for x in range(0, MAP_SIZE, CELL) if (x, y) not in _walls]

"""this function combined with the for loop below preforms a BFS search from every non wall cell to every other non wall cell
    dist is a dictionary of (x, y) : (distance from starting cell)
    input: starting cell
    output: a dictionary of every cell and it's distance from start"""
def bfs_from(start):
    dist = {start: 0}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        for dx, dy in ((-10, 0), (10, 0), (0, -10), (0, 10)):
            n = (x + dx, y + dy)
            if n not in dist and n not in _walls and 0 <= n[0] < MAP_SIZE and 0 <= n[1] < MAP_SIZE:
                dist[n] = dist[(x, y)] + 1
                queue.append(n)
    return dist

DIST = {cell: bfs_from(cell) for cell in OPEN}
