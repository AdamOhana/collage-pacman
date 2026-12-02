import random
import pygame
from pacman_map import MAP_SIZE, GRID, CELL
from config import BROWN, YELLOW, GREEN


def random_free_cell(bricks, apples):
    """Return a random (x, y) cell that holds no brick and no apple."""
    taken = {(b.x, b.y) for b in bricks} | {(a.x, a.y) for a in apples}
    while True:
        pos = (random.randint(0, GRID - 1) * CELL,
               random.randint(0, GRID - 1) * CELL)
        if pos not in taken:
            return pos


class Brick:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def draw(self, surface):
        pygame.draw.rect(surface, BROWN, (self.x, self.y, 10, 10))


class Respawnable:
    def random_tp(self, bricks, apples):
        self.x, self.y = random_free_cell(bricks, apples)

    def handle_collision(self, x1, y1, bricks, apples):
        if x1 == self.x and y1 == self.y:
            self.random_tp(bricks, apples)
            return True
        return False


class Apple(Respawnable):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def draw(self, surface):
        pygame.draw.rect(surface, GREEN, (self.x, self.y, 10, 10))


class Enemy(Respawnable):
    def __init__(self, x, y, direction, is_blocked):
        self.x = x
        self.y = y
        self.direction = direction
        self.is_blocked = is_blocked

    def draw(self, surface):
        pygame.draw.rect(surface, YELLOW, (self.x, self.y, 10, 10))

    def move(self, dx, dy):
        match self.direction:
            case "right":
                if self.x + dx < MAP_SIZE:
                    self.x += dx
            case "left":
                if self.x - dx >= 0:
                    self.x -= dx
            case "up":
                if self.y - dy >= 0:
                    self.y -= dy
            case "down":
                if self.y + dy < MAP_SIZE:
                    self.y += dy

    def check_bricks(self, bricks):
        for brick in bricks:
            match self.direction:
                case "up":
                    if self.x == brick.x and self.y - 10 == brick.y:
                        self.is_blocked = True
                        return
                case "down":
                    if self.x == brick.x and self.y + 10 == brick.y:
                        self.is_blocked = True
                        return
                case "left":
                    if self.x - 10 == brick.x and self.y == brick.y:
                        self.is_blocked = True
                        return
                case "right":
                    if self.x + 10 == brick.x and self.y == brick.y:
                        self.is_blocked = True
                        return
        self.is_blocked = False

    def switch_direction(self):
        self.direction = random.choice(("up", "down", "left", "right"))