import random
from collections import deque
from enum import Enum

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from pacman_map import MAP_SIZE, DIST, MAX_DIST_NORM

torch.set_num_threads(1)

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
CELL = 10            # size of one grid cell in pixels
MAX_HEALTH = 5
MAX_AMMO = 3

NUM_MOVE_ACTIONS = 4
NUM_ACTIONS = 8      # 4 moves + 4 shoots

# State layout: [health, enemy_dist, apple_dist] + 4 * [blocked, d_enemy, d_apple]
#               + [ammo] + 4 * [enemy_in_line]
STATE_SIZE = 3 + 4 * 3 + 1 + 4   # = 20
AMMO_IDX = 3 + 4 * 3             # = 15, position of ammo in the state


class Direction(str, Enum):
    LEFT = "left"    # HL x-
    RIGHT = "right"  # HL x+
    UP = "up"        # HL y-
    DOWN = "down"    # HL y+


class ActionType(str, Enum):
    MOVE = "move"
    SHOOT = "shoot"


MOVE_DIRS = [Direction.LEFT, Direction.RIGHT, Direction.UP, Direction.DOWN]

# Unit step per direction
DIR_VECTORS = {
    Direction.LEFT: (-1, 0),
    Direction.RIGHT: (1, 0),
    Direction.UP: (0, -1),
    Direction.DOWN: (0, 1),
}


def in_bounds(x, y):
    return 0 <= x < MAP_SIZE and 0 <= y < MAP_SIZE


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------
class BotBrain(nn.Module):
    def __init__(self, input_size=STATE_SIZE, output_size=NUM_ACTIONS):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, output_size)

    def forward(self, x):
        # ReLU zeroes negative values, which lets stacked layers learn
        # IF/THEN-style logic instead of collapsing into plain linear math.
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


# --------------------------------------------------------------------------
# Replay buffer
# --------------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)  # oldest items drop off when full

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size=128):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


# --------------------------------------------------------------------------
# Bot
# --------------------------------------------------------------------------
class Bot:
    def __init__(self, enemies, apples, bricks, bot_x, bot_y, bot_dir):
        # Environment
        self.enemies = enemies
        self.apples = apples
        self.set_bricks(bricks)
        self.x = bot_x
        self.y = bot_y
        self.bot_dir = bot_dir
        self.is_blocked = False
        self.score = 0
        self.health = MAX_HEALTH
        self.ammo = 0

        # Actions: indices 0-3 move, 4-7 shoot (same direction order as MOVE_DIRS)
        self.actions = ([(ActionType.MOVE, d) for d in MOVE_DIRS] +
                        [(ActionType.SHOOT, d) for d in MOVE_DIRS])
        self.state_size = STATE_SIZE
        self.action_size = NUM_ACTIONS

        # DQN
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.brain = BotBrain(self.state_size, self.action_size).to(self.device)
        self.target_brain = BotBrain(self.state_size, self.action_size).to(self.device)
        self.target_brain.load_state_dict(self.brain.state_dict())
        self.target_brain.eval()

        # Hyperparameters
        self.gamma = 0.99
        self.optimizer = optim.Adam(self.brain.parameters(), lr=0.001)
        self.memory = ReplayBuffer(capacity=100000)
        self.batch_size = 128
        self.eps = 1
        self.eps_decay = 0.98
        self.min_eps = 0.005

    # ---------------------------------------------------------------- setup
    def set_bricks(self, bricks):
        self.bricks = bricks
        self.brick_set = {(b.x, b.y) for b in bricks}

    def restart(self, enemies, apples, bricks, x, y):
        self.enemies = enemies
        self.apples = apples
        self.set_bricks(bricks)
        self.x = x
        self.y = y
        self.bot_dir = Direction.LEFT
        self.score = 0
        self.health = MAX_HEALTH
        self.ammo = 0
        self.is_blocked = False

    # ---------------------------------------------------------------- state
    def get_state(self):
        close_enemy = self.closest_object(self.enemies)
        close_apple = self.closest_object(self.apples)
        ex, ey = close_enemy.x, close_enemy.y
        ax, ay = close_apple.x, close_apple.y

        cur_dist_enemy = DIST[self.x, self.y][ex, ey]
        cur_dist_apple = DIST[self.x, self.y][ax, ay]

        state = [
            self.health / MAX_HEALTH,
            cur_dist_enemy / MAX_DIST_NORM,
            cur_dist_apple / MAX_DIST_NORM,
        ]

        # Movement features
        for direction in MOVE_DIRS:
            nx, ny = self.simulate_move(CELL, CELL, direction)
            blocked = 1 if (nx, ny) == (self.x, self.y) else 0
            d_enemy = DIST[nx, ny][ex, ey] - cur_dist_enemy
            d_apple = DIST[nx, ny][ax, ay] - cur_dist_apple
            state += [blocked, d_enemy, d_apple]

        # Ammo + line of fire (order matches the shoot actions)
        state.append(self.ammo / MAX_AMMO)
        state += [self.enemy_in_line(d) for d in MOVE_DIRS]

        return state

    def trace_shot(self, direction):
        """Hitscan from the bot in `direction`.

        Returns (enemy_or_None, (end_x, end_y)): the first enemy hit and the last
        cell the shot reached (the enemy's cell, or the last free cell before a wall).
        Used by BOTH the state (enemy_in_line) and the game's shoot logic,
        so what the agent sees always matches what a shot actually does.
        """
        vx, vy = DIR_VECTORS[Direction(direction)]
        enemy_at = {(e.x, e.y): e for e in self.enemies}

        end = (self.x, self.y)
        x, y = self.x + vx * CELL, self.y + vy * CELL
        while in_bounds(x, y) and (x, y) not in self.brick_set:
            end = (x, y)
            if (x, y) in enemy_at:
                return enemy_at[(x, y)], end
            x, y = x + vx * CELL, y + vy * CELL
        return None, end

    def first_enemy_in_line(self, direction):
        """The first enemy a shot in `direction` would hit, else None."""
        return self.trace_shot(direction)[0]

    def enemy_in_line(self, direction):
        """1 if a shot in `direction` would hit an enemy, else 0 (state feature)."""
        return 1 if self.first_enemy_in_line(direction) is not None else 0

    def closest_object(self, objects):
        return min(objects, key=lambda o: DIST[self.x, self.y][o.x, o.y])

    # --------------------------------------------------------------- acting
    def update_decay(self):
        self.eps = max(self.min_eps, self.eps * self.eps_decay)

    def legal_action_count(self):
        """Shoot actions (indices 4-7) are only legal with ammo."""
        return self.action_size if self.ammo > 0 else NUM_MOVE_ACTIONS

    def select_action(self, state):
        n_legal = self.legal_action_count()

        # Exploration: random legal action
        if random.random() < self.eps:
            action_idx = random.randrange(n_legal)
            return action_idx, self.actions[action_idx]

        # Exploitation: best legal action (shoot actions are last, so slice them off)
        tensor_state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_vals = self.brain(tensor_state)[0, :n_legal]

        action_idx = int(torch.argmax(q_vals))
        return action_idx, self.actions[action_idx]

    # ------------------------------------------------------------- training
    def train_step(self):
        if len(self.memory) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # Q-value of the action that was actually taken -> [batch, 1]
        current_q = self.brain(states).gather(1, actions)

        with torch.no_grad():
            next_q = self.target_brain(next_states)  # [batch, 8]

            # Shooting is illegal in next states with no ammo: exclude from the max
            no_ammo = next_states[:, AMMO_IDX] <= 0
            next_q[no_ammo, NUM_MOVE_ACTIONS:] = float("-inf")

            max_next_q = next_q.max(1)[0].unsqueeze(1)
            target_q = rewards + (1 - dones) * self.gamma * max_next_q

        loss = F.mse_loss(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def update_target_brain(self):
        self.target_brain.load_state_dict(self.brain.state_dict())

    # -------------------------------------------------------------- movement
    def is_direction_blocked(self, direction):
        vx, vy = DIR_VECTORS[Direction(direction)]
        tx, ty = self.x + vx * CELL, self.y + vy * CELL
        return not in_bounds(tx, ty) or (tx, ty) in self.brick_set

    def check_bricks(self):
        vx, vy = DIR_VECTORS[Direction(self.bot_dir)]
        self.is_blocked = (self.x + vx * CELL, self.y + vy * CELL) in self.brick_set

    def move(self, dx, dy):
        """Moves in self.bot_dir (bounds-checked, does not check bricks)."""
        vx, vy = DIR_VECTORS[Direction(self.bot_dir)]
        nx, ny = self.x + vx * dx, self.y + vy * dy
        if in_bounds(nx, ny):
            self.x, self.y = nx, ny

    def simulate_move(self, dx, dy, direction):
        """Returns the position after moving, or the current one if blocked."""
        vx, vy = DIR_VECTORS[Direction(direction)]
        nx, ny = self.x + vx * dx, self.y + vy * dy
        if not in_bounds(nx, ny) or (nx, ny) in self.brick_set:
            return self.x, self.y
        return nx, ny

    # ----------------------------------------------------------- checkpoints
    def save_checkpoint(self, path, episode):
        torch.save({
            "brain": self.brain.state_dict(),
            "target_brain": self.target_brain.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "eps": self.eps,
            "episode": episode,
        }, path)

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.brain.load_state_dict(checkpoint["brain"])
        self.target_brain.load_state_dict(checkpoint["target_brain"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.eps = checkpoint["eps"]
        self.target_brain.eval()
        return checkpoint["episode"]