import os

from pacman_map import MAP_SIZE

# --- Rewards (shared) ---
R_STEP = -0.05
R_HIT = -10.0
R_DEATH = -10.0
R_DANGER = 0.5
DANGER_RADIUS = 5      # cells

# --- Rewards (move) ---
R_APPLE = 10.0
R_BUMP = -0.5
R_APPLE_PROGRESS = 0.3
R_ENEMY_PROGRESS = 0.4

# --- Rewards (shoot) ---
R_KILL = 5.0           # shot hit an enemy
R_MISS_NEAR = -1.0     # enemy was close and the shot missed
R_WASTED_SHOT = -0.2   # shot missed and no enemy was close (set 0 to disable)
R_NO_AMMO = -1.0       # tried to shoot with no ammo (masking normally prevents this)

# --- Display ---
SCALE = 2              # window = map size * SCALE
VIEW_SIZE = MAP_SIZE * SCALE
SHOT_LINE_STEPS = 2    # how many steps a shot line stays visible
RENDER_EVERY_N_EPISODES = 500
FRAME_TIME = 50

# --- Colors ---
RED = (255, 0, 0)
BROWN = (139, 69, 19)
BACKGROUND = (204, 204, 186)   # was WHITE
BLACK = (0, 0, 0)
GREEN = (0, 255, 0)
YELLOW = (255, 255, 9)
BLUE = (0, 90, 255)

# --- Paths ---
save_dir = r"E:\projects\collage-pacman\logs"
os.makedirs(save_dir, exist_ok=True)
checkpoint_path = os.path.join(save_dir, "pacman_checkpoint.pt")
log_path = os.path.join(save_dir, "episode_log.csv")