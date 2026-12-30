# Pacman Deep Q-Learning

A Pacman-style grid game where a bot learns to play using Deep Q-Learning (DQN). The bot collects apples, avoids wandering enemies, and can shoot enemies when it has ammo. A game window is rendered only every N episodes, which is good for performance.

## How the game works

- The map is a grid of 10x10 cells with brick walls (`pacman_map.py`).
- **Apples** give +1 score and +1 ammo (up to `MAX_AMMO`). A collected apple respawns on a random free cell.
- **Enemies** wander randomly, changing direction with a 30% chance each step and whenever they hit a wall.
- **Health** drops by 1 each time the bot touches an enemy. The episode ends when health reaches 0.
- **Shooting** is hitscan: the shot travels in a straight line and hits the first enemy in its path, stopping at walls. A killed enemy respawns elsewhere.

### Bot actions

Each step the bot picks one action: **move** or **shoot**, in one of four directions (up, down, left, right). Shooting is masked when the bot has no ammo.

## Project structure

| File | Purpose |
|---|---|
| `deep_q_pacman.py` | Entry point. Runs episodes, trains the bot, saves checkpoints |
| `deep_q_bot.py` | The DQN agent: state, action selection, replay memory, training |
| `pacman_map.py` | Map layout, walls, start positions, and the `DIST` lookup table |
| `entities.py` | `Brick`, `Apple`, and `Enemy` classes |
| `actions.py` | Move and shoot handlers that compute rewards |
| `renderer.py` | All pygame drawing (window, entities, stats, shot lines) |
| `config.py` | Reward values, colors, display settings, and file paths |
| `logger.py` | Appends one line per episode to the log file |
| `log_analyze.py` | Helper for analyzing the training log |

## Setup

Requires Python 3.10 or newer (the code uses `match` statements).

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Configuration (important)

**Before running, open `config.py` and change `save_dir` to a folder that already exists on your computer.** This is where the project saves its files, and it will not know where to save otherwise.

```python
save_dir = r"E:\projects\collage_pacman\logs"   # change this to your own folder
```

**Every run is saved to the logs.** Inside `save_dir` you will find:

- `episode_log.csv`: one line per episode with the episode number, steps survived, and score.
- `pacman_checkpoint.pt`: model weights and episode counter. Training resumes from it on the next run. Delete it to start from scratch.

### Starting from scratch

The `logs` folder is included with this project and already contains a saved training log and a trained model checkpoint. If you want to test the code from the beginning, with no logs and no saved model, simply delete everything **inside** the `logs` folder (keep the folder itself). The next run will start training from episode 1.

## Running

To run the project, run the script `deep_q_pacman.py`.