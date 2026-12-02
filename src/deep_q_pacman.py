import pygame
import random
import time
import os

from deep_q_bot import Bot, Direction, ActionType, MAX_AMMO
from pacman_map import BRICKS, BOT_START, ENEMY_STARTS, APPLE_STARTS
from logger import log_episode
from entities import Brick, Apple, Enemy
from actions import handle_move, handle_shoot
from renderer import init_renderer, draw_frame, draw_game_over
from config import (
    RENDER_EVERY_N_EPISODES,
    checkpoint_path, R_STEP, R_HIT, R_DEATH
)

init_renderer()

# Handle Game over
def game_over(score, steps, episode, shots, kills):
    draw_game_over(score)
    # Log episode
    log_episode(episode, steps, score, shots, kills)


# Track progress
episode_num = 0
episode_steps = 0
bot = Bot([], [], [], 20, 40, Direction.LEFT)

if os.path.exists(checkpoint_path):
    episode_num = bot.load_checkpoint(checkpoint_path)
    print(f"Loaded checkpoint from episode {episode_num}")


# ==========================================================================
# Action handlers: each returns (reward, hits_taken, killed_enemy)
# ==========================================================================
# Recent shots to draw: [x1, y1, x2, y2, steps_left]
SHOT_LINE_STEPS = 2
shot_traces = []



def start_game():
    # === Game state ===
    ep_start = time.perf_counter()
    train_time = 0
    shots = 0
    kills = 0
    shot_traces.clear()

    bricks = [Brick(x, y) for x, y in BRICKS]
    apples_arr = [Apple(x, y) for x, y in APPLE_STARTS]
    enemies_arr = [Enemy(x, y, d, False) for x, y, d in ENEMY_STARTS]
    bot.restart(enemies_arr, apples_arr, bricks, BOT_START[0], BOT_START[1])
    # Reset/increment tracking vars
    global episode_num
    global episode_steps
    episode_steps = 0
    episode_num += 1
    should_render = (episode_num % RENDER_EVERY_N_EPISODES == 0)

    if episode_num % 10 == 0:
        bot.update_target_brain()

    # === Game loop ===
    running = True
    while running:

        episode_steps += 1
        # -== Handle events -==
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # ==========================================================
        # Choose action: (index, (ActionType, Direction))
        # ==========================================================
        state = bot.get_state()
        action_idx, (action_type, direction) = bot.select_action(state)

        # ==========================================================
        # Execute action and compute its reward
        # ==========================================================
        if action_type == ActionType.MOVE:
            reward, hits, killed = handle_move(bot, direction, apples_arr, enemies_arr)
        else:
            reward, hits, killed = handle_shoot(bot, direction, apples_arr, enemies_arr, bricks, shot_traces)
            shots += 1
            kills += killed

        reward += R_STEP

        # World update + reward update
        # Handle enemies movement
        for enemy in enemies_arr:
            if random.randint(1, 100) <= 30:
                enemy.switch_direction()
            enemy.check_bricks(bricks)

            while enemy.is_blocked:
                enemy.switch_direction()
                enemy.check_bricks(bricks)
            enemy.move(10, 10)

        # Enemies that walked into the bot
        for enemy in enemies_arr:
            if enemy.handle_collision(bot.x, bot.y, bricks, apples_arr):
                hits += 1

        # Pick up apple if possible (each apple also gives 1 ammo)
        for apple in apples_arr:
            if apple.handle_collision(bot.x, bot.y, bricks, apples_arr):
                bot.score += 1
                bot.ammo = min(MAX_AMMO, bot.ammo + 1)

        # One penalty value for every hit
        reward += R_HIT * hits
        bot.health -= hits
        if bot.health <= 0:
            reward += R_DEATH

        # ==========================================================
        # Memory
        # ==========================================================
        new_state = bot.get_state()
        done = 1 if bot.health <= 0 else 0
        bot.memory.push(state, action_idx, reward, new_state, done)

        # ==========================================================
        # Learning
        # ==========================================================
        if episode_steps % 4 == 0:
            t0 = time.perf_counter()
            bot.train_step()
            train_time += time.perf_counter() - t0

        if episode_steps > 0 and episode_steps % 1000 == 0:
            bot.update_target_brain()

        # ==========================================================
        # Drawing + Game over
        # ==========================================================

        if should_render:
            draw_frame(bot, bricks, apples_arr, enemies_arr, shot_traces)

        # Age shot lines: each one is drawn for SHOT_LINE_STEPS steps, then removed
        for trace in shot_traces:
            trace[4] -= 1
        shot_traces[:] = [t for t in shot_traces if t[4] > 0]


        if bot.health <= 0:
            bot.update_decay()
            running = False

            log_episode(episode_num, episode_steps, bot.score, shots, kills)
            total = time.perf_counter() - ep_start
            print(
                f"ep {episode_num} steps {episode_steps} score {bot.score} "
                f"shots {shots} kills {kills} "
                f"total {total:.2f}s train {train_time:.2f}s ({100 * train_time / total:.0f}%) "
                f"render={should_render}")
            bot.save_checkpoint(checkpoint_path, episode_num)
            return True


keep_playing = True
while keep_playing:
    keep_playing = start_game()

pygame.quit()
