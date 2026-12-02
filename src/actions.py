from config import *
from pacman_map import DIST, CELL


def danger_penalty(enemy_dist):
    """Penalty that grows as the nearest enemy gets closer than DANGER_RADIUS."""
    if enemy_dist < DANGER_RADIUS:
        return -R_DANGER * (DANGER_RADIUS - enemy_dist) / DANGER_RADIUS
    return 0.0


def handle_move(bot, direction, apples, enemies):
    # distances BEFORE the move
    here = DIST[(bot.x, bot.y)]
    apple_before = min(here[(a.x, a.y)] for a in apples)
    enemy_before = min(here[(e.x, e.y)] for e in enemies)

    bot.bot_dir = direction
    old_x, old_y = bot.x, bot.y
    bot.check_bricks()
    if not bot.is_blocked:
        bot.move(CELL, CELL)

    # distances AFTER the move
    there = DIST[(bot.x, bot.y)]
    apple_after = min(there[(a.x, a.y)] for a in apples)
    enemy_after = min(there[(e.x, e.y)] for e in enemies)

    reward = 0.0
    hits = 0

    if (bot.x, bot.y) == (old_x, old_y):
        reward += R_BUMP                                 # bumped into a wall

    if enemy_after == 0:
        hits += 1                                        # walked into an enemy
    else:
        if min(enemy_before, enemy_after) < DANGER_RADIUS:
            reward += R_ENEMY_PROGRESS * (enemy_after - enemy_before)
        reward += danger_penalty(enemy_after)

    if apple_after == 0:
        reward += R_APPLE
    else:
        reward += R_APPLE_PROGRESS * (apple_before - apple_after)

    return reward, hits, False


def handle_shoot(bot, direction, apples, enemies, bricks, shot_traces):
    # Safety net: select_action already masks shooting without ammo
    if bot.ammo <= 0:
        return R_NO_AMMO, 0, False

    bot.bot_dir = direction
    bot.ammo -= 1

    # Was an enemy close BEFORE the shot?
    here = DIST[(bot.x, bot.y)]
    enemy_nearby = min(here[(e.x, e.y)] for e in enemies) < DANGER_RADIUS

    # Hitscan: first enemy in the line of fire (stops at walls/edges)
    target, (end_x, end_y) = bot.trace_shot(direction)

    # Remember the shot so it can be drawn for the next few steps
    half = CELL // 2
    shot_traces.append([bot.x + half, bot.y + half, end_x + half, end_y + half, SHOT_LINE_STEPS])

    if target is not None:
        target.random_tp(bricks, apples)                 # respawn anywhere valid
        reward = R_KILL
        killed = True
    else:
        reward = R_MISS_NEAR if enemy_nearby else R_WASTED_SHOT
        killed = False

    # Danger is judged AFTER the shot (a killed enemy may now be far away)
    there = DIST[(bot.x, bot.y)]
    reward += danger_penalty(min(there[(e.x, e.y)] for e in enemies))

    return reward, 0, killed