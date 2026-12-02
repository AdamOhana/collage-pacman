import pygame

from pacman_map import MAP_SIZE
from config import VIEW_SIZE, BACKGROUND, RED, BLUE, BLACK,FRAME_TIME

game_screen = None   # off-screen surface at map resolution
screen = None        # the real window (scaled up)
font = None
small_font = None
big_font = None


def init_renderer():
    global game_screen, screen, font, small_font, big_font
    pygame.init()
    game_screen = pygame.Surface((MAP_SIZE, MAP_SIZE))
    screen = pygame.display.set_mode((VIEW_SIZE, VIEW_SIZE))
    font = pygame.font.SysFont("Consolas", 26)
    small_font = pygame.font.SysFont("Consolas", 20)
    big_font = pygame.font.SysFont("Consolas", 40)


def draw_frame(bot, bricks, apples, enemies, shot_traces):
    # -== Draw background -==
    game_screen.fill(BACKGROUND)

    # -== Draw entities -==
    pygame.draw.rect(game_screen, RED, (bot.x, bot.y, 10, 10))
    for brick in bricks:
        brick.draw(game_screen)
    for apple in apples:
        apple.draw(game_screen)
    for enemy in enemies:
        enemy.draw(game_screen)

    # -== Draw recent shots (thin line from the bot to where the shot ended) -==
    for x1, y1, x2, y2, _ in shot_traces:
        pygame.draw.line(game_screen, BLUE, (x1, y1), (x2, y2), 1)

    # -== Scale up, then draw stats on the real window -==
    pygame.transform.scale(game_screen, (VIEW_SIZE, VIEW_SIZE), screen)
    screen.blit(font.render(f"health: {bot.health}", True, BLACK), (10, 10))
    screen.blit(font.render(f"score: {bot.score}", True, BLACK), (10, 40))
    screen.blit(font.render(f"ammo: {bot.ammo}", True, BLACK), (10, 70))

    pygame.display.flip()
    pygame.time.delay(FRAME_TIME)


def draw_game_over(score):
    screen.blit(big_font.render("GAME OVER", True, BLACK), (40, 100))
    screen.blit(small_font.render(f"FINAL SCORE: {score}", True, BLACK), (60, 140))
    screen.blit(small_font.render("wait 1 second", True, BLACK), (40, 160))
    pygame.display.flip()
    pygame.time.delay(500)