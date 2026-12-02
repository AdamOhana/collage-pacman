from config import log_path


def log_episode(episode_num, steps, score, shots, kills, filename=log_path):
    try:
        with open(filename, "a") as f:
            f.write(f"episode: {episode_num}, steps: {steps}, score: {score}, shots: {shots}, kills: {kills}\n")
    except PermissionError:
        print(f"log locked, skipped episode {episode_num}")