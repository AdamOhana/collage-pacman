import statistics
import matplotlib.pyplot as plt
from config import log_path

window = 50
refresh_seconds = 30


def load_episodes(path):
    episodes = []
    with open(path, "r") as f:
        for line in f:
            try:
                parts = line.strip().split(",")
                episodes.append((
                    int(parts[0].split(":")[1]),  # episode
                    int(parts[1].split(":")[1]),  # steps
                    int(parts[2].split(":")[1]),  # score
                    int(parts[3].split(":")[1]),  # shots
                    int(parts[4].split(":")[1]),  # kills
                ))
            except (IndexError, ValueError):
                continue   # blank, legacy, or half-written line
    return episodes


def compute(episodes):
    num_metrics = 6
    labels = []
    med = [[] for _ in range(num_metrics)]
    avg = [[] for _ in range(num_metrics)]

    for i in range(window, len(episodes) + 1):
        chunk = episodes[i - window:i]
        series = (
            [e[1] for e in chunk],                              # Steps
            [e[2] for e in chunk],                              # Score
            [e[2] / e[1] for e in chunk if e[1]],               # Score/Step
            [e[3] for e in chunk],                              # Shots
            [e[4] for e in chunk],                              # Kills
            [e[4] / e[3] if e[3] > 0 else 0.0 for e in chunk],  # Kills/Shots (accuracy)
        )
        labels.append(chunk[-1][0])
        for k, s in enumerate(series):
            med[k].append(statistics.median(s))
            avg[k].append(statistics.mean(s))
    return labels, med, avg


names = ["Steps", "Score", "Score/Step", "Shots", "Kills", "Kills/Shots"]
colors = ["tab:blue", "tab:green", "tab:red", "tab:purple", "tab:orange", "tab:cyan"]

plt.ion()
fig, axes = plt.subplots(len(names), 1, figsize=(10, 16), sharex=True)

while plt.fignum_exists(fig.number):
    episodes = load_episodes(log_path)
    if len(episodes) >= window:
        labels, med, avg = compute(episodes)
        for k, ax in enumerate(axes):
            ax.clear()
            ax.plot(labels, avg[k], color=colors[k], alpha=0.35, linestyle="--", label="mean")
            ax.plot(labels, med[k], color=colors[k], label="median")
            ax.set_ylabel(f"{names[k]} (last {window})")
            ax.grid(True)
            ax.legend(loc="upper left")
        axes[0].set_title(f"Bot Learning Progress ({len(episodes)} episodes)")
        axes[-1].set_xlabel("Episode")
    plt.pause(refresh_seconds)
