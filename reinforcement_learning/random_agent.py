import csv
import random
import time
from datetime import datetime
from pathlib import Path

from environment import VizDoomEnv



results_dir = Path(__file__).resolve().parent / "results"
results_dir.mkdir(exist_ok=True)

csv_path = results_dir / "random_results.csv"

metrics_path = results_dir / "random_metrics.csv"




date_execution = datetime.now().isoformat(timespec="seconds")

# Ajouter les noms des colonnes seulement si nécessaire
ajouter_entete = (
    not csv_path.exists() or csv_path.stat().st_size == 0
)

ajouter_entete_metrics = (
    not metrics_path.exists() or metrics_path.stat().st_size == 0
)

env = VizDoomEnv(visible=True)

try:
    with open(csv_path, "a", newline="", encoding="utf-8") as fichier, \
         open(metrics_path, "a", newline="", encoding="utf-8") as fichier_metrics:

        writer = csv.writer(fichier)
        metrics_writer = csv.writer(fichier_metrics)

        if ajouter_entete:
            writer.writerow([
                "date_execution",
                "episode",
                "total_reward"
            ])

        if ajouter_entete_metrics:
            metrics_writer.writerow([
                "date_execution",
                "episode",
                "kill_count",
                "success",
                "total_reward",
                "episode_tics",
                "timeout"
            ])

        for episode in range(5):
            observation = env.reset()

            print(
                "Forme :", observation.shape,
                "| Type :", observation.dtype,
                "| Min :", observation.min(),
                "| Max :", observation.max()
            )

            done = False
            total_reward = 0

            while not done:
                action = random.randrange(len(env.actions))
                observation, reward, done, infos = env.step(action)
                total_reward += reward

                time.sleep(0.02)

            stats = env.get_episode_stats()

            # Ancien CSV : format conservé
            writer.writerow([
                date_execution,
                episode + 1,
                total_reward
            ])

            # Nouveau CSV : statistiques détaillées
            metrics_writer.writerow([
                date_execution,
                episode + 1,
                stats["kill_count"],
                stats["success"],
                stats["total_reward"],
                stats["episode_tics"],
                stats["timeout"]
            ])

            fichier.flush()
            fichier_metrics.flush()

            print(
                f"Partie {episode + 1} : "
                f"éliminations = {stats['kill_count']} | "
                f"réussite = {stats['success']} | "
                f"récompense = {stats['total_reward']} | "
                f"durée = {stats['episode_tics']} tics | "
                f"timeout = {stats['timeout']}"
            )

    print(f"Résultats enregistrés dans : {csv_path}")
    print(f"Statistiques enregistrées dans : {metrics_path}")

finally:
    env.close()