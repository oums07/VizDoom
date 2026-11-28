#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from datetime import datetime
from pathlib import Path
import csv

from agent import DQNAgent
from environment import VizDoomEnv

# Modèle à évaluer
MODEL_VERSION = "dqn_v1"
MODEL_RUN_ID = "20261128_014058_668689"

# Paramètres de l'évaluation
NB_EPISODES = 250  # Test initial, puis passer à 250
VISIBLE = True

def main():

    project_dir = Path(__file__).resolve().parent

    models_dir = project_dir / "models"
    results_dir = project_dir / "results"

    results_dir.mkdir(parents=True, exist_ok=True)

    # Retrouver le modèle entraîné
    model_name = f"{MODEL_VERSION}_run_{MODEL_RUN_ID}"
    model_path = models_dir / f"{model_name}.pth"

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Modèle introuvable : {model_path}"
        )

    # Identifiant propre à cette évaluation
    eval_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    metrics_path = (
        results_dir /
        f"{model_name}_eval_{eval_id}_metrics.csv"
    )

    env = VizDoomEnv(visible=VISIBLE)

    try:
        # Créer l'agent avec le même nombre d'actions
        agent = DQNAgent(nb_actions=len(env.actions))

        # Charger le modèle entraîné
        agent.charger(str(model_path))

        # Désactiver complètement l'exploration
        agent.epsilon = 0.0

        # Mettre le réseau en mode évaluation
        agent.model.eval()
        agent.target_model.eval()

        print("Modèle chargé avec succès !")
        print(f"Modèle : {model_name}")
        print(f"Epsilon : {agent.epsilon}")
        print(f"Épisodes d'évaluation : {NB_EPISODES}")

        episode_metrics = []

        for episode in range(1, NB_EPISODES + 1):

            state = env.reset()
            done = False

            while not done:

                action = agent.choisir_action(state)

                next_state, reward, done, infos = env.step(action)

                state = next_state

            # Récupérer les statistiques de l'épisode
            stats = env.get_episode_stats()

            episode_metrics.append({
                "episode": episode,
                "kill_count": stats["kill_count"],
                "total_reward": stats["total_reward"],
                "episode_tics": stats["episode_tics"],
                "timeout": stats["timeout"],
                "shots_fired": stats["shots_fired"],
                "monster_position": stats["monster_position"],
                "epsilon": agent.epsilon
            })

            print(
                f"Episode {episode}/{NB_EPISODES} | "
                f"Kills: {stats['kill_count']} | "
                f"Reward: {stats['total_reward']:.2f} | "
                f"Tics: {stats['episode_tics']} | "
                f"Tirs: {stats['shots_fired']}"
            )

        # Écriture du CSV à la fin de l'évaluation
        colonnes = [
            "episode",
            "kill_count",
            "total_reward",
            "episode_tics",
            "timeout",
            "shots_fired",
            "monster_position",
            "epsilon"
        ]

        with open(
            metrics_path,
            "x",
            newline="",
            encoding="utf-8"
        ) as fichier:

            writer = csv.DictWriter(
                fichier,
                fieldnames=colonnes
            )

            writer.writeheader()
            writer.writerows(episode_metrics)

        # Bilan global
        success_rate = (
            sum(row["kill_count"] > 0 for row in episode_metrics)
            / NB_EPISODES
        )

        mean_reward = (
            sum(row["total_reward"] for row in episode_metrics)
            / NB_EPISODES
        )

        mean_shots = (
            sum(row["shots_fired"] for row in episode_metrics)
            / NB_EPISODES
        )

        print("\nÉvaluation terminée !")
        print(f"Taux de réussite : {success_rate:.1%}")
        print(f"Récompense moyenne : {mean_reward:.2f}")
        print(f"Nombre moyen de tirs : {mean_shots:.2f}")
        print(f"Métriques enregistrées : {metrics_path}")

    finally:
        env.close()

if __name__ == "__main__":
    main()