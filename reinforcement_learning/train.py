#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import csv
import argparse

from agent import DQNAgent
from environment import VizDoomEnv
from replay_memory import ReplayMemory


# Identification de l'implémentation
parser = argparse.ArgumentParser(
    description="Entraîner un DQN et choisir le chemin de sauvegarde."
)
parser.add_argument(
    "--model-version",
    type=str
    )
parser.add_argument(
    "--nb-episodes",
    type=int
    )
args = parser.parse_args()

MODEL_VERSION = "dqn_v" + args.model_version


# Paramètres de l'expérience
NB_EPISODES = args.nb_episodes
BATCH_SIZE = 32
MEMORY_CAPACITY = 10_000
VISIBLE = True  # Est-ce que les fenêtres apparaissent ?


# Hyperparamètres du DQN
GAMMA = 0.99
LEARNING_RATE = 0.0001

EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995

TARGET_UPDATE_FREQUENCY = 1000


# Correspondance entre les indices et les noms des actions
ACTION_NAMES = {
    0: "left",
    1: "right",
    2: "shoot"
}


def arrondir(valeur, decimales=2):
    """Arrondit une valeur numérique, en conservant les valeurs None."""
    if valeur is None:
        return None

    return round(float(valeur), decimales)


def main():

    project_dir = Path(__file__).resolve().parent

    models_dir = project_dir / "models"
    results_dir = project_dir / "results"

    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / f"{MODEL_VERSION}.pth"
    metrics_path = results_dir / f"{MODEL_VERSION}_metrics.csv"
    decisions_path = results_dir / f"{MODEL_VERSION}_decisions.csv"

    env = VizDoomEnv(visible=VISIBLE)

    try:

        agent = DQNAgent(
            nb_actions=len(env.actions),
            epsilon=EPSILON_START,
            epsilon_min=EPSILON_MIN,
            epsilon_decay=EPSILON_DECAY,
            gamma=GAMMA,
            learning_rate=LEARNING_RATE,
            target_update_frequency=TARGET_UPDATE_FREQUENCY
        )

        memory = ReplayMemory(
            capacity=MEMORY_CAPACITY
        )

        print("Initialisation réussie !")
        print(f"Version : {MODEL_VERSION}")
        print(f"Épisodes prévus : {NB_EPISODES}")
        print(f"Taille de la mémoire : {len(memory)}")
        print(f"Fichier modèle : {model_path}")
        print(f"Fichier métriques : {metrics_path}")
        print(f"Fichier actions détaillées : {decisions_path}")

        # Colonnes du CSV récapitulatif des épisodes
        colonnes_metrics = [
            "episode",
            "monster_position",
            "kill_count",
            "total_reward",
            "shots_fired",
            "episode_tics",
            "timeout",
            "epsilon",
            "updates",
            "mean_loss",
            "actions_left",
            "actions_right",
            "actions_shoot"
        ]

        # Colonnes du CSV contenant chaque décision
        colonnes_decisions = [
            "episode",
            "step",
            "monster_position",
            "action",
            "action_name",
            "reward",
            "player_y_before",
            "player_y_after",
            "ammo_before",
            "ammo_after"
        ]

        # Ouvrir les deux fichiers pendant toute la durée de l'entraînement
        with open(
            metrics_path, "x", newline="", encoding="utf-8"
        ) as fichier_metrics, open(
            decisions_path, "x", newline="", encoding="utf-8"
        ) as fichier_decisions:

            metrics_writer = csv.DictWriter(
                fichier_metrics,
                fieldnames=colonnes_metrics
            )

            decisions_writer = csv.DictWriter(
                fichier_decisions,
                fieldnames=colonnes_decisions
            )

            metrics_writer.writeheader()
            decisions_writer.writeheader()

            # Entraînement
            for episode in range(1, NB_EPISODES + 1):

                state = env.reset()
                done = False
                losses = []

                # Compteur des actions de cet épisode
                actions_count = [0, 0, 0]

                # Numéro de la décision dans cet épisode
                step = 0

                while not done:

                    step += 1

                    # 1. Choisir une action
                    action = agent.choisir_action(state)

                    actions_count[action] += 1

                    # 2. Faire avancer le jeu
                    next_state, reward, done, infos = env.step(action)

                    # 3. Enregistrer la décision dans le CSV détaillé
                    decisions_writer.writerow({
                        "episode": episode,
                        "step": step,
                        "monster_position": arrondir(
                            infos["monster_position"]
                        ),
                        "action": action,
                        "action_name": ACTION_NAMES[action],
                        "reward": arrondir(reward),
                        "player_y_before": arrondir(
                            infos["player_y_before"]
                        ),
                        "player_y_after": arrondir(
                            infos["player_y_after"]
                        ),
                        "ammo_before": arrondir(
                            infos["ammo_before"]
                        ),
                        "ammo_after": arrondir(
                            infos["ammo_after"]
                        )
                    })

                    # 4. Mémoriser l'expérience
                    memory.ajouter(
                        state, action, reward, next_state, done
                    )

                    # 5. Apprendre à partir d'un mini-batch
                    loss = agent.apprendre(memory, BATCH_SIZE)

                    if loss is not None:
                        losses.append(loss)

                    # Passer à l'état suivant
                    state = next_state

                # La partie est terminée : récupérer ses statistiques
                stats = env.get_episode_stats()

                # Diminuer progressivement l'exploration
                agent.diminuer_epsilon()

                mean_loss = (
                    sum(losses) / len(losses)
                    if losses else None
                )

                # 6. Enregistrer le résumé de l'épisode
                metrics_writer.writerow({
                    "episode": episode,
                    "monster_position": arrondir(
                        stats["monster_position"]
                    ),
                    "kill_count": stats["kill_count"],
                    "total_reward": arrondir(
                        stats["total_reward"]
                    ),
                    "shots_fired": stats["shots_fired"],
                    "episode_tics": stats["episode_tics"],
                    "timeout": stats["timeout"],
                    "epsilon": arrondir(agent.epsilon, 4),
                    "updates": len(losses),
                    "mean_loss": arrondir(mean_loss, 6),
                    "actions_left": actions_count[0],
                    "actions_right": actions_count[1],
                    "actions_shoot": actions_count[2]
                })

                # Sauvegarder les CSV après chaque épisode
                fichier_metrics.flush()
                fichier_decisions.flush()

                # Affichage dans le terminal
                loss_display = (
                    f"{mean_loss:.6f}"
                    if mean_loss is not None
                    else "N/A"
                )

                print(
                    f"Episode {episode}/{NB_EPISODES} | "
                    f"Kills: {stats['kill_count']} | "
                    f"Shots: {stats['shots_fired']} | "
                    f"Reward: {stats['total_reward']:.2f} | "
                    f"Tics: {stats['episode_tics']} | "
                    f"Epsilon: {agent.epsilon:.4f} | "
                    f"Loss: {loss_display} | "
                    f"Actions: G={actions_count[0]} "
                    f"D={actions_count[1]} "
                    f"T={actions_count[2]}"
                )

        # Sauvegarder le modèle à la fin de la série
        agent.sauvegarder(str(model_path))

        print("\nEntraînement terminé !")
        print(f"Modèle sauvegardé : {model_path}")
        print(f"Métriques enregistrées : {metrics_path}")
        print(f"Actions détaillées enregistrées : {decisions_path}")

    finally:
        env.close()


if __name__ == "__main__":
    main()

