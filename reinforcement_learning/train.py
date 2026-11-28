#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import io
import shutil
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

from agent import DQNAgent
from environment import VizDoomEnv
from replay_memory import ReplayMemory


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MIN_EPISODES = 700
MAX_EPISODES = 10000

BATCH_SIZE = 32
MEMORY_CAPACITY = 10_000
VISIBLE = True

VALIDATION_FREQUENCY = 100
VALIDATION_EPISODES = 250
VALIDATION_SEED = 424242

MIN_REWARD_IMPROVEMENT = 1.0
MAX_VALIDATIONS_WITHOUT_IMPROVEMENT = 5

GAMMA = 0.99
LEARNING_RATE = 0.0001

EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995

TARGET_UPDATE_FREQUENCY = 1000

ACTION_NAMES = {
    0: "left",
    1: "right",
    2: "shoot"
}


# --------------------------------------------------
# UTILITAIRES
# --------------------------------------------------

def arrondir(valeur, decimales=2):
    """Arrondit une valeur numérique en conservant les valeurs None."""
    if valeur is None:
        return None
    return round(float(valeur), decimales)


def obtenir_chemin_modele(project_dir, chemin_saisi):
    """Résout le chemin du modèle, relatif au dossier du projet si besoin."""
    chemin = Path(chemin_saisi).expanduser()
    if not chemin.is_absolute():
        chemin = project_dir / chemin
    if chemin.suffix.lower() != ".pth":
        chemin = chemin.with_suffix(".pth")
    return chemin.resolve()


def demander_chemin_modele(project_dir, valeur_argument):
    """Récupère le chemin de sortie depuis --model-path ou input()."""
    chemin_saisi = valeur_argument
    if not chemin_saisi:
        chemin_saisi = input(
            "Chemin du modèle à créer [models/dqn_v1.3.pth] : "
        ).strip()
    if not chemin_saisi:
        chemin_saisi = "models/dqn_v1.3.pth"

    model_path = obtenir_chemin_modele(project_dir, chemin_saisi)

    best_path = model_path.with_name(
        f"{model_path.stem}_best{model_path.suffix}"
    )
    last_path = model_path.with_name(
        f"{model_path.stem}_last{model_path.suffix}"
    )

    # Évite d'écraser un modèle ou des checkpoints existants.
    chemins_existants = [
        path for path in (model_path, best_path, last_path) if path.exists()
    ]
    if chemins_existants:
        liste = "\n".join(f"  - {path}" for path in chemins_existants)
        raise FileExistsError(
            "Au moins un fichier de destination existe déjà :\n"
            f"{liste}\n"
            "Choisis un autre nom pour ne rien écraser."
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    return model_path, best_path, last_path


def evaluer_modele(agent, nb_episodes, seed):
    """Évalue le modèle sans exploration ni apprentissage."""
    epsilon_precedent = agent.epsilon
    mode_precedent = agent.model.training

    agent.epsilon = 0.0
    agent.model.eval()

    env_validation = VizDoomEnv(visible=VISIBLE, seed=seed)

    victoires = 0
    total_reward = 0.0
    total_tics = 0
    timeouts = 0

    try:
        for ep_i in range(nb_episodes):
            if ep_i % 10 == 0:
                print(
                    f"Évaluation {ep_i + 1}/{nb_episodes}",
                    flush=True
                )

            # Masque les messages de reset() sans masquer la progression.
            with redirect_stdout(io.StringIO()):
                state = env_validation.reset()
                done = False

                while not done:
                    action = agent.choisir_action(state)
                    next_state, reward, done, infos = env_validation.step(action)
                    state = next_state

                stats = env_validation.get_episode_stats()

            if stats["kill_count"] > 0:
                victoires += 1

            total_reward += stats["total_reward"]
            total_tics += stats["episode_tics"]

            if stats["timeout"]:
                timeouts += 1

    finally:
        env_validation.close()
        agent.epsilon = epsilon_precedent
        agent.model.train(mode_precedent)

    return {
        "wins": victoires,
        "win_rate": victoires / nb_episodes,
        "mean_reward": total_reward / nb_episodes,
        "mean_tics": total_tics / nb_episodes,
        "timeouts": timeouts
    }


# --------------------------------------------------
# ENTRAINEMENT
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Entraîner un DQN et choisir le chemin de sauvegarde."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        help=(
            "Chemin du modèle final, par exemple "
            "models/dqn_v1.3.pth."
        )
    )
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    model_path, best_model_path, last_model_path = demander_chemin_modele(
        project_dir,
        args.model_path
    )

    results_dir = project_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Les CSV restent horodatés pour ne jamais écraser les résultats.
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_name = f"{model_path.stem}_run_{run_id}"
    metrics_path = results_dir / f"{run_name}_metrics.csv"
    decisions_path = results_dir / f"{run_name}_decisions.csv"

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

        memory = ReplayMemory(capacity=MEMORY_CAPACITY)

        best_score = (-1.0, float("-inf"))
        best_validation_reward = None
        plateau_reference_reward = None
        validations_without_improvement = 0

        print("\n===================================")
        print("DÉBUT DE L'ENTRAÎNEMENT")
        print("===================================")
        print(f"Modèle final : {model_path}")
        print(f"Meilleur checkpoint : {best_model_path}")
        print(f"Dernier checkpoint : {last_model_path}")
        print(f"Expérience : {run_name}")
        print(f"Minimum d'épisodes : {MIN_EPISODES}")
        print(f"Maximum d'épisodes : {MAX_EPISODES}")
        print(f"Validation : tous les {VALIDATION_FREQUENCY} épisodes")
        print(f"Épisodes par validation : {VALIDATION_EPISODES}")
        print(f"Seed de validation : {VALIDATION_SEED}")
        print(
            "Arrêt anticipé : après "
            f"{MAX_VALIDATIONS_WITHOUT_IMPROVEMENT} validations "
            "sans hausse de récompense d’au moins "
            f"{MIN_REWARD_IMPROVEMENT:.1f} point(s), "
            f"à partir de {MIN_EPISODES} épisodes."
        )
        print(f"Fichier métriques : {metrics_path}")
        print(f"Fichier décisions : {decisions_path}")
        print("===================================\n")

        colonnes_metrics = [
            "episode", "monster_position", "kill_count", "total_reward",
            "shots_fired", "episode_tics", "timeout", "epsilon", "updates",
            "mean_loss", "actions_left", "actions_right", "actions_shoot",
            "validation_episodes", "validation_wins", "validation_win_rate",
            "validation_mean_reward", "validation_mean_tics",
            "validation_timeouts", "best_validation_reward",
            "validations_without_improvement"
        ]

        colonnes_decisions = [
            "episode", "step", "monster_position", "action", "action_name",
            "reward", "player_y_before", "player_y_after", "ammo_before",
            "ammo_after"
        ]

        with open(
            metrics_path, "x", newline="", encoding="utf-8"
        ) as fichier_metrics, open(
            decisions_path, "x", newline="", encoding="utf-8"
        ) as fichier_decisions:

            metrics_writer = csv.DictWriter(
                fichier_metrics, fieldnames=colonnes_metrics
            )
            decisions_writer = csv.DictWriter(
                fichier_decisions, fieldnames=colonnes_decisions
            )

            metrics_writer.writeheader()
            decisions_writer.writeheader()

            for episode in range(1, MAX_EPISODES + 1):
                state = env.reset()
                done = False
                losses = []
                actions_count = [0, 0, 0]
                step = 0

                while not done:
                    step += 1
                    action = agent.choisir_action(state)
                    actions_count[action] += 1

                    next_state, reward, done, infos = env.step(action)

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
                        "ammo_before": arrondir(infos["ammo_before"]),
                        "ammo_after": arrondir(infos["ammo_after"])
                    })

                    memory.ajouter(
                        state, action, reward, next_state, done
                    )

                    loss = agent.apprendre(memory, BATCH_SIZE)
                    if loss is not None:
                        losses.append(loss)

                    state = next_state

                stats = env.get_episode_stats()
                agent.diminuer_epsilon()

                mean_loss = (
                    sum(losses) / len(losses) if losses else None
                )

                validation_data = {
                    "validation_episodes": None,
                    "validation_wins": None,
                    "validation_win_rate": None,
                    "validation_mean_reward": None,
                    "validation_mean_tics": None,
                    "validation_timeouts": None
                }

                if episode % VALIDATION_FREQUENCY == 0:
                    print("\n-----------------------------------")
                    print(f"VALIDATION — ÉPISODE {episode}")
                    print("-----------------------------------")

                    validation = evaluer_modele(
                        agent, VALIDATION_EPISODES, VALIDATION_SEED
                    )

                    validation_data = {
                        "validation_episodes": VALIDATION_EPISODES,
                        "validation_wins": validation["wins"],
                        "validation_win_rate": arrondir(
                            validation["win_rate"], 4
                        ),
                        "validation_mean_reward": arrondir(
                            validation["mean_reward"]
                        ),
                        "validation_mean_tics": arrondir(
                            validation["mean_tics"]
                        ),
                        "validation_timeouts": validation["timeouts"]
                    }

                    print(
                        f"Victoires : {validation['wins']}/"
                        f"{VALIDATION_EPISODES}"
                    )
                    print(f"Taux de victoire : {validation['win_rate']:.2%}")
                    print(
                        f"Récompense moyenne : "
                        f"{validation['mean_reward']:.2f}"
                    )
                    print(f"Tics moyens : {validation['mean_tics']:.2f}")

                    current_score = (
                        validation["win_rate"],
                        validation["mean_reward"]
                    )

                    if current_score > best_score:
                        best_score = current_score
                        best_validation_reward = validation["mean_reward"]
                        agent.sauvegarder(str(best_model_path))
                        print(
                            f"Nouveau meilleur checkpoint : "
                            f"{best_model_path}"
                        )

                    # Sauvegarde du dernier état à chaque validation.
                    agent.sauvegarder(str(last_model_path))

                    # Le critère de convergence dépend uniquement de la
                    # récompense moyenne, quel que soit le taux de victoire.
                    if plateau_reference_reward is None:
                        plateau_reference_reward = validation["mean_reward"]
                        validations_without_improvement = 0
                    elif (
                        validation["mean_reward"]
                        >= plateau_reference_reward + MIN_REWARD_IMPROVEMENT
                    ):
                        plateau_reference_reward = validation["mean_reward"]
                        validations_without_improvement = 0
                    else:
                        validations_without_improvement += 1

                    print(
                        "Validations sans amélioration significative : "
                        f"{validations_without_improvement}/"
                        f"{MAX_VALIDATIONS_WITHOUT_IMPROVEMENT}"
                    )

                    if (
                        episode >= MIN_EPISODES
                        and validations_without_improvement
                        >= MAX_VALIDATIONS_WITHOUT_IMPROVEMENT
                    ):
                        print("\n===================================")
                        print("CONVERGENCE ATTEINTE")
                        print("===================================")
                        print(
                            f"Entraînement arrêté à l'épisode {episode}."
                        )
                        break

                metrics_writer.writerow({
                    "episode": episode,
                    "monster_position": arrondir(stats["monster_position"]),
                    "kill_count": stats["kill_count"],
                    "total_reward": arrondir(stats["total_reward"]),
                    "shots_fired": stats["shots_fired"],
                    "episode_tics": stats["episode_tics"],
                    "timeout": stats["timeout"],
                    "epsilon": arrondir(agent.epsilon, 4),
                    "updates": len(losses),
                    "mean_loss": arrondir(mean_loss, 6),
                    "actions_left": actions_count[0],
                    "actions_right": actions_count[1],
                    "actions_shoot": actions_count[2],
                    **validation_data,
                    "best_validation_reward": arrondir(
                        best_validation_reward
                    ),
                    "validations_without_improvement": (
                        validations_without_improvement
                    )
                })

                fichier_metrics.flush()
                fichier_decisions.flush()

                loss_display = (
                    f"{mean_loss:.6f}" if mean_loss is not None else "N/A"
                )
                print(
                    f"Episode {episode}/{MAX_EPISODES} | "
                    f"Kills: {stats['kill_count']} | "
                    f"Reward: {stats['total_reward']:.2f} | "
                    f"Tics: {stats['episode_tics']} | "
                    f"Epsilon: {agent.epsilon:.4f} | "
                    f"Loss: {loss_display} | "
                    f"Actions: G={actions_count[0]} "
                    f"D={actions_count[1]} T={actions_count[2]}",
                    flush=True
                )

        # Sauvegarde finale du dernier état.
        agent.sauvegarder(str(last_model_path))

        # Le fichier sans suffixe correspond au meilleur modèle validé.
        if best_model_path.exists():
            shutil.copy2(best_model_path, model_path)
        else:
            # Si aucune validation n'a produit de best, conserver le dernier.
            shutil.copy2(last_model_path, model_path)

        print("\n===================================")
        print("ENTRAÎNEMENT TERMINÉ")
        print("===================================")
        print(f"Modèle final (meilleur) : {model_path}")
        print(f"Meilleur checkpoint : {best_model_path}")
        print(f"Dernier checkpoint : {last_model_path}")
        print(f"Métriques : {metrics_path}")
        print(f"Décisions : {decisions_path}")
        if best_validation_reward is not None:
            print(
                f"Meilleure récompense de validation : "
                f"{best_validation_reward:.2f}"
            )
        print("===================================\n")

    finally:
        env.close()


if __name__ == "__main__":
    main()
