
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from agent import DQNAgent
from environment import VizDoomEnv

def save_observation(image, path):
    image = np.asarray(image)

    # Retirer la dimension du canal : (1, 84, 84) -> (84, 84)
    image = np.squeeze(image)

    if image.ndim != 2:
        raise ValueError(
            f"Format d'image inattendu : shape={image.shape}"
        )

    # Les observations prétraitées sont normalisées entre 0 et 1.
    if np.issubdtype(image.dtype, np.floating):
        image = np.nan_to_num(image)
        if image.max() <= 1.0:
            image = image * 255.0

    image = np.clip(image, 0, 255).astype(np.uint8)

    save_observation(image, path)

    # Vérifier que le fichier contient bien une image lisible.
    with Image.open(path) as check:
        check.verify()

    if Path(path).stat().st_size == 0:
        raise RuntimeError(f"Image vide : {path}")

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_VERSION = "dqn_v1"
MODEL_RUN_ID = "20261128_155445_397771"

DEFAULT_EPISODES = 250
VISIBLE = False

ACTION_NAMES = {
    0: "left",
    1: "right",
    2: "shoot"
}

METRIC_COLUMNS = [
    "episode",
    "kill_count",
    "success",
    "total_reward",
    "episode_tics",
    "timeout",
    "shots_fired",
    "monster_position",
    "epsilon",
    "player_y_start",
    "player_y_final",
    "distance_travelled",
    "left_actions",
    "right_actions",
    "shoot_actions",
    "direction_changes",
    "no_motion_moves",
    "first_shot_player_y",
    "first_shot_distance"
]

DECISION_COLUMNS = [
    "episode",
    "step",
    "monster_y",
    "player_y_before",
    "player_y_after",
    "player_y_delta",
    "distance_before",
    "distance_after",
    "action",
    "action_name",
    "q_left",
    "q_right",
    "q_shoot",
    "q_selected",
    "q_max",
    "q_second",
    "q_margin",
    "ammo_before",
    "ammo_after",
    "ammo_consumed",
    "reward",
    "done"
]

# --------------------------------------------------
# UTILITAIRES
# --------------------------------------------------

def save_observation(observation, path):
    """Sauvegarde l'image réellement reçue par le DQN."""

    if observation is None:
        return

    image = np.clip(
        observation[0] * 255,
        0,
        255
    ).astype(np.uint8)

    save_observation(image, path)

def get_q_metrics(q_values, action):
    """Calcule les indicateurs de décision du réseau."""

    if q_values is None:
        return {
            "q_left": None,
            "q_right": None,
            "q_shoot": None,
            "q_selected": None,
            "q_max": None,
            "q_second": None,
            "q_margin": None
        }

    q_values = np.asarray(q_values, dtype=np.float64)

    if not np.all(np.isfinite(q_values)):
        raise ValueError("Valeurs Q non finies détectées.")

    ordered = np.sort(q_values)

    return {
        "q_left": float(q_values[0]),
        "q_right": float(q_values[1]),
        "q_shoot": float(q_values[2]),
        "q_selected": float(q_values[action]),
        "q_max": float(ordered[-1]),
        "q_second": float(ordered[-2]),
        "q_margin": float(ordered[-1] - ordered[-2])
    }

# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes",
        type=int,
        default=DEFAULT_EPISODES
    )
    
    parser.add_argument(
    "--seed",
    type=int,
    default=12345,
    help="Graine aléatoire ViZDoom pour rendre les scénarios reproductibles."
    )
    
    parser.add_argument(
        "--model-run-id",
        type=str,
        default=MODEL_RUN_ID,
        help="Identifiant du checkpoint à évaluer."
    )

    parser.add_argument(
        "--random",
        action="store_true",
        help="Utiliser une politique aléatoire au lieu du DQN."
    )

    args = parser.parse_args()

    if args.episodes <= 0:
        raise ValueError("Le nombre d'épisodes doit être positif.")

    # Répertoires
    project_dir = Path(__file__).resolve().parent

    results_dir = project_dir / "results" / "diagnostic"
    images_dir = project_dir / "results" / "diagnostic_images"

    results_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    # Identification de l'expérience
    eval_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    if args.random:
        model_name = "random_baseline"
    else:
        model_name = f"{MODEL_VERSION}_run_{args.model_run_id}"

    metrics_path = (
        results_dir /
        f"{model_name}_eval_{eval_id}_metrics.csv"
    )

    decisions_path = (
        results_dir /
        f"{model_name}_eval_{eval_id}_decisions.csv"
    )

    episode_images_dir = images_dir / eval_id
    episode_images_dir.mkdir(parents=True, exist_ok=True)

    # Environnement
    env = VizDoomEnv(visible=VISIBLE,seed=args.seed)

    try:

        # Agent
        if args.random:
            agent = None
            epsilon = None

        else:
            model_path = (
                project_dir /
                "models" /
                f"{model_name}.pth"
            )

            if not model_path.is_file():
                raise FileNotFoundError(
                    f"Checkpoint introuvable : {model_path}"
                )

            agent = DQNAgent(nb_actions=len(env.actions))
            agent.charger(str(model_path))

            agent.epsilon = 0.0
            agent.model.eval()
            agent.target_model.eval()

            epsilon = 0.0

        print("\n===================================")
        print("DÉBUT DE L'ÉVALUATION")
        print("===================================")
        print(f"Mode : {'RANDOM' if args.random else 'DQN'}")
        print(f"Épisodes : {args.episodes}")
        print(f"Visible : {VISIBLE}")
        print(f"Identifiant : {eval_id}")
        print(f"Graine : {args.seed}")
        print("===================================\n")

        # Statistiques globales
        successes = 0
        total_rewards = 0.0
        total_shots = 0
        total_tics = 0

        # Ouverture des deux fichiers.
        # Chaque épisode sera écrit et sauvegardé immédiatement.
        with open(
            metrics_path,
            "x",
            newline="",
            encoding="utf-8"
        ) as metrics_file, open(
            decisions_path,
            "x",
            newline="",
            encoding="utf-8"
        ) as decisions_file:

            metrics_writer = csv.DictWriter(
                metrics_file,
                fieldnames=METRIC_COLUMNS
            )

            decisions_writer = csv.DictWriter(
                decisions_file,
                fieldnames=DECISION_COLUMNS
            )

            metrics_writer.writeheader()
            decisions_writer.writeheader()

            metrics_file.flush()
            decisions_file.flush()

            # Boucle des épisodes
            for episode in range(1, args.episodes + 1):

                state = env.reset()
                initial_state = state.copy()

                done = False
                step_number = 0

                # Compteurs de l'épisode
                left_actions = 0
                right_actions = 0
                shoot_actions = 0

                direction_changes = 0
                no_motion_moves = 0

                distance_travelled = 0.0

                previous_move = None

                player_y_start = None
                player_y_final = None

                first_shot_player_y = None
                first_shot_distance = None
                first_shot_state = None

                last_state = state.copy()

                # Boucle des décisions
                while not done:

                    step_number += 1

                    # Choix de l'action
                    if args.random:
                        action = random.randrange(len(env.actions))
                        q_values = None

                    else:
                        action = agent.choisir_action(state)

                        q_values = (
                            None
                            if agent.last_q_values is None
                            else agent.last_q_values.copy()
                        )

                    # Image juste avant l'action
                    state_before_action = state.copy()

                    # Exécution
                    next_state, reward, done, info = env.step(action)

                    player_before = info["player_y_before"]
                    player_after = info["player_y_after"]
                    player_delta = info["player_y_delta"]

                    monster_y = info["monster_position"]

                    if player_y_start is None:
                        player_y_start = player_before

                    player_y_final = player_after

                    # Distances au monstre
                    distance_before = (
                        abs(monster_y - player_before)
                        if monster_y is not None else None
                    )

                    distance_after = (
                        abs(monster_y - player_after)
                        if monster_y is not None else None
                    )

                    # Comptage des actions
                    if action == 0:
                        left_actions += 1

                    elif action == 1:
                        right_actions += 1

                    elif action == 2:
                        shoot_actions += 1

                        # Position au premier tir
                        if first_shot_player_y is None:
                            first_shot_player_y = player_before
                            first_shot_distance = distance_before
                            first_shot_state = state_before_action.copy()

                    # Changements de direction
                    if action in (0, 1):

                        if (
                            previous_move is not None
                            and action != previous_move
                        ):
                            direction_changes += 1

                        previous_move = action

                        # Détection d'une action sans déplacement
                        if abs(player_delta) < 0.0001:
                            no_motion_moves += 1

                    # Distance réellement parcourue
                    distance_travelled += abs(player_delta)

                    # Valeurs Q
                    q_metrics = get_q_metrics(q_values, action)

                    # Enregistrement d'une décision
                    decisions_writer.writerow({
                        "episode": episode,
                        "step": step_number,
                        "monster_y": monster_y,
                        "player_y_before": player_before,
                        "player_y_after": player_after,
                        "player_y_delta": player_delta,
                        "distance_before": distance_before,
                        "distance_after": distance_after,
                        "action": action,
                        "action_name": ACTION_NAMES[action],
                        **q_metrics,
                        "ammo_before": info["ammo_before"],
                        "ammo_after": info["ammo_after"],
                        "ammo_consumed": (
                            info["ammo_before"] - info["ammo_after"]
                        ),
                        "reward": reward,
                        "done": done
                    })

                    # Préparer l'itération suivante
                    last_state = state_before_action

                    state = next_state

                # Fin de l'épisode
                stats = env.get_episode_stats()

                success = stats["kill_count"] > 0

                if success:
                    successes += 1

                total_rewards += stats["total_reward"]
                total_shots += stats["shots_fired"]
                total_tics += stats["episode_tics"]

                # Enregistrement des métriques
                metrics_writer.writerow({
                    "episode": episode,
                    "kill_count": stats["kill_count"],
                    "success": int(success),
                    "total_reward": stats["total_reward"],
                    "episode_tics": stats["episode_tics"],
                    "timeout": stats["timeout"],
                    "shots_fired": stats["shots_fired"],
                    "monster_position": stats["monster_position"],
                    "epsilon": epsilon,
                    "player_y_start": player_y_start,
                    "player_y_final": player_y_final,
                    "distance_travelled": distance_travelled,
                    "left_actions": left_actions,
                    "right_actions": right_actions,
                    "shoot_actions": shoot_actions,
                    "direction_changes": direction_changes,
                    "no_motion_moves": no_motion_moves,
                    "first_shot_player_y": first_shot_player_y,
                    "first_shot_distance": first_shot_distance
                })

                # Sauvegarder les données après chaque épisode
                metrics_file.flush()
                decisions_file.flush()

                # Images des épisodes ratés uniquement
                if not success:

                    episode_prefix = (
                        f"episode_{episode:04d}"
                    )

                    save_observation(
                        initial_state,
                        episode_images_dir /
                        f"{episode_prefix}_initial.png"
                    )

                    save_observation(
                        last_state,
                        episode_images_dir /
                        f"{episode_prefix}_final.png"
                    )

                    if first_shot_state is not None:
                        save_observation(
                            first_shot_state,
                            episode_images_dir /
                            f"{episode_prefix}_first_shot.png"
                        )

                # Progression
                print(
                    f"Episode {episode}/{args.episodes} | "
                    f"Kill: {stats['kill_count']} | "
                    f"Reward: {stats['total_reward']:.2f} | "
                    f"Tics: {stats['episode_tics']} | "
                    f"Shots: {stats['shots_fired']} | "
                    f"Actions: {step_number} | "
                    f"Position monstre: {stats['monster_position']} | "
                    f"Succès: {successes}/{episode}",
                    flush=True
                )

        # Bilan final
        summary = {
            "eval_id": eval_id,
            "mode": "random" if args.random else "dqn",
            "model": model_name,
            "episodes": args.episodes,
            "successes": successes,
            "failures": args.episodes - successes,
            "success_rate": successes / args.episodes,
            "mean_reward": total_rewards / args.episodes,
            "mean_shots": total_shots / args.episodes,
            "mean_tics": total_tics / args.episodes,
            "metrics_file": str(metrics_path),
            "decisions_file": str(decisions_path)
        }

        summary_path = (
            results_dir /
            f"{model_name}_eval_{eval_id}_summary.json"
        )

        with open(
            summary_path,
            "x",
            encoding="utf-8"
        ) as summary_file:

            json.dump(
                summary,
                summary_file,
                indent=4,
                ensure_ascii=False
            )

        print("\n===================================")
        print("ÉVALUATION TERMINÉE")
        print("===================================")
        print(f"Réussite : {successes}/{args.episodes}")
        print(f"Taux : {summary['success_rate']:.2%}")
        print(f"Récompense moyenne : {summary['mean_reward']:.2f}")
        print(f"Tirs moyens : {summary['mean_shots']:.2f}")
        print(f"Tics moyens : {summary['mean_tics']:.2f}")
        print(f"Métriques : {metrics_path}")
        print(f"Décisions : {decisions_path}")
        print(f"Résumé : {summary_path}")
        print("===================================\n")

    finally:
        env.close()

if __name__ == "__main__":
    main()