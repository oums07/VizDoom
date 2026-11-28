#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from datetime import datetime
from pathlib import Path
import csv

from agent import DQNAgent
from environment import VizDoomEnv
from replay_memory import ReplayMemory

# Identification de l'implémentation
MODEL_VERSION = "dqn_v1"

# Paramètres de l'expérience
NB_EPISODES = 500
BATCH_SIZE = 32
MEMORY_CAPACITY = 10_000
VISIBLE=True #est-ce que les fenêtres apparaissent

# Hyperparamètres du DQN
GAMMA = 0.99
LEARNING_RATE = 0.0001

EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995

TARGET_UPDATE_FREQUENCY = 1000

def main():

    project_dir = Path(__file__).resolve().parent

    models_dir = project_dir / "models"
    results_dir = project_dir / "results"

    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Identifiant unique de cette exécution
    run_time = datetime.now()

    run_id = run_time.strftime("%Y%m%d_%H%M%S_%f")
    run_name = f"{MODEL_VERSION}_run_{run_id}"

    model_path = models_dir / f"{run_name}.pth"
    metrics_path = results_dir / f"{run_name}_metrics.csv"
    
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
        print(f"Expérience : {run_name}")
        print(f"Épisodes prévus : {NB_EPISODES}")
        print(f"Taille de la mémoire : {len(memory)}")
        print(f"Fichier modèle : {model_path}")
        print(f"Fichier métriques : {metrics_path}")
        
        # Stockage temporaire des métriques de la série
        episode_metrics = []

        for episode in range(1, NB_EPISODES + 1):
        
            state = env.reset()
            done = False
            losses = []
        
            while not done:
        
                # 1. Choisir une action
                action = agent.choisir_action(state)
        
                # 2. Faire avancer le jeu
                next_state, reward, done, infos = env.step(action)
        
                # 3. Mémoriser l'expérience
                memory.ajouter(
                    state, action, reward, next_state, done
                )
        
                # 4. Apprendre à partir d'un mini-batch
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
        
            # Conserver les données en mémoire
            episode_metrics.append({
                "episode": episode,
                "kill_count": stats["kill_count"],
                "total_reward": stats["total_reward"],
                "episode_tics": stats["episode_tics"],
                "timeout": stats["timeout"],
                "epsilon": agent.epsilon,
                "updates": len(losses),
                "shots_fired": stats["shots_fired"],
                "mean_loss": mean_loss
            })
        
            print(
                f"Episode {episode}/{NB_EPISODES} | "
                f"Kills: {stats['kill_count']} | "
                f"Shots: {stats['shots_fired']}| "
                f"Reward: {stats['total_reward']:.2f} | "
                f"Tics: {stats['episode_tics']} | "
                f"Epsilon: {agent.epsilon:.4f} | "
                f"Loss: {mean_loss if mean_loss is not None else 'N/A'}"
            )
        
        # Sauvegarder le modèle à la fin de la série
        agent.sauvegarder(str(model_path))
        
        print(f"Modèle sauvegardé : {model_path}")
        
        # Écriture des métriques à la fin de la série
        with open(metrics_path, "x", newline="", encoding="utf-8") as fichier:
            colonnes = [
                "episode",
                "kill_count",
                "total_reward",
                "shots_fired",
                "episode_tics",
                "timeout",
                "epsilon",
                "updates",
                "mean_loss"
            ]
        
            writer = csv.DictWriter(fichier, fieldnames=colonnes)
            writer.writeheader()
            writer.writerows(episode_metrics)

        print(f"Métriques enregistrées : {metrics_path}")

    finally:
        env.close()

if __name__ == "__main__":
    main()