
import os
import tempfile
import numpy as np
import torch

from agent import DQNAgent
from replay_memory import ReplayMemory


def test_initialisation():
    agent = DQNAgent()

    assert agent.nb_actions == 3
    assert agent.epsilon == 1.0  #surement à changer

    # Vérifier que les deux réseaux commencent avec les mêmes poids
    for p1, p2 in zip(
        agent.model.parameters(),
        agent.target_model.parameters()
    ):
        assert torch.equal(p1, p2)

    print("Initialisation : OK")


def test_choisir_action():
    agent = DQNAgent(epsilon=0.0)

    observation = np.zeros((1, 84, 84), dtype=np.float32)

    action = agent.choisir_action(observation)

    assert isinstance(action, int)
    assert 0 <= action < agent.nb_actions

    print("Choix d'action : OK")


def test_epsilon():
    agent = DQNAgent(epsilon=1.0)

    agent.diminuer_epsilon()

    assert agent.epsilon == 0.995

    print("Diminution epsilon : OK")


def test_apprentissage():
    agent = DQNAgent(target_update_frequency=1000)
    memoire = ReplayMemory(capacity=100)

    # Créer 40 expériences fictives
    for _ in range(40):
        state = np.random.rand(1, 84, 84).astype(np.float32)
        next_state = np.random.rand(1, 84, 84).astype(np.float32)

        action = np.random.randint(0, 3)
        reward = float(np.random.randn())
        done = False

        memoire.ajouter(
            state, action, reward, next_state, done
        )

    # Sauvegarder les poids avant apprentissage
    anciens_poids = [
        p.detach().clone()
        for p in agent.model.parameters()
    ]

    loss = agent.apprendre(memoire, batch_size=32)

    assert loss is not None
    assert np.isfinite(loss)
    assert agent.training_steps == 1

    # Vérifier que les poids ont réellement changé
    changement = any(
        not torch.equal(old, new)
        for old, new in zip(
            anciens_poids,
            agent.model.parameters()
        )
    )

    assert changement

    print("Apprentissage : OK")
    print("Loss :", loss)


def test_synchronisation():
    agent = DQNAgent(target_update_frequency=1)
    memoire = ReplayMemory(capacity=100)

    for _ in range(40):
        state = np.random.rand(1, 84, 84).astype(np.float32)
        next_state = np.random.rand(1, 84, 84).astype(np.float32)

        memoire.ajouter(
            state,
            np.random.randint(0, 3),
            1.0,
            next_state,
            False
        )

    agent.apprendre(memoire, batch_size=32)

    # Après une mise à jour, les deux réseaux doivent être identiques
    for p1, p2 in zip(
        agent.model.parameters(),
        agent.target_model.parameters()
    ):
        assert torch.equal(p1, p2)

    print("Synchronisation : OK")


def test_sauvegarde_chargement():
    agent = DQNAgent()
    agent.epsilon = 0.42
    agent.training_steps = 123

    with tempfile.TemporaryDirectory() as dossier:
        chemin = os.path.join(dossier, "test.pth")

        agent.sauvegarder(chemin)

        nouvel_agent = DQNAgent()
        nouvel_agent.charger(chemin)

        assert nouvel_agent.epsilon == 0.42
        assert nouvel_agent.training_steps == 123

        for p1, p2 in zip(
            agent.model.parameters(),
            nouvel_agent.model.parameters()
        ):
            assert torch.equal(p1, p2)

    print("Sauvegarde / chargement : OK")


if __name__ == "__main__":
    test_initialisation()
    test_choisir_action()
    test_epsilon()
    test_apprentissage()
    test_synchronisation()
    test_sauvegarde_chargement()

    print("\nTous les tests sont réussis !")
