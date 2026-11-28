from pathlib import Path
import vizdoom as vzd
import numpy as np
from PIL import Image

class VizDoomEnv:
    def __init__(self, visible=True):
        self.game = vzd.DoomGame()

        scenario = Path(vzd.scenarios_path) / "basic.cfg"
        self.game.load_config(str(scenario))
        self.game.set_objects_info_enabled(True)
        # Limite de durée en tics de simulation
        self.game.set_episode_timeout(300)
        self.episode_tics = 0

        # Pénalité pour chaque tic écoulé
        #self.game.set_living_reward(-1.0) # déjà déf dans basic.cfg
        self.game.set_window_visible(visible)
        self.game.set_mode(vzd.Mode.PLAYER)
        self.game.set_screen_resolution(
            vzd.ScreenResolution.RES_1280X720
        )

        self.game.set_available_buttons([
            vzd.Button.MOVE_LEFT,
            vzd.Button.MOVE_RIGHT,
            vzd.Button.ATTACK
        ])

        self.actions = [
            [True, False, False],   # Action 0 : aller à gauche
            [False, True, False],   # Action 1 : aller à droite
            [False, False, True]    # Action 2 : tirer
        ]
        self.game.set_screen_format(vzd.ScreenFormat.GRAY8)
        self.game.init()

    def reset(self):
        self.game.new_episode()
        self.episode_initial_ammo = self.game.get_game_variable(vzd.GameVariable.AMMO2)
        self.episode_tics = 0
        state = self.game.get_state()

        # Récupération de la position initiale du monstre
        self.monster_position = None
        
        for obj in state.objects:
            if obj.category == "Monster":
                self.monster_position = round(obj.position_y)
                break
        print("Position initiale du monstre :", self.monster_position)
        image = state.screen_buffer
        return self.preprocess(image)
    def preprocess(self, image):
        image = Image.fromarray(image)
        image = image.resize((84, 84), Image.Resampling.BILINEAR)

        observation = np.asarray(image, dtype=np.float32) / 255.0

        return observation[np.newaxis, :, :]

    
    def step(self, action):
        if not isinstance(action, (int, np.integer)):
            raise ValueError("L'action doit être un entier : 0, 1 ou 2.")

        if not 0 <= action < len(self.actions):
            raise ValueError("Action invalide : choisir 0, 1 ou 2.")

        if self.game.is_episode_finished():
            raise RuntimeError(
                "La partie est terminée. Appelle reset() avant de rejouer."
            )

        # Informations avant l'action (diagnostic uniquement)
        player_y_before = round(self.game.get_game_variable(
            vzd.GameVariable.POSITION_Y
        ),2)
        ammo_before = self.game.get_game_variable(
            vzd.GameVariable.AMMO2
        )

        # Exécution inchangée de l'action
        reward = self.game.make_action(self.actions[action])
        self.episode_tics += 1
        done = self.game.is_episode_finished()

        # Informations après l'action
        player_y_after = round(self.game.get_game_variable(
            vzd.GameVariable.POSITION_Y
        ),2)
        ammo_after = self.game.get_game_variable(
            vzd.GameVariable.AMMO2
        )

        if done:
            observation = None
        else:
            image = self.game.get_state().screen_buffer
            observation = self.preprocess(image)

        # Informations destinées au journal d'évaluation,
        # jamais à l'observation du DQN.
        info = {
            "monster_position": self.monster_position,
            "player_y_before": player_y_before,
            "player_y_after": player_y_after,
            "player_y_delta": round(player_y_after - player_y_before,2),
            "ammo_before": ammo_before,
            "ammo_after": ammo_after,
            "action_tics": 1
        }

        return observation, reward, done, info
    
    def get_episode_stats(self):
        if not self.game.is_episode_finished():
            raise RuntimeError("La partie n'est pas terminée.")
        kill_count = int(self.game.get_game_variable(vzd.GameVariable.KILLCOUNT))
        final_ammo = self.game.get_game_variable(vzd.GameVariable.AMMO2)

        shots_fired = max(0,int(round(self.episode_initial_ammo - final_ammo)))

        return {
            "kill_count": kill_count,
            "timeout": self.game.is_episode_timeout_reached(),
            "episode_tics": self.episode_tics,
            "shots_fired": shots_fired,
            "total_reward": self.game.get_total_reward(),
            "monster_position" : self.monster_position
        }

    def close(self):
        self.game.close()


if __name__ == "__main__":
    env = VizDoomEnv(visible=True)

    try:
        input("Jeu chargé. Appuie sur Entrée ici pour fermer.")
    finally:
        env.close()