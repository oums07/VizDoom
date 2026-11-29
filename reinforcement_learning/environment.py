from pathlib import Path
import vizdoom as vzd
import numpy as np
from PIL import Image

class VizDoomEnv:
    def __init__(self, visible=True, seed=None):
        self.game = vzd.DoomGame()

        scenario = Path(vzd.scenarios_path) / "basic.cfg"
        self.game.load_config(str(scenario))
        self.game.set_objects_info_enabled(True)
        # Limite de durée en tics de simulation
        self.game.set_episode_timeout(300)
        #self.game.set_ticrate(200) #le jeu va plus vite pour le train, que en mode async donc marche pas
        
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

        # Variables accessibles pour le diagnostic.
        # Elles ne sont PAS ajoutées à l'observation du réseau.
        self.game.set_available_game_variables([
            vzd.GameVariable.AMMO2,
            vzd.GameVariable.POSITION_Y
        ])
        
        # Graine fixe pour rendre les épisodes reproductibles.
        if seed is not None:
            self.game.set_seed(seed)
        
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
            raise ValueError("Action invalide : 0, 1 ou 2.")

        if self.game.is_episode_finished():
            raise RuntimeError("La partie est déjà terminée.")

        # Position et munitions avant l'action
        player_y_before = float(
            self.game.get_game_variable(vzd.GameVariable.POSITION_Y)
        )
        ammo_before = float(
            self.game.get_game_variable(vzd.GameVariable.AMMO2)
        )

        # Une action = un tic, comme dans le code actuel
        reward = self.game.make_action(self.actions[action], 1)

        self.episode_tics += 1
        done = self.game.is_episode_finished()

        # Position et munitions après l'action
        player_y_after = float(
            self.game.get_game_variable(vzd.GameVariable.POSITION_Y)
        )
        ammo_after = float(
            self.game.get_game_variable(vzd.GameVariable.AMMO2)
        )

        if done:
            observation = None
        else:
            image = self.game.get_state().screen_buffer
            observation = self.preprocess(image)

        info = {
            "monster_position": self.monster_position,
            "player_y_before": player_y_before,
            "player_y_after": player_y_after,
            "player_y_delta": player_y_after - player_y_before,
            "ammo_before": ammo_before,
            "ammo_after": ammo_after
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