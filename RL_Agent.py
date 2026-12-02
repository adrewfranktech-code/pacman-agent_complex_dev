from collections import deque
from math import isfinite
from threading import RLock
from time import monotonic, sleep

import numpy as np
from enev import Environment


class RL_Agent:
    def __init__(self, game_env: Environment, gamma = 0.9, alpha = 0.1, epsilon = 1, min_epsilon = 0, episode_num = 200, epsilon_decay_rate = 0.9995, max_moves = 500) -> None:
        self.gamma = gamma
        self.alpha = alpha
        self.epsilon = epsilon
        self.min_epsilon = min_epsilon
        self.epsilon_decay_rate = epsilon_decay_rate
        self.state_space_size = game_env.layout.shape[0] * game_env.layout.shape[1]
        self.action_space_size = 4
        self.episode_num = episode_num
        self.max_moves = max_moves
        self.game_env = game_env
        self.Q_hat = None
        self._checkpoint_lock = RLock()
        self.episodes_completed = 0
        self.current_episode = 0
        self.current_move_count = 0
        self.current_episode_reward = 0.0
        self.current_episode_in_progress = False
        self.current_state = None
        self.training_initialized = False
        self.last_episode_reward = 0.0
        self.last_episode_moves = 0
        self.recent_wins = deque(maxlen=100)
        self.recent_moves = deque(maxlen=1000)

    def tune_hyperparams(self, gamma_new = 0.9, alpha_new = 0.1):
        self.gamma = gamma_new
        self.alpha = alpha_new

    def initialize_Q_table(self, m, n):
        self.Q_hat = {}


    def decay_epsilon(self):
        # Apply decay factor to epsilon
        if self.epsilon > self.min_epsilon:
            self.epsilon = max(
                self.min_epsilon, self.epsilon * self.epsilon_decay_rate
            )
        else:
            self.epsilon = self.min_epsilon
        


    
    def select_action(self, s):
        # Select the next action using the epsilon-greedy policy.
        if np.random.uniform() >= self.epsilon:
            # Filter out invalid actions and find the best valid action.
            valid_actions = [action for action in range(self.action_space_size) if self.game_env.move_verification(action)]
            if valid_actions:
                # Find action with the highest Q value among valid actions.
                action = max(valid_actions, key=lambda a: self.Q_hat.setdefault(s, np.zeros(self.action_space_size))[a])
            else:
                # In case there are no valid actions, choose randomly.
                action = np.random.randint(0, self.action_space_size)
        else:
            # Choose a random explorative action.
            while True:
                action = np.random.randint(0, self.action_space_size)
                if self.game_env.move_verification(action):
                    break

        # Decay the epsilon value towards the minimum amount.
        self.decay_epsilon()

        return action
        

    
    def update_Q(self, reward, prev_state, curr_state, action, done=False):
        previous_values = self.Q_hat.setdefault(prev_state, np.zeros(self.action_space_size))
        next_value = 0 if done else np.max(
            self.Q_hat.setdefault(curr_state, np.zeros(self.action_space_size))
        )
        previous_values[action] = (1 - self.alpha) * previous_values[action] +\
            self.alpha * (reward + self.gamma * next_value)

        

    def learn_Q(
        self,
        on_progress=None,
        stop_requested=None,
        pause_event=None,
        step_delay=0.0,
    ):
        with self._checkpoint_lock:
            if not self.training_initialized:
                self.initialize_Q_table(
                    self.game_env.layout.shape[0], self.game_env.layout.shape[1]
                )
                self.game_env.reset()
                self.current_state = self.game_env.current_state()
                self.training_initialized = True
            elif self.current_state is None:
                self.current_state = self.game_env.current_state()

        move_num_array = deque(maxlen=1000) if self.episode_num is None else []
        last_progress_time = 0.0
        while self.episode_num is None or self.episodes_completed < self.episode_num:
            if stop_requested and stop_requested():
                break

            with self._checkpoint_lock:
                if not self.current_episode_in_progress:
                    self.current_episode = self.episodes_completed + 1
                    self.current_move_count = 0
                    self.current_episode_reward = 0.0
                    self.current_episode_in_progress = True
                episode = self.current_episode
                move_number = self.current_move_count
                episode_reward = self.current_episode_reward
                state = self.current_state

            done = False
            interrupted = False

            while not done and move_number < self.max_moves:
                if stop_requested and stop_requested():
                    interrupted = True
                    break
                if pause_event is not None:
                    pause_event.wait()
                    if stop_requested and stop_requested():
                        interrupted = True
                        break

                with self._checkpoint_lock:
                    action = self.select_action(state)
                    reward, new_state, done = self.game_env.step(action)
                    move_number += 1
                    episode_reward += reward
                    episode_limit_reached = move_number >= self.max_moves
                    self.update_Q(
                        reward,
                        state,
                        new_state,
                        action,
                        done or episode_limit_reached,
                    )
                    state = new_state
                    self.current_state = new_state
                    self.current_move_count = move_number
                    self.current_episode_reward = episode_reward

                    episode_complete = done or episode_limit_reached
                    now = monotonic()
                    report_progress = on_progress and (
                        episode_complete or now - last_progress_time >= 1 / 30
                    )
                    progress = None
                    if report_progress:
                        progress = {
                            "episode": episode,
                            "moves": move_number,
                            "reward": episode_reward,
                            "epsilon": self.epsilon,
                            "points": self.game_env.points,
                            "layout": self.game_env.layout.tolist(),
                            "direction": int(self.game_env.pacman_direction),
                            "episode_complete": episode_complete,
                            "won": self.game_env.is_won(),
                            "q_states": len(self.Q_hat),
                        }
                        last_progress_time = now

                    if episode_complete:
                        self.episodes_completed = episode
                        self.last_episode_reward = episode_reward
                        self.last_episode_moves = move_number
                        self.recent_wins.append(self.game_env.is_won())
                        self.recent_moves.append(move_number)
                        self.current_episode_in_progress = False
                        self.current_episode = episode + 1
                        self.current_move_count = 0
                        self.current_episode_reward = 0.0
                        self.current_state = self.game_env.reset()

                    if (
                        progress is not None
                        and episode_complete
                        and episode % 100 == 0
                    ):
                        progress["checkpoint_agent_state"] = (
                            self.checkpoint_state()
                        )

                if progress is not None:
                    on_progress(progress)
                delay = step_delay() if callable(step_delay) else step_delay
                if delay > 0:
                    sleep(delay)

            if interrupted:
                break

            move_num_array.append(move_number)

            if stop_requested and stop_requested():
                break
        
        # Return the array of move numbers through the episodes.
        return list(move_num_array)

    def checkpoint_state(self):
        with self._checkpoint_lock:
            random_name, random_keys, random_position, has_gaussian, cached_gaussian = (
                np.random.get_state()
            )
            q_table = None
            if self.Q_hat is not None:
                q_table = [
                    {
                        "state": Environment.state_to_checkpoint(state),
                        "values": values.tolist(),
                    }
                    for state, values in self.Q_hat.items()
                ]
            return {
                "state_format": Environment.STATE_FORMAT,
                "hyperparameters": {
                    "gamma": self.gamma,
                    "alpha": self.alpha,
                    "epsilon": self.epsilon,
                    "min_epsilon": self.min_epsilon,
                    "epsilon_decay_rate": self.epsilon_decay_rate,
                    "episode_num": self.episode_num,
                    "max_moves": self.max_moves,
                },
                "training": {
                    "episodes_completed": self.episodes_completed,
                    "current_episode": self.current_episode,
                    "current_move_count": self.current_move_count,
                    "current_episode_reward": self.current_episode_reward,
                    "current_episode_in_progress": self.current_episode_in_progress,
                    "current_state": (
                        Environment.state_to_checkpoint(self.current_state)
                        if self.current_state is not None
                        else None
                    ),
                    "training_initialized": self.training_initialized,
                    "last_episode_reward": self.last_episode_reward,
                    "last_episode_moves": self.last_episode_moves,
                    "recent_wins": list(self.recent_wins),
                    "recent_moves": list(self.recent_moves),
                },
                "q_table": q_table,
                "environment": self.game_env.checkpoint_state(),
                "numpy_random_state": {
                    "name": random_name,
                    "keys": random_keys.tolist(),
                    "position": int(random_position),
                    "has_gaussian": int(has_gaussian),
                    "cached_gaussian": float(cached_gaussian),
                },
            }

    def evaluate_policy(self, games=100, stop_requested=None):
        if type(games) is not int or games <= 0:
            raise ValueError("The number of evaluation games must be a positive integer.")

        with self._checkpoint_lock:
            if self.Q_hat is None:
                raise ValueError("Train or load an agent before evaluating its policy.")

            environment = Environment(
                self.game_env.layout_copy,
                self.game_env.reward_config,
            )
            random_state = np.random.get_state()
            wins = 0
            completed = 0
            try:
                for _ in range(games):
                    if stop_requested is not None and stop_requested():
                        break
                    environment.reset()
                    state = environment.current_state()
                    done = False

                    for _ in range(self.max_moves):
                        if stop_requested is not None and stop_requested():
                            break
                        valid_actions = [
                            action
                            for action in range(self.action_space_size)
                            if environment.move_verification(action)
                        ]
                        if not valid_actions:
                            break
                        values = self.Q_hat.get(state)
                        action = max(
                            valid_actions,
                            key=lambda candidate: (
                                values[candidate] if values is not None else 0
                            ),
                        )
                        _, state, done = environment.step(action)
                        if done:
                            break

                    if stop_requested is not None and stop_requested():
                        break
                    completed += 1
                    wins += int(environment.is_won())
            finally:
                np.random.set_state(random_state)

            return wins, completed

    def restore_checkpoint_state(self, checkpoint):
        if not isinstance(checkpoint, dict):
            raise ValueError("Checkpoint learning state must be an object.")
        hyperparameters = checkpoint.get("hyperparameters")
        training = checkpoint.get("training")
        q_table = checkpoint.get("q_table")
        if not isinstance(hyperparameters, dict) or not isinstance(training, dict):
            raise ValueError("Checkpoint learning settings are missing.")
        if checkpoint.get("state_format") != Environment.STATE_FORMAT:
            raise ValueError(
                "This checkpoint uses a different Q-learning state format. "
                "Start a new training run with the directional-feature state."
            )
        if q_table is not None and not isinstance(q_table, list):
            raise ValueError("Checkpoint Q-table is invalid.")
        environment_state = checkpoint.get("environment")
        if not isinstance(environment_state, dict):
            raise ValueError("Checkpoint environment state is missing.")
        saved_ghost_positions = environment_state.get("ghost_positions")
        removed_ghosts = (
            isinstance(saved_ghost_positions, list)
            and len(saved_ghost_positions) > len(self.game_env.ghost_positions)
        )

        def decode_learning_state(value):
            return Environment.state_from_checkpoint(value)

        def finite_number(name):
            value = hyperparameters.get(name)
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"Checkpoint {name} is invalid.")
            return float(value)

        gamma = finite_number("gamma")
        alpha = finite_number("alpha")
        epsilon = finite_number("epsilon")
        min_epsilon = finite_number("min_epsilon")
        epsilon_decay_rate = finite_number("epsilon_decay_rate")
        episode_num = hyperparameters.get("episode_num")
        max_moves = hyperparameters.get("max_moves")
        if not 0 <= gamma <= 1 or not 0 <= alpha <= 1:
            raise ValueError("Checkpoint learning rate or discount is out of range.")
        if not 0 <= min_epsilon <= epsilon <= 1:
            raise ValueError("Checkpoint exploration settings are out of range.")
        if not 0 <= epsilon_decay_rate <= 1:
            raise ValueError("Checkpoint exploration decay is out of range.")
        if episode_num is not None and (type(episode_num) is not int or episode_num < 1):
            raise ValueError("Checkpoint episode target is invalid.")
        if type(max_moves) is not int or max_moves < 1:
            raise ValueError("Checkpoint move limit is invalid.")

        restored_table = None
        if q_table is not None:
            restored_table = {}
            for entry in q_table:
                if not isinstance(entry, dict):
                    raise ValueError("Checkpoint Q-table entry is invalid.")
                state = entry.get("state")
                values = entry.get("values")
                if (
                    not isinstance(values, list)
                    or len(values) != self.action_space_size
                    or any(
                        type(value) not in (int, float) or not isfinite(value)
                        for value in values
                    )
                ):
                    raise ValueError("Checkpoint Q-table contains invalid values.")
                state_key = decode_learning_state(state)
                if state_key in restored_table:
                    raise ValueError("Checkpoint Q-table contains duplicate states.")
                restored_table[state_key] = np.asarray(values, dtype=float)

        completed = training.get("episodes_completed")
        current_episode = training.get("current_episode")
        current_moves = training.get("current_move_count")
        current_reward = training.get("current_episode_reward")
        in_progress = training.get("current_episode_in_progress")
        initialized = training.get("training_initialized")
        current_state = training.get("current_state")
        last_reward = training.get("last_episode_reward")
        last_moves = training.get("last_episode_moves")
        recent_wins = training.get("recent_wins")
        recent_moves = training.get("recent_moves")
        if (
            type(completed) is not int
            or completed < 0
            or type(current_episode) is not int
            or current_episode < 0
            or type(current_moves) is not int
            or current_moves < 0
            or type(current_reward) not in (int, float)
            or not isfinite(current_reward)
            or type(in_progress) is not bool
            or type(initialized) is not bool
            or type(last_reward) not in (int, float)
            or not isfinite(last_reward)
            or type(last_moves) is not int
            or last_moves < 0
            or not isinstance(recent_wins, list)
            or len(recent_wins) > 100
            or any(type(won) is not bool for won in recent_wins)
            or not isinstance(recent_moves, list)
            or len(recent_moves) > 1000
            or any(type(moves) is not int or moves < 0 for moves in recent_moves)
        ):
            raise ValueError("Checkpoint episode progress is invalid.")
        if current_state is not None:
            decode_learning_state(current_state)
        if in_progress and (
            current_episode != completed + 1
            or current_moves >= max_moves
            or (episode_num is not None and completed >= episode_num)
        ):
            raise ValueError("Checkpoint in-progress episode is inconsistent.")
        if not in_progress and (current_moves != 0 or current_reward != 0):
            raise ValueError("Checkpoint completed episode state is inconsistent.")
        if in_progress and not initialized:
            raise ValueError("Checkpoint training state is inconsistent.")
        if current_state is None and initialized:
            raise ValueError("Checkpoint current state is missing.")
        if initialized and restored_table is None:
            raise ValueError("Checkpoint Q-table is missing.")
        if episode_num is not None and completed > episode_num:
            raise ValueError("Checkpoint completed episodes exceed the target.")

        random_state = checkpoint.get("numpy_random_state")
        if not isinstance(random_state, dict):
            raise ValueError("Checkpoint random state is missing.")
        random_name = random_state.get("name")
        random_keys = random_state.get("keys")
        random_position = random_state.get("position")
        has_gaussian = random_state.get("has_gaussian")
        cached_gaussian = random_state.get("cached_gaussian")
        if (
            not isinstance(random_name, str)
            or random_name != "MT19937"
            or not isinstance(random_keys, list)
            or len(random_keys) != 624
            or any(type(value) is not int or not 0 <= value <= 0xFFFFFFFF for value in random_keys)
            or type(random_position) is not int
            or not 0 <= random_position <= len(random_keys)
            or type(has_gaussian) is not int
            or has_gaussian not in (0, 1)
            or type(cached_gaussian) not in (int, float)
            or not isfinite(cached_gaussian)
        ):
            raise ValueError("Checkpoint random state is invalid.")

        with self._checkpoint_lock:
            self.game_env.restore_checkpoint_state(environment_state)
            self.gamma = gamma
            self.alpha = alpha
            self.epsilon = epsilon
            self.min_epsilon = min_epsilon
            self.epsilon_decay_rate = epsilon_decay_rate
            self.episode_num = episode_num
            self.max_moves = max_moves
            self.Q_hat = restored_table
            self.episodes_completed = completed
            self.current_episode = current_episode
            self.current_move_count = current_moves
            self.current_episode_reward = float(current_reward)
            self.current_episode_in_progress = in_progress
            self.current_state = (
                decode_learning_state(current_state)
                if current_state is not None
                else None
            )
            self.training_initialized = initialized
            self.last_episode_reward = float(last_reward)
            self.last_episode_moves = last_moves
            self.recent_wins = deque(recent_wins, maxlen=100)
            self.recent_moves = deque(recent_moves, maxlen=1000)
            if self.current_state is not None:
                current_environment_state = self.game_env.current_state()
                if self.current_state != current_environment_state:
                    saved_environment_state = (
                        self.game_env.current_state(saved_ghost_positions)
                        if removed_ghosts
                        else None
                    )
                    if self.current_state == saved_environment_state:
                        self.current_state = current_environment_state
                    else:
                        raise ValueError(
                            "Checkpoint state does not match the saved maze."
                        )
            np.random.set_state(
                (
                    random_name,
                    np.asarray(random_keys, dtype=np.uint32),
                    random_position,
                    has_gaussian,
                    float(cached_gaussian),
                )
            )

    def navigate_optimally(self, max_steps=5000):
        state = self.game_env.reset()  # Reset the environment to the initial state
        steps = 0
        total_reward = 0

        while not self.game_env.is_terminal() and steps < max_steps:
            # Select the best action based on the current state
            temp = self.epsilon
            self.epsilon = 0
            action = self.select_action(state)
            self.epsilon = temp
            
            # Execute the chosen action and observe the new state and reward
            reward, new_state, done = self.game_env.step(action)
            total_reward += reward
            state = new_state

            # Increment the step count
            steps += 1

            # Optional: Display the current state of the environment
            # self.game_env.display()

        return total_reward, steps
