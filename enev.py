from collections import deque
from dataclasses import asdict, dataclass
from math import atan2, floor, pi

import numpy as np
from ghosts import Ghosts


@dataclass(frozen=True)
class RewardConfig:
    move_reward: float = -0.1
    first_pellet_reward: float = 10
    additional_pellet_increment: float = 0
    max_pellet_reward: float = 10
    last_three_pellet_bonus: float = 50
    win_reward: float = 100
    ghost_collision_reward: float = -100
    move_closer_to_pellet_reward: float = 0.2
    move_away_from_pellet_reward: float = -0.2
    ghost_distance_1_reward: float = -5
    ghost_distance_2_reward: float = -2
    ghost_distance_3_reward: float = -0.5
    ghost_distance_4_reward: float = 0
    ghost_distance_5_plus_reward: float = 0

    @classmethod
    def from_checkpoint(cls, reward_data):
        if not isinstance(reward_data, dict):
            raise ValueError("Checkpoint reward settings are invalid.")

        current_fields = set(asdict(cls()))
        previous_current_fields = current_fields - {"last_three_pellet_bonus"}
        legacy_fields = {
            "move_reward",
            "dot_reward",
            "last_dots_bonus",
            "ghost_collision_reward",
            "close_ghost_reward",
            "close_ghost_distance",
            "win_reward",
            "dot_reward_increment",
        }
        directional_fields = {
            "move_closer_to_ghost_reward",
            "move_away_from_ghost_reward",
            "move_away_from_pellet_reward",
            "move_closer_to_pellet_reward",
        }
        accepted_legacy_fields = {
            frozenset(legacy_fields),
            frozenset(legacy_fields | {"nearest_dot_distance_reward"}),
            frozenset(legacy_fields | directional_fields),
            frozenset(
                legacy_fields
                | directional_fields
                | {"nearest_dot_distance_reward"}
            ),
        }
        reward_fields = set(reward_data)

        if reward_fields == current_fields:
            return cls(**reward_data)
        if reward_fields == previous_current_fields:
            return cls(**reward_data, last_three_pellet_bonus=0)
        if reward_fields in accepted_legacy_fields:
            pellet_reward = reward_data.get("nearest_dot_distance_reward")
            return cls(
                move_reward=reward_data["move_reward"],
                first_pellet_reward=reward_data["dot_reward"],
                additional_pellet_increment=reward_data["dot_reward_increment"],
                last_three_pellet_bonus=0,
                win_reward=reward_data["win_reward"],
                ghost_collision_reward=reward_data["ghost_collision_reward"],
                move_closer_to_pellet_reward=reward_data.get(
                    "move_closer_to_pellet_reward",
                    (
                        pellet_reward
                        if pellet_reward is not None
                        else cls.move_closer_to_pellet_reward
                    ),
                ),
                move_away_from_pellet_reward=reward_data.get(
                    "move_away_from_pellet_reward",
                    (
                        -pellet_reward
                        if pellet_reward is not None
                        else cls.move_away_from_pellet_reward
                    ),
                ),
            )

        raise ValueError("Checkpoint reward settings are invalid.")


class Environment:
    STATE_FORMAT = "directional-features-v3"

    def __init__(self, layout, reward_config=None) -> None:
        self.reward_config = reward_config or RewardConfig()
        self.layout_copy = np.array(layout)
        self.terrain = self.layout_copy.copy()
        self.pacman = self.find_pacman()
        self.terrain[tuple(self.pacman)] = 'E'
        self.ghost_controller = Ghosts(self.layout_copy)
        self.ghost_positions = self.ghost_controller.reset()
        self.points = 0
        self.lost = False
        self.pacman_direction = 1
        self.layout = self.terrain.copy()
        self._render()
        
    def find_pacman(self):
        pacman_positions = np.argwhere(self.layout_copy == 'A')
        if pacman_positions.size > 0:
            return [int(coordinate) for coordinate in pacman_positions[0]]
        else:
            raise ValueError("Pacman position 'A' not found in the layout.")

    def is_terminal(self):
        return self.lost or not np.any(self.terrain == 'D')

    def is_won(self):
        return not self.lost and not np.any(self.terrain == 'D')

    def _render(self):
        self.layout = self.terrain.copy()
        for ghost_name, (row, col) in zip(Ghosts.NAMES, self.ghost_positions):
            self.layout[row, col] = ghost_name
        self.layout[tuple(self.pacman)] = 'A'
    
    def manhattan_distance(self, p1, p2):
        # Calculate the L1 norm or manhattan norm.
        return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

    def _nearest_ghost_distance(self, position):
        distances = (
            self.ghost_controller.distance_between(position, ghost_position)
            for ghost_position in self.ghost_positions
        )
        reachable_distances = [
            distance for distance in distances if distance is not None
        ]
        return min(reachable_distances) if reachable_distances else None

    def _nearest_dot_distance_from(self, position, dot_positions):
        if not len(dot_positions):
            return None
        dots = set()
        for dot in dot_positions:
            dots.add((int(dot[0]), int(dot[1])))
        distances = self._path_distances_from(position)
        reachable_distances = [
            distances[dot] for dot in dots if dot in distances
        ]
        return min(reachable_distances) if reachable_distances else None

    def _path_distances_from(self, position):
        position = tuple(int(coordinate) for coordinate in position)
        distances = {position: 0}
        queue = deque([position])
        while queue:
            current = queue.popleft()
            row, column = current
            for neighbor in (
                (row - 1, column),
                (row + 1, column),
                (row, column - 1),
                (row, column + 1),
            ):
                if (
                    0 <= neighbor[0] < self.terrain.shape[0]
                    and 0 <= neighbor[1] < self.terrain.shape[1]
                    and self.terrain[neighbor] != "W"
                    and neighbor not in distances
                ):
                    distances[neighbor] = distances[current] + 1
                    queue.append(neighbor)
        return distances

    @staticmethod
    def _direction8(origin, target):
        """Return the N, NE, E, SE, S, SW, W, or NW direction index."""
        delta_row = target[0] - origin[0]
        delta_column = target[1] - origin[1]
        if delta_row == 0 and delta_column == 0:
            return 0
        angle = atan2(-delta_row, delta_column)
        east_counterclockwise_octant = floor(
            (angle + pi / 8) / (pi / 4)
        ) % 8
        return (2 - east_counterclockwise_octant) % 8
    
    def nearest_dots_distances(self, pacman_pos, num_dots = 3):
        dot_positions = np.argwhere(self.terrain == 'D')
        sorted_distances = sorted([self.manhattan_distance(pacman_pos, dot_pos) for dot_pos in dot_positions])
        while len(sorted_distances) < num_dots:
            sorted_distances.append(self.layout.shape[0] + self.layout.shape[1] - 1)  # Replace 'max_distance' with an appropriate value
        return sorted_distances[:num_dots]    
    
    def current_state(self, ghost_positions=None):
        """Return wall mask, capped remaining pellets, target directions, and ghost distance."""
        wall_directions = (
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
        )
        wall_mask = 0
        for bit, (delta_row, delta_column) in enumerate(wall_directions):
            neighbor = (
                self.pacman[0] + delta_row,
                self.pacman[1] + delta_column,
            )
            if (
                not 0 <= neighbor[0] < self.terrain.shape[0]
                or not 0 <= neighbor[1] < self.terrain.shape[1]
                or self.terrain[neighbor] == "W"
            ):
                wall_mask |= 1 << bit

        distances = self._path_distances_from(self.pacman)
        pellet_positions = [
            tuple(int(coordinate) for coordinate in position)
            for position in np.argwhere(self.terrain == "D")
        ]
        nearest_pellet = min(
            (
                position
                for position in pellet_positions
                if position in distances
            ),
            key=lambda position: (distances[position], position),
            default=None,
        )
        pellet_direction = (
            self._direction8(self.pacman, nearest_pellet)
            if nearest_pellet is not None
            # A missing pellet target only occurs in a terminal state.
            else 0
        )

        reachable_ghosts = [
            tuple(int(coordinate) for coordinate in position)
            for position in (
                self.ghost_positions if ghost_positions is None else ghost_positions
            )
            if tuple(position) in distances
        ]
        nearest_ghost = min(
            reachable_ghosts,
            key=lambda position: (distances[position], position),
            default=None,
        )
        ghost_direction = (
            self._direction8(self.pacman, nearest_ghost)
            if nearest_ghost is not None
            else 0
        )
        ghost_distance = (
            distances[nearest_ghost] if nearest_ghost is not None else 3
        )
        ghost_distance_bucket = max(1, min(3, ghost_distance))

        return (
            wall_mask,
            min(len(pellet_positions), 3),
            pellet_direction,
            ghost_direction,
            ghost_distance_bucket,
        )

    @staticmethod
    def state_to_checkpoint(state):
        if not isinstance(state, tuple) or len(state) != 5:
            raise ValueError("Learning state must contain five features.")
        (
            wall_mask,
            remaining_pellets,
            pellet_direction,
            ghost_direction,
            ghost_distance,
        ) = state
        if (
            type(wall_mask) is not int
            or not 0 <= wall_mask <= 15
            or type(remaining_pellets) is not int
            or not 0 <= remaining_pellets <= 3
            or type(pellet_direction) is not int
            or not 0 <= pellet_direction <= 7
            or type(ghost_direction) is not int
            or not 0 <= ghost_direction <= 7
            or type(ghost_distance) is not int
            or not 1 <= ghost_distance <= 3
        ):
            raise ValueError("Learning state contains an invalid feature value.")
        return list(state)

    @staticmethod
    def state_from_checkpoint(state):
        if (
            not isinstance(state, list)
            or len(state) != 5
            or any(type(feature) is not int for feature in state)
        ):
            raise ValueError("Checkpoint learning state has an invalid format.")
        decoded = tuple(state)
        Environment.state_to_checkpoint(decoded)
        return decoded
    
    def reset(self):
        # Reset the game.
        self.terrain = self.layout_copy.copy()
        self.pacman = self.find_pacman()
        self.terrain[tuple(self.pacman)] = 'E'
        self.points = 0
        self.lost = False
        self.pacman_direction = 1
        self.ghost_positions = self.ghost_controller.reset()
        self._render()
        return self.current_state()

    def checkpoint_state(self):
        return {
            "terrain": self.terrain.tolist(),
            "pacman": [int(coordinate) for coordinate in self.pacman],
            "ghost_positions": [
                [int(coordinate) for coordinate in position]
                for position in self.ghost_positions
            ],
            "points": self.points,
            "lost": self.lost,
            "pacman_direction": self.pacman_direction,
            "reward_config": asdict(self.reward_config),
        }

    def restore_checkpoint_state(self, state):
        if not isinstance(state, dict):
            raise ValueError("Checkpoint environment state must be an object.")
        terrain = np.asarray(state.get("terrain"), dtype=str)
        if terrain.shape != self.layout_copy.shape:
            raise ValueError("Checkpoint maze dimensions do not match this game.")
        if not np.isin(terrain, ("W", "E", "D")).all():
            raise ValueError("Checkpoint maze contains an invalid tile.")
        if not np.array_equal(terrain == "W", self.layout_copy == "W") or np.any(
            (terrain == "D") & (self.layout_copy != "D")
        ):
            raise ValueError("Checkpoint maze tiles do not match the original maze.")

        def position(value, name):
            if (
                not isinstance(value, list)
                or len(value) != 2
                or any(type(coordinate) is not int for coordinate in value)
            ):
                raise ValueError(f"Checkpoint {name} is invalid.")
            row, col = value
            if not (0 <= row < terrain.shape[0] and 0 <= col < terrain.shape[1]):
                raise ValueError(f"Checkpoint {name} is outside the maze.")
            return (row, col)

        pacman = list(position(state.get("pacman"), "Pac-Man position"))
        saved_ghost_positions = state.get("ghost_positions")
        if (
            not isinstance(saved_ghost_positions, list)
            or len(saved_ghost_positions) < len(Ghosts.NAMES)
        ):
            raise ValueError("Checkpoint ghost positions are invalid.")
        saved_ghost_positions = [
            position(value, f"Ghost {index + 1} position")
            for index, value in enumerate(saved_ghost_positions)
        ]
        if terrain[tuple(pacman)] != "E" or any(
            terrain[tuple(ghost)] == "W" for ghost in saved_ghost_positions
        ):
            raise ValueError("Checkpoint character positions are invalid.")
        if len(set(saved_ghost_positions)) != len(saved_ghost_positions):
            raise ValueError("Checkpoint ghosts cannot occupy the same tile.")
        ghost_positions = saved_ghost_positions[:len(Ghosts.NAMES)]

        points = state.get("points")
        lost = state.get("lost")
        direction = state.get("pacman_direction")
        if type(points) is not int or points < 0:
            raise ValueError("Checkpoint dot count is invalid.")
        if type(lost) is not bool:
            raise ValueError("Checkpoint loss state is invalid.")
        if type(direction) is not int or direction not in range(4):
            raise ValueError("Checkpoint Pac-Man direction is invalid.")
        if points != int(np.count_nonzero(self.layout_copy == "D")) - int(
            np.count_nonzero(terrain == "D")
        ):
            raise ValueError("Checkpoint dot count does not match the maze.")
        if not lost and any(tuple(pacman) == ghost for ghost in ghost_positions):
            raise ValueError("Checkpoint collision state is inconsistent.")

        self.reward_config = RewardConfig.from_checkpoint(state.get("reward_config"))
        self.terrain = terrain.copy()
        self.pacman = pacman
        self.ghost_positions = ghost_positions
        self.ghost_controller.positions = list(ghost_positions)
        self.points = points
        self.lost = lost
        self.pacman_direction = direction
        self._render()
    
    def move_pacman(self, action):
        # Verify to see if the move is valid or not.
        assert self.move_verification(action) == 1, "Move not valid!"

        reward = self.reward_config.move_reward

        self.terrain[self.pacman[0], self.pacman[1]] = 'E'

        # Update the pacman coordinates.
        # Move left.
        if action == 0:
            self.pacman[1] -= 1 
        
        # Move right.
        elif action == 1: 
            self.pacman[1] += 1 

        # Move down.    
        elif action == 2: 
            self.pacman[0] += 1 
        
        # Move up.
        else:
            self.pacman[0] -= 1
        self.pacman_direction = action
        
        if self.terrain[self.pacman[0], self.pacman[1]] == 'D':
            reward += min(
                self.reward_config.first_pellet_reward
                + self.points * self.reward_config.additional_pellet_increment,
                self.reward_config.max_pellet_reward,
            )
            if np.count_nonzero(self.terrain == "D") <= 3:
                reward += self.reward_config.last_three_pellet_bonus
            self.points += 1
            self.terrain[self.pacman[0], self.pacman[1]] = 'E'

        self._render()
        return reward

    def move_verification(self, action):
        row, col = self.pacman

        # Check for left move.
        if action == 0:
            if col > 0 and self.terrain[row, col - 1] != 'W':
                return 1

        # Check for right move.
        elif action == 1:
            if col < self.layout.shape[1] - 1 and self.terrain[row, col + 1] != 'W':
                return 1

        # Check for down move.
        elif action == 2:
            if row < self.layout.shape[0] - 1 and self.terrain[row + 1, col] != 'W':
                return 1

        # Check for up move.
        elif action == 3:
            if row > 0 and self.terrain[row - 1, col] != 'W':
                return 1
            
        return 0
    
    def step(self, action):
        reward = 0
        done = False
        dot_positions = np.argwhere(self.terrain == "D")
        previous_dot_distance = self._nearest_dot_distance_from(
            self.pacman, dot_positions
        )

        # Move the pacman.
        reward += self.move_pacman(action)
        current_dot_distance = self._nearest_dot_distance_from(
            self.pacman, np.argwhere(self.terrain == "D")
        )
        if previous_dot_distance is not None and current_dot_distance is not None:
            if current_dot_distance < previous_dot_distance:
                reward += self.reward_config.move_closer_to_pellet_reward
            elif current_dot_distance > previous_dot_distance:
                reward += self.reward_config.move_away_from_pellet_reward

        if tuple(self.pacman) in self.ghost_positions:
            self.lost = True

        if not self.lost:
            self.ghost_positions = self.ghost_controller.move(
                tuple(self.pacman), self.pacman_direction
            )
            if tuple(self.pacman) in self.ghost_positions:
                self.lost = True

        if self.lost:
            reward += self.reward_config.ghost_collision_reward
        else:
            ghost_distance = self._nearest_ghost_distance(self.pacman)
            if ghost_distance == 1:
                reward += self.reward_config.ghost_distance_1_reward
            elif ghost_distance == 2:
                reward += self.reward_config.ghost_distance_2_reward
            elif ghost_distance == 3:
                reward += self.reward_config.ghost_distance_3_reward
            elif ghost_distance == 4:
                reward += self.reward_config.ghost_distance_4_reward
            else:
                reward += self.reward_config.ghost_distance_5_plus_reward

        self._render()

        # Check to see if the game is over or not.
        if self.is_terminal():
            if self.is_won():
                reward += self.reward_config.win_reward
            done = True

        # Create the new state as a tuple of the new position of the pacman.
        new_state = self.current_state()
        # self.display()

        return reward, new_state, done

    
    def display(self):
        print(self.layout)