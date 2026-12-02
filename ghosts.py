from collections import deque

import numpy as np


class Ghosts:
    BLINKY = "B"
    AMBUSHER = "P"
    CHASER = BLINKY
    NAMES = (BLINKY, AMBUSHER)
    MOVE_CHANCE = 0.75
    RANDOM_ACTION_CHANCE = 0.10
    START_POSITIONS = ((4, 7), (4, 8))
    DIRECTIONS = {
        0: (0, -1),
        1: (0, 1),
        2: (1, 0),
        3: (-1, 0),
    }

    def __init__(self, layout):
        self.layout = np.array(layout)
        self.start_positions = self._find_start_positions()
        self.positions = list(self.start_positions)

    def _find_start_positions(self):
        if not np.any(self.layout == "A"):
            raise ValueError("Pacman position 'A' not found in the layout.")
        if any(
            not (0 <= row < self.layout.shape[0] and 0 <= col < self.layout.shape[1])
            or self.layout[row, col] in ("W", "A")
            for row, col in self.START_POSITIONS
        ):
            raise ValueError("The maze does not have a valid starting position for the ghost.")
        if len(set(self.START_POSITIONS)) != len(self.NAMES):
            raise ValueError("Ghost starting positions must be distinct.")
        return self.START_POSITIONS

    def reset(self):
        self.positions = list(self.start_positions)
        return list(self.positions)

    def _neighbors(self, position):
        row, col = position
        for delta_row, delta_col in self.DIRECTIONS.values():
            neighbor = (row + delta_row, col + delta_col)
            if (
                0 <= neighbor[0] < self.layout.shape[0]
                and 0 <= neighbor[1] < self.layout.shape[1]
                and self.layout[neighbor] != "W"
            ):
                yield neighbor

    def _distances_from(self, target):
        distances = {target: 0}
        queue = deque([target])
        while queue:
            position = queue.popleft()
            for neighbor in self._neighbors(position):
                if neighbor not in distances:
                    distances[neighbor] = distances[position] + 1
                    queue.append(neighbor)
        return distances

    def distance_between(self, start, target):
        return self._distances_from(tuple(target)).get(tuple(start))

    def _chaser_target(self, pacman_position):
        return pacman_position

    def _ambusher_target(self, pacman_position, pacman_direction):
        direction = {
            0: (0, -1),
            1: (0, 1),
            2: (1, 0),
            3: (-1, 0),
        }[pacman_direction]
        target = pacman_position
        for _ in range(4):
            next_position = (
                target[0] + direction[0],
                target[1] + direction[1],
            )
            if (
                not 0 <= next_position[0] < self.layout.shape[0]
                or not 0 <= next_position[1] < self.layout.shape[1]
                or self.layout[next_position] == "W"
            ):
                break
            target = next_position
        return target

    def move(self, pacman_position, pacman_direction=1):
        pacman_position = tuple(pacman_position)
        targets = {
            self.CHASER: self._chaser_target(pacman_position),
            self.AMBUSHER: self._ambusher_target(
                pacman_position, pacman_direction
            ),
        }
        occupied = set()
        pending = set(self.NAMES)

        move_order = (self.CHASER, self.AMBUSHER)
        for ghost_name in move_order:
            index = self.NAMES.index(ghost_name)
            target = targets[ghost_name]
            distances = self._distances_from(target)
            current = self.positions[index]
            reserved = occupied.union(
                self.positions[self.NAMES.index(other)]
                for other in pending
                if other != ghost_name
            )
            choices = [
                position
                for position in self._neighbors(current)
                if position not in reserved and position in distances
            ]
            if current not in reserved and current in distances:
                choices.append(current)
            if choices and np.random.random() < self.MOVE_CHANCE:
                if np.random.random() < self.RANDOM_ACTION_CHANCE:
                    self.positions[index] = choices[np.random.randint(len(choices))]
                else:
                    self.positions[index] = min(
                        choices, key=lambda position: distances[position]
                    )
            pending.remove(ghost_name)
            occupied.add(self.positions[index])

        return list(self.positions)
