from collections import deque
import json
from math import isfinite, sin
import os
from pathlib import Path
import tempfile
from threading import Event, Lock
from time import monotonic

from PySide6.QtCore import (
    QObject,
    QPointF,
    QRectF,
    QThread,
    QTimer,
    QFile,
    QIODevice,
    Qt,
    Signal,
    Slot,
)
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen, QPolygonF
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QLabel,
    QMessageBox,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QWidget,
)

from enev import Environment, RewardConfig
from RL_Agent import RL_Agent


LAYOUT = [
    ["D", "D", "D", "D", "D", "D", "D", "D", "D", "D", "D", "D", "D", "D", "D"],
    ["D", "W", "W", "D", "W", "W", "D", "D", "D", "W", "W", "D", "W", "W", "D"],
    ["D", "D", "D", "D", "W", "D", "D", "W", "D", "D", "W", "D", "D", "D", "D"],
    ["D", "W", "W", "D", "W", "D", "W", "W", "W", "D", "W", "D", "W", "W", "D"],
    ["D", "D", "D", "D", "W", "D", "D", "E", "E", "D", "D", "D", "D", "D", "D"],
    ["D", "W", "D", "W", "W", "D", "W", "D", "W", "W", "W", "W", "D", "W", "D"],
    ["D", "W", "D", "D", "D", "D", "W", "D", "W", "D", "D", "D", "D", "W", "D"],
    ["D", "D", "D", "W", "W", "D", "W", "D", "W", "D", "W", "W", "D", "D", "D"],
    ["D", "W", "D", "D", "D", "D", "D", "D", "D", "D", "D", "D", "D", "W", "D"],
    ["D", "W", "W", "W", "D", "W", "W", "W", "D", "W", "D", "W", "W", "W", "D"],
    ["A", "D", "D", "D", "D", "D", "D", "D", "D", "D", "D", "D", "D", "D", "D"],
]


class NoWheelSpinBox(QSpinBox):
    def wheelEvent(self, event):
        event.ignore()


class NoWheelDoubleSpinBox(QDoubleSpinBox):
    def wheelEvent(self, event):
        event.ignore()


class PacmanMainWindow(QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.before_close = None

    def closeEvent(self, event):
        if self.before_close is not None:
            self.before_close()
        super().closeEvent(event)


class PacmanUiLoader(QUiLoader):
    def createWidget(self, class_name, parent=None, name=""):
        widget_types = {
            "QMainWindow": PacmanMainWindow,
            "QSpinBox": NoWheelSpinBox,
            "QDoubleSpinBox": NoWheelDoubleSpinBox,
        }
        widget_type = widget_types.get(class_name)
        if widget_type is None:
            return super().createWidget(class_name, parent, name)
        widget = widget_type(parent)
        widget.setObjectName(name)
        return widget


class MazeWidget(QWidget):
    CELL_SIZE = 33
    MARGIN = 6
    COLORS = {
        "B": QColor("#fb7185"),
        "P": QColor("#f472b6"),
    }

    def __init__(self, rows, columns, parent=None):
        super().__init__(parent)
        self.rows = rows
        self.columns = columns
        self.setFixedSize(
            columns * self.CELL_SIZE + self.MARGIN * 2,
            rows * self.CELL_SIZE + self.MARGIN * 2,
        )
        self._layout = None
        self._start_positions = {}
        self._target_positions = {}
        self._animation_started = 0.0
        self._animation_duration = 0.0
        self._direction = 1
        self._animation_timer = QTimer(self)
        self._animation_timer.setInterval(16)
        self._animation_timer.timeout.connect(self._advance_animation)

    @staticmethod
    def _entity_positions(layout):
        positions = {}
        for row, values in enumerate(layout):
            for col, value in enumerate(values):
                if value in ("A", "B", "P"):
                    positions[value] = (float(row), float(col))
        return positions

    def _current_positions(self):
        if not self._animation_duration:
            return dict(self._target_positions)
        progress = min(
            1.0,
            (monotonic() - self._animation_started) / self._animation_duration,
        )
        eased = progress * progress * (3 - 2 * progress)
        positions = {}
        for name, target in self._target_positions.items():
            start = self._start_positions.get(name, target)
            positions[name] = (
                start[0] + (target[0] - start[0]) * eased,
                start[1] + (target[1] - start[1]) * eased,
            )
        return positions

    def set_layout(self, layout, direction=1, duration_ms=120):
        new_positions = self._entity_positions(layout)
        if self._layout is None:
            self._start_positions = dict(new_positions)
        else:
            self._start_positions = self._current_positions()

        self._layout = layout.copy()
        self._target_positions = new_positions
        self._direction = direction
        self._animation_started = monotonic()
        self._animation_duration = max(0.001, duration_ms / 1000)
        if self._start_positions != self._target_positions:
            self._animation_timer.start()
        else:
            self._animation_timer.stop()
        self.update()

    def _advance_animation(self):
        if monotonic() - self._animation_started >= self._animation_duration:
            self._animation_timer.stop()
        self.update()

    def _center(self, row, col):
        return QPointF(
            self.MARGIN + (col + 0.5) * self.CELL_SIZE,
            self.MARGIN + (row + 0.5) * self.CELL_SIZE,
        )

    def paintEvent(self, event):
        if self._layout is None:
            return
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            background = QLinearGradient(0, 0, self.width(), self.height())
            background.setColorAt(0, QColor("#10182a"))
            background.setColorAt(1, QColor("#0a0e18"))
            painter.fillRect(self.rect(), background)

            for row, values in enumerate(self._layout):
                for col, value in enumerate(values):
                    x = self.MARGIN + col * self.CELL_SIZE
                    y = self.MARGIN + row * self.CELL_SIZE
                    tile = QRectF(
                        x + 2, y + 2, self.CELL_SIZE - 4, self.CELL_SIZE - 4
                    )
                    if value == "W":
                        painter.setPen(QPen(QColor(47, 215, 231, 58), 3.0))
                        painter.setBrush(QColor("#20365e"))
                        painter.drawRoundedRect(tile, 9, 9)
                        painter.setPen(QPen(QColor("#5277bd"), 1))
                        painter.setBrush(QColor("#192b4d"))
                        painter.drawRoundedRect(tile.adjusted(2, 2, -2, -2), 7, 7)
                    elif value == "D":
                        painter.setPen(Qt.PenStyle.NoPen)
                        painter.setBrush(QColor(255, 200, 87, 35))
                        painter.drawEllipse(self._center(row, col), 9, 9)
                        painter.setBrush(QColor("#ffe29a"))
                        painter.drawEllipse(self._center(row, col), 3.5, 3.5)
                    else:
                        painter.setPen(QPen(QColor(48, 65, 92, 48), 1))
                        painter.setBrush(QColor(12, 19, 32, 90))
                        painter.drawRoundedRect(tile, 8, 8)

            painter.setPen(QPen(QColor("#263b5c"), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(
                QRectF(1, 1, self.width() - 2, self.height() - 2), 12, 12
            )

            positions = self._current_positions()
            if "A" in positions:
                self._draw_pacman(painter, positions["A"])
            for name in ("B", "P"):
                if name in positions:
                    self._draw_ghost(painter, positions[name], self.COLORS[name])
        finally:
            painter.end()

    def _draw_pacman(self, painter, position):
        center = self._center(*position)
        radius = self.CELL_SIZE * 0.34
        painter.setPen(QPen(QColor("#fff0b8"), 1.5))
        painter.setBrush(QColor("#ffd166"))
        painter.drawEllipse(center, radius, radius)

        direction_vectors = {
            0: (-1, 0),
            1: (1, 0),
            2: (0, 1),
            3: (0, -1),
        }
        dx, dy = direction_vectors[self._direction]
        jaw = radius * (0.08 + 0.2 * (0.5 + 0.5 * sin(monotonic() * 12)))
        mouth = QPolygonF(
            [
                center,
                QPointF(center.x() + dx * radius, center.y() + dy * radius),
                QPointF(
                    center.x() + dx * radius * 0.55 - dy * jaw,
                    center.y() + dy * radius * 0.55 + dx * jaw,
                ),
                QPointF(
                    center.x() + dx * radius * 0.55 + dy * jaw,
                    center.y() + dy * radius * 0.55 - dx * jaw,
                ),
            ]
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#111827"))
        painter.drawPolygon(mouth)
        painter.setBrush(QColor("#fff8e7"))
        painter.drawEllipse(
            QPointF(center.x() + dx * 2 - dy * 4, center.y() + dy * 2 + dx * 4),
            2,
            2,
        )

    def _draw_ghost(self, painter, position, color):
        center = self._center(*position)
        radius = self.CELL_SIZE * 0.31
        body = QRectF(
            center.x() - radius,
            center.y() - radius,
            radius * 2,
            radius * 2,
        )
        painter.setPen(QPen(color.lighter(145), 1.5))
        ghost_gradient = QLinearGradient(body.topLeft(), body.bottomLeft())
        ghost_gradient.setColorAt(0, color.lighter(125))
        ghost_gradient.setColorAt(1, color.darker(110))
        painter.setBrush(ghost_gradient)
        painter.drawEllipse(body)
        painter.drawRect(
            QRectF(body.left(), center.y(), body.width(), radius * 0.9)
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#191e2b"))
        for index in range(3):
            x = body.left() + (index + 0.5) * body.width() / 3
            painter.drawEllipse(
                QPointF(x, body.bottom() - 1), body.width() / 6, body.width() / 6
            )
        eye_y = center.y() - radius * 0.05
        for eye_x in (center.x() - radius * 0.34, center.x() + radius * 0.34):
            painter.setBrush(QColor("#ffffff"))
            painter.drawEllipse(QPointF(eye_x, eye_y), radius * 0.24, radius * 0.29)
            painter.setBrush(QColor("#25314b"))
            painter.drawEllipse(
                QPointF(eye_x + radius * 0.07, eye_y), radius * 0.1, radius * 0.14
            )


class TrainingSpeed:
    def __init__(self, moves_per_second):
        self._lock = Lock()
        self._moves_per_second = moves_per_second

    def set_rate(self, moves_per_second):
        with self._lock:
            self._moves_per_second = moves_per_second

    def get_step_delay(self):
        with self._lock:
            if self._moves_per_second == 0 or self._moves_per_second >= 60:
                return 0.0
            return 1.0 / self._moves_per_second


class TrainingWorker(QObject):
    progress = Signal(dict)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, agent, pause_event, stop_event, step_delay):
        super().__init__()
        self.agent = agent
        self.pause_event = pause_event
        self.stop_event = stop_event
        self.step_delay = step_delay

    @Slot()
    def run(self):
        try:
            results = self.agent.learn_Q(
                on_progress=self.progress.emit,
                stop_requested=self.stop_event.is_set,
                pause_event=self.pause_event,
                step_delay=self.step_delay,
            )
            self.finished.emit(results)
        except Exception as error:
            self.failed.emit(str(error))
            self.finished.emit(None)


class PolicyEvaluationWorker(QObject):
    finished = Signal(int, int)
    failed = Signal(str)

    def __init__(self, agent, games, stop_event):
        super().__init__()
        self.agent = agent
        self.games = games
        self.stop_event = stop_event

    @Slot()
    def run(self):
        try:
            wins, completed = self.agent.evaluate_policy(
                self.games,
                stop_requested=self.stop_event.is_set,
            )
            self.finished.emit(wins, completed)
        except Exception as error:
            self.failed.emit(str(error))


class PacmanApp(QObject):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.window = self._load_ui()
        self.window.before_close = self._stop_training_thread
        self.reward_config = RewardConfig()
        self.environment = Environment(LAYOUT, self.reward_config)
        self.agent = None
        self._checkpoint_loaded = False
        self.thread = None
        self.worker = None
        self.evaluation_thread = None
        self.evaluation_worker = None
        self.evaluation_stop_event = None
        self.pause_event = None
        self.stop_event = None
        self.history = deque(maxlen=1000)
        self.training_speed = TrainingSpeed(self._control("speedInput").value())
        self.policy_timer = QTimer(self.window)
        self.policy_timer.timeout.connect(self._policy_step)

        self.win_results = deque(maxlen=100)
        self.total_completed = 0
        self.maze_widget = None
        self._create_board()
        self._connect_controls()
        self._control("saveCheckpointButton").setEnabled(False)
        legend = self.window.findChild(QLabel, "legendLabel")
        if legend is None:
            raise RuntimeError("The UI is missing its maze legend.")
        legend.setTextFormat(Qt.TextFormat.RichText)
        legend.setText(
            '<span style="color:#ffd166">● PAC-MAN</span> &nbsp; '
            '<span style="color:#fb7185">● BLINKY · CHASER</span> &nbsp; '
            '<span style="color:#f472b6">● PINKY · AMBUSHER</span> &nbsp; '
            '<span style="color:#ffe29a">● DOTS</span>'
        )
        legend.setToolTip(
            "Pac-Man moves four times for every three ghost moves. "
            "Blinky chases Pac-Man; Pinky targets four tiles ahead."
        )
        self._set_mode("READY")
        self._render_board(self.environment.layout)
        self.window.show()

    @staticmethod
    def _load_ui():
        ui_file = QFile(str(Path(__file__).with_name("pacman.ui")))
        if not ui_file.open(QIODevice.OpenModeFlag.ReadOnly):
            raise RuntimeError(f"Unable to open the UI file: {ui_file.fileName()}")
        try:
            window = PacmanUiLoader().load(ui_file)
        finally:
            ui_file.close()
        if window is None:
            raise RuntimeError("Qt could not load pacman.ui.")
        settings_grid = window.findChild(QGridLayout, "settingsGrid")
        if settings_grid is None:
            raise RuntimeError("The UI is missing its settings grid.")
        for index in range(settings_grid.count()):
            item = settings_grid.itemAt(index)
            row, _, _, _ = settings_grid.getItemPosition(index)
            widget = item.widget()
            if isinstance(widget, QLabel):
                widget.setWordWrap(True)
                widget.setMaximumWidth(260 if row == 0 else 140)
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                widget.setMaximumWidth(112)
            elif isinstance(widget, QCheckBox):
                widget.setMaximumWidth(260)
        settings_grid.invalidate()
        settings_grid.activate()
        settings_grid.parentWidget().updateGeometry()
        panel = window.findChild(QWidget, "panelCard")
        if panel is None:
            raise RuntimeError("The UI is missing its control panel.")
        panel.layout().invalidate()
        panel.layout().activate()
        panel.updateGeometry()
        return window

    def _create_board(self):
        board_grid = self.window.findChild(QGridLayout, "boardGrid")
        if board_grid is None:
            raise RuntimeError("The UI is missing its boardGrid layout.")
        self.maze_widget = MazeWidget(len(LAYOUT), len(LAYOUT[0]))
        board_grid.addWidget(self.maze_widget, 0, 0, len(LAYOUT), len(LAYOUT[0]))
        board_grid.setAlignment(self.maze_widget, Qt.AlignmentFlag.AlignCenter)

    def _connect_controls(self):
        self._control("trainButton").clicked.connect(self.start_training)
        self._control("pauseButton").clicked.connect(self.toggle_pause)
        self._control("stopButton").clicked.connect(self.stop_training)
        self._control("policyButton").clicked.connect(self.run_policy)
        self._control("evaluatePolicyButton").clicked.connect(
            self.evaluate_policy
        )
        self._control("resetButton").clicked.connect(self.reset_learning)
        self._control("saveCheckpointButton").clicked.connect(self.save_checkpoint)
        self._control("loadCheckpointButton").clicked.connect(self.load_checkpoint)
        self._control("infiniteInput").toggled.connect(
            lambda checked: self._control("episodesInput").setEnabled(not checked)
        )
        self._control("infiniteInput").toggled.connect(
            self._on_live_training_setting_changed
        )
        self._control("speedInput").valueChanged.connect(self._on_speed_changed)
        for name in (
            "episodesInput",
            "alphaInput",
            "gammaInput",
            "epsilonInput",
            "decayInput",
            "minEpsilonInput",
            "maxMovesInput",
            "moveRewardInput",
            "dotRewardInput",
            "dotRewardIncrementInput",
            "lastDotsBonusInput",
            "lastThreePelletBonusInput",
            "winRewardInput",
            "collisionRewardInput",
            "closeGhostRewardInput",
            "closeGhostDistanceInput",
            "moveCloserToGhostRewardInput",
            "moveAwayFromGhostRewardInput",
            "moveCloserToPelletRewardInput",
            "moveAwayFromPelletRewardInput",
            "ghostDistance5PlusRewardInput",
        ):
            self._control(name).valueChanged.connect(
                self._on_live_training_setting_changed
            )

    def _render_board(self, layout, direction=None):
        if direction is None:
            direction = self.environment.pacman_direction
        moves_per_second = self._control("speedInput").value()
        animation_duration = (
            16
            if moves_per_second == 0 or moves_per_second >= 60
            else max(12, min(160, int(800 / moves_per_second)))
        )
        self.maze_widget.set_layout(
            layout,
            direction,
            duration_ms=animation_duration,
        )

    @staticmethod
    def _policy_interval(moves_per_second):
        if moves_per_second == 0:
            return 16
        return max(16, int(1000 / moves_per_second))

    def _control(self, name):
        control_types = {
            "trainButton": QPushButton,
            "pauseButton": QPushButton,
            "stopButton": QPushButton,
            "policyButton": QPushButton,
            "evaluatePolicyButton": QPushButton,
            "resetButton": QPushButton,
            "saveCheckpointButton": QPushButton,
            "loadCheckpointButton": QPushButton,
            "infiniteInput": QCheckBox,
            "episodesInput": QSpinBox,
            "maxMovesInput": QSpinBox,
            "speedInput": QSpinBox,
            "moveRewardInput": QDoubleSpinBox,
            "winRewardInput": QDoubleSpinBox,
            "dotRewardInput": QDoubleSpinBox,
            "dotRewardIncrementInput": QDoubleSpinBox,
            "lastDotsBonusInput": QDoubleSpinBox,
            "lastThreePelletBonusInput": QDoubleSpinBox,
            "collisionRewardInput": QDoubleSpinBox,
            "closeGhostRewardInput": QDoubleSpinBox,
            "closeGhostDistanceInput": QDoubleSpinBox,
            "moveCloserToGhostRewardInput": QDoubleSpinBox,
            "moveAwayFromGhostRewardInput": QDoubleSpinBox,
            "moveCloserToPelletRewardInput": QDoubleSpinBox,
            "moveAwayFromPelletRewardInput": QDoubleSpinBox,
            "ghostDistance5PlusRewardInput": QDoubleSpinBox,
            "alphaInput": QDoubleSpinBox,
            "gammaInput": QDoubleSpinBox,
            "epsilonInput": QDoubleSpinBox,
            "decayInput": QDoubleSpinBox,
            "minEpsilonInput": QDoubleSpinBox,
            "trainingProgress": QProgressBar,
            "historyLog": QPlainTextEdit,
            "boardStatus": QLabel,
            "modeBadge": QLabel,
            "episodeValue": QLabel,
            "rewardValue": QLabel,
            "epsilonValue": QLabel,
            "statesValue": QLabel,
            "winRateValue": QLabel,
        }
        control_type = control_types.get(name)
        if control_type is None:
            raise RuntimeError(f"No widget type is configured for {name}.")
        control = self.window.findChild(control_type, name)
        if control is None:
            raise RuntimeError(f"The UI is missing the {name} control.")
        return control

    def _set_mode(self, text, color="#39e6c1"):
        badge = self._control("modeBadge")
        badge.setText(f"● {text}")
        background = {
            "#39e6c1": "#10251f",
            "#ffd166": "#292313",
            "#ff9aab": "#2b1820",
            "#ff718b": "#2b1820",
        }.get(color, "#101827")
        badge.setStyleSheet(
            f"background: {background}; color: {color}; border: 1px solid {color}; "
            "border-radius: 10px; padding: 8px 12px; "
            "font-size: 10px; font-weight: 800;"
        )

    def _set_training_controls(self, active):
        for name in (
            "trainButton",
            "resetButton",
            "policyButton",
            "evaluatePolicyButton",
        ):
            self._control(name).setEnabled(not active)
        self._control("episodesInput").setEnabled(
            not self._control("infiniteInput").isChecked()
        )
        self._control("saveCheckpointButton").setEnabled(self.agent is not None)
        self._control("loadCheckpointButton").setEnabled(
            not active and self.thread is None
        )
        self._control("resetButton").setEnabled(
            not active
        )
        self._control("policyButton").setEnabled(
            not active
            and not self._checkpoint_loaded
            and self.agent is not None
            and bool(self.agent.Q_hat)
        )
        self._control("evaluatePolicyButton").setEnabled(
            not active and self.agent is not None and bool(self.agent.Q_hat)
        )
        self._control("pauseButton").setEnabled(active)
        self._control("stopButton").setEnabled(active)

    def _on_live_training_setting_changed(self, *_):
        if self.agent is None or self.thread is None:
            return

        control = self.sender()
        name = control.objectName()
        if name == "minEpsilonInput" and (
            self._control("epsilonInput").value() < control.value()
        ):
            self._control("epsilonInput").setValue(control.value())
        elif name == "epsilonInput" and (
            control.value() < self._control("minEpsilonInput").value()
        ):
            control.setValue(self._control("minEpsilonInput").value())

        if (
            name == "maxMovesInput"
            and self.agent.current_episode_in_progress
            and control.value() <= self.agent.current_move_count
        ):
            control.setValue(self.agent.current_move_count + 1)

        with self.agent._checkpoint_lock:
            if name == "alphaInput":
                self.agent.alpha = control.value()
            elif name == "gammaInput":
                self.agent.gamma = control.value()
            elif name == "epsilonInput":
                self.agent.epsilon = control.value()
            elif name == "minEpsilonInput":
                self.agent.min_epsilon = control.value()
            elif name == "decayInput":
                self.agent.epsilon_decay_rate = control.value()
            elif name == "episodesInput" or name == "infiniteInput":
                self.agent.episode_num = (
                    None
                    if self._control("infiniteInput").isChecked()
                    else self._control("episodesInput").value()
                )
            elif name == "maxMovesInput":
                self.agent.max_moves = control.value()
            else:
                self.reward_config = self._reward_config_from_controls()
                self.agent.game_env.reward_config = self.reward_config

        if name in ("episodesInput", "infiniteInput"):
            episode_num = self.agent.episode_num
            if episode_num is None:
                self._control("trainingProgress").setRange(0, 0)
            else:
                self._control("trainingProgress").setRange(0, episode_num)
                self._control("trainingProgress").setValue(
                    self.agent.episodes_completed
                )

    @Slot()
    def start_training(self):
        self.policy_timer.stop()
        if self.evaluation_thread is not None:
            QMessageBox.information(
                self.window,
                "Policy evaluation is running",
                "Wait for policy evaluation to finish before training.",
            )
            return
        if self._checkpoint_loaded or (
            self.agent is not None and self.agent.training_initialized
        ):
            self._resume_training()
            return

        if self._control("minEpsilonInput").value() > self._control("epsilonInput").value():
            QMessageBox.warning(
                self.window,
                "Invalid exploration settings",
                "Minimum exploration must not exceed the initial exploration value.",
            )
            return
        self.reward_config = self._reward_config_from_controls()
        self.environment = Environment(LAYOUT, self.reward_config)
        self.agent = RL_Agent(
            self.environment,
            gamma=self._control("gammaInput").value(),
            alpha=self._control("alphaInput").value(),
            epsilon=self._control("epsilonInput").value(),
            min_epsilon=self._control("minEpsilonInput").value(),
            episode_num=(
                None
                if self._control("infiniteInput").isChecked()
                else self._control("episodesInput").value()
            ),
            epsilon_decay_rate=self._control("decayInput").value(),
            max_moves=self._control("maxMovesInput").value(),
        )
        self.history.clear()
        self.win_results.clear()
        self.total_completed = 0
        self._checkpoint_loaded = False
        self._control("historyLog").clear()
        self._control("statesValue").setText("0")
        self._control("winRateValue").setText("0.0%")
        self._launch_training_worker()

    def _reward_config_from_controls(self):
        return RewardConfig(
            move_reward=self._control("moveRewardInput").value(),
            first_pellet_reward=self._control("dotRewardInput").value(),
            additional_pellet_increment=self._control(
                "dotRewardIncrementInput"
            ).value(),
            max_pellet_reward=self._control("lastDotsBonusInput").value(),
            last_three_pellet_bonus=self._control(
                "lastThreePelletBonusInput"
            ).value(),
            win_reward=self._control("winRewardInput").value(),
            ghost_collision_reward=self._control(
                "collisionRewardInput"
            ).value(),
            ghost_distance_1_reward=self._control(
                "moveCloserToGhostRewardInput"
            ).value(),
            ghost_distance_2_reward=self._control(
                "moveAwayFromGhostRewardInput"
            ).value(),
            ghost_distance_3_reward=self._control("closeGhostRewardInput").value(),
            ghost_distance_4_reward=self._control("closeGhostDistanceInput").value(),
            move_closer_to_pellet_reward=self._control(
                "moveCloserToPelletRewardInput"
            ).value(),
            move_away_from_pellet_reward=self._control(
                "moveAwayFromPelletRewardInput"
            ).value(),
            ghost_distance_5_plus_reward=self._control(
                "ghostDistance5PlusRewardInput"
            ).value(),
        )

    def _resume_training(self):
        if self.agent is None:
            QMessageBox.warning(
                self.window, "No learned agent", "Start training or load a checkpoint first."
            )
            return
        if self.evaluation_thread is not None:
            QMessageBox.information(
                self.window,
                "Policy evaluation is running",
                "Wait for policy evaluation to finish before training.",
            )
            return
        if self._control("minEpsilonInput").value() > self._control("epsilonInput").value():
            QMessageBox.warning(
                self.window,
                "Invalid exploration settings",
                "Minimum exploration must not exceed the current exploration value.",
            )
            return

        episode_num = (
            None
            if self._control("infiniteInput").isChecked()
            else self._control("episodesInput").value()
        )
        max_moves = self._control("maxMovesInput").value()
        if episode_num is not None and episode_num <= self.agent.episodes_completed:
            episode_num = (
                self.agent.episodes_completed
                + self._control("episodesInput").value()
            )
            self._control("episodesInput").setValue(episode_num)
            if episode_num <= self.agent.episodes_completed:
                QMessageBox.warning(
                    self.window,
                    "Episode limit reached",
                    "Increase the episode limit before continuing training.",
                )
                return
        if (
            self.agent.current_episode_in_progress
            and max_moves <= self.agent.current_move_count
        ):
            QMessageBox.warning(
                self.window,
                "Move limit too low",
                "The move limit must exceed the moves already taken in this episode.",
            )
            return

        reward_config = self._reward_config_from_controls()
        if reward_config != self.agent.game_env.reward_config:
            QMessageBox.warning(
                self.window,
                "Reward policy changed",
                "The learned Q-table was trained with different rewards. "
                "Reset learning before training with this reward policy.",
            )
            return

        self.agent.gamma = self._control("gammaInput").value()
        self.agent.alpha = self._control("alphaInput").value()
        self.agent.epsilon = self._control("epsilonInput").value()
        self.agent.min_epsilon = self._control("minEpsilonInput").value()
        self.agent.epsilon_decay_rate = self._control("decayInput").value()
        self.agent.episode_num = episode_num
        self.agent.max_moves = max_moves
        self.reward_config = reward_config
        self.agent.game_env.reward_config = self.reward_config
        self.environment = self.agent.game_env
        self._checkpoint_loaded = False
        self._launch_training_worker(resuming=True)

    def _launch_training_worker(self, resuming=False):
        self._control("pauseButton").setText("Pause")
        self._control("boardStatus").setText(
            "Resuming training…" if resuming else "Training in progress…"
        )
        self._set_mode("TRAINING")
        self._render_board(self.environment.layout)
        if self.agent.episode_num is None:
            self._control("trainingProgress").setRange(0, 0)
        else:
            self._control("trainingProgress").setRange(0, self.agent.episode_num)
        self._control("trainingProgress").setValue(self.agent.episodes_completed)
        self._set_training_controls(True)

        self.pause_event = Event()
        self.pause_event.set()
        self.stop_event = Event()
        self.thread = QThread(self.window)
        self.worker = TrainingWorker(
            self.agent,
            self.pause_event,
            self.stop_event,
            self.training_speed.get_step_delay,
        )
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(
            self._on_progress, Qt.ConnectionType.QueuedConnection
        )
        self.worker.failed.connect(self._on_error, Qt.ConnectionType.QueuedConnection)
        self.worker.finished.connect(
            self._on_training_finished, Qt.ConnectionType.QueuedConnection
        )
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.finished.connect(self._release_worker)
        self.thread.start()

    @Slot()
    def evaluate_policy(self):
        if self.thread is not None:
            QMessageBox.information(
                self.window,
                "Training is active",
                "Stop training before evaluating the learned policy.",
            )
            return
        if self.agent is None or not self.agent.Q_hat:
            QMessageBox.information(
                self.window,
                "No learned policy",
                "Train or load an agent before evaluating its policy.",
            )
            return
        if self.evaluation_thread is not None:
            return

        games = 100
        self.evaluation_stop_event = Event()
        self.evaluation_thread = QThread(self.window)
        self.evaluation_worker = PolicyEvaluationWorker(
            self.agent,
            games,
            self.evaluation_stop_event,
        )
        self.evaluation_worker.moveToThread(self.evaluation_thread)
        self.evaluation_thread.started.connect(self.evaluation_worker.run)
        self.evaluation_worker.finished.connect(
            self._on_policy_evaluated, Qt.ConnectionType.QueuedConnection
        )
        self.evaluation_worker.failed.connect(
            self._on_policy_evaluation_error, Qt.ConnectionType.QueuedConnection
        )
        self.evaluation_worker.finished.connect(self.evaluation_thread.quit)
        self.evaluation_worker.failed.connect(self.evaluation_thread.quit)
        self.evaluation_worker.finished.connect(
            self.evaluation_worker.deleteLater
        )
        self.evaluation_worker.failed.connect(
            self.evaluation_worker.deleteLater
        )
        self.evaluation_thread.finished.connect(
            self.evaluation_thread.deleteLater
        )
        self.evaluation_thread.finished.connect(
            self._release_evaluation_worker
        )
        for name in (
            "evaluatePolicyButton",
            "trainButton",
            "policyButton",
            "resetButton",
            "saveCheckpointButton",
            "loadCheckpointButton",
        ):
            self._control(name).setEnabled(False)
        self._control("boardStatus").setText(
            f"Evaluating greedy policy · {games} games"
        )
        self._set_mode("EVALUATING", "#ffd166")
        self.evaluation_thread.start()

    @Slot(int, int)
    def _on_policy_evaluated(self, wins, completed):
        if completed == 0:
            self._control("boardStatus").setText("Policy evaluation cancelled")
            return
        win_rate = 100 * wins / completed
        message = f"Greedy policy won {wins} of {completed} games ({win_rate:.1f}%)."
        self._control("boardStatus").setText(message)
        self._control("historyLog").appendPlainText(message)
        QMessageBox.information(self.window, "Policy evaluation", message)

    @Slot(str)
    def _on_policy_evaluation_error(self, message):
        self._control("boardStatus").setText(f"Policy evaluation failed: {message}")
        QMessageBox.critical(
            self.window,
            "Policy evaluation failed",
            message,
        )

    @Slot()
    def _release_evaluation_worker(self):
        self.evaluation_thread = None
        self.evaluation_worker = None
        self.evaluation_stop_event = None
        has_policy = self.agent is not None and bool(self.agent.Q_hat)
        self._control("evaluatePolicyButton").setEnabled(has_policy)
        self._control("trainButton").setEnabled(True)
        self._control("policyButton").setEnabled(
            has_policy and not self._checkpoint_loaded
        )
        self._control("resetButton").setEnabled(True)
        self._control("saveCheckpointButton").setEnabled(self.agent is not None)
        self._control("loadCheckpointButton").setEnabled(True)
        if self.agent is not None:
            self._control("trainButton").setText(
                "Resume training"
                if self._checkpoint_loaded
                else "Continue training"
            )

    def _checkpoint_payload(self, agent_state=None):
        if self.agent is None:
            raise ValueError("There is no learning state to save.")
        if agent_state is None:
            agent_state = self.agent.checkpoint_state()
        return {
            "format": "pacman-learning-checkpoint",
            "version": 4,
            "state_format": Environment.STATE_FORMAT,
            "layout": LAYOUT,
            "agent": agent_state,
            "settings": {
                "episodes": (
                    self.agent.episode_num
                    if self.agent.episode_num is not None
                    else self._control("episodesInput").value()
                ),
                "infinite": self.agent.episode_num is None,
                "speed": self._control("speedInput").value(),
            },
            "display": {
                "history_log": self._control("historyLog").toPlainText(),
            },
        }

    @staticmethod
    def _write_checkpoint_file(target, payload):
        temporary_path = None
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            serialized_payload = json.dumps(payload, allow_nan=False)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(target.parent),
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as checkpoint_file:
                temporary_path = Path(checkpoint_file.name)
                checkpoint_file.write(serialized_payload)
                checkpoint_file.flush()
                os.fsync(checkpoint_file.fileno())
            os.replace(str(temporary_path), str(target))
        except (OSError, TypeError, ValueError, OverflowError) as error:
            if temporary_path is not None:
                try:
                    temporary_path.unlink()
                except FileNotFoundError:
                    pass
                except OSError as cleanup_error:
                    raise OSError(
                        f"{error}; temporary file cleanup failed: {cleanup_error}"
                    ) from error
            raise

    @Slot()
    def save_checkpoint(self):
        if self.agent is None:
            QMessageBox.information(
                self.window,
                "No learning state",
                "Start training before saving a checkpoint.",
            )
            return
        filename, _ = QFileDialog.getSaveFileName(
            self.window,
            "Save Pac-Man checkpoint",
            "pacman-checkpoint.json",
            "Pac-Man checkpoint (*.json)",
        )
        if not filename:
            return

        target = Path(filename)
        if target.suffix.lower() != ".json":
            target = target.with_name(f"{target.name}.json")
        try:
            self._write_checkpoint_file(target, self._checkpoint_payload())
        except (OSError, TypeError, ValueError, OverflowError) as error:
            QMessageBox.critical(
                self.window,
                "Checkpoint save failed",
                f"Could not save the checkpoint: {error}",
            )
            return

        self._control("boardStatus").setText(
            f"Checkpoint saved · {self.agent.episodes_completed} episodes"
        )

    def _save_automatic_checkpoint(self, agent_state):
        training_state = agent_state["training"]
        episode = training_state["episodes_completed"]
        recent_wins = training_state["recent_wins"]
        win_rate = 100 * sum(recent_wins) / len(recent_wins)
        target = (
            Path(__file__).resolve().parent
            / "checkpoints"
            / f"checkpoint-episode-{episode}-winrate-{win_rate:.1f}pct.json"
        )
        try:
            self._write_checkpoint_file(
                target,
                self._checkpoint_payload(agent_state),
            )
        except (OSError, TypeError, ValueError, OverflowError) as error:
            message = f"Could not save automatic checkpoint: {error}"
            self._control("boardStatus").setText(message)
            QMessageBox.critical(self.window, "Automatic checkpoint failed", message)
            return

        self._control("boardStatus").setText(
            f"Automatic checkpoint saved · Episode {episode} · "
            f"Win rate {win_rate:.1f}%"
        )

    @Slot()
    def load_checkpoint(self):
        if self.thread is not None or self.evaluation_thread is not None:
            QMessageBox.warning(
                self.window,
                "Agent is busy",
                "Wait for training or policy evaluation to finish before loading a checkpoint.",
            )
            return
        filename, _ = QFileDialog.getOpenFileName(
            self.window,
            "Load Pac-Man checkpoint",
            "",
            "Pac-Man checkpoint (*.json)",
        )
        if not filename:
            return
        try:
            with open(filename, "r", encoding="utf-8") as checkpoint_file:
                payload = json.load(checkpoint_file)
            self._restore_checkpoint(payload)
        except (OSError, TypeError, ValueError, KeyError, OverflowError) as error:
            QMessageBox.critical(
                self.window,
                "Checkpoint load failed",
                f"Could not load the checkpoint: {error}",
            )
            return

        self._control("boardStatus").setText(
            f"Checkpoint loaded · {self.agent.episodes_completed} episodes · ready to resume"
        )
        self._set_mode("CHECKPOINT", "#ffd166")

    def _restore_checkpoint(self, payload):
        if (
            not isinstance(payload, dict)
            or payload.get("format") != "pacman-learning-checkpoint"
            or payload.get("layout") != LAYOUT
        ):
            raise ValueError(
                "This checkpoint uses an unsupported format or maze."
            )
        if (
            payload.get("version") != 4
            or payload.get("state_format") != Environment.STATE_FORMAT
        ):
            if payload.get("state_format") == "coordinate-food-v1":
                raise ValueError(
                    "This checkpoint uses the old coordinate-and-pellet Q-state. "
                    "It cannot be resumed with the new directional-feature state; "
                    "start fresh training. The checkpoint file is unchanged."
                )
            raise ValueError(
                "This checkpoint uses an older or unsupported Q-learning state format."
            )
        settings = payload.get("settings")
        display = payload.get("display")
        agent_state = payload.get("agent")
        if (
            not isinstance(settings, dict)
            or not isinstance(display, dict)
            or not isinstance(agent_state, dict)
            or not isinstance(display.get("history_log"), str)
        ):
            raise ValueError("Checkpoint is missing application state.")

        environment_state = agent_state.get("environment")
        if not isinstance(environment_state, dict):
            raise ValueError("Checkpoint is missing maze state.")
        hyperparameters = agent_state.get("hyperparameters")
        if not isinstance(hyperparameters, dict):
            raise ValueError("Checkpoint is missing learning settings.")
        reward_data = environment_state.get("reward_config")
        if not isinstance(reward_data, dict):
            raise ValueError("Checkpoint is missing reward settings.")
        reward_config = RewardConfig.from_checkpoint(reward_data)
        candidate_environment = Environment(LAYOUT, reward_config)
        candidate_agent = RL_Agent(candidate_environment)

        settings_values = {
            "episodesInput": settings.get("episodes"),
            "infiniteInput": settings.get("infinite"),
            "speedInput": settings.get("speed"),
            "alphaInput": hyperparameters.get("alpha"),
            "gammaInput": hyperparameters.get("gamma"),
            "epsilonInput": hyperparameters.get("epsilon"),
            "decayInput": hyperparameters.get("epsilon_decay_rate"),
            "minEpsilonInput": hyperparameters.get("min_epsilon"),
            "maxMovesInput": hyperparameters.get("max_moves"),
            "moveRewardInput": reward_config.move_reward,
            "dotRewardInput": reward_config.first_pellet_reward,
            "dotRewardIncrementInput": (
                reward_config.additional_pellet_increment
            ),
            "lastDotsBonusInput": reward_config.max_pellet_reward,
            "lastThreePelletBonusInput": reward_config.last_three_pellet_bonus,
            "winRewardInput": reward_config.win_reward,
            "collisionRewardInput": reward_config.ghost_collision_reward,
            "moveCloserToGhostRewardInput": reward_config.ghost_distance_1_reward,
            "moveAwayFromGhostRewardInput": reward_config.ghost_distance_2_reward,
            "closeGhostRewardInput": reward_config.ghost_distance_3_reward,
            "closeGhostDistanceInput": reward_config.ghost_distance_4_reward,
            "moveCloserToPelletRewardInput": (
                reward_config.move_closer_to_pellet_reward
            ),
            "moveAwayFromPelletRewardInput": (
                reward_config.move_away_from_pellet_reward
            ),
            "ghostDistance5PlusRewardInput": (
                reward_config.ghost_distance_5_plus_reward
            ),
        }
        for name, value in settings_values.items():
            control = self._control(name)
            if isinstance(control, QCheckBox):
                if type(value) is not bool:
                    raise ValueError(f"Checkpoint setting {name} is invalid.")
            elif isinstance(control, QSpinBox):
                if (
                    type(value) is not int
                    or value < control.minimum()
                    or value > control.maximum()
                ):
                    raise ValueError(f"Checkpoint setting {name} is out of range.")
            elif (
                type(value) not in (int, float)
                or not isfinite(value)
                or value < control.minimum()
                or value > control.maximum()
            ):
                raise ValueError(f"Checkpoint setting {name} is out of range.")

        if settings_values["infiniteInput"] != (
            hyperparameters.get("episode_num") is None
        ):
            raise ValueError("Checkpoint episode mode does not match its settings.")
        if (
            not settings_values["infiniteInput"]
            and settings_values["episodesInput"] != hyperparameters.get("episode_num")
        ):
            raise ValueError("Checkpoint episode target does not match its settings.")

        candidate_agent.restore_checkpoint_state(agent_state)
        self.policy_timer.stop()
        self.agent = candidate_agent
        self.environment = candidate_environment
        self.reward_config = reward_config
        self._control("episodesInput").setValue(settings_values["episodesInput"])
        self._control("infiniteInput").setChecked(settings_values["infiniteInput"])
        self._control("speedInput").setValue(settings_values["speedInput"])
        self.training_speed.set_rate(settings_values["speedInput"])
        for name, value in settings_values.items():
            if name not in ("episodesInput", "infiniteInput", "speedInput"):
                self._control(name).setValue(value)

        self.total_completed = candidate_agent.episodes_completed
        self.history = deque(candidate_agent.recent_moves, maxlen=1000)
        self.win_results = deque(candidate_agent.recent_wins, maxlen=100)
        self._control("historyLog").setPlainText(display["history_log"])
        self._control("statesValue").setText(
            str(len(candidate_agent.Q_hat or {}))
        )
        self._control("epsilonValue").setText(f"{candidate_agent.epsilon:.3f}")
        if candidate_agent.current_episode_in_progress:
            episode = candidate_agent.current_episode
            reward = candidate_agent.current_episode_reward
        else:
            episode = candidate_agent.episodes_completed
            reward = candidate_agent.last_episode_reward
        target = (
            str(candidate_agent.episode_num)
            if candidate_agent.episode_num is not None
            else "∞"
        )
        self._control("episodeValue").setText(
            f"{episode}/{target}" if episode else "—"
        )
        self._control("rewardValue").setText(str(reward))
        win_rate = (
            100 * sum(self.win_results) / len(self.win_results)
            if self.win_results
            else 0.0
        )
        self._control("winRateValue").setText(f"{win_rate:.1f}%")
        if candidate_agent.episode_num is None:
            self._control("trainingProgress").setRange(0, 0)
        else:
            self._control("trainingProgress").setRange(
                0, candidate_agent.episode_num
            )
        self._control("trainingProgress").setValue(candidate_agent.episodes_completed)
        self._control("policyButton").setEnabled(False)
        self._control("evaluatePolicyButton").setEnabled(
            bool(candidate_agent.Q_hat)
        )
        self._control("resetButton").setEnabled(True)
        self._control("trainButton").setText("Resume training")
        self._control("saveCheckpointButton").setEnabled(True)
        self._checkpoint_loaded = True
        self._render_board(candidate_environment.layout)

    @Slot(dict)
    def _on_progress(self, update):
        required_fields = {
            "layout",
            "direction",
            "episode",
            "reward",
            "epsilon",
            "q_states",
            "episode_complete",
            "won",
            "moves",
            "points",
        }
        missing_fields = (
            required_fields.difference(update)
            if isinstance(update, dict)
            else required_fields
        )
        if missing_fields:
            self._control("boardStatus").setText(
                "Training progress update is invalid: missing "
                + ", ".join(sorted(missing_fields))
                + "."
            )
            return
        layout = update["layout"]
        if (
            not isinstance(layout, list)
            or len(layout) != len(LAYOUT)
            or any(
                not isinstance(row, list)
                or len(row) != len(LAYOUT[0])
                or any(not isinstance(cell, str) for cell in row)
                for row in layout
            )
        ):
            self._control("boardStatus").setText(
                "Training progress update is invalid: maze layout has an unexpected format."
            )
            return
        self._render_board(layout, update["direction"])
        self._control("episodeValue").setText(
            f'{update["episode"]}/'
            f'{self.agent.episode_num if self.agent.episode_num is not None else "∞"}'
        )
        self._control("rewardValue").setText(str(update["reward"]))
        self._control("epsilonValue").setText(f'{update["epsilon"]:.3f}')
        self._control("statesValue").setText(str(update["q_states"]))
        if self.agent.episode_num is not None:
            self._control("trainingProgress").setValue(update["episode"])
        if update["episode_complete"]:
            self.total_completed = update["episode"]
            self.win_results.append(update["won"])
            self.history.append(update["moves"])
            win_rate = 100 * sum(self.win_results) / len(self.win_results)
            self._control("winRateValue").setText(f"{win_rate:.1f}%")
        self._control("boardStatus").setText(
            f'Move {update["moves"]}  ·  Dots collected {update["points"]}'
        )
        if update["episode_complete"]:
            self._control("historyLog").appendPlainText(
                f'Episode {update["episode"]:>4}   '
                f'{update["moves"]:>4} moves   '
                f'reward {update["reward"]:>5}   '
                f'epsilon {update["epsilon"]:.3f}'
            )
        checkpoint_agent_state = update.get("checkpoint_agent_state")
        if checkpoint_agent_state is not None:
            self._save_automatic_checkpoint(checkpoint_agent_state)

    @Slot(object)
    def _on_training_finished(self, results):
        if self.agent is not None:
            self._control("epsilonInput").setValue(self.agent.epsilon)
        self._set_training_controls(False)
        self._control("episodesInput").setEnabled(
            not self._control("infiniteInput").isChecked()
        )
        if self.agent.episode_num is None:
            self._control("trainingProgress").setRange(0, 1)
            self._control("trainingProgress").setValue(1)
        self._control("policyButton").setEnabled(
            self.agent is not None and bool(self.agent.Q_hat)
        )
        if results is not None:
            stopped = self.stop_event is not None and self.stop_event.is_set()
            status = "Training stopped" if stopped else "Training complete"
            self._set_mode("STOPPED" if stopped else "COMPLETE",
                           "#ff9aab" if stopped else "#39e6c1")
            self._control("boardStatus").setText(
                f"{status} · {self.total_completed} episodes completed"
            )
            if self.agent.episode_num is not None:
                self._control("trainingProgress").setValue(self.total_completed)
        else:
            self._control("boardStatus").setText("Training stopped")
            self._set_mode("ERROR", "#ff718b")
        self._control("pauseButton").setText("Pause")
        self._control("trainButton").setText("Continue training")

    @Slot(str)
    def _on_error(self, message):
        self._control("boardStatus").setText(f"Training error: {message}")
        QMessageBox.critical(self.window, "Training error", message)

    @Slot()
    def _release_worker(self):
        self.thread = None
        self.worker = None
        self._control("loadCheckpointButton").setEnabled(True)

    def _stop_training_thread(self):
        if self.thread is not None and self.thread.isRunning():
            if self.stop_event is not None:
                self.stop_event.set()
            if self.pause_event is not None:
                self.pause_event.set()
            self.thread.quit()
            self.thread.wait()
        if (
            self.evaluation_thread is not None
            and self.evaluation_thread.isRunning()
        ):
            if self.evaluation_stop_event is not None:
                self.evaluation_stop_event.set()
            self.evaluation_thread.quit()
            self.evaluation_thread.wait()

    @Slot()
    def toggle_pause(self):
        if self.pause_event is None:
            return
        if self.pause_event.is_set():
            self.pause_event.clear()
            self._control("pauseButton").setText("Resume")
            self._control("boardStatus").setText("Training paused")
            self._set_mode("PAUSED", "#ffd166")
        else:
            self.pause_event.set()
            self._control("pauseButton").setText("Pause")
            self._control("boardStatus").setText("Training in progress…")
            self._set_mode("TRAINING")

    @Slot()
    def stop_training(self):
        if self.stop_event is not None:
            self.stop_event.set()
        if self.pause_event is not None:
            self.pause_event.set()
        self._control("boardStatus").setText("Stopping after the current step…")
        self._set_mode("STOPPING", "#ff718b")

    @Slot()
    def run_policy(self):
        if self.agent is None or not self.agent.Q_hat:
            return
        self.environment.reset()
        self._render_board(self.environment.layout)
        self._control("boardStatus").setText("Running learned policy")
        self._set_mode("POLICY", "#ffd166")
        self.policy_timer.setInterval(
            self._policy_interval(self._control("speedInput").value())
        )
        self.policy_timer.start()

    @Slot(int)
    def _on_speed_changed(self, moves_per_second):
        self.training_speed.set_rate(moves_per_second)
        if self.policy_timer.isActive():
            self.policy_timer.setInterval(
                self._policy_interval(moves_per_second)
            )

    @Slot()
    def _policy_step(self):
        if self.environment.is_terminal():
            self.policy_timer.stop()
            result = "Caught by a ghost" if self.environment.lost else "All dots collected"
            self._set_mode("CAUGHT" if self.environment.lost else "VICTORY",
                           "#ff718b" if self.environment.lost else "#39e6c1")
            self._control("boardStatus").setText(
                f"{result} · {self.environment.points} dots"
            )
            return

        state = self.environment.current_state()
        valid_actions = [
            action
            for action in range(self.agent.action_space_size)
            if self.environment.move_verification(action)
        ]
        if not valid_actions:
            self.policy_timer.stop()
            self._control("boardStatus").setText("No valid moves remain")
            self._set_mode("BLOCKED", "#ff9aab")
            return
        action = max(
            valid_actions,
            key=lambda candidate: self.agent.Q_hat.get(
                state, [0.0] * self.agent.action_space_size
            )[candidate],
        )
        _, _, done = self.environment.step(action)
        self._render_board(
            self.environment.layout, self.environment.pacman_direction
        )
        self._control("boardStatus").setText(
            f"Policy running · {self.environment.points} dots collected"
        )
        if done:
            self._policy_step()

    @Slot()
    def reset_learning(self):
        self.policy_timer.stop()
        if self.thread is not None or self.evaluation_thread is not None:
            QMessageBox.information(
                self.window,
                "Learning is active",
                "Stop training or wait for evaluation before resetting learning.",
            )
            return
        if QMessageBox.question(
            self.window,
            "Reset learning",
            "Clear the current Q-table and training history, and restore the "
            "default reward policy? Saved checkpoint files will not be deleted.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return

        self.agent = None
        self._checkpoint_loaded = False
        self.reward_config = RewardConfig()
        self.environment = Environment(LAYOUT, self.reward_config)
        self.history.clear()
        self.win_results.clear()
        self.total_completed = 0

        for name, value in {
            "episodesInput": 200,
            "alphaInput": 0.1,
            "gammaInput": 0.9,
            "epsilonInput": 1.0,
            "decayInput": 0.9995,
            "minEpsilonInput": 0.05,
            "maxMovesInput": 500,
            "moveRewardInput": self.reward_config.move_reward,
            "dotRewardInput": self.reward_config.first_pellet_reward,
            "dotRewardIncrementInput": self.reward_config.additional_pellet_increment,
            "lastDotsBonusInput": self.reward_config.max_pellet_reward,
            "lastThreePelletBonusInput": (
                self.reward_config.last_three_pellet_bonus
            ),
            "winRewardInput": self.reward_config.win_reward,
            "collisionRewardInput": self.reward_config.ghost_collision_reward,
            "moveCloserToGhostRewardInput": self.reward_config.ghost_distance_1_reward,
            "moveAwayFromGhostRewardInput": self.reward_config.ghost_distance_2_reward,
            "closeGhostRewardInput": self.reward_config.ghost_distance_3_reward,
            "closeGhostDistanceInput": self.reward_config.ghost_distance_4_reward,
            "moveCloserToPelletRewardInput": self.reward_config.move_closer_to_pellet_reward,
            "moveAwayFromPelletRewardInput": self.reward_config.move_away_from_pellet_reward,
            "ghostDistance5PlusRewardInput": self.reward_config.ghost_distance_5_plus_reward,
        }.items():
            self._control(name).setValue(value)
        self._control("infiniteInput").setChecked(False)
        self._control("trainingProgress").setRange(0, 200)
        self._control("trainingProgress").setValue(0)
        self._control("historyLog").clear()
        self._control("episodeValue").setText("—")
        self._control("rewardValue").setText("—")
        self._control("epsilonValue").setText("—")
        self._control("statesValue").setText("0")
        self._control("winRateValue").setText("0.0%")
        self._control("trainButton").setText("Start training")
        self._control("saveCheckpointButton").setEnabled(False)
        self._control("policyButton").setEnabled(False)
        self._control("evaluatePolicyButton").setEnabled(False)
        self._control("loadCheckpointButton").setEnabled(True)
        self.environment.reset()
        self._render_board(
            self.environment.layout, self.environment.pacman_direction
        )
        self._control("boardStatus").setText(
            "Learning reset · fresh Q-table and default rewards"
        )
        self._set_mode("READY")


def main():
    app = QApplication.instance() or QApplication([])
    window = PacmanApp(app)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())