import cv2
import mediapipe as mp
mp_pose = mp.solutions.pose
import numpy as np
import json
import time
import math
import sys
import csv
import itertools
import datetime
from collections import deque
import pygame
from PIL import Image, ImageDraw, ImageFont

# ==================== Ініціалізація MediaPipe ====================
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# ==================== Ініціалізація звуку ====================
pygame.mixer.init()
SOUND_CORRECT = "correct.wav"           # коли поза стала правильною
SOUND_STEP_DONE = "step_complete.wav"   # коли крок витримано
try:
    sound_correct = pygame.mixer.Sound(SOUND_CORRECT)
except:
    sound_correct = None
try:
    sound_step_done = pygame.mixer.Sound(SOUND_STEP_DONE)
except:
    sound_step_done = None

# ==================== Константи ====================
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
BUTTON_WIDTH = 200
BUTTON_HEIGHT = 50
MARGIN_DEG = 15.0          # запас для режиму тренера

# Кольори
COLOR_BG = (50, 50, 50)
COLOR_BUTTON = (100, 100, 200)
COLOR_BUTTON_HOVER = (0, 200, 0)
COLOR_TEXT = (255, 255, 255)
COLOR_CORRECT = (0, 255, 0)
COLOR_INCORRECT = (255, 0, 0)

# Шрифт (PIL)
try:
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 20)
    font_small = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16)
except:
    font = ImageFont.load_default()
    font_small = ImageFont.load_default()


# ==================== Налаштування фільтрів (режим "filters") ====================
MA_WINDOW = 5                 # Moving Average: розмір вікна (кадри)
EMA_ALPHA = 0.4               # EMA: 0..1, більше = швидша реакція, менше згладжування
MEDIAN_WINDOW = 5             # Median: розмір вікна (кадри)
ONE_EURO_MIN_CUTOFF = 1.5     # One Euro: мінімальна частота зрізу (Гц) – згладжування в спокої
ONE_EURO_BETA = 0.02          # One Euro: реакція на швидкість (значення для координат у пікселях)
ONE_EURO_D_CUTOFF = 1.0       # One Euro: частота зрізу для похідної (Гц)
KALMAN_PROCESS_STD = 1500.0   # Kalman: СКВ прискорення (пікс/с²) – більше = слабше згладжування
KALMAN_MEASURE_STD = 4.0      # Kalman: СКВ шуму вимірювання (пікс)
SG_WINDOW = 9                 # Savitzky-Golay: розмір вікна (кадри)
SG_POLYORDER = 2              # Savitzky-Golay: порядок полінома
FILTER_RESET_SECONDS = 0.5    # скільки секунд людини не видно, перш ніж скинути стан фільтрів
SIMILARITY_SCALE_PX = 10.0    # масштаб для "similarity_percent" = 100*exp(-середня_відстань/масштаб)

# (ключ, повна назва, підпис на кнопці, колір RGB)
FILTER_SPECS = [
    ("raw",      "Raw",              "Raw",      (230, 50, 50)),
    ("ma",       "Moving Average",   "MA",       (240, 140, 0)),
    ("ema",      "EMA",              "EMA",      (200, 170, 0)),
    ("median",   "Median",           "Median",   (40, 190, 60)),
    ("one_euro", "One Euro",         "OneEuro",  (0, 190, 200)),
    ("kalman",   "Kalman",           "Kalman",   (60, 100, 255)),
    ("savgol",   "Savitzky-Golay",   "SavGol",   (200, 60, 220)),
]
FILTER_NAMES = {k: name for k, name, _, _ in FILTER_SPECS}
FILTER_BUTTON_LABELS = {f"filter_{k}": lbl for k, _, lbl, _ in FILTER_SPECS}
FILTER_BUTTON_COLORS = {f"filter_{k}": col for k, _, _, col in FILTER_SPECS}
COLOR_BUTTON_OFF = (70, 70, 70)

MODES = ["practice", "trainer", "filters"]

# ==================== Фільтри ====================
# Усі фільтри працюють з масивом (33, 2) – піксельні координати x, y усіх орієнтирів,
# і повертають масив такої ж форми. t – час кадру в секундах.
class RawFilter:
    def reset(self):
        pass

    def update(self, xy, t):
        return xy.copy()


class MovingAverageFilter:
    def __init__(self, window=MA_WINDOW):
        self.window = window
        self.buf = deque(maxlen=window)

    def reset(self):
        self.buf.clear()

    def update(self, xy, t):
        self.buf.append(xy)
        return np.mean(np.stack(self.buf), axis=0)


class ExponentialMovingAverageFilter:
    def __init__(self, alpha=EMA_ALPHA):
        self.alpha = alpha
        self.state = None

    def reset(self):
        self.state = None

    def update(self, xy, t):
        if self.state is None:
            self.state = xy.copy()
        else:
            self.state = self.alpha * xy + (1.0 - self.alpha) * self.state
        return self.state.copy()


class MedianFilter:
    def __init__(self, window=MEDIAN_WINDOW):
        self.window = window
        self.buf = deque(maxlen=window)

    def reset(self):
        self.buf.clear()

    def update(self, xy, t):
        self.buf.append(xy)
        return np.median(np.stack(self.buf), axis=0)


class OneEuroFilter:
    """One Euro filter (Casiez et al., 2012) – адаптивний фільтр низьких частот."""
    def __init__(self, min_cutoff=ONE_EURO_MIN_CUTOFF, beta=ONE_EURO_BETA, d_cutoff=ONE_EURO_D_CUTOFF):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self):
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def update(self, xy, t):
        if self.x_prev is None:
            self.x_prev = xy.copy()
            self.dx_prev = np.zeros_like(xy)
            self.t_prev = t
            return xy.copy()
        dt = max(t - self.t_prev, 1e-3)
        self.t_prev = t

        dx = (xy - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * xy + (1.0 - a) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat.copy()


class KalmanFilter:
    """Калман з моделлю сталої швидкості; окремий фільтр для кожної координати кожного орієнтира."""
    def __init__(self, process_std=KALMAN_PROCESS_STD, measure_std=KALMAN_MEASURE_STD):
        self.q = process_std ** 2
        self.r = measure_std ** 2
        self.reset()

    def reset(self):
        self.x = None
        self.t_prev = None

    def update(self, z, t):
        if self.x is None:
            self.x = z.copy()
            self.v = np.zeros_like(z)
            self.p00 = np.full_like(z, self.r)
            self.p01 = np.zeros_like(z)
            self.p11 = np.full_like(z, 1e6)     # швидкість спочатку невідома
            self.t_prev = t
            return self.x.copy()

        dt = max(t - self.t_prev, 1e-3)
        self.t_prev = t
        dt2, dt3, dt4 = dt * dt, dt ** 3, dt ** 4

        # Прогноз
        x_pred = self.x + self.v * dt
        p00 = self.p00 + 2.0 * dt * self.p01 + dt2 * self.p11 + self.q * dt4 / 4.0
        p01 = self.p01 + dt * self.p11 + self.q * dt3 / 2.0
        p11 = self.p11 + self.q * dt2

        # Корекція
        s = p00 + self.r
        k0 = p00 / s
        k1 = p01 / s
        innovation = z - x_pred
        self.x = x_pred + k0 * innovation
        self.v = self.v + k1 * innovation
        self.p00 = (1.0 - k0) * p00
        self.p01 = (1.0 - k0) * p01
        self.p11 = p11 - k1 * p01
        return self.x.copy()


class SavitzkyGolayFilter:
    """
    Каузальний (real-time) Savitzky-Golay: у вікні з останніх N кадрів підганяється поліном
    заданого порядку, а результатом є його значення в ОСТАННЬОМУ кадрі.
    Припускається приблизно рівномірний інтервал між кадрами.
    """
    def __init__(self, window=SG_WINDOW, polyorder=SG_POLYORDER):
        self.window = window
        self.polyorder = polyorder
        self.buf = deque(maxlen=window)
        self._coef_cache = {}

    def reset(self):
        self.buf.clear()

    def _coefs(self, n):
        if n not in self._coef_cache:
            order = min(self.polyorder, n - 1)
            tt = np.arange(-(n - 1), 1, dtype=np.float64)       # ... -2, -1, 0 (0 = поточний кадр)
            A = np.vander(tt, order + 1, increasing=True)       # стовпці: t^0, t^1, ...
            self._coef_cache[n] = np.linalg.pinv(A)[0]          # коефіцієнт при t^0 = значення при t=0
        return self._coef_cache[n]

    def update(self, xy, t):
        self.buf.append(xy)
        data = np.stack(self.buf)
        return np.tensordot(self._coefs(len(data)), data, axes=(0, 0))


class FilterBank:
    """Запускає всі фільтри на кожному кадрі та накопичує статистику схожості між усіма парами."""
    def __init__(self):
        self.filters = {
            "raw": RawFilter(),
            "ma": MovingAverageFilter(),
            "ema": ExponentialMovingAverageFilter(),
            "median": MedianFilter(),
            "one_euro": OneEuroFilter(),
            "kalman": KalmanFilter(),
            "savgol": SavitzkyGolayFilter(),
        }
        self.keys = [k for k, _, _, _ in FILTER_SPECS]
        self.pairs = list(itertools.combinations(self.keys, 2))   # raw-пари йдуть першими
        self.reset_stats()

    def reset_filters(self):
        for f in self.filters.values():
            f.reset()

    def reset_stats(self):
        # для кожної пари: [сума відстаней, сума квадратів, максимум, кількість]
        self.stats = {pair: [0.0, 0.0, 0.0, 0] for pair in self.pairs}
        self.frames = 0
        self.dirty = False

    def update(self, xy, visible, t):
        outputs = {k: f.update(xy, t) for k, f in self.filters.items()}
        for a, b in self.pairs:
            d = np.linalg.norm(outputs[a] - outputs[b], axis=1)[visible]
            if d.size:
                s = self.stats[(a, b)]
                s[0] += float(d.sum())
                s[1] += float((d ** 2).sum())
                s[2] = max(s[2], float(d.max()))
                s[3] += int(d.size)
        self.frames += 1
        self.dirty = True
        return outputs

    def mean_distance(self, a, b):
        s = self.stats.get((a, b)) or self.stats.get((b, a))
        if not s or s[3] == 0:
            return None
        return s[0] / s[3]

    def write_csv(self, path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["filter_a", "filter_b", "mean_distance_px", "rmse_px",
                        "max_distance_px", "similarity_percent", "samples"])
            for a, b in self.pairs:
                s_sum, s_sq, s_max, n = self.stats[(a, b)]
                if n == 0:
                    continue
                mean_d = s_sum / n
                rmse = math.sqrt(s_sq / n)
                sim = 100.0 * math.exp(-mean_d / SIMILARITY_SCALE_PX)
                w.writerow([FILTER_NAMES[a], FILTER_NAMES[b], round(mean_d, 4), round(rmse, 4),
                            round(s_max, 4), round(sim, 2), n])


def draw_filtered_skeleton(frame, pts, visible, color_rgb, thickness, radius):
    """Малює скелет для одного фільтра безпосередньо на BGR-кадрі."""
    color = (color_rgb[2], color_rgb[1], color_rgb[0])
    p = [(int(round(x)), int(round(y))) for x, y in pts]
    for a, b in mp_pose.POSE_CONNECTIONS:
        if visible[a] and visible[b]:
            cv2.line(frame, p[a], p[b], color, thickness, cv2.LINE_AA)
    for i, pt in enumerate(p):
        if visible[i]:
            cv2.circle(frame, pt, radius, color, -1, cv2.LINE_AA)


# ==================== Допоміжні функції ====================
def calculate_angle(landmark1, landmark2, landmark3):
    """
    Обчислює кут між трьома орієнтирами (вершина – landmark2).
    Повертає кут у градусах (0-180).
    """
    x1, y1 = landmark1.x, landmark1.y
    x2, y2 = landmark2.x, landmark2.y
    x3, y3 = landmark3.x, landmark3.y

    v1 = (x1 - x2, y1 - y2)
    v2 = (x3 - x2, y3 - y2)

    dot = v1[0]*v2[0] + v1[1]*v2[1]
    mag1 = math.hypot(v1[0], v1[1])
    mag2 = math.hypot(v2[0], v2[1])

    if mag1 * mag2 == 0:
        return 0.0

    cos_angle = dot / (mag1 * mag2)
    angle = math.degrees(math.acos(max(-1.0, min(1.0, cos_angle))))
    return angle

def load_pose_from_json(filepath):
    """Завантажує вправу з JSON-файлу."""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data["YogaPose"]

def save_pose_to_json(filepath, pose_data):
    """Зберігає вправу у JSON-файл (з обгорткою YogaPose)."""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump({"YogaPose": pose_data}, f, ensure_ascii=False, indent=2)

def get_landmark_index(name):
    """Повертає індекс landmark за його рядковим ім'ям (наприклад, 'RIGHT_HIP')."""
    try:
        return mp_pose.PoseLandmark[name].value
    except:
        print(f"Помилка: невідомий landmark {name}")
        return None

def get_current_angles(landmarks, angle_specs):
    """
    Для списку специфікацій кутів (кожна з joint1, base_joint, joint2)
    повертає список обчислених кутів.
    """
    angles = []
    for spec in angle_specs:
        idx1 = get_landmark_index(spec["joint1"])
        idx2 = get_landmark_index(spec["base_joint"])
        idx3 = get_landmark_index(spec["joint2"])
        if None in (idx1, idx2, idx3):
            angles.append(None)
            continue
        angle = calculate_angle(landmarks[idx1], landmarks[idx2], landmarks[idx3])
        angles.append(angle)
    return angles

def check_angles_within_range(angles, angle_specs):
    """Перевіряє, чи всі кути знаходяться в заданих діапазонах."""
    if len(angles) != len(angle_specs):
        return False
    for i, spec in enumerate(angle_specs):
        if angles[i] is None:
            return False
        if angles[i] < spec["min_angle"] or angles[i] > spec["max_angle"]:
            return False
    return True

def draw_text_pil(frame_pil, text, pos, color=COLOR_TEXT, font=font):
    """Малює текст на PIL-зображенні."""
    draw = ImageDraw.Draw(frame_pil)
    draw.text(pos, text, fill=color, font=font)

def draw_button(draw, rect, text, hover=False, base_color=None):
    """Малює кнопку з текстом."""
    color = COLOR_BUTTON_HOVER if hover else (base_color or COLOR_BUTTON)
    draw.rectangle(rect, fill=color)
    # Центруємо текст
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = rect[0] + (rect[2] - rect[0] - text_w) // 2
    y = rect[1] + (rect[3] - rect[1] - text_h) // 2
    draw.text((x, y), text, fill=COLOR_TEXT, font=font)


def build_filter_buttons():
    """Розкладка кнопок для режиму фільтрів."""
    y = WINDOW_HEIGHT - 60
    btns = {"mode_switch": (10, y, 150, 40)}
    x = 166
    for key, _, _, _ in FILTER_SPECS:
        btns[f"filter_{key}"] = (x, y, 110, 40)
        x += 116
    btns["save_csv"] = (x, y, 110, 40)
    x += 116
    btns["exit"] = (x, y, 110, 40)
    return btns

# ==================== Основний клас програми ====================
class YogaTrainerApp:
    def __init__(self, json_path):
        self.json_path = json_path
        self.pose_data = load_pose_from_json(json_path)
        self.steps = self.pose_data["steps"]
        self.total_steps = len(self.steps)

        # Стан програми
        self.mode = "practice"          # "practice" або "trainer"
        self.current_step = 0
        self.hold_start_time = None     # час, коли поза стала правильною
        self.step_completed = False
        self.show_skeleton = True
        self.recording = False          # чи йде запис у режимі тренера

        # Таймери для кнопок (запобігання випадковим натисканням)
        self.button_press_start = {}

        # Для збереження записаних кутів у режимі тренера
        self.recorded_angles = []        # не використовується, записуємо відразу в steps

        # Визначаємо кнопки: назва -> (x, y, ширина, висота)
        self.buttons_standard = {
            "mode_switch": (10, WINDOW_HEIGHT - 60, 150, 40),
            "toggle_skeleton": (170, WINDOW_HEIGHT - 60, 150, 40),
            "record_step": (330, WINDOW_HEIGHT - 60, 150, 40),
            "next_step": (490, WINDOW_HEIGHT - 60, 150, 40),
            "save_json": (650, WINDOW_HEIGHT - 60, 150, 40),
            "exit": (810, WINDOW_HEIGHT - 60, 150, 40),
        }
        self.buttons_filters = build_filter_buttons()
        self.button_locked = set()      # кнопки, які вже спрацювали, поки палець не прибрано

        # Для звуків
        self.last_sound_time = 0
        self.sound_cooldown = 2.0

        # Режим фільтрів
        self.filter_bank = FilterBank()
        self.filter_enabled = {k: (k in ("raw", "one_euro")) for k in self.filter_bank.keys}
        self.filter_lost_since = None
        self.status_message = ""
        self.status_until = 0.0

    @property
    def buttons(self):
        """Набір кнопок залежить від поточного режиму."""
        return self.buttons_filters if self.mode == "filters" else self.buttons_standard

    def run(self):
        cap = cv2.VideoCapture(0)  # спробуйте 0 або 1
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WINDOW_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WINDOW_HEIGHT)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Дзеркальне відображення
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (WINDOW_WIDTH, WINDOW_HEIGHT))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose.process(rgb)

            # Отримуємо landmarks якщо є
            landmarks = None
            if result.pose_landmarks:
                landmarks = result.pose_landmarks.landmark
                self.last_landmarks = landmarks

            # Малювання скелета на BGR-кадрі
            if self.mode == "filters":
                self.process_filters(frame, landmarks)
            elif landmarks is not None and self.show_skeleton:
                mp_drawing.draw_landmarks(
                    frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0,255,0), thickness=2),
                    mp_drawing.DrawingSpec(color=(0,0,255), thickness=2)
                )

            # PIL-копія (зі скелетом) для малювання тексту та кнопок
            frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(frame_pil)

            # Обробка натискань пальцем
            if landmarks:
                self.handle_finger_interaction(landmarks, frame_pil)

            # Відображення інформації залежно від режиму
            if self.mode == "practice":
                self.draw_practice_mode(frame_pil, draw, landmarks)
            elif self.mode == "trainer":
                self.draw_trainer_mode(frame_pil, draw, landmarks)
            else:  # filters
                self.draw_filters_mode(frame_pil, draw, landmarks)

            # Малюємо кнопки
            self.draw_buttons(draw)

            # Конвертуємо назад у OpenCV для показу
            frame = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)
            cv2.imshow('Yoga Trainer', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            self.handle_key(key)

        # Автозбереження CSV при виході з програми
        if self.mode == "filters":
            self.save_filter_csv(auto=True)
        cap.release()
        cv2.destroyAllWindows()

    def handle_finger_interaction(self, landmarks, frame_pil):
        h, w = frame_pil.size[1], frame_pil.size[0]
        finger_points = [
            landmarks[mp_pose.PoseLandmark.LEFT_INDEX],
            landmarks[mp_pose.PoseLandmark.RIGHT_INDEX]
        ]
        current_time = time.time()
        hovered_buttons = set()

        for finger in finger_points:
            if finger.visibility < 0.5:
                continue
            fx, fy = int(finger.x * w), int(finger.y * h)

            for btn_name, (bx, by, bw, bh) in self.buttons.items():
                if bx <= fx <= bx + bw and by <= fy <= by + bh:
                    hovered_buttons.add(btn_name)
                    if btn_name in self.button_locked:
                        break   # кнопка вже спрацювала – чекаємо, поки палець піде
                    # Якщо таймер не запущено або скинуто – запускаємо
                    if (btn_name not in self.button_press_start or
                            self.button_press_start[btn_name] is None):
                        self.button_press_start[btn_name] = current_time
                    else:
                        # Якщо таймер вже є і минуло більше 1 секунди – активуємо
                        elapsed = current_time - self.button_press_start[btn_name]
                        if elapsed > 1.0:
                            self.button_locked.add(btn_name)
                            self.button_press_start[btn_name] = None  # скидаємо після активації
                            self.execute_button_action(btn_name)
                    break  # виходимо з циклу кнопок для цього пальця (одночасно тільки одна кнопка)

        # Скидаємо таймери для кнопок, на які не наведено жоден палець
        for btn_name in list(self.button_press_start.keys()):
            if btn_name not in hovered_buttons:
                self.button_press_start[btn_name] = None
        self.button_locked &= hovered_buttons

    def execute_button_action(self, btn_name):
        """Виконує дію при натисканні кнопки."""
        if btn_name == "mode_switch":
            self.cycle_mode()
        elif btn_name.startswith("filter_"):
            self.toggle_filter(btn_name[len("filter_"):])
        elif btn_name == "save_csv":
            self.save_filter_csv()
        elif btn_name == "toggle_skeleton":
            self.show_skeleton = not self.show_skeleton
        elif btn_name == "record_step":
            if self.mode == "trainer" and self.current_step < self.total_steps:
                self.record_current_step()
        elif btn_name == "next_step":
            if self.mode == "trainer" and self.current_step < self.total_steps - 1:
                self.current_step += 1
                self.hold_start_time = None
        elif btn_name == "save_json":
            # Зберігаємо поточні дані в новий файл
            new_path = self.json_path.replace(".json", "_trained.json")
            save_pose_to_json(new_path, self.pose_data)
            print(f"Збережено у {new_path}")
        elif btn_name == "exit":
            if self.mode == "filters":
                self.save_filter_csv(auto=True)
            cv2.destroyAllWindows()
            sys.exit()

    def draw_buttons(self, draw):
        """Малює всі кнопки з підсвіткою, якщо наведено палець."""
        for btn_name, (bx, by, bw, bh) in self.buttons.items():
            hover = (btn_name in self.button_press_start and
                     self.button_press_start[btn_name] is not None)
            label = FILTER_BUTTON_LABELS.get(btn_name)
            if label is None:
                label = "Save CSV" if btn_name == "save_csv" else btn_name.replace("_", " ").title()
            base_color = None
            if btn_name in FILTER_BUTTON_COLORS:
                on = self.filter_enabled[btn_name[len("filter_"):]]
                base_color = FILTER_BUTTON_COLORS[btn_name] if on else COLOR_BUTTON_OFF
            draw_button(draw, (bx, by, bx+bw, by+bh), label, hover, base_color)

    def draw_practice_mode(self, frame_pil, draw, landmarks):
        """Відображає інформацію в режимі практики."""
        if self.current_step >= self.total_steps:
            draw_text_pil(frame_pil, "Вправа завершена!", (50, 50), COLOR_CORRECT, font)
            return

        step = self.steps[self.current_step]
        step_num = step["stepNumber"]
        desc = step["description"]
        duration = step["duration"]
        body_part = step["bodyPart"]
        angle_specs = step["angles"]

        # Виводимо заголовок
        draw_text_pil(frame_pil, f"Режим: Практика", (50, 20), COLOR_TEXT, font_small)
        draw_text_pil(frame_pil, f"Крок {step_num}/{self.total_steps}: {desc}", (50, 50), COLOR_TEXT, font)
        draw_text_pil(frame_pil, f"Частина тіла: {body_part}", (50, 80), COLOR_TEXT, font_small)
        draw_text_pil(frame_pil, f"Утримувати: {duration} сек", (50, 105), COLOR_TEXT, font_small)

        if landmarks is None:
            draw_text_pil(frame_pil, "Тіло не видно", (50, 150), COLOR_INCORRECT, font)
            return

        # Обчислюємо поточні кути
        angles = get_current_angles(landmarks, angle_specs)
        correct = check_angles_within_range(angles, angle_specs)

        # Відображаємо кути
        y_offset = 150
        for i, spec in enumerate(angle_specs):
            if angles[i] is not None:
                status = "✓" if (angles[i] >= spec["min_angle"] and angles[i] <= spec["max_angle"]) else "✗"
                color = COLOR_CORRECT if status == "✓" else COLOR_INCORRECT
                text = f"{spec['base_joint']}: {angles[i]:.1f}° (має бути {spec['min_angle']}-{spec['max_angle']}) {status}"
            else:
                color = COLOR_INCORRECT
                text = f"{spec['base_joint']}: недоступно"
            draw_text_pil(frame_pil, text, (50, y_offset + i*25), color, font_small)

        # Логіка утримання
        current_time = time.time()
        if correct:
            if self.hold_start_time is None:
                self.hold_start_time = current_time
                # Відтворюємо звук "правильно"
                if sound_correct and (current_time - self.last_sound_time > self.sound_cooldown):
                    sound_correct.play()
                    self.last_sound_time = current_time
            else:
                elapsed = current_time - self.hold_start_time
                remaining = max(0, duration - elapsed)
                draw_text_pil(frame_pil, f"Утримуйте: {remaining:.1f} сек", (50, y_offset + len(angle_specs)*25 + 10), COLOR_CORRECT, font)
                if elapsed >= duration:
                    # Крок виконано
                    if sound_step_done:
                        sound_step_done.play()
                    self.current_step += 1
                    self.hold_start_time = None
                    if self.current_step >= self.total_steps:
                        draw_text_pil(frame_pil, "Вітаємо! Вправа завершена.", (50, 300), COLOR_CORRECT, font)
        else:
            self.hold_start_time = None
            draw_text_pil(frame_pil, "Поза неправильна", (50, y_offset + len(angle_specs)*25 + 10), COLOR_INCORRECT, font)

    def draw_trainer_mode(self, frame_pil, draw, landmarks):
        """Відображає інформацію в режимі тренера."""
        if self.current_step >= self.total_steps:
            draw_text_pil(frame_pil, "Усі кроки записано. Натисніть Save JSON.", (50, 50), COLOR_CORRECT, font)
            return

        step = self.steps[self.current_step]
        step_num = step["stepNumber"]
        desc = step["description"]
        body_part = step["bodyPart"]
        angle_specs = step["angles"]

        draw_text_pil(frame_pil, f"Режим: Тренер", (50, 20), COLOR_TEXT, font_small)
        draw_text_pil(frame_pil, f"Крок {step_num}/{self.total_steps}: {desc}", (50, 50), COLOR_TEXT, font)
        draw_text_pil(frame_pil, f"Частина тіла: {body_part}", (50, 80), COLOR_TEXT, font_small)

        if landmarks is None:
            draw_text_pil(frame_pil, "Тіло не видно", (50, 120), COLOR_INCORRECT, font)
            return

        # Обчислюємо поточні кути
        angles = get_current_angles(landmarks, angle_specs)

        # Відображаємо кути та поточні значення
        y_offset = 120
        for i, spec in enumerate(angle_specs):
            if angles[i] is not None:
                text = f"{spec['base_joint']}: {angles[i]:.1f}° (записано: {spec.get('min_angle',0)}-{spec.get('max_angle',0)})"
            else:
                text = f"{spec['base_joint']}: недоступно"
            draw_text_pil(frame_pil, text, (50, y_offset + i*25), COLOR_TEXT, font_small)

        draw_text_pil(frame_pil, "Наведіть палець на кнопку RECORD STEP для запису", (50, y_offset + len(angle_specs)*25 + 20), COLOR_TEXT, font_small)

    # ---------- Режим фільтрів ----------
    def cycle_mode(self):
        """practice -> trainer -> filters -> practice ..."""
        self.set_mode(MODES[(MODES.index(self.mode) + 1) % len(MODES)])

    def set_mode(self, new_mode):
        if self.mode == "filters" and new_mode != "filters":
            self.save_filter_csv(auto=True)
        self.mode = new_mode
        self.current_step = 0
        self.hold_start_time = None
        if new_mode == "filters":
            self.filter_bank.reset_filters()
            self.filter_bank.reset_stats()
            self.filter_lost_since = None
        print(f"Mode changed to {self.mode}")

    def toggle_filter(self, key):
        if key in self.filter_enabled:
            self.filter_enabled[key] = not self.filter_enabled[key]

    def set_status(self, text, seconds=4.0):
        self.status_message = text
        self.status_until = time.time() + seconds
        print(text)

    def save_filter_csv(self, auto=False):
        """Зберігає CSV зі схожістю всіх фільтрів. При auto=True – лише якщо є нові дані."""
        bank = self.filter_bank
        if bank.frames == 0 or (auto and not bank.dirty):
            if not auto:
                self.set_status("No data to save")
            return
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"filter_similarity_{stamp}.csv"
        bank.write_csv(path)
        bank.dirty = False
        self.set_status(f"CSV saved: {path}")

    def process_filters(self, frame, landmarks):
        """Пропускає орієнтири через усі фільтри та малює увімкнені на кадрі."""
        now = time.time()
        if landmarks is None:
            if self.filter_lost_since is None:
                self.filter_lost_since = now
            elif now - self.filter_lost_since > FILTER_RESET_SECONDS:
                self.filter_bank.reset_filters()   # довга пауза – старі дані вже неактуальні
            return
        self.filter_lost_since = None

        h, w = frame.shape[:2]
        xy = np.array([[lm.x * w, lm.y * h] for lm in landmarks], dtype=np.float64)
        visible = np.array([lm.visibility >= 0.5 for lm in landmarks])
        outputs = self.filter_bank.update(xy, visible, now)

        # Малюємо від сірішого до яскравішого; товщина/радіус зменшуються, щоб шари не перекривали один одного
        for idx, (key, _, _, color) in enumerate(FILTER_SPECS):
            if self.filter_enabled[key]:
                draw_filtered_skeleton(frame, outputs[key], visible, color,
                                       thickness=max(1, 4 - idx // 2), radius=max(2, 8 - idx))

    def draw_filters_mode(self, frame_pil, draw, landmarks):
        """Легенда режиму фільтрів (інтерфейс йога-пози тут не показується)."""
        draw_text_pil(frame_pil, "Mode: Filters", (50, 20), COLOR_TEXT, font_small)
        y = 50
        for idx, (key, name, _, color) in enumerate(FILTER_SPECS):
            on = self.filter_enabled[key]
            draw.rectangle((50, y + 2, 66, y + 18), fill=color if on else (90, 90, 90))
            extra = ""
            if key != "raw":
                d = self.filter_bank.mean_distance("raw", key)
                if d is not None:
                    extra = f"   Δ from raw: {d:.2f} px"
            draw_text_pil(frame_pil, f"[{idx + 1}] {name}{extra}", (74, y),
                          COLOR_TEXT if on else (140, 140, 140), font_small)
            y += 24

        y += 8
        draw_text_pil(frame_pil, f"Frames recorded: {self.filter_bank.frames}", (50, y), COLOR_TEXT, font_small)
        y += 24
        draw_text_pil(frame_pil, "Shortcuts: 1-7 Filters | C Save CSV | R Reset stats | M Mode | Q Quit",
                      (50, y), COLOR_TEXT, font_small)
        y += 24
        if landmarks is None:
            draw_text_pil(frame_pil, "Тіло не видно", (50, y), COLOR_INCORRECT, font)
            y += 30
        if time.time() < self.status_until:
            draw_text_pil(frame_pil, self.status_message, (50, y), COLOR_CORRECT, font_small)

    def handle_key(self, key):
        """Клавіатурні скорочення (працюють, коли вікно OpenCV у фокусі)."""
        if key == 255:
            return
        if key == ord('m'):
            self.cycle_mode()
        elif self.mode == "filters":
            if ord('1') <= key <= ord('7'):
                self.toggle_filter(FILTER_SPECS[key - ord('1')][0])
            elif key == ord('c'):
                self.save_filter_csv()
            elif key == ord('r'):
                self.filter_bank.reset_stats()
                self.set_status("Stats reset")

    def record_current_step(self):
        """Записує кути для поточного кроку в режимі тренера."""
        # Тут ми не маємо доступу до landmarks, тому цей метод викликається з handle_finger_interaction,
        # але landmarks там немає. Треба передати landmarks через self.
        # Для спрощення зробимо так: в handle_finger_interaction зберігаємо останні landmarks у змінну.
        # Додамо атрибут self.last_landmarks.
        if not hasattr(self, 'last_landmarks') or self.last_landmarks is None:
            print("Немає даних про позу")
            return

        step = self.steps[self.current_step]
        angle_specs = step["angles"]
        angles = get_current_angles(self.last_landmarks, angle_specs)

        for i, spec in enumerate(angle_specs):
            if angles[i] is not None:
                # Встановлюємо діапазон з запасом
                min_angle = max(0, angles[i] - MARGIN_DEG)
                max_angle = min(180, angles[i] + MARGIN_DEG)
                spec["min_angle"] = round(min_angle, 1)
                spec["max_angle"] = round(max_angle, 1)
                print(f"Записано кут {angles[i]:.1f}° -> діапазон {min_angle:.1f}-{max_angle:.1f}")
            else:
                print(f"Не вдалося обчислити кут для {spec['base_joint']}")

        # Можна автоматично перейти до наступного кроку
        if self.current_step < self.total_steps - 1:
            self.current_step += 1
        else:
            print("Усі кроки записано")

# ==================== Точка входу ====================
if __name__ == "__main__":
    if len(sys.argv) > 1:
        json_file = sys.argv[1]
    else:
        json_file = "warrior2.json"  # за замовчуванням
        # Для тесту можна створити приклад JSON з наданими даними

    app = YogaTrainerApp(json_file)
    app.run()