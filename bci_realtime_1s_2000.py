"""
BCI + MonitorTracking 結合版（多次眨眼 + 先校正再開始判斷 + 按 m 硬退出）

流程：
1. 啟動程式後，先訓練 SVM 分類器（用 bci_dataset_114-1/S*/1.txt, 2.txt）
2. 開啟攝影機，顯示臉部特徵點與頭部方位立方框
3. 你可以先調整姿勢：
   - 按 'c'：把當前頭向當作「正中」做校正
4. 當你準備好要開始 BCI 測試時：
   - 按 's'：啟動 EEG 放鬆/專注判斷執行緒
     - Relax：連續約 6 秒判定為 Relax → 按 ↓ 兩次（冷卻約 6 秒）
     - Focus：點擊動作僅在 Focus 狀態 + 多次眨眼時觸發。
5. 測試過程中：
   - 按 'm'：**硬停止 Exit** → 立刻結束整個程式（所有 threads 一起砍掉）
   - 按 'q'：關閉攝影機視窗並結束主程式（因為 EEG thread 是 daemon，也會一起結束）

使用方式：
    python bci_realtime_1s_2000.py current_short_window.txt
"""

import os
import sys
import glob
import time
import warnings
import math
import threading
from collections import deque

import numpy as np
import pyautogui
import cv2
import mediapipe as mp
from scipy import signal
from scipy.integrate import trapezoid
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest, f_classif


# ================== Config ==================
class Config:
    DATASET_PATH = "bci_dataset_114-1"
    SAMPLING_RATE = 500

    WIN_LEN_SEC = 2.0
    WIN_SAMPLES = int(WIN_LEN_SEC * SAMPLING_RATE)
    OVERLAP = 0.2

    LOW_FREQ = 1.0
    HIGH_FREQ = 40.0

    USE_ZSCORE_RAW = True

    N_FEATURES = 14


# ========== 全域旗標：由 EEG 判斷控制頭部追蹤是否啟動 ==========
# True  = 專注中 → 允許眨眼點擊
# False = 放鬆 / 其他 → 不點擊
bci_focus_active = False
bci_start = False

# ================== 前處理 ==================
def apply_baseline_correction(data: np.ndarray) -> np.ndarray:
    return data - np.mean(data)


def apply_notch_filter(data: np.ndarray, notch_freq: float, sampling_rate: float) -> np.ndarray:
    nyq = sampling_rate / 2.0
    w0 = notch_freq / nyq
    b, a = signal.iirnotch(w0, Q=30.0)
    return signal.filtfilt(b, a, data)


def apply_bandpass_filter(
    data: np.ndarray, low_freq: float, high_freq: float, sampling_rate: float
) -> np.ndarray:
    nyq = sampling_rate / 2.0
    low = max(0.01, low_freq / nyq)
    high = min(0.99, high_freq / nyq)
    if high <= low:
        return data
    b, a = signal.butter(4, [low, high], btype="band")
    return signal.filtfilt(b, a, data)


def apply_zscore_normalization(data: np.ndarray) -> np.ndarray:
    mean = np.mean(data)
    std = np.std(data)
    if std == 0:
        return data - mean
    return (data - mean) / std


# ================== 頻帶特徵 ==================
def compute_band_power(data: np.ndarray, freq_band, sampling_rate: float) -> float:
    nperseg = min(len(data), sampling_rate, 512)
    freqs, psd = signal.welch(
        data, sampling_rate, nperseg=nperseg, noverlap=nperseg // 2
    )
    idx = (freqs >= freq_band[0]) & (freqs <= freq_band[1])
    if not np.any(idx):
        return 0.0
    return trapezoid(psd[idx], freqs[idx])


def extract_band_power_features(segments: np.ndarray, sampling_rate: float) -> np.ndarray:
    bands = [
        (1.0, 4.0),    # delta
        (4.0, 8.0),    # theta
        (8.0, 13.0),   # alpha
        (13.0, 20.0),  # beta_low
        (20.0, 30.0),  # beta_high
        (30.0, 40.0),  # gamma
    ]
    n_segments = len(segments)
    n_bands = len(bands)
    n_features = n_bands * 2 + 5

    features = np.zeros((n_segments, n_features), dtype=float)

    for i, seg in enumerate(segments):
        seg = np.asarray(seg)
        band_powers = np.zeros(n_bands, dtype=float)
        for j, fb in enumerate(bands):
            band_powers[j] = compute_band_power(seg, fb, sampling_rate)
        total = np.sum(band_powers) + 1e-6
        rel = band_powers / total

        features[i, 0:n_bands] = band_powers
        features[i, n_bands:2 * n_bands] = rel

        delta_rel, theta_rel, alpha_rel, beta_low_rel, beta_high_rel, gamma_rel = rel
        alpha_beta = alpha_rel / (beta_low_rel + beta_high_rel + 1e-6)
        theta_alpha = theta_rel / (alpha_rel + 1e-6)
        beta_alpha_diff = (beta_low_rel + beta_high_rel - alpha_rel) / (
            beta_low_rel + beta_high_rel + alpha_rel + 1e-6
        )
        gamma_alpha = gamma_rel / (alpha_rel + 1e-6)
        beta_total = beta_low_rel + beta_high_rel

        base = n_bands * 2
        features[i, base + 0] = np.log1p(alpha_beta)
        features[i, base + 1] = np.log1p(theta_alpha)
        features[i, base + 2] = beta_alpha_diff
        features[i, base + 3] = np.log1p(gamma_alpha)
        features[i, base + 4] = beta_total

    return features


def prepare_signal(raw: np.ndarray) -> np.ndarray:
    x = apply_baseline_correction(raw)
    x = apply_notch_filter(x, 60.0, Config.SAMPLING_RATE)
    x = apply_bandpass_filter(x, Config.LOW_FREQ, Config.HIGH_FREQ, Config.SAMPLING_RATE)
    if Config.USE_ZSCORE_RAW:
        x = apply_zscore_normalization(x)
    return x


# ================== Model Wrapper ==================
class OnlineBCIClassifier:
    def __init__(self):
        self.scaler = StandardScaler()
        self.selector = None
        self.model = SVC(
            kernel="rbf",
            C=2.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
        )

    def fit(self, X: np.ndarray, y: np.ndarray):
        Xs = self.scaler.fit_transform(X)
        k = min(Config.N_FEATURES, Xs.shape[1])
        self.selector = SelectKBest(f_classif, k=k)
        Xk = self.selector.fit_transform(Xs, y)
        self.model.fit(Xk, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        if self.selector is not None:
            Xk = self.selector.transform(Xs)
        else:
            Xk = Xs
        return self.model.predict_proba(Xk)

    def predict_label(self, X: np.ndarray, threshold: float = 0.5):
        proba = self.predict_proba(X)
        p1 = proba[:, 1]
        y = (p1 >= threshold).astype(int)
        return y, proba


# ================== Training ==================
def load_eeg_pair(subject_path: str):
    relax_file = os.path.join(subject_path, "1.txt")
    focus_file = os.path.join(subject_path, "2.txt")
    try:
        relax = np.loadtxt(relax_file)
        focus = np.loadtxt(focus_file)
        return relax, focus
    except Exception as e:
        print(f"[WARN] Load fail {subject_path}: {e}")
        return None, None


def sliding_windows(x: np.ndarray, win_len: int, overlap: float):
    if len(x) < win_len:
        return []
    step = int(win_len * (1.0 - overlap))
    if step <= 0:
        step = 1

    segments = []
    for start in range(0, len(x) - win_len + 1, step):
        seg = x[start: start + win_len]
        segments.append(seg)
    return segments


def train_final_classifier() -> OnlineBCIClassifier:
    all_X = []
    all_y = []

    subject_folders = sorted(glob.glob(os.path.join(Config.DATASET_PATH, "S*")))
    if not subject_folders:
        raise RuntimeError(f"No S* folders in {Config.DATASET_PATH}")

    win_len = Config.WIN_SAMPLES
    overlap = Config.OVERLAP

    print(f"[Train] 使用視窗長度 {Config.WIN_LEN_SEC} 秒，樣本數 {win_len}，overlap={overlap}")

    for subj in subject_folders:
        sid = os.path.basename(subj)
        relax_raw, focus_raw = load_eeg_pair(subj)
        if relax_raw is None or focus_raw is None:
            continue

        relax = prepare_signal(relax_raw)
        focus = prepare_signal(focus_raw)

        relax_segments = sliding_windows(relax, win_len, overlap)
        focus_segments = sliding_windows(focus, win_len, overlap)

        if not relax_segments or not focus_segments:
            print(f"[WARN] {sid} 資料長度不足，略過。")
            continue

        relax_segments = np.array(relax_segments)
        focus_segments = np.array(focus_segments)

        X_relax = extract_band_power_features(relax_segments, Config.SAMPLING_RATE)
        X_focus = extract_band_power_features(focus_segments, Config.SAMPLING_RATE)

        y_relax = np.zeros(len(X_relax), dtype=int)
        y_focus = np.ones(len(X_focus), dtype=int)

        all_X.append(X_relax)
        all_X.append(X_focus)
        all_y.append(y_relax)
        all_y.append(y_focus)

        print(
            f"[Train] {sid}: Relax segments={len(X_relax)}, "
            f"Focus segments={len(X_focus)}"
        )

    X = np.vstack(all_X)
    y = np.hstack(all_y)

    print(f"[Train] Total segments: {X.shape[0]}, feature dim: {X.shape[1]}")
    clf = OnlineBCIClassifier().fit(X, y)
    print("[Train] Final classifier ready.")
    return clf


# ================== Online 判斷（EEG 執行緒） ==================
def classify_file_loop_short(
    file_path: str,
    clf: OnlineBCIClassifier,
    threshold: float,
    start_event: threading.Event,
):
    """
    每 ~2.2 秒重讀一次檔案，整段當一個 segment 判斷。
    Relax 行為：
        - 若連續 6 秒都是 Relax(0)，且距離上一次觸發已超過 6 秒，按 ↓
    Focus 行為：
        - 將全域 bci_focus_active 設為 True，使點擊動作能在多次眨眼時觸發。

    start_event：等待主程式按 's' 之後才開始進入 loop。
    """
    global bci_focus_active
    global bci_start

    print("\n[Online-Short] EEG 判斷執行緒已啟動，等待按 's' 開始測試...")
    start_event.wait()
    print("[Online-Short] 收到開始訊號，放鬆/專注判斷開始！\n")

    relax_seconds = 0
    RELAX_TO_SCROLL = 6
    last_scroll_time = 0.0
    SCROLL_COOLDOWN = 6.0

    while True:
        try:
            # 若你的資料不是 UTF-8，可以改掉 encoding 或拿掉這個參數
            raw = np.loadtxt(file_path, encoding="utf-8-sig")
        except Exception as e:
            print(f"[ERROR] 讀檔失敗: {e}")
            time.sleep(1.0)
            continue

        if raw.ndim > 1:
            raw = raw.ravel()

        if len(raw) == 0:
            print("[WARN] 檔案目前是空的，略過這次。")
            time.sleep(2.2)
            continue

        x = prepare_signal(raw)
        seg = x.reshape(1, -1)
        feat = extract_band_power_features(seg, Config.SAMPLING_RATE)

        y, proba = clf.predict_label(feat, threshold=threshold)
        label = int(y[0])             # 0=Relax, 1=Focus
        p_focus = float(proba[0, 1])  # Focus 的機率

        # ====== 依照 label 控制 EEG 行為 + Focus 旗標 ======
        if label == 0:
            relax_seconds += 2
            bci_focus_active = False   # 放鬆時關閉頭部控制滑鼠
        else:
            relax_seconds = 0
            bci_focus_active = True    # 專注時啟動頭部控制滑鼠

        now = time.time()
        if (
            relax_seconds >= RELAX_TO_SCROLL
            and now - last_scroll_time > SCROLL_COOLDOWN
        ):
            try:
                pyautogui.press("down")
                pyautogui.press("down")
                print("[Action] Relax 3s → press DOWN two times")
            except Exception as e:
                print(f"[ERROR] pyautogui.press 失敗: {e}")
            last_scroll_time = now
            relax_seconds = 0

        label_str = "Relax(0)" if label == 0 else "Focus(1)"
        t_now = time.strftime("%H:%M:%S")
        print(
            f"[{t_now}] length={len(raw):4d}  Label = {label_str}, "
            f"P(Focus) = {p_focus:.3f}, FocusActive={bci_focus_active}, bci_start={bci_start}"
        )

        time.sleep(2.2)


# ================== Monitor Tracking（主執行緒） ==================

# Monitor / mouse settings
MONITOR_WIDTH, MONITOR_HEIGHT = pyautogui.size()
CENTER_X = MONITOR_WIDTH // 2
CENTER_Y = MONITOR_HEIGHT // 2
mouse_control_enabled = True  # 現在只看 bci_focus_active，其實這個可以永遠 True
filter_length = 8

# Blink settings（多次眨眼點擊）
CLICK_BLINK_THRESH = 0.015
BLINK_MIN_SEC = 0.01
BLINK_MAX_SEC = 0.50
BLINK_REQUIRED = 2     # 要連續眨幾次才 click，想要 3 次就改成 3
BLINK_INTERVAL = 0.5   # 兩次眨眼之間最多允許間隔秒數

blink_start = None
last_click_time = 0
blink_count = 0
last_blink_time = 0


FACE_OUTLINE_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356,
    454, 323, 361, 288, 397, 365, 379, 378,
    400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21,
    54, 103, 67, 109
]

mouse_target = [CENTER_X, CENTER_Y]
mouse_lock = threading.Lock()

calibration_offset_yaw = 0
calibration_offset_pitch = 0

ray_origins = deque(maxlen=filter_length)
ray_directions = deque(maxlen=filter_length)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False,
                                  max_num_faces=1,
                                  refine_landmarks=True,
                                  min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)

cap = cv2.VideoCapture(1)

LANDMARKS = {
    "left": 234,
    "right": 454,
    "top": 10,
    "bottom": 152,
    "front": 1,
}

LEFT_EYE_LIDS = [145, 159]
RIGHT_EYE_LIDS = [374, 386]


def landmark_to_np(landmark, w, h):
    return np.array([landmark.x * w, landmark.y * h, landmark.z * w])

def mouse_mover():
    global bci_start
    """獨立執行緒：根據 mouse_target 移動滑鼠（由 bci_start 控制是否啟動）"""
    while True:
        # 只有在專注狀態下才移動滑鼠
        if mouse_control_enabled and bci_start:
            with mouse_lock:
                x, y = mouse_target
            pyautogui.moveTo(x, y)
        time.sleep(0.01)


# 啟動滑鼠移動執行緒（常駐）
threading.Thread(target=mouse_mover, daemon=True).start()


def monitor_tracking_loop(start_event: threading.Event):
    """
    主執行緒：讀取攝影機 + Mediapipe + 畫面 + 眨眼偵測 + 校正。
    start_event：在此 loop 中按 's' 會觸發 start_event.set()，讓 EEG 執行緒開始跑。
    """
    global blink_start, last_click_time
    global calibration_offset_yaw, calibration_offset_pitch
    global blink_count, last_blink_time
    global bci_start

    raw_yaw_deg = 0.0
    raw_pitch_deg = 0.0
    bci_started = False
    bci_start = False

    print("\n[Monitor] 攝影機啟動。請先調整姿勢，按 'c' 校正頭向。")
    print("[Monitor] 準備好要開始 BCI 放鬆/專注判斷時，按 's'。")
    print("[Monitor] 測試過程中若要立刻結束程式，按 'm'（硬退出）。\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        landmarks_frame = np.zeros_like(frame)

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0].landmark

            # 1) 468 Landmarks
            for i, landmark in enumerate(face_landmarks):
                pt = landmark_to_np(landmark, w, h)
                x, y = int(pt[0]), int(pt[1])
                if 0 <= x < w and 0 <= y < h:
                    color = (155, 155, 155) if i in FACE_OUTLINE_INDICES else (255, 25, 10)
                    cv2.circle(landmarks_frame, (x, y), 2, color, -1)

            # -----------------------------
            # 2) 眨眼偵測（連續眨 N 次才 click）
            # -----------------------------
            left_eye_open = abs(face_landmarks[LEFT_EYE_LIDS[0]].y - face_landmarks[LEFT_EYE_LIDS[1]].y)
            right_eye_open = abs(face_landmarks[RIGHT_EYE_LIDS[0]].y - face_landmarks[RIGHT_EYE_LIDS[1]].y)
            eye_open_avg = (left_eye_open + right_eye_open) / 2.0

            now_time = time.time()

            # 眼睛閉合 → 開始計時
            if eye_open_avg < CLICK_BLINK_THRESH:
                if blink_start is None:
                    blink_start = now_time

            # 眼睛張開 → 判定是否為有效 blink
            else:
                if blink_start is not None:
                    duration = now_time - blink_start

                    if BLINK_MIN_SEC < duration < BLINK_MAX_SEC:
                        # 檢查兩次 blink 之間是否超過可接受間隔
                        if now_time - last_blink_time > BLINK_INTERVAL:
                            # 超過間隔 → 重置計數
                            blink_count = 0

                        blink_count += 1
                        last_blink_time = now_time
                        print(f"[Blink] count = {blink_count}")

                        # 達到指定次數才 click，且需在專注狀態
                        if blink_count >= BLINK_REQUIRED and bci_focus_active and bci_start:
                            pyautogui.click()
                            print("[Action] Multiple-blink click triggered!")
                            blink_count = 0
                            last_click_time = now_time

                    blink_start = None

            # 3) Head bounding box and axes
            key_points = {name: landmark_to_np(face_landmarks[idx], w, h) for name, idx in LANDMARKS.items()}
            left = key_points["left"]
            right = key_points["right"]
            top = key_points["top"]
            bottom = key_points["bottom"]
            front = key_points["front"]

            right_axis = right - left
            right_axis /= np.linalg.norm(right_axis)

            up_axis = top - bottom
            up_axis /= np.linalg.norm(up_axis)

            forward_axis = np.cross(right_axis, up_axis)
            forward_axis /= np.linalg.norm(forward_axis)
            forward_axis = -forward_axis

            center = (left + right + top + bottom + front) / 5

            half_width = np.linalg.norm(right - left) / 2
            half_height = np.linalg.norm(top - bottom) / 2
            half_depth = 80

            def corner(x_sign, y_sign, z_sign):
                return (
                    center
                    + x_sign * half_width * right_axis
                    + y_sign * half_height * up_axis
                    + z_sign * half_depth * forward_axis
                )

            cube = [
                corner(-1, 1, -1), corner(1, 1, -1),
                corner(1, -1, -1), corner(-1, -1, -1),
                corner(-1, 1, 1),  corner(1, 1, 1),
                corner(1, -1, 1),  corner(-1, -1, 1),
            ]

            def project(pt3d):
                return int(pt3d[0]), int(pt3d[1])

            edges = [
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
            ]
            for i, j in edges:
                cv2.line(frame, project(cube[i]), project(cube[j]), (255, 125, 35), 2)

            # 4) head ray smoothing
            ray_origins.append(center)
            ray_directions.append(forward_axis)

            avg_origin = np.mean(ray_origins, axis=0)
            avg_direction = np.mean(ray_directions, axis=0)
            avg_direction /= np.linalg.norm(avg_direction)

            # 5) yaw / pitch
            reference_forward = np.array([0, 0, -1])

            xz_proj = np.array([avg_direction[0], 0, avg_direction[2]])
            xz_proj /= np.linalg.norm(xz_proj)
            yaw_rad = math.acos(np.clip(np.dot(reference_forward, xz_proj), -1, 1))
            if avg_direction[0] < 0:
                yaw_rad = -yaw_rad

            yz_proj = np.array([0, avg_direction[1], avg_direction[2]])
            yz_proj /= np.linalg.norm(yz_proj)
            pitch_rad = math.acos(np.clip(np.dot(reference_forward, yz_proj), -1, 1))
            if avg_direction[1] > 0:
                pitch_rad = -pitch_rad

            yaw_deg = abs(math.degrees(yaw_rad)) if math.degrees(yaw_rad) < 0 else 360 - math.degrees(yaw_rad)
            pitch_deg = 360 + math.degrees(pitch_rad) if math.degrees(pitch_rad) < 0 else math.degrees(pitch_rad)

            raw_yaw_deg = yaw_deg
            raw_pitch_deg = pitch_deg

            yaw_deg += calibration_offset_yaw
            pitch_deg += calibration_offset_pitch

            yaw_range = 20
            pitch_range = 10

            screen_x = int(((yaw_deg - (180 - yaw_range)) / (2 * yaw_range)) * MONITOR_WIDTH)
            screen_y = int(((180 + pitch_range - pitch_deg) / (2 * pitch_range)) * MONITOR_HEIGHT)

            screen_x = min(max(screen_x, 10), MONITOR_WIDTH - 10)
            screen_y = min(max(screen_y, 10), MONITOR_HEIGHT - 10)

            if mouse_control_enabled:
                with mouse_lock:
                    mouse_target[0] = screen_x
                    mouse_target[1] = screen_y

            # 畫射線
            ray_end = avg_origin - avg_direction * (2.5 * half_depth)
            cv2.line(frame, project(avg_origin), project(ray_end), (15, 255, 0), 3)
            cv2.line(landmarks_frame, project(avg_origin), project(ray_end), (15, 255, 0), 3)

        # 顯示畫面
        cv2.imshow("Facial Landmarks", landmarks_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("c"):
            calibration_offset_yaw = 180 - raw_yaw_deg
            calibration_offset_pitch = 180 - raw_pitch_deg
            print("[CALIBRATED] yaw_offset=", calibration_offset_yaw,
                  "pitch_offset=", calibration_offset_pitch)
        elif key == ord("s"):
            if not bci_started:
                start_event.set()
                bci_started = True
                bci_start = True
                print("[Monitor] 已送出開始指令，EEG 放鬆/專注判斷啟動！")
        elif key == ord("m"):
            print("[Monitor] 收到 m → 立即硬退出程式。")
            cap.release()
            cv2.destroyAllWindows()
            os._exit(0)  # 直接終止整個 process（包含所有 threads）
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# ================== CLI ==================
def main():
    if len(sys.argv) != 2:
        print("用法：")
        print("python bci_realtime_1s_2000.py current_short_window.txt")
        sys.exit(1)

    target_file = sys.argv[1]

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    # 1. 先訓練
    clf = train_final_classifier()

    # 2. 建立 Event，讓 EEG 執行緒等你按 's' 再開始
    start_event = threading.Event()

    # 啟動 EEG 線上判斷執行緒（daemon）
    eeg_thread = threading.Thread(
        target=classify_file_loop_short,
        args=(target_file, clf, 0.5, start_event),
        daemon=True,
    )
    eeg_thread.start()

    # 3. 主執行緒跑 monitor tracking（攝影機 & 畫面 & 頭部追蹤）
    monitor_tracking_loop(start_event)


if __name__ == "__main__":
    main()
