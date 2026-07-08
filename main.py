"""
MirrorHand — управление виртуальной робо-рукой (Franka Panda) через веб-камеру.

Рука отслеживается MediaPipe, движения ретаргетятся на робота в MuJoCo:
  - позиция ладони по X/Y кадра  -> лево/право и высота схвата
  - расстояние ладони до камеры  -> глубина (ближе к камере = рука вперёд)
  - щипок (большой + указательный) -> закрытие гриппера

Клавиши (в окне камеры):
  R - начать/остановить запись эпизода (сохраняется в episodes/*.json)
  P - воспроизвести последний записанный эпизод
  C - вернуть кубик на место
  Q / ESC - выход

Запуск:  python main.py [--camera 0]
"""

import argparse
import json
import math
import os
import time
from datetime import datetime

import cv2
import mediapipe as mp
import mujoco
import mujoco.viewer
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_XML = os.path.join(_HERE, "models", "franka_emika_panda", "mirrorhand_scene.xml")
HAND_TASK = os.path.join(_HERE, "models", "hand_landmarker.task")

# ---------- рабочая зона робота (метры) ----------
Y_RANGE = (-0.45, 0.45)   # лево/право
Z_RANGE = (0.02, 0.60)    # высота
X_RANGE = (0.28, 0.68)    # глубина (от базы робота)

# размер ладони в кадре (расстояние запястье -> основание среднего пальца),
# по нему оцениваем расстояние до камеры
HAND_SCALE_NEAR = 0.30    # ладонь близко к камере
HAND_SCALE_FAR = 0.10     # ладонь далеко

SMOOTH_POS = 0.35         # сглаживание позиции (EMA), 1 = без сглаживания
SMOOTH_GRIP = 0.5         # сглаживание гриппера

HOME_QPOS = [0.0, -0.4, 0.0, -2.1, 0.0, 1.75, -0.785]
EE_OFFSET = np.array([0.0, 0.0, 0.103])   # центр схвата относительно фланца
# схват смотрит строго вниз
R_DOWN = np.array([[1.0, 0.0, 0.0],
                   [0.0, -1.0, 0.0],
                   [0.0, 0.0, -1.0]])

CUBE_START = [0.5, 0.15, 0.02]


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def remap(v, src_lo, src_hi, dst_lo, dst_hi):
    t = clamp((v - src_lo) / (src_hi - src_lo), 0.0, 1.0)
    return dst_lo + t * (dst_hi - dst_lo)


# ============================ симуляция ============================

class PandaSim:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(MODEL_XML)
        self.data = mujoco.MjData(self.model)
        self.hand_id = self.model.body("hand").id
        self.jnt_lo = self.model.jnt_range[:7, 0]
        self.jnt_hi = self.model.jnt_range[:7, 1]

        # штатный серво гриппера слишком слабый (~2Н на кубике) — усиливаем
        # kp/kd и масштаб ctrl вместе, чтобы калибровка 0..255 -> 0..0.04 не поплыла
        k = 5.0
        self.model.actuator_gainprm[7, 0] *= k
        self.model.actuator_biasprm[7, 1] *= k
        self.model.actuator_biasprm[7, 2] *= k
        self.model.actuator_forcerange[7] = [-40.0, 40.0]

        # контакты пальцев и кубика: без торсионного трения (condim 6) кубик
        # медленно проворачивается в схвате и выскальзывает при подъёме
        cube_geom = self.model.geom("cube_geom").id
        for gid in range(self.model.ngeom):
            body = self.model.body(self.model.geom_bodyid[gid]).name
            if body in ("left_finger", "right_finger") or gid == cube_geom:
                self.model.geom_friction[gid] = [2.5, 1.0, 0.05]
                self.model.geom_condim[gid] = 6
                self.model.geom_solref[gid] = [0.004, 1.0]

        cube_jnt = self.model.joint("cube_free")
        self.cube_qadr = cube_jnt.qposadr[0]
        self.cube_vadr = cube_jnt.dofadr[0]

        self.data.qpos[:7] = HOME_QPOS
        self.data.qpos[7:9] = 0.04           # пальцы открыты
        self.data.ctrl[:7] = HOME_QPOS
        self.data.ctrl[7] = 255.0
        mujoco.mj_forward(self.model, self.data)

        self.ik_data = mujoco.MjData(self.model)  # черновик для IK
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)

    def running(self):
        return self.viewer.is_running()

    def ee_pos(self, data):
        R = data.xmat[self.hand_id].reshape(3, 3)
        return data.xpos[self.hand_id] + R @ EE_OFFSET, R

    def solve_ik(self, target, iters=10):
        """Инверсная кинематика (damped least squares) на черновой копии данных."""
        d = self.ik_data
        d.qpos[:] = self.data.qpos
        for _ in range(iters):
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            pos, R = self.ee_pos(d)
            err_p = target - pos
            err_r = 0.5 * (np.cross(R[:, 0], R_DOWN[:, 0]) +
                           np.cross(R[:, 1], R_DOWN[:, 1]) +
                           np.cross(R[:, 2], R_DOWN[:, 2]))
            err = np.concatenate([err_p, err_r])
            if np.linalg.norm(err) < 1e-3:
                break
            jacp = np.zeros((3, self.model.nv))
            jacr = np.zeros((3, self.model.nv))
            mujoco.mj_jac(self.model, d, jacp, jacr, pos, self.hand_id)
            J = np.vstack([jacp[:, :7], jacr[:, :7]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
            d.qpos[:7] = np.clip(d.qpos[:7] + dq, self.jnt_lo, self.jnt_hi)
        return d.qpos[:7].copy()

    def move_to(self, target, grip):
        """target: [x,y,z] схвата; grip: 0 (закрыт) .. 1 (открыт)."""
        q = self.solve_ik(np.asarray(target, dtype=float))
        self.data.ctrl[:7] = q
        self.data.ctrl[7] = clamp(grip, 0.0, 1.0) * 255.0

    def step(self, dt):
        """Прокрутить физику на dt секунд и обновить окно."""
        n = clamp(int(dt / self.model.opt.timestep), 1, 50)
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
        self.viewer.sync()

    def reset_cube(self):
        self.data.qpos[self.cube_qadr:self.cube_qadr + 7] = CUBE_START + [1, 0, 0, 0]
        self.data.qvel[self.cube_vadr:self.cube_vadr + 6] = 0
        mujoco.mj_forward(self.model, self.data)


# ============================ трекинг руки ============================

# соединения скелета руки (21 точка MediaPipe)
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7),
                    (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13),
                    (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
                    (18, 19), (19, 20), (0, 17)]


class HandTracker:
    def __init__(self):
        opts = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=HAND_TASK),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_tracking_confidence=0.5)
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(opts)
        self.t0 = time.time()
        self.last_ts = -1

    def draw(self, frame, pts):
        h, w = frame.shape[:2]
        px = [(int(p.x * w), int(p.y * h)) for p in pts]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, px[a], px[b], (0, 200, 0), 2)
        for i, pt in enumerate(px):
            cv2.circle(frame, pt, 4, (0, 0, 255) if i in (4, 8) else (255, 0, 0), -1)

    def process(self, frame_bgr):
        """Возвращает (target_xyz, grip) или (None, None); рисует скелет на кадре."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ts = max(int((time.time() - self.t0) * 1000), self.last_ts + 1)
        self.last_ts = ts
        res = self.landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        if not res.hand_landmarks:
            return None, None
        pts = res.hand_landmarks[0]
        self.draw(frame_bgr, pts)

        wrist, mid_mcp = pts[0], pts[9]
        thumb, index = pts[4], pts[8]

        # размер ладони -> глубина
        scale = math.hypot(wrist.x - mid_mcp.x, wrist.y - mid_mcp.y)

        x = remap(scale, HAND_SCALE_FAR, HAND_SCALE_NEAR, *X_RANGE)
        y = remap(wrist.x, 0.08, 0.92, *Y_RANGE)
        z = remap(wrist.y, 0.95, 0.10, *Z_RANGE)  # рука вверх = схват вверх

        # щипок: нормируем на размер ладони, чтобы не зависел от расстояния
        pinch = math.hypot(thumb.x - index.x, thumb.y - index.y) / max(scale, 1e-6)
        grip = remap(pinch, 0.35, 1.1, 0.0, 1.0)  # 0 закрыт, 1 открыт

        return np.array([x, y, z]), grip


# ============================ запись эпизодов ============================

class Recorder:
    def __init__(self):
        self.frames = []
        self.active = False
        self.t0 = 0.0
        self.last_episode = None
        os.makedirs("episodes", exist_ok=True)

    def toggle(self):
        if self.active:
            self.stop()
        else:
            self.frames = []
            self.t0 = time.time()
            self.active = True
            print("[rec] запись началась")

    def stop(self):
        self.active = False
        if not self.frames:
            return
        name = datetime.now().strftime("episodes/ep_%Y%m%d_%H%M%S.json")
        with open(name, "w") as f:
            json.dump({"frames": self.frames}, f)
        self.last_episode = self.frames
        print(f"[rec] эпизод сохранён: {name} ({len(self.frames)} кадров)")

    def add(self, target, grip):
        if self.active:
            self.frames.append({"t": time.time() - self.t0,
                                "target": [float(v) for v in target],
                                "grip": float(grip)})


def replay(sim, frames):
    """Робот сам повторяет записанную демонстрацию."""
    print(f"[replay] воспроизведение {len(frames)} кадров...")
    t_prev = 0.0
    for fr in frames:
        if not sim.running():
            return
        sim.move_to(fr["target"], fr["grip"])
        sim.step(max(fr["t"] - t_prev, 0.001))
        t_prev = fr["t"]
    print("[replay] готово")


# ============================ main ============================

def open_camera(preferred):
    for idx in [preferred, 0, 1, 2]:
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                print(f"[cam] камера {idx} открыта")
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                return cap
        cap.release()
    raise RuntimeError("Камера не найдена. Укажи индекс: python main.py --camera 1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0, help="индекс веб-камеры")
    args = ap.parse_args()

    cap = open_camera(args.camera)
    sim = PandaSim()
    tracker = HandTracker()
    rec = Recorder()

    target = np.array([0.45, 0.0, 0.35])  # стартовая позиция схвата
    grip = 1.0
    fps, t_prev = 0.0, time.time()

    while sim.running():
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)  # зеркало — интуитивнее

        new_target, new_grip = tracker.process(frame)
        if new_target is not None:
            target = SMOOTH_POS * new_target + (1 - SMOOTH_POS) * target
            grip = SMOOTH_GRIP * new_grip + (1 - SMOOTH_GRIP) * grip

        now = time.time()
        dt, t_prev = now - t_prev, now

        sim.move_to(target, grip)
        sim.step(dt)
        rec.add(target, grip)

        # ---------- оверлей ----------
        fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-6))
        closed = grip < 0.4
        state = "GRIP CLOSED" if closed else "grip open"
        color = (0, 0, 255) if closed else (0, 200, 0)
        cv2.putText(frame, f"{state}   fps {fps:.0f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, "R-rec  P-replay  C-reset cube  Q-quit", (10, 465),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        if rec.active:
            cv2.circle(frame, (620, 25), 10, (0, 0, 255), -1)
            cv2.putText(frame, "REC", (570, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow("MirrorHand - camera", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord('r'):
            rec.toggle()
        elif key == ord('c'):
            sim.reset_cube()
        elif key == ord('p') and rec.last_episode:
            replay(sim, rec.last_episode)

    rec.stop()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
