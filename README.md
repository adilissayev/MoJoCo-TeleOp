# MojoCo TeleOp 🤖✋

**Turn any webcam into a robot training device.**

MojoCo TeleOp is an Embodied AI project: wave your hand in front of a Logitech webcam and a virtual **Franka Panda** robotic arm mirrors you in real time. Pinch to grip, move objects, and hit one key to record the whole demonstration as a trajectory dataset for **imitation learning** — then watch the robot replay it entirely on its own.

> One hour of hacking = dozens of episodes. 10,000 people with webcams = a GR00T-scale dataset, collected without a single physical robot.

## ✨ Highlights

- 🖐️ **Hand-to-arm teleoperation** — MediaPipe hand tracking drives the end-effector in 3D (including depth from hand scale)
- 🤏 **Pinch-to-grip** — thumb + index finger closes the gripper; grab and carry the cube
- 🎥 **One-key data recording** — press `R` to save an episode to `episodes/*.json`
- 🔁 **Autonomous replay** — press `P` and the robot repeats your demonstration, no human in the loop

## 🛠️ Tech Stack

- **Python** — core pipeline
- **MediaPipe** — real-time hand landmark tracking
- **MuJoCo** — physics simulation (Franka Panda)
- **WebSockets + Three.js** — browser-based 3D viewer
- **Cursor** — AI-native development
- **Reactor Inc** — hackathon platform

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch (webcam + simulator windows open)
python main.py            # wrong camera? try: python main.py --camera 1

# 3. Teleoperate: move your hand, pinch to grip, press R to record
```

## 🎮 Controls

| Key / Gesture | Action |
|---|---|
| Move palm | Arm follows in X/Y/Z (depth via distance to camera) |
| Pinch (thumb + index) | Close gripper |
| `R` | Start/stop episode recording → `episodes/*.json` |
| `P` | Replay last recorded episode autonomously |
| `C` | Reset the cube |
| `Q` / `Esc` | Quit |

---

*Built at the hackathon with ☕ and Cursor.*
