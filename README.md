<img width="2940" height="1682" alt="image" src="https://github.com/user-attachments/assets/62963811-7179-4e9c-84e6-0d4a59a08bc6" />
# 🚦 Intelligent Traffic Signal Control & MQTT Emergency Green Corridor

An end-to-end urban traffic optimization, emergency vehicle preemption, and 3D Digital Twin telemetry platform built with **SUMO (`TraCI`)**, **TensorFlow Deep Q-Networks (DQN)**, **MQTT (Mosquitto QoS 1)**, and a **real-time 3D Isometric WebGL/Canvas Control Center**.

<img width="2940" height="1682" alt="3D Urban Mobility Digital Twin" src="https://github.com" />

---

## 🏗️ System Architecture

```text
[CV Camera Trigger] ──(QoS 1 Preempt Alert)──▶ [Mosquitto MQTT Broker]
                                                         │
                                     ┌───────────────────┼───────────────────┐
                                     ▼                   ▼                   ▼
                              [Junction A1]       [Junction B1]       [Junction C1]
                              (DQN + Preempt)     (DQN + Preempt)     (DQN + Preempt)
                                     │                   │                   │
                                     └───────────────────┼───────────────────┘
                                                         ▼
                                            [SUMO Traffic Simulation]
                                                         │
                                             (Live Telemetry Stream)
                                                         ▼
                                    [3D Isometric Mobility Digital Twin]
```

### Key Engineering Highlights
* **Multi-Agent Reinforcement Learning (DQN):** Custom `TraCI` environment and TensorFlow/Keras DQN agents trained across a 9-intersection (`3×3`) rush-hour urban grid with experience replay and mandatory yellow-phase safety clearance.
* **Event-Driven MQTT Green Wave (QoS 1):** Upstream computer vision detection (`0.97` confidence) triggers an idempotent, deduplicated MQTT cascade across consecutive corridor junctions (`A1 → B1 → C1`), clearing queues ahead of approaching emergency vehicles.
* **Heartbeat Fail-Safe Mechanism:** Continuous broker health monitoring automatically degrades intersections to a safe fixed-time cycle (`FAIL-SAFE FIXED`) if the MQTT broker disconnects.
* **3D Isometric Digital Twin UI:** Real-time browser control center rendering the 3×3 road network, volumetric signal beacons, moving vehicles, and live telemetry logs.

---

## 📊 Experimental Benchmarks (3×3 Urban Rush-Hour Grid)

| Control Strategy | Total Vehicle Waiting Time | Improvement vs. Baseline | Emergency Corridor Clearance |
| :--- | :---: | :---: | :---: |
| **Fixed-Time Signal (Baseline)** | `1,453,779.0 s` | — | Unprioritized |
| **Multi-Agent DQN + MQTT Corridor** | **`359,912.0 s`** | **`-75.2%` Waiting Time** | **Zero-Stop Green Wave (`50s` across 3 junctions)** |

---

## 🚀 Quickstart

### 1. First-Time Setup (Clone & Install Dependencies)
```bash
git clone https://github.com
cd smart-green-corridor
python3 -m venv venv && source venv/bin/activate
pip install eclipse-sumo traci sumolib numpy tensorflow paho-mqtt websockets
```

### 2. Launch the 3D Digital Twin & Live Simulation
```bash
cd ~/smart-green-corridor
source venv/bin/activate
brew services restart mosquitto
lsof -ti :8080 | xargs kill -9 2>/dev/null
python3 -u serve_3d.py & sleep 3 && open "http://localhost:8080/dashboard.html" && fg
```

