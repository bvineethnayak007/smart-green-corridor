# Intelligent Traffic Signal Control & MQTT Emergency Green Corridor

Multi-agent reinforcement learning for traffic signals, plus an MQTT-based emergency vehicle preemption pipeline and a live 3D digital twin, all running on a 9-intersection rush-hour grid in **SUMO (TraCI)**.

![3D Urban Mobility Digital Twin](https://github.com/user-attachments/assets/62963811-7179-4e9c-84e6-0d4a59a08bc6)

**Stack:** Python, TensorFlow/Keras (DQN), SUMO + TraCI, MQTT (Mosquitto, QoS 1), HTML5 Canvas 2D

---

## What it does

Adaptive signals reduce general congestion, but they do not help when an ambulance is stuck in a queue and the junctions ahead do not know it is coming. This project tackles both problems in three layers:

1. **Congestion control.** An independent Deep Q-Network agent controls each of the 9 junctions in a 3x3 grid and learns to pick the green phase from live queue lengths.
2. **Emergency preemption.** When an ambulance is detected upstream, an MQTT message cascades along the corridor (A1 -> B1 -> C1) and each junction opens a green wave just before the vehicle arrives.
3. **Safety and resilience.** Mandatory yellow clearance on every phase change, bounded preemption windows, and a heartbeat fail-safe that falls back to a fixed-time cycle if the MQTT broker goes down.

A browser dashboard shows the simulation as a live 3D isometric digital twin.

---

## System architecture

```text
[Upstream CV trigger] --(QoS 1 preempt JSON)--> [Mosquitto MQTT broker]
        (simulated)                                      |
                                  +----------------------+----------------------+
                                  v                      v                      v
                           [Junction A1]          [Junction B1]          [Junction C1]
                           DQN + preempt          DQN + preempt          DQN + preempt
                           idempotent dedupe      idempotent dedupe      idempotent dedupe
                           2 s yellow interlock   2 s yellow interlock   2 s yellow interlock
                                  |                      |                      |
                                  +----------------------+----------------------+
                                                         v
                                        [SUMO microscopic simulator via TraCI]
                                           9 signalized intersections (A0..C2)
                                                         |
                                       (same-origin JSON /state at 10 Hz, port 8080)
                                                         v
                                        [3D isometric digital twin dashboard]
```

### Control priority (evaluated every 1-second simulation tick)

1. **Safety interlock (highest).** Any switch between North-South and East-West green runs a mandatory 2-second yellow phase first.
2. **Emergency preemption.** If a preemption window is active for the junction, the DQN decision is overridden and the arterial green phase is held.
3. **Broker heartbeat fail-safe.** If the broker is unreachable, the junction switches to alternating 30-second fixed phases so no signal freezes on red.
4. **DQN policy (normal operation).** The trained network chooses the green phase from halting-vehicle counts.

---

## Key features

- **Multi-agent DQN (independent Q-learning).** Custom Gym-style TraCI environment. One agent per junction with its own network, replay buffer and epsilon schedule. State: normalized halting vehicles per incoming lane plus the normalized phase index. Action: choose East-West or North-South green. Reward: negative sum of halting vehicles on the junction's incoming lanes.
- **MQTT QoS 1 preemption with idempotency.** At-least-once delivery over lossy links. Each controller de-duplicates messages by `(ambulance_id, target_junction)` so a redelivered packet never extends or restarts a hold timer.
- **Staggered green wave.** One detection event generates per-junction ETAs (0 s, 12 s, 24 s) with a 45-second bounded hold, so a lost "all clear" message can never leave a junction stuck on green.
- **Heartbeat fail-safe.** Broker or publisher heartbeat loss degrades the system to deterministic fixed-time control.
- **3D digital twin.** A custom isometric projection renders roads, buildings, signals and vehicles on a plain HTML5 Canvas 2D context, with no WebGL or external 3D libraries. The page polls `GET /state` from the same origin.

> **Note on the detector.** The upstream "computer vision" trigger is **simulated**: a publisher script emits the detection event (`ambulance_01`, confidence 0.97) when the ambulance enters segment A0-A1. The project evaluates the signal-control and messaging layers, not a trained vehicle detector.

---

## Benchmarks (3x3 rush-hour grid, 1,800 s of demand)

Both controllers run against the same road network (`corridor.net.xml`) and the same vehicle arrival schedule (`routes.rou.xml`). Total waiting time is the sum of `traci.lane.getWaitingTime()` over all lanes at every 1-second step until all vehicles leave the network.

| Control strategy | Total vehicle waiting time | Change vs. baseline |
| :--- | :---: | :---: |
| Fixed-time signals (30 s phases) | 1,453,779.0 s | baseline |
| Multi-agent DQN + MQTT corridor | 359,912.0 s | -75.2% |

### Robustness and emergency-vehicle results

| Metric | Fixed-time baseline | DQN + MQTT corridor |
| :--- | :---: | :---: |
| Ambulance transit time, A0 to C1 | TBD s | TBD s |
| Total waiting time, mean +/- std over TBD random demand seeds | TBD | TBD |
| Broker-down scenario (fail-safe active), total waiting time | n/a | TBD |

---

## Quickstart

### Prerequisites

- Python 3.10 or newer
- An MQTT broker (Mosquitto) running on `localhost:1883`
  - macOS: `brew install mosquitto && brew services start mosquitto`
  - Ubuntu/Debian: `sudo apt install mosquitto && sudo systemctl start mosquitto`
  - Windows: install from https://mosquitto.org/download/ and start the service

### Install

```bash
git clone https://github.com/bvineethnayak007/smart-green-corridor.git
cd smart-green-corridor
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install eclipse-sumo traci sumolib numpy tensorflow paho-mqtt
```

### Run the live digital twin

```bash
python3 serve_3d.py
```

Then open http://localhost:8080/dashboard.html in your browser.

### Reproduce the benchmark

```bash
python3 baseline.py              # fixed-time baseline -> total waiting time
python3 train.py                 # trains one DQN per junction (dqn_A0.keras ... dqn_C2.keras)
python3 corridor_controller.py   # headless run: DQN + MQTT preemption + fail-safe
```

---

## Repository map

| File | Purpose |
| :--- | :--- |
| `corridor.net.xml`, `routes.rou.xml` | 3x3 signalized SUMO network and chronologically sorted rush-hour plus ambulance demand |
| `baseline.py` | Fixed-time baseline evaluation |
| `env.py` | Custom TraCI reinforcement-learning environment |
| `dqn_agent.py`, `train.py` | TensorFlow DQN agent with replay memory, and the multi-agent training loop |
| `corridor_controller.py` | Headless evaluation: trained DQNs, MQTT preemption, heartbeat fail-safe |
| `serve_3d.py`, `dashboard.html` | Threaded HTTP and telemetry server plus the isometric digital twin UI |

---

## Design decisions

- **Independent agents instead of one central agent.** A joint controller over 9 junctions has 2^9 = 512 actions and grows exponentially with city size. Independent agents keep each action space at 2 and scale linearly.
- **QoS 1 instead of QoS 2.** QoS 2 needs a four-step handshake, which adds latency when an ambulance is approaching. QoS 1 plus application-level de-duplication gives effectively-once behavior at lower cost.
- **Decoupled control and actuation.** Neither the DQN nor the preemption handler can set lamp states directly. They only request a target phase, and the actuation layer inserts the yellow clearance.
- **Same-origin HTTP polling instead of WebSockets.** No cross-origin blocks, no reconnection logic, and the client is stateless: refreshing the page shows the latest tick.

---

## Limitations and future work

- Results come from simulation only. SUMO assumes strict lane discipline, while real Indian traffic has two-wheelers and auto-rickshaws filtering between lanes. SUMO's sublane model and area-based occupancy features would be the next step.
- The reward is a queue-length sum, which can starve low-traffic side streets. A starvation cap or a squared-waiting-time reward would address this.
- Preemption uses a fixed 45-second open-loop window. A closed-loop version would renew the window from ETA updates until an exit detector confirms the ambulance has cleared.
- Only one ambulance is handled at a time. Conflicting emergency vehicles would need ETA and priority arbitration.
- The CV detector is simulated. Integrating a real detector (for example a quantized YOLO model on an edge device) is future work.

---

## License

Released under the MIT License.
