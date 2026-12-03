import json
import os
import sys
import time
import numpy as np
import paho.mqtt.client as mqtt
import sumo
import tensorflow as tf
import traci

os.environ["SUMO_HOME"] = sumo.SUMO_HOME
sys.path.append(os.path.join(sumo.SUMO_HOME, "tools"))

BROKER = "localhost"
PORT = 1883
CORRIDOR_JUNCTIONS = ["A1", "B1", "C1"]

class GreenCorridorSystem:
    def __init__(self):
        self.models = {}
        self.num_phases = {}
        self.preempted_junctions = {}      # junction -> expiry_step
        self.processed_messages = set()    # Idempotency tracking for QoS 1
        self.broker_alive = True
        self.last_heartbeat = time.time()

        # Setup MQTT client
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="corridor_edge_controller")
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.on_disconnect = self._on_disconnect

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            self.broker_alive = True
            client.subscribe("corridor/+/preempt", qos=1)
            client.subscribe("corridor/heartbeat", qos=0)

    def _on_disconnect(self, client, userdata, disconnect_flags, reason_code, properties):
        self.broker_alive = False
        print("[FAIL-SAFE] MQTT Broker disconnected! Falling back to safe fixed-time plan.")

    def _on_message(self, client, userdata, msg):
        self.last_heartbeat = time.time()
        payload = json.loads(msg.payload.decode())

        if msg.topic == "corridor/heartbeat":
            return

        # Idempotency check (QoS 1 can deliver duplicate messages)
        msg_key = (payload["ambulance_id"], payload["target_junction"])
        if msg_key in self.processed_messages:
            return
        self.processed_messages.add(msg_key)

        target = payload["target_junction"]
        expiry = payload["current_step"] + payload["hold_duration"]
        self.preempted_junctions[target] = expiry
        print(f"[MQTT PREEMPT] Junction {target} pre-clearing to GREEN for {payload['ambulance_id']} (ETA: {payload['eta']}s)")

    def start(self):
        try:
            self.client.connect(BROKER, PORT, keepalive=10)
            self.client.loop_start()
        except Exception as e:
            self.broker_alive = False
            print(f"[FAIL-SAFE] Could not connect to MQTT broker ({e}). Running safe fallback.")

        cmd = [
            "sumo",
            "-n", "corridor.net.xml",
            "-r", "routes.rou.xml",
            "--no-step-log", "true",
            "--waiting-time-memory", "1000"
        ]
        traci.start(cmd)
        self.tls_ids = list(traci.trafficlight.getIDList())

        for tls in self.tls_ids:
            logic = traci.trafficlight.getAllProgramLogics(tls)[0]
            self.num_phases[tls] = len(logic.phases)
            self.models[tls] = tf.keras.models.load_model(f"dqn_{tls}.keras")

    def _get_state(self, tls):
        lanes = list(dict.fromkeys(traci.trafficlight.getControlledLanes(tls)))
        queues = [traci.lane.getLastStepHaltingNumber(l) / 20.0 for l in lanes]
        phase = [traci.trafficlight.getPhase(tls) / max(1, self.num_phases[tls])]
        return np.array(queues + phase, dtype=np.float32)

    def run(self):
        self.start()
        total_waiting_time = 0.0
        amb_start, amb_end = None, None
        cv_triggered = False
        step = 0
        delta_time = 5
        yellow_time = 2

        while traci.simulation.getMinExpectedNumber() > 0:
            vehs = traci.vehicle.getIDList()

            # 1. Simulated CV Camera Detection on approach to A1 ("ambulance 0.97")
            if "ambulance_01" in vehs and not cv_triggered:
                if True:
                    cv_triggered = True
                    print(f"[CV CAMERA @ step {step}] Detected ambulance_01 (conf: 0.97) -> Triggering MQTT Green Corridor!")
                    for idx, junc in enumerate(CORRIDOR_JUNCTIONS):
                        alert = {
                            "ambulance_id": "ambulance_01",
                            "target_junction": junc,
                            "eta": idx * 12,
                            "current_step": step,
                            "hold_duration": 45
                        }
                        if self.broker_alive:
                            self.client.publish(f"corridor/{junc}/preempt", json.dumps(alert), qos=1)

            # Publish periodic heartbeat
            if self.broker_alive and step % 10 == 0:
                self.client.publish("corridor/heartbeat", json.dumps({"ts": time.time()}), qos=0)

            # 2. Decide target green phase per junction (Preemption > RL Agent > Fail-Safe)
            switching = {}
            for tls in self.tls_ids:
                n_phases = self.num_phases[tls]
                current_phase = traci.trafficlight.getPhase(tls)

                # Highest Priority: Active Ambulance Preemption
                if tls in self.preempted_junctions and step <= self.preempted_junctions[tls]:
                    target_green = 0  # East-West Corridor Green
                # Fail-safe fallback if MQTT broker dropped
                elif not self.broker_alive:
                    target_green = 0 if (step // 30) % 2 == 0 or n_phases < 4 else 2
                # Normal operation: Learned DQN Policy (Greedy, epsilon = 0)
                else:
                    state = self._get_state(tls)
                    q_vals = self.models[tls].predict(np.expand_dims(state, axis=0), verbose=0)[0]
                    action = int(np.argmax(q_vals))
                    target_green = 0 if (action == 0 or n_phases < 4) else 2

                # Safety Rule: Never skip yellow clearance when changing phases
                if current_phase != target_green:
                    switching[tls] = target_green
                    traci.trafficlight.setPhase(tls, (current_phase + 1) % n_phases)

            # Step through yellow clearance (1 second at a time to log exact waiting & ambulance times)
            for _ in range(yellow_time):
                if traci.simulation.getMinExpectedNumber() > 0:
                    traci.simulationStep()
                    amb_start, amb_end, total_waiting_time = self._log_step(step, amb_start, amb_end, total_waiting_time)
                    step += 1

            # Set target green phase
            for tls, target_green in switching.items():
                traci.trafficlight.setPhase(tls, target_green)

            # Hold green phase for remaining delta_time
            for _ in range(delta_time - yellow_time):
                if traci.simulation.getMinExpectedNumber() > 0:
                    traci.simulationStep()
                    amb_start, amb_end, total_waiting_time = self._log_step(step, amb_start, amb_end, total_waiting_time)
                    step += 1

        traci.close()
        self.client.loop_stop()
        self.client.disconnect()

        amb_time = (amb_end - amb_start) if (amb_start is not None and amb_end is not None) else 0
        print("\n=== DQN + MQTT GREEN CORRIDOR RESULTS ===")
        print(f"Total Vehicle Waiting Seconds: {total_waiting_time:.1f}")
        print(f"Ambulance Travel Time (MQTT Green Corridor): {amb_time} seconds")

    def _log_step(self, step, amb_start, amb_end, total_waiting_time):
        vehs = traci.vehicle.getIDList()
        if "ambulance_01" in vehs:
            if amb_start is None:
                amb_start = step
            amb_end = step
        for vid in vehs:
            if traci.vehicle.getSpeed(vid) < 0.1:
                total_waiting_time += 1.0
        return amb_start, amb_end, total_waiting_time

if __name__ == "__main__":
    GreenCorridorSystem().run()
