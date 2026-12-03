import asyncio
import json
import os
import sys
import numpy as np
import paho.mqtt.client as mqtt
import sumo
import tensorflow as tf
import traci
import websockets

os.environ["SUMO_HOME"] = sumo.SUMO_HOME
sys.path.append(os.path.join(sumo.SUMO_HOME, "tools"))

CORRIDOR_JUNCTIONS = ["A1", "B1", "C1"]
connected_clients = set()

class LiveCorridorServer:
    def __init__(self):
        self.models = {}
        self.num_phases = {}
        self.preempted_junctions = {}
        self.processed_messages = set()
        self.broker_alive = True
        self.events = []

        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="corridor_ws_bridge")
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.on_disconnect = self._on_disconnect

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            self.broker_alive = True
            client.subscribe("corridor/+/preempt", qos=1)

    def _on_disconnect(self, client, userdata, disconnect_flags, reason_code, properties):
        self.broker_alive = False
        self.events.append("⚠️ MQTT Broker lost — Fail-safe active")

    def _on_message(self, client, userdata, msg):
        payload = json.loads(msg.payload.decode())
        msg_key = (payload["ambulance_id"], payload["target_junction"])
        if msg_key in self.processed_messages:
            return
        self.processed_messages.add(msg_key)
        target = payload["target_junction"]
        self.preempted_junctions[target] = payload["current_step"] + payload["hold_duration"]
        self.events.append(f"🚑 MQTT Preempt: {target} → GREEN (ETA {payload['eta']}s)")

    def init_sim(self):
        try:
            self.client.connect("localhost", 1883, keepalive=10)
            self.client.loop_start()
        except Exception:
            self.broker_alive = False

        cmd = ["sumo", "-n", "corridor.net.xml", "-r", "routes.rou.xml", "--no-step-log", "true"]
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

    async def broadcast(self, payload):
        if connected_clients:
            msg = json.dumps(payload)
            await asyncio.gather(*(ws.send(msg) for ws in connected_clients), return_exceptions=True)

    async def sim_loop(self):
        self.init_sim()
        step = 0
        cv_triggered = False

        while traci.simulation.getMinExpectedNumber() > 0:
            vehs = traci.vehicle.getIDList()
            amb_road = traci.vehicle.getRoadID("ambulance_01") if "ambulance_01" in vehs else None

            if amb_road and not cv_triggered:
                cv_triggered = True
                self.events.append(f"📷 CV Camera @ step {step}: Ambulance detected (0.97)")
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

            all_junctions = {}
            for tls in self.tls_ids:
                n_phases = self.num_phases[tls]
                is_preempted = tls in self.preempted_junctions and step <= self.preempted_junctions[tls]

                if is_preempted:
                    target_green = 0
                    mode = "PREEMPT (GREEN WAVE)"
                elif not self.broker_alive:
                    target_green = 0 if (step // 30) % 2 == 0 or n_phases < 4 else 2
                    mode = "FAIL-SAFE FIXED"
                else:
                    state = self._get_state(tls)
                    q_vals = self.models[tls].predict(np.expand_dims(state, axis=0), verbose=0)[0]
                    action = int(np.argmax(q_vals))
                    target_green = 0 if (action == 0 or n_phases < 4) else 2
                    mode = "DQN RL AGENT"

                traci.trafficlight.setPhase(tls, target_green)
                lanes = list(dict.fromkeys(traci.trafficlight.getControlledLanes(tls)))
                halted = sum(traci.lane.getLastStepHaltingNumber(l) for l in lanes)
                jx, jy = traci.junction.getPosition(tls)

                all_junctions[tls] = {
                    "x": round(jx, 1),
                    "y": round(jy, 1),
                    "phase": "EW-GREEN" if target_green == 0 else "NS-GREEN",
                    "mode": mode,
                    "halted": halted,
                    "is_corridor": tls in CORRIDOR_JUNCTIONS
                }

            traci.simulationStep()

            # Collect live vehicle positions for the 2D road map canvas
            vehicles = []
            for vid in traci.vehicle.getIDList():
                vx, vy = traci.vehicle.getPosition(vid)
                vehicles.append({
                    "id": vid,
                    "x": round(vx, 1),
                    "y": round(vy, 1),
                    "angle": round(traci.vehicle.getAngle(vid), 1),
                    "is_amb": vid == "ambulance_01"
                })

            await self.broadcast({
                "step": step,
                "broker_alive": self.broker_alive,
                "ambulance_road": amb_road,
                "junctions": all_junctions,
                "vehicles": vehicles,
                "events": self.events[-6:]
            })
            step += 1
            await asyncio.sleep(0.08)

        traci.close()

async def ws_handler(websocket):
    connected_clients.add(websocket)
    try:
        await websocket.wait_closed()
    finally:
        connected_clients.remove(websocket)

async def main():
    server = LiveCorridorServer()
    async with websockets.serve(ws_handler, "0.0.0.0", 8765):
        print("Live WebSocket Telemetry Server running on ws://localhost:8765")
        while True:
            server = LiveCorridorServer()
            await server.sim_loop()

if __name__ == "__main__":
    asyncio.run(main())
