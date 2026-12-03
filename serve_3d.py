import http.server, json, os, socketserver, sys, threading, time
import numpy as np, paho.mqtt.client as mqtt, sumo, tensorflow as tf, traci

os.environ["SUMO_HOME"] = sumo.SUMO_HOME
sys.path.append(os.path.join(sumo.SUMO_HOME, "tools"))

CORRIDOR = ["A1", "B1", "C1"]
STATE = {"step": 0, "broker_alive": False, "ambulance_road": None, "junctions": {}, "vehicles": [], "events": ["Initializing SUMO..."]}

class Handler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/state":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(json.dumps(STATE).encode())
        else:
            super().do_GET()
    def log_message(self, *args): pass

def run_http():
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", 8080), Handler) as httpd:
        print("SERVER READY -> Open http://localhost:8080/dashboard.html", flush=True)
        httpd.serve_forever()

def sim_loop():
    global STATE
    models, phases, preempted, seen, events = {}, {}, {}, set(), []
    broker_alive = False
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="twin_bridge")
    def on_conn(cl, u, f, rc, p):
        nonlocal broker_alive
        if rc == 0:
            broker_alive = True
            cl.subscribe("corridor/+/preempt", qos=1)
    def on_msg(cl, u, msg):
        p = json.loads(msg.payload.decode())
        k = (p["ambulance_id"], p["target_junction"])
        if k not in seen:
            seen.add(k)
            preempted[p["target_junction"]] = p["current_step"] + p["hold_duration"]
            events.append(f"🚑 MQTT Preempt: {p['target_junction']} -> GREEN (ETA {p['eta']}s)")
    c.on_connect, c.on_message = on_conn, on_msg
    try:
        c.connect("127.0.0.1", 1883, keepalive=10)
        c.loop_start()
    except Exception: pass

    traci.start(["sumo", "-n", "corridor.net.xml", "-r", "routes.rou.xml", "--no-step-log", "true"])
    tls_ids = list(traci.trafficlight.getIDList())
    for t in tls_ids:
        phases[t] = len(traci.trafficlight.getAllProgramLogics(t)[0].phases)
        models[t] = tf.keras.models.load_model(f"dqn_{t}.keras")

    step, triggered = 0, False
    while traci.simulation.getMinExpectedNumber() > 0:
        vehs = traci.vehicle.getIDList()
        amb = traci.vehicle.getRoadID("ambulance_01") if "ambulance_01" in vehs else None
        if amb and not triggered:
            triggered = True
            events.append(f"📷 CV Camera @ {step}s: Ambulance detected (0.97)")
            for i, j in enumerate(CORRIDOR):
                if broker_alive:
                    c.publish(f"corridor/{j}/preempt", json.dumps({"ambulance_id": "ambulance_01", "target_junction": j, "eta": i*12, "current_step": step, "hold_duration": 45}), qos=1)
        juncs = {}
        for t in tls_ids:
            np_cnt = phases[t]
            if t in preempted and step <= preempted[t]:
                tg, mode = 0, "PREEMPT (GREEN WAVE)"
            elif not broker_alive:
                tg, mode = (0 if (step // 30) % 2 == 0 or np_cnt < 4 else 2), "FAIL-SAFE FIXED"
            else:
                lanes = list(dict.fromkeys(traci.trafficlight.getControlledLanes(t)))
                st = np.array([traci.lane.getLastStepHaltingNumber(l)/20.0 for l in lanes] + [traci.trafficlight.getPhase(t)/max(1, np_cnt)], dtype=np.float32)
                act = int(np.argmax(models[t].predict(np.expand_dims(st, 0), verbose=0)[0]))
                tg, mode = (0 if (act == 0 or np_cnt < 4) else 2), "DQN RL AGENT"
            traci.trafficlight.setPhase(t, tg)
            lanes = list(dict.fromkeys(traci.trafficlight.getControlledLanes(t)))
            jx, jy = traci.junction.getPosition(t)
            juncs[t] = {"x": round(jx, 1), "y": round(jy, 1), "phase": "EW-GREEN" if tg == 0 else "NS-GREEN", "mode": mode, "halted": sum(traci.lane.getLastStepHaltingNumber(l) for l in lanes), "is_corridor": t in CORRIDOR}
        traci.simulationStep()
        vlist = [{"id": v, "x": round(traci.vehicle.getPosition(v)[0], 1), "y": round(traci.vehicle.getPosition(v)[1], 1), "angle": round(traci.vehicle.getAngle(v), 1), "is_amb": v == "ambulance_01"} for v in traci.vehicle.getIDList()]
        STATE = {"step": step, "broker_alive": broker_alive, "ambulance_road": amb, "junctions": juncs, "vehicles": vlist, "events": events[-6:]}
        step += 1
        time.sleep(0.08)
    traci.close()
    c.loop_stop()

if __name__ == "__main__":
    threading.Thread(target=run_http, daemon=True).start()
    while True: sim_loop()
