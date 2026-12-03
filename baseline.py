import os
import sys
import sumo
import traci

os.environ["SUMO_HOME"] = sumo.SUMO_HOME
sys.path.append(os.path.join(sumo.SUMO_HOME, "tools"))

sumo_cmd = [
    "sumo",
    "-n", "corridor.net.xml",
    "-r", "routes.rou.xml",
    "--no-step-log", "true",
    "--waiting-time-memory", "1000"
]

def run_baseline():
    traci.start(sumo_cmd)
    total_waiting_time = 0.0
    amb_start, amb_end = None, None
    step = 0

    while traci.simulation.getMinExpectedNumber() > 0:
        traci.simulationStep()
        vehs = traci.vehicle.getIDList()
        if "ambulance_01" in vehs:
            if amb_start is None:
                amb_start = step
            amb_end = step
        for vid in vehs:
            if traci.vehicle.getSpeed(vid) < 0.1:
                total_waiting_time += 1.0
        step += 1

    traci.close()
    amb_time = (amb_end - amb_start) if (amb_start and amb_end) else 0
    print(f"--- FIXED-TIME BASELINE ---")
    print(f"Total Vehicle Waiting Seconds: {total_waiting_time:.1f}")
    print(f"Ambulance Travel Time (No Corridor): {amb_time} seconds")

if __name__ == "__main__":
    run_baseline()
