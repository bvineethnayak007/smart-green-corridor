import os
import sys
import numpy as np
import sumo
import traci

os.environ["SUMO_HOME"] = sumo.SUMO_HOME
sys.path.append(os.path.join(sumo.SUMO_HOME, "tools"))

class TrafficEnv:
    def __init__(self, net_file="corridor.net.xml", route_file="routes.rou.xml", gui=False):
        self.net_file = net_file
        self.route_file = route_file
        self.binary = "sumo-gui" if gui else "sumo"
        self.tls_ids = []
        self.num_phases = {}
        self.delta_time = 5   # Agent decides every 5 seconds
        self.yellow_time = 2  # Mandatory 2-second yellow safety clearance

    def start(self):
        cmd = [
            self.binary,
            "-n", self.net_file,
            "-r", self.route_file,
            "--no-step-log", "true",
            "--waiting-time-memory", "1000"
        ]
        traci.start(cmd)
        self.tls_ids = list(traci.trafficlight.getIDList())
        for tls in self.tls_ids:
            logic = traci.trafficlight.getAllProgramLogics(tls)[0]
            self.num_phases[tls] = len(logic.phases)
        return self._get_states()

    def _get_states(self):
        states = {}
        for tls in self.tls_ids:
            lanes = list(dict.fromkeys(traci.trafficlight.getControlledLanes(tls)))
            queues = [traci.lane.getLastStepHaltingNumber(l) / 20.0 for l in lanes]
            phase = [traci.trafficlight.getPhase(tls) / max(1, self.num_phases[tls])]
            states[tls] = np.array(queues + phase, dtype=np.float32)
        return states

    def _get_waiting_time(self):
        wait = 0.0
        for tls in self.tls_ids:
            lanes = list(dict.fromkeys(traci.trafficlight.getControlledLanes(tls)))
            for l in lanes:
                wait += traci.lane.getWaitingTime(l)
        return wait

    def step(self, actions):
        prev_wait = self._get_waiting_time()

        # 1. Determine target green phase safely based on junction's phase count
        switching = {}
        for tls, action in actions.items():
            n_phases = self.num_phases[tls]
            current_phase = traci.trafficlight.getPhase(tls)
            target_green = 0 if (action == 0 or n_phases < 4) else 2
            if current_phase != target_green:
                switching[tls] = target_green
                yellow_phase = (current_phase + 1) % n_phases
                traci.trafficlight.setPhase(tls, yellow_phase)

        # 2. Step through mandatory yellow clearance (Safety Rule)
        for _ in range(self.yellow_time):
            if traci.simulation.getMinExpectedNumber() > 0:
                traci.simulationStep()

        # 3. Switch to target green phase and hold for remaining delta_time
        for tls, target_green in switching.items():
            traci.trafficlight.setPhase(tls, target_green)

        for _ in range(self.delta_time - self.yellow_time):
            if traci.simulation.getMinExpectedNumber() > 0:
                traci.simulationStep()

        curr_wait = self._get_waiting_time()
        reward = (prev_wait - curr_wait) / 100.0
        done = traci.simulation.getMinExpectedNumber() == 0
        return self._get_states(), reward, done

    def close(self):
        traci.close()
