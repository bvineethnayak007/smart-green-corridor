import traci
from env import TrafficEnv
from dqn_agent import DQNAgent

def train(episodes=3):
    env = TrafficEnv()
    states = env.start()
    agents = {tls: DQNAgent(state_size=len(s)) for tls, s in states.items()}
    env.close()

    for ep in range(1, episodes + 1):
        states = env.start()
        total_wait = 0.0
        step_count = 0
        done = False

        while not done:
            actions = {tls: agents[tls].act(states[tls]) for tls in env.tls_ids}
            next_states, reward, done = env.step(actions)

            for tls in env.tls_ids:
                agents[tls].remember(states[tls], actions[tls], reward, next_states[tls], done)
                if step_count % 4 == 0:
                    agents[tls].replay(batch_size=32)

            for vid in traci.vehicle.getIDList():
                if traci.vehicle.getSpeed(vid) < 0.1:
                    total_wait += env.delta_time

            states = next_states
            step_count += 1

        env.close()
        print(f"Episode {ep}/{episodes} | Waiting Seconds: {total_wait:.1f} | Epsilon: {list(agents.values())[0].epsilon:.2f}")

    for tls, agent in agents.items():
        agent.save(f"dqn_{tls}.keras")
    print("Training complete! All 9 junction models saved.")

if __name__ == "__main__":
    train(episodes=3)
