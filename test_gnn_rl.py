import json
import asyncio
import websockets
from gnn_rl_agent import GNN_DQNAgent
from sumo_env import SumoEnvironment

# WebSocket config
WS_HOST = "localhost"
WS_PORT = 8888   # make sure Hoppscotch uses the same


async def agent_loop(websocket):
    """
    Handles a WebSocket client connection and streams actions step-by-step.
    Runs SUMO episodes in an infinite loop until client disconnects.
    Also streams JSON messages to Hoppscotch continuously.
    """
    sumo_cfg = "data/net.sumocfg"

    # must match training config
    agent = GNN_DQNAgent(num_node_features=3, hidden_dim=64, num_actions=3)
    agent.load("data/gnn_dqn.pth")

    episode_num = 0

    while True:  # keep running episodes until client disconnects
        env = SumoEnvironment(
            sumo_cfg=sumo_cfg,
            sumo_binary="sumo-gui",   # requires SUMO installed + added to PATH
            num_node_features=3,
            num_actions=3
        )

        state = env.reset()
        total_reward = 0.0
        done = False
        episode_data = []

        while not done:
            state_x, edge_index = state

            # Agent picks actions (deterministic during test)
            actions = agent.act(state_x, edge_index, epsilon=0.0)

            # JSON message to send + save
            message = {
                "actions": actions.tolist(),
                "step": env.step_count,
                "status": "running"
            }

            # Send over WebSocket
            try:
                await websocket.send(json.dumps(message))
                print(f"📤 Sent: {message}")
            except websockets.ConnectionClosed:
                print("❌ Client disconnected")
                env.close()
                return

            # Save locally in memory
            episode_data.append(message)

            # Step SUMO
            next_state, reward, done = env.step(actions)
            state = next_state
            total_reward += reward

            # small delay for smooth streaming
            await asyncio.sleep(0.5)

        # ✅ Save episode JSON to file
        episode_num += 1
        filename = f"episode_{episode_num}.json"
        with open(filename, "w") as f:
            json.dump(episode_data, f, indent=4)
        print(f"💾 Saved episode data to {filename}")

        print(f"✅ Episode finished | Total Reward: {total_reward:.2f}")
        env.close()


async def main():
    async with websockets.serve(agent_loop, WS_HOST, WS_PORT):
        print(f"🚦 WebSocket server started at ws://{WS_HOST}:{WS_PORT}")
        await asyncio.Future()  # run forever


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("🛑 Server stopped by user")
