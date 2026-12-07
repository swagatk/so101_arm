import time
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

FOLLOWER_PORT = "COM6"
LEADER_PORT = "COM7"
FOLLOWER_ID = "my_so101_follower"
LEADER_ID = "my_so101_leader"


def safe_read(bus, register: str):
    try:
        return bus.sync_read(register, normalize=False)
    except Exception as e:
        return f"err ({e})"


def main():
    leader = SO101Leader(SO101LeaderConfig(port=LEADER_PORT, id=LEADER_ID, use_degrees=True))
    follower = SO101Follower(SO101FollowerConfig(port=FOLLOWER_PORT, id=FOLLOWER_ID, use_degrees=True))

    leader.connect()
    follower.connect()

    try:
        status_lines = ["=== FOLLOWER SERVO STATUS ==="]
        for reg in [
            "Present_Voltage",
            "Torque_Enable",
            "Operating_Mode",
            "Torque_Limit",
            "Min_Position_Limit",
            "Max_Position_Limit",
        ]:
            val = safe_read(follower.bus, reg)
            if reg == "Present_Voltage" and isinstance(val, dict):
                val = {k: f"{v / 10:.1f}V" for k, v in val.items()}
            status_lines.append(f"{reg:20s}: {val}")
        status_block = "\n".join(status_lines)

        while True:
            action = leader.get_action()
            sent = follower.send_action(action)
            obs = follower.get_observation()
            raw_goal = safe_read(follower.bus, "Goal_Position")
            raw_pres = safe_read(follower.bus, "Present_Position")

            print("\033[2J\033[H", end="")
            print(status_block)
            print("\nMove the leader arm slowly. Press Ctrl+C to stop.\n")
            print(f"{'Joint':<15} | {'Leader':>8} | {'Sent':>8} | {'Follower':>8} | {'RawGoal':>8} | {'RawPos':>8}")
            print("-" * 70)
            for key, leader_val in action.items():
                joint = key.removesuffix(".pos")
                s_val = sent.get(key, float("nan"))
                f_val = obs.get(key, float("nan"))
                rg = raw_goal.get(joint, "-") if isinstance(raw_goal, dict) else "-"
                rp = raw_pres.get(joint, "-") if isinstance(raw_pres, dict) else "-"
                print(f"{joint:<15} | {leader_val:8.2f} | {s_val:8.2f} | {f_val:8.2f} | {str(rg):>8} | {str(rp):>8}")
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        follower.disconnect()
        leader.disconnect()


if __name__ == "__main__":
    main()