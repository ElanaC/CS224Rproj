import argparse



from env.factory import make_reach_over_env
from env.utils import get_reach_over_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--render",
        action="store_true",
        help="Show live sim window (uses OpenCV; works with `python test.py` on macOS)",
    )
    parser.add_argument("--reward-mode", choices=["none", "sac"], default="sac")
    args = parser.parse_args()

    print("Initializing reach-over environment pipeline...")
    env = make_reach_over_env(
        render=args.render,
        obs_mode="vision_lang",
        reward_mode=args.reward_mode,
        seed=0,
        randomize_colors=False,
        target_color="red",
        distractor_color="blue",
    )

    raw_env = get_reach_over_env(env)

    print("Running a single test episode...")
    obs = env.reset()
    print(f"Observation shape: {obs.shape}")
    print(f"Instruction: {raw_env.instruction}")

    for step in range(50):
        action = env.action_space.sample()
        obs, reward, done, info = env.step(action)
        if args.render:
            raw_env.render()
        if reward != 0.0:
            print(f"Step {step}: reward={reward}")
        if done:
            print("Episode completed.", info)
            break

    env.close()
    print("Pipeline sanity check passed.")


if __name__ == "__main__":
    main()
