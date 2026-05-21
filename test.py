import argparse

import clip
import torch
from reach_over_env import ReachOverEnv
from env_wrapper import LanguageGroundingWrapper


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--render",
        action="store_true",
        help="Show live sim window (uses OpenCV; works with `python test.py` on macOS)",
    )
    args = parser.parse_args()
    print("Loading CLIP...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    
    print("Initializing Custom Robosuite Environment...")
    raw_env = ReachOverEnv(
        robots="Panda",
        has_renderer=args.render,
        has_offscreen_renderer=True,  # Required for CLIP camera images
        use_camera_obs=True,
        camera_names="agentview",
        control_freq=20,
        # Avoid mjviewer on macOS (requires mjpython + main-thread GLFW window).
        renderer="mujoco" if args.render else "mjviewer",
        render_camera="agentview",
    )
    
    # Wrap it up
    instruction = "pick up the red block"
    env = LanguageGroundingWrapper(raw_env, model, preprocess, instruction)
    
    print("Running a single test episode...")
    obs = env.reset()
    print(f"Success! Initialized observation vector with shape: {obs.shape}")
    
    for step in range(50):
        # Take a random exploratory action
        random_action = env.action_space.sample()
        obs, reward, done, info = env.step(random_action)

        if args.render:
            raw_env.render()

        if reward != 0.0:
            print(f"Step {step}: Reward triggered! Value: {reward}")
            
        if done:
            print("Episode completed.")
            break
            
    env.close()
    print("Pipeline sanity check completely passed.")

if __name__ == "__main__":
    main()