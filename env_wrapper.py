import clip
import gym
from gym import spaces
import numpy as np
import torch

class LanguageGroundingWrapper(gym.Wrapper):
    def __init__(self, env, clip_model, clip_preprocess, text_instruction):
        super().__init__(env)
        self.env = env
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = clip_model
        self.preprocess = clip_preprocess
        
        # Pre-compute the frozen text embedding (z_lang) to save compute
        with torch.no_grad():
            text_tokens = clip.tokenize([text_instruction]).to(self.device)
            self.z_lang = self.model.encode_text(text_tokens).cpu().numpy().flatten()
            # Normalize the embedding
            self.z_lang /= np.linalg.norm(self.z_lang)

        # Define 1024-dim state space (512 vision + 512 language)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(1024,), dtype=np.float32
        )
        low, high = self.env.action_spec
        self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)

    def _process_observation(self, robosuite_obs):
        # Extract the front-facing or wrist camera frame
        # Robosuite returns frames upside down by default; flip it vertically
        rgb_frame = np.flipud(robosuite_obs["agentview_image"])
        
        # Prepare for CLIP
        from PIL import Image
        pil_img = Image.fromarray(rgb_frame)
        img_tensor = self.preprocess(pil_img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            z_vis = self.model.encode_image(img_tensor).cpu().numpy().flatten()
            z_vis /= np.linalg.norm(z_vis)
            
        # Concatenate into your 1024-dimensional master state vector
        return np.concatenate([z_vis, self.z_lang])

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        processed_obs = self._process_observation(obs)
        
        # --- William's Custom Reward & Penalty Logic ---
        # Robosuite tracks object contacts natively
        distractor_touched = self.env.check_contact(self.env.robots[0].gripper, self.env.objects[0])
        target_picked = self.env._check_success() # Built-in to PickPlace base class
        
        custom_reward = 0.0
        if target_picked:
            custom_reward += 1.0
            done = True
        if distractor_touched:
            custom_reward -= 1.0
            done = True # Terminate early on language neglect failure
            
        return processed_obs, custom_reward, done, info

    def reset(self):
        obs = self.env.reset()
        return self._process_observation(obs)