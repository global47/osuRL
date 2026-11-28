import gymnasium as gym
from gymnasium import spaces
import numpy as np


class NormalizeObservation(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)

        base_env = env.unwrapped

        self.scale = np.array(
            [base_env.width, base_env.height, np.hypot(base_env.width, base_env.height), 1000.0, 1.0],
            dtype=np.float32,
        )

        if base_env.object_mode == "mixed":
            self.scale = np.concatenate((self.scale, np.array(
                [1, 1, 1, 1000, 1, 1, 1, 1, 1, 1, 640, 512, 384, 1], dtype=np.float32)))

        self.observation_space = spaces.Box(
            low=env.observation_space.low / self.scale,
            high=env.observation_space.high / self.scale,
            dtype=np.float32,
        )

    def observation(self, observation):
        return np.asarray(observation, dtype=np.float32) / self.scale


class TimingOnlyAction(gym.ActionWrapper):

    def __init__(self, env):
        super().__init__(env)

        self.action_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32,
        )

    def action(self, action):
        click = float(action[0])
        return np.array([0.0, 0.0, click], dtype=np.float32)

class NearbyStart(gym.Wrapper):
    def __init__(self, env, distance=45.0):
        super().__init__(env)
        self.distance = distance

    def reset(self, *, seed=None, options=None):
        reset_options = {"start_distance": self.distance}

        if options is not None:
            reset_options.update(options)

        return self.env.reset(seed=seed, options=reset_options)


class SliderPracticeReward(gym.Wrapper):
    # Award one training point for the first valid press and up to two for tracking.

    def step(self, action):
        base = self.env.unwrapped
        obj = base.current_object
        had_head = base.head_hit
        previous_ms = base.tracked_ms
        obs, reward, done, truncated, info = self.env.step(action)
        if obj.kind == "slider":
            # On the tail step the base environment has already advanced.
            if info["judgements"]:
                event = info["judgements"][0]
                has_head, tracked_ms = event["head_hit"], event["tracked_ms"]
            else:
                has_head, tracked_ms = base.head_hit, base.tracked_ms
            reward += float(has_head and not had_head)
            reward += 2 * (tracked_ms - previous_ms) / obj.duration
        return obs, reward, done, truncated, info
