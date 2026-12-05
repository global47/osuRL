from dataclasses import dataclass, replace
from operator import attrgetter

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame

from beatmapParser import HitObject, load_hit_circles, load_hit_objects, load_difficulty, BeatmapDifficulty
from sliderPath import SliderPath


@dataclass
class ObjectState:
    head_hit: bool = False
    tracked_ms: float = 0.0
    held_ms: float = 0.0
    on_path_ms: float = 0.0
    held_on_path_ms: float = 0.0
    head_window_presses: int = 0
    rotation: float = 0.0

    def slider_diagnostics(self, obj):
        return dict(start_ms=obj.time, duration_ms=obj.duration, head_hit=self.head_hit,
                    head_window_presses=self.head_window_presses, held_ms=self.held_ms,
                    on_path_ms=self.on_path_ms, held_on_path_ms=self.held_on_path_ms,
                    tracked_ms=self.tracked_ms)


class osuAimEnv(gym.Env):
    # osu!-style simulation. Default circles-v1 preserves the existing interface.

    metadata = {"render_modes": ["human"], "render_fps": 60}

    # Existing policies read these measurements for the object in their observation.
    head_hit = property(attrgetter("current_state.head_hit"))
    tracked_ms = property(attrgetter("current_state.tracked_ms"))
    held_ms = property(attrgetter("current_state.held_ms"))
    on_path_ms = property(attrgetter("current_state.on_path_ms"))
    held_on_path_ms = property(attrgetter("current_state.held_on_path_ms"))
    head_window_presses = property(attrgetter("current_state.head_window_presses"))
    rotation = property(attrgetter("current_state.rotation"))

    def __init__(self, render_mode=None, beatmap_path=None, num_targets=10, start_on_target=False, bad_click_penalty=1.0, sim_hz=60, object_mode="circles", slider_practice=False, practice_profile="straight"):
        super().__init__()

        if render_mode not in (None, "human"):
            raise ValueError(f"Unsupported render mode: {render_mode!r}")

        if object_mode not in ("circles", "mixed"):
            raise ValueError("object_mode must be circles or mixed")
        self.object_mode = object_mode
        if slider_practice and (beatmap_path is not None or object_mode != "mixed"):
            raise ValueError("Slider practice requires synthetic mixed mode")
        self.slider_practice = slider_practice
        if practice_profile not in ("straight", "paths") or (practice_profile == "paths" and not slider_practice):
            raise ValueError("The paths profile requires slider practice")
        self.practice_profile = practice_profile
        self.interface_version = "mixed-v3" if object_mode == "mixed" else "circles-v1"
        self.beatmap_path = beatmap_path

        self.start_on_target = start_on_target

        self.width = 512
        self.height = 384

        self.cursor_speed = 1200
        self.cursor = np.zeros(2, dtype=np.float32)

        if beatmap_path is not None:
            self.difficulty = load_difficulty(beatmap_path)
        else:
            self.difficulty = BeatmapDifficulty(hp=3.0, cs=4.2, od=6.0, ar=8.0)

        if any(not np.isfinite(value) or not 0 <= value <= 10 for value in
               (self.difficulty.hp, self.difficulty.cs, self.difficulty.od, self.difficulty.ar)):
            raise ValueError("Difficulty values must be finite and between 0 and 10")
        self.hit_radius = (54.4 - 4.48 * self.difficulty.cs) * 1.00041


        od = self.difficulty.od

        self.hit_window_300 = 80.0 - 6.0 * od
        self.hit_window_100 = 140.0 - 8.0 * od
        self.hit_window_50 = 200.0 - 10.0 * od

        self.hit_objects = []

        self.curr_step = 0

        if not isinstance(num_targets, (int, np.integer)) or num_targets < 1:
            raise ValueError("num_targets must be atleast 1.")

        self.synth_num_targets = num_targets
        self.num_targets = num_targets
        self.current_target_i = 0
        self.current_state = ObjectState()
        self._active = {}
        self._next_index = 0
        self.target_interval = 800.0

        self.max_jump_distance = 300.0
        self.jump_difficulty = 0.5

        self.render_mode = render_mode
        self.window = None
        self.clock = None

        self.current_time = 0.0

        if not np.isfinite(sim_hz) or sim_hz <= 0:
            raise ValueError("sim_hz must be finite and positive.")
        
        self.sim_hz = float(sim_hz)
        self.dt = 1000.0 / self.sim_hz
        self.fps = self.metadata["render_fps"]

        self.hits = 0
        self.misses = 0
        self.bad_clicks = 0
        self.button_held = False

        if not np.isfinite(bad_click_penalty) or bad_click_penalty < 0:
            raise ValueError("bad_click_penalty must be finite and nonnegative.")
        
        self.bad_click_penalty = float(bad_click_penalty)

        self.observation_space = spaces.Box(
            low=np.array([-512, -384, 0, -np.inf, 0], dtype=np.float32),
            high=np.array([512, 384, 640, np.inf, 1], dtype=np.float32),
            dtype=np.float32,
        )

        if self.object_mode == "mixed":
            # Heads stay in-field; slider paths may leave it by at most the hit
            # radius (maximum <55 pixels across supported CS values).
            self.observation_space = spaces.Box(
                low=np.array([-567, -439, 0, -np.inf, 0], dtype=np.float32),
                high=np.array([567, 439, np.hypot(567, 439), np.inf, 1], dtype=np.float32),
                dtype=np.float32)
            # type one-hot, duration, progress, head, coverage, signed turns,
            # cursor angle sin/cos, radius, endpoint dx/dy, span count.
            extra_low = [0, 0, 0, 0, 0, 0, 0, -np.inf, -1, -1, 0, -567, -439, 1]
            extra_high = [1, 1, 1, np.inf, 1, 1, 1, np.inf, 1, 1, 640, 567, 439, np.inf]
            # Terminal observations are all zeros, including span count.
            extra_low[-1] = 0
            self.observation_space = spaces.Box(
                np.concatenate((self.observation_space.low, extra_low)).astype(np.float32),
                np.concatenate((self.observation_space.high, extra_high)).astype(np.float32),
                dtype=np.float32)

        self.action_space = spaces.Box(
            low=np.array([-1, -1, 0], dtype=np.float32),
            high=np.array([1, 1, 1], dtype=np.float32),
            dtype=np.float32,
        )

    @property
    def current_object(self):
        if self.current_target_i >= len(self.hit_objects):
            return None
        return self.hit_objects[self.current_target_i]

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.current_target_i = 0
        self.curr_step = 0
        self.current_time = 0.0

        self.button_held = False
        self.hits = 0
        self.misses = 0
        self.bad_clicks = 0
        self.judgement_counts = {300: 0, 100: 0, 50: 0, 0: 0}
        self.object_metrics = {kind: {"hits": 0, "misses": 0} for kind in ("circle", "slider", "spinner")}
        self.current_state = ObjectState()
        self._active = {0: self.current_state}
        self._next_index = 1

        self.cursor = np.array(
            [
                self.np_random.uniform(0, self.width),
                self.np_random.uniform(0, self.height),
            ],
            dtype=np.float32,
        )
        if self.beatmap_path is not None:
            loader = load_hit_objects if self.object_mode == "mixed" else load_hit_circles
            source_objects = loader(self.beatmap_path)
            self.hit_objects = self._normalize_times(source_objects)
        elif self.slider_practice:
            self.hit_objects = self._tracking_sequence() if self.practice_profile == "paths" else [self._practice_object()]
        else:
            self.hit_objects = self._generate_mixed_targets() if self.object_mode == "mixed" else self._generate_targets()
        if len(self.hit_objects) == 0:
            raise ValueError("Beatmap contains no hit circles or supported objects.")
        if self.object_mode == "mixed":
            self._validate_paths()
        self.num_targets = len(self.hit_objects)

        if self.start_on_target:
            first_object = self.hit_objects[0]
            self.cursor = np.array([
                first_object.x,
                first_object.y,
                ], dtype=np.float32)

        if options is not None:

            if "first_target_time" in options:
                first_target_time = float(options["first_target_time"])

                if not np.isfinite(first_target_time) or first_target_time <= 0:
                    raise ValueError("first target time must be finite and positive.")

                time_shift = first_target_time - self.hit_objects[0].time

                self.hit_objects = [
                        replace(obj, time=obj.time + time_shift)
                        for obj in self.hit_objects
                        ]

            if "start_distance" in options:
                start_distance = float(options["start_distance"])

                if not np.isfinite(start_distance) or not 0 <= start_distance <= 100:
                    raise ValueError("start_distance must be between 0 and 100")

                first_object = self.hit_objects[0]
                target_pos = np.array([
                    first_object.x, first_object.y
                    ], dtype=np.float32)

                while True:
                    angle = self.np_random.uniform(0,2*np.pi)
                    offset = start_distance * np.array([
                        np.cos(angle), np.sin(angle)
                        ], dtype=np.float32)
                    candidate = target_pos + offset

                    if (
                            0 <= candidate[0] <= self.width
                            and 0 <= candidate[1] <= self.height
                            ):
                        self.cursor = candidate.astype(np.float32)
                        break

        observation = self._get_obs()
        info = {"interface_version": self.interface_version}
        if self.render_mode == "human":
            self.render()
        return observation, info

    def step(self, action):
        if self.current_object is None:
            raise RuntimeError("Call reset() before stepping a new episode.")

        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError("Action must be a finite three-vector within action_space")
        previous_cursor = self.cursor.copy()
        previously_held = self.button_held
        previous_time = self.current_time
        self.curr_step += 1
        self.current_time = self.curr_step * self.dt
        movement = np.asarray(action[:2], dtype=np.float32)
        self.cursor = np.clip(
            self.cursor + movement * self.cursor_speed * (self.dt / 1000.0),
            [0, 0],
            [self.width, self.height],
        ).astype(np.float32)

        button_held = bool(action[2] > 0.5)
        pressed = button_held and not self.button_held
        self.button_held = button_held

        first_new_index = self._next_index
        while self._next_index < len(self.hit_objects):
            obj = self.hit_objects[self._next_index]
            if obj.time - self.hit_window_50 > self.current_time:
                break
            # The circles-v1 interface plays in order and only advances extra
            # circles in one step when their late windows have already closed.
            if self.object_mode == "circles" and self.current_time <= obj.time + self.hit_window_50:
                break
            self._active[self._next_index] = ObjectState()
            self._next_index += 1

        judgements = []
        press_available = pressed
        valid_press = False
        reward = 0.0
        slider_heads_hit = 0
        slider_tracking_gain = 0.0
        # Insertion order is beatmap order, including ties. A fresh press can
        # hit one head, while every active hold samples the same cursor and button.
        for index, state in self._active.items():
            obj = self.hit_objects[index]
            if index >= first_new_index and obj.kind != "circle" and obj.end_time <= self.current_time:
                # A coarse step skipped this entire hold before it became active.
                judgement = 0
            else:
                had_head, tracked_before = state.head_hit, state.tracked_ms
                judgement, accepted = self._process_object(
                    obj, state, press_available, previous_cursor, previously_held, previous_time)
                if accepted:
                    valid_press = True
                    if obj.kind != "spinner":
                        press_available = False
                if obj.kind == "slider":
                    slider_heads_hit += int(state.head_hit and not had_head)
                    slider_tracking_gain += (state.tracked_ms - tracked_before) / obj.duration
            if judgement is None:
                continue
            event = {"index": index, "kind": obj.kind, "judgement": judgement}
            if obj.kind == "slider":
                event.update(state.slider_diagnostics(obj))
            judgements.append(event)
            success = judgement > 0
            self.hits += int(success)
            self.misses += int(not success)
            self.object_metrics[obj.kind]["hits" if success else "misses"] += 1
            self.judgement_counts[judgement] += 1
            reward += judgement / 300.0 if success else -1.0

        if pressed and not valid_press:
            self.bad_clicks += 1
            reward -= self.bad_click_penalty
        for event in judgements:
            del self._active[event["index"]]
        self._select_target()
        terminated = self.current_object is None

        observation = self._get_obs()
        info = {
            "distance": float(observation[2]),
            "target_index": self.current_target_i,
            "current_time": self.current_time,
            "hits": self.hits,
            "misses": self.misses,
            "bad_clicks": self.bad_clicks,
            "judgement": judgements[0]["judgement"] if judgements else None,
            "judgements": judgements,
            "slider_heads_hit": slider_heads_hit,
            "slider_tracking_gain": slider_tracking_gain,
            "judgement_counts": self.judgement_counts.copy(),
            "object_metrics": {key: value.copy() for key, value in self.object_metrics.items()},
            "interface_version": self.interface_version
        }
        if not terminated:
            info["time_until_target"] = self.current_object.time - self.current_time
        if self.render_mode == "human":
            self.render()
        return observation, reward, terminated, False, info

    def _get_obs(self):
        current_object = self.current_object
        if current_object is None:
            return np.zeros(self.observation_space.shape, dtype=np.float32)

        target = current_object.position_at(self.current_time)
        dx = target[0] - self.cursor[0]
        dy = target[1] - self.cursor[1]
        distance = np.hypot(dx, dy)
        time_to_target = current_object.time - self.current_time
        values = [dx, dy, distance, time_to_target, float(self.button_held)]
        if self.object_mode == "mixed":
            obj = current_object
            angle = np.arctan2(self.cursor[1] - obj.y, self.cursor[0] - obj.x)
            endpoint = obj.end_position or (obj.x, obj.y)
            values.extend([
                float(obj.kind == "circle"), float(obj.kind == "slider"), float(obj.kind == "spinner"),
                obj.duration, self._progress(obj), float(self.head_hit),
                self.tracked_ms / obj.duration if obj.duration else 0.0,
                self.rotation / (2 * np.pi), np.sin(angle), np.cos(angle),
                np.hypot(self.cursor[0] - obj.x, self.cursor[1] - obj.y),
                endpoint[0] - obj.x, endpoint[1] - obj.y, obj.spans])
        return np.array(values, dtype=np.float32)

    def render(self):
        if self.render_mode != "human":
            return
        if self.window is None:
            pygame.init()
            self.window = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("osu! RL env")
            self.clock = pygame.time.Clock()
        current_object = self.current_object
        if current_object is not None:
            time_until = current_object.time - self.current_time
            pygame.display.set_caption(
                f"osu! RL | Time: {self.current_time:.0f} ms "
                f"| Target in: {time_until:.0f} ms"
            )

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return
        # background
        self.window.fill((20, 20, 20))
        # Draw the observed target last so it remains visible over other active objects.
        for index in sorted(self._active, key=lambda i: i == self.current_target_i):
            obj = self.hit_objects[index]
            focused = index == self.current_target_i
            target_pos = tuple(int(v) for v in obj.position_at(self.current_time))
            if obj.kind == "slider":
                pygame.draw.lines(self.window, (70, 90, 120), False,
                                  obj.path.points, 8)
            elif obj.kind == "spinner":
                pygame.draw.circle(self.window, (70, 90, 120), target_pos, 80, 3)
            color = (200, 100, 150) if focused else (135, 150, 175)
            pygame.draw.circle(self.window, color, target_pos, self.hit_radius, 0 if focused else 2)
        # draw cursor
        pygame.draw.circle(self.window, (255, 255, 255), self.cursor.astype(int), 6)
        pygame.display.flip()
        self.clock.tick(self.sim_hz)

    def close(self):
        if self.window is not None:
            pygame.quit()
            self.window = None
            self.clock = None

    def _generate_targets(self):
        if self.synth_num_targets == 0:
            return []
        first_position = np.array(
            [
                self.np_random.uniform(0, self.width),
                self.np_random.uniform(0, self.height),
            ],
            dtype=np.float32,
        )
        targets = [HitObject(first_position[0], first_position[1], 1000.0, 1)]
        for i in range(1, self.synth_num_targets):
            previous = np.array([targets[i - 1].x, targets[i - 1].y])
            time_difference = self.target_interval
            available_seconds = time_difference / 1000.0
            reachable_distance = self.cursor_speed * available_seconds
            allowed_distance = min(
                self.max_jump_distance, reachable_distance * self.jump_difficulty
            )
            min_jump = min(50, allowed_distance)
            while True:
                angle = self.np_random.uniform(0, 2 * np.pi)
                jump_distance = self.np_random.uniform(min_jump, allowed_distance)
                candidate = previous + np.array(
                    [np.cos(angle) * jump_distance, np.sin(angle) * jump_distance]
                )
                x, y = candidate
                if 0 <= x <= self.width and 0 <= y <= self.height:
                    targets.append(
                        HitObject(
                            x=float(candidate[0]),
                            y=float(candidate[1]),
                            time=1000.0 + i * self.target_interval,
                            object_type=1,
                        )
                    )
                    break
        return targets

    def _normalize_times(self, hit_objects):
        first_time = hit_objects[0].time if hit_objects else 0.0
        return [
            replace(obj, time=obj.time - first_time + 1000.0)
            for obj in hit_objects
        ]

    def _select_target(self):
        if not self._active and self._next_index < len(self.hit_objects):
            self._active[self._next_index] = ObjectState()
            self._next_index += 1
        if not self._active:
            self.current_target_i = len(self.hit_objects)
            self.current_state = ObjectState()
            return
        # Keep a single focus for existing checkpoints. Show a due, unpressed
        # head during a hold, then return to the hold once the head is judged.
        focus = next(iter(self._active))
        for index, state in self._active.items():
            obj = self.hit_objects[index]
            if obj.kind != "spinner" and not state.head_hit and 0 <= self.current_time - obj.time <= self.hit_window_50:
                focus = index
                break
        self.current_target_i = focus
        self.current_state = self._active[focus]

    def _progress(self, obj):
        return float(np.clip((self.current_time - obj.time) / obj.duration, 0, 1)) if obj.duration else 0.0

    def _validate_paths(self):
        for index, obj in enumerate(self.hit_objects, 1):
            if obj.path is not None:
                points = np.asarray(obj.path.points)
                nearest = np.clip(points, [0, 0], [self.width, self.height])
                if np.any(np.linalg.norm(points - nearest, axis=1) > self.hit_radius):
                    raise ValueError(f"Hit object {index}: slider path is outside cursor reach")

    def _practice_object(self):
        x, y = self.np_random.uniform([80, 80], [432, 304])
        start_ms = self.np_random.uniform(350, 700)
        if self.np_random.random() < 0.30:
            return HitObject(x, y, start_ms, 1)
        angle = self.np_random.uniform(0, 2 * np.pi)
        length = self.np_random.uniform(25, 80)
        endpoint = (x + length * np.cos(angle), y + length * np.sin(angle))
        duration = self.np_random.uniform(350, 800)
        return HitObject(x, y, start_ms, 2, duration, endpoint)

    def _tracking_sequence(self):
        rng = self.np_random
        objects = []
        start = rng.uniform(400, 750)
        for _ in range(self.synth_num_targets):
            if rng.random() < 0.25:
                x, y = rng.uniform([20, 20], [self.width - 20, self.height - 20])
                obj = HitObject(x, y, start, 1)
            else:
                obj = self._tracking_slider(start)
            if objects:
                previous = objects[-1]
                dx, dy = np.subtract(previous.position_at(previous.end_time), (obj.x, obj.y))
                travel_ms = max(abs(dx), abs(dy)) * 1000 / self.cursor_speed
                # Allow enough time to release, move to the next head and press.
                gap = max(self.hit_window_50, travel_ms) + rng.uniform(30, 350)
                obj = replace(obj, time=previous.end_time + gap)
            objects.append(obj)
        return objects

    def _tracking_slider(self, start):
        rng = self.np_random
        curve = rng.choice(["L", "P", "B", "C"])
        bend = rng.uniform(0.25, 0.85) * rng.choice([-1, 1])
        controls = {"L": [(0, 0), (1, 0)],
                    "P": [(0, 0), (0.5, bend), (1, 0)],
                    "B": [(0, 0), (0.2, bend), (0.8, -bend), (1, 0)],
                    "C": [(0, 0), (0.3, bend), (0.7, -bend / 2), (1, 0)]}
        length = rng.uniform(40, 300)
        angle = rng.uniform(0, 2 * np.pi)
        c, s = np.cos(angle), np.sin(angle)
        points = length * np.asarray(controls[curve]) @ np.array([[c, s], [-s, c]])
        path = SliderPath.build(curve, points, length)
        # Translate the sampled curve as a whole so every point is playable.
        points = np.asarray(path.points)
        shift = rng.uniform(8 - points.min(axis=0), [self.width - 8, self.height - 8] - points.max(axis=0))
        path = SliderPath(tuple(map(tuple, points + shift)), path.distances)
        spans = int(rng.choice([1, 2, 3], p=[0.65, 0.25, 0.10]))
        speed = rng.uniform(60, 180) if rng.random() < 0.15 else rng.uniform(180, 460)
        return HitObject(*path.points[0], start, 2, 1000 * spans * length / speed, spans=spans, path=path)

    def _generate_mixed_targets(self):
        objects = []
        time = 1000.0
        for i in range(self.synth_num_targets):
            x, y = self.np_random.uniform([100, 100], [350, 280])
            if i % 3 == 0:
                obj = HitObject(float(x), float(y), time, 1)
            elif i % 3 == 1:
                obj = HitObject(float(x), float(y), time, 2, 1600.0, (float(x + 100), float(y)), 2)
            else:
                obj = HitObject(256, 192, time, 8, 2000.0)
            objects.append(obj)
            time = obj.end_time + self.target_interval
        return objects

    def _process_object(self, obj, state, pressed, old_cursor, old_held, old_time):
        timing = self._judge_timing(self.current_time - obj.time)
        if obj.kind == "circle":
            valid = (pressed and timing is not None
                     and np.hypot(self.cursor[0] - obj.x, self.cursor[1] - obj.y) <= self.hit_radius)
            return (timing if valid else 0 if self.current_time - obj.time > self.hit_window_50 else None), valid
        overlap = max(0.0, min(self.current_time, obj.end_time) - max(old_time, obj.time))
        if obj.kind == "slider":
            head_distance = np.hypot(self.cursor[0] - obj.x, self.cursor[1] - obj.y)
            valid = pressed and not state.head_hit and head_distance <= self.hit_radius and timing is not None and self.current_time <= obj.end_time
            state.head_hit = state.head_hit or bool(valid)
            if pressed and timing is not None and self.current_time <= obj.end_time:
                state.head_window_presses += 1
            target_x, target_y = obj.position_at(self.current_time)
            inside = np.hypot(self.cursor[0] - target_x, self.cursor[1] - target_y) <= self.hit_radius
            if self.button_held:
                state.held_ms += overlap
            if inside:
                state.on_path_ms += overlap
                if self.button_held:
                    state.held_on_path_ms += overlap
            if state.head_hit and self.button_held and inside:
                state.tracked_ms += overlap
            if self.current_time >= obj.end_time:
                return (300 if state.head_hit and state.tracked_ms / obj.duration >= 0.9 - 1e-9 else 0), valid
            return None, valid
        # Spinner: signed shortest angular deltas. Reversals cancel, avoiding
        # oscillation farming. Both samples must be outside the 30-pixel deadzone.
        before = old_cursor - np.array([obj.x, obj.y])
        after = self.cursor - np.array([obj.x, obj.y])
        segment = after - before
        length_squared = float(segment @ segment)
        fraction = float(np.clip(-(before @ segment) / length_squared, 0, 1)) if length_squared else 0
        closest_radius = np.linalg.norm(before + fraction * segment)
        if overlap and old_held and self.button_held and closest_radius >= 30:
            delta = np.arctan2(after[1], after[0]) - np.arctan2(before[1], before[0])
            delta = (delta + np.pi) % (2 * np.pi) - np.pi
            state.rotation += delta * overlap / self.dt
        valid = pressed and obj.time <= self.current_time <= obj.end_time
        if self.current_time >= obj.end_time:
            required = obj.duration / 1000.0 * 2 * np.pi  # one turn/second
            return (300 if abs(state.rotation) >= required - 1e-6 else 0), valid
        return None, valid

    def _judge_timing(self, timing_error):
        error = abs(timing_error)

        if error <= self.hit_window_300:
            return 300
        elif error <= self.hit_window_100:
            return 100
        elif error <= self.hit_window_50:
            return 50

        return None
