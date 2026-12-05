
import argparse
import json
from pathlib import Path

import numpy as np

from osuEnv import osuAimEnv
from policies import scripted_action
from wrappers import NormalizeObservation
from configPaths import relative_path, resolve_beatmap_path, resolve_config_paths


class EvaluationCancelled(Exception):
    pass


def evaluate(policy, seeds, env=None, reset_options=None, slider_diagnostics=False):
    if env is None:
        env = osuAimEnv(num_targets=1)
    seeds = list(seeds)
    if not seeds:
        raise ValueError("At least one evaluation seed is required")
    counts = {300: 0, 100: 0, 50: 0, 0: 0}
    by_type = {kind: {"hits": 0, "misses": 0} for kind in ("circle", "slider", "spinner")}
    episodes = []
    slider_rows = []
    try:
        for seed in seeds:
            observation, _ = env.reset(seed=seed, options=reset_options)
            total_reward = 0.0
            while True:
                if env.unwrapped.render_mode == "human" and env.unwrapped.window is None:
                    raise EvaluationCancelled("Visual evaluation window was closed")
                observation, reward, terminated, truncated, info = env.step(policy(observation, env))
                if slider_diagnostics:
                    slider_rows.extend(dict(seed=int(seed), **event) for event in info["judgements"]
                                       if event["kind"] == "slider")
                total_reward += reward
                if terminated or truncated:
                    break
            for judgement, count in info["judgement_counts"].items():
                counts[judgement] += count
            for kind, metrics in info["object_metrics"].items():
                for key, value in metrics.items():
                    by_type[kind][key] += value
            episodes.append({"seed": int(seed), "targets": env.unwrapped.num_targets,
                             "hits": info["hits"], "misses": info["misses"],
                             "bad_clicks": info["bad_clicks"], "reward": total_reward})
    finally:
        env.close()
    total = sum(counts.values())
    hits = sum(row["hits"] for row in episodes)
    bad_clicks = sum(row["bad_clicks"] for row in episodes)
    for metrics in by_type.values():
        n = metrics["hits"] + metrics["misses"]
        metrics["hit_rate"] = metrics["hits"] / n if n else None
    results = {"interface_version": env.unwrapped.interface_version,
            "targets": total, "hits": hits, "misses": counts[0], "bad_clicks": bad_clicks,
            "hit_rate": hits / total, "bad_clicks_per_episode": bad_clicks / len(episodes),
            "mean_reward": float(np.mean([row["reward"] for row in episodes])),
            "accuracy": sum(j * n for j, n in counts.items()) / (300 * total),
            "judgement_counts": counts, "by_type": by_type, "episodes": episodes}
    if slider_diagnostics:
        duration = sum(row["duration_ms"] for row in slider_rows)
        fractions = {key.removesuffix("_ms"): sum(row[key] for row in slider_rows) / duration
                     if duration else None for key in
                     ("held_ms", "on_path_ms", "held_on_path_ms", "tracked_ms")}
        results["slider_diagnostics"] = {
            "count": len(slider_rows), "heads_hit": sum(row["head_hit"] for row in slider_rows),
            "heads_with_press_in_window": sum(row["head_window_presses"] > 0 for row in slider_rows),
            "fraction_of_slider_time": fractions, "objects": slider_rows}
    return results


def main(require_model=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=require_model)
    parser.add_argument("--mode", choices=["circles", "mixed"])
    parser.add_argument("--beatmap", type=resolve_beatmap_path, help="Path to an .osu file or a filename in beatmaps/")
    parser.add_argument("--practice-profile", choices=["straight", "paths"],
                        help="Evaluate on generated slider practice instead of the configured scenario")
    parser.add_argument("--num-targets", type=int)
    parser.add_argument("--sim-hz", type=float)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--slider-diagnostics", action="store_true", help="Include per-slider head, hold and tracking measurements")
    parser.add_argument("--render", action="store_true", help="Watch evaluation in a Pygame window")
    args = parser.parse_args()
    config = {}
    if args.model:
        config_path = args.model.parent / "config.json"
        if config_path.exists():
            try:
                config = resolve_config_paths(json.loads(config_path.read_text()), config_path)
            except ValueError as error:
                parser.error(str(error))
    mode = args.mode or config.get("mode", "mixed")
    if args.practice_profile and args.beatmap:
        parser.error("Select a practice profile or a beatmap")
    practice = bool(args.practice_profile or (config.get("slider_practice") and args.beatmap is None))
    profile = args.practice_profile or (config.get("practice_profile", "straight") if practice else "straight")
    beatmap = None if practice else args.beatmap or config.get("beatmap")
    env = osuAimEnv(render_mode="human" if args.render else None, slider_practice=practice,
                    object_mode=mode, beatmap_path=beatmap, practice_profile=profile,
                    num_targets=args.num_targets if args.num_targets is not None else config.get("num_targets", 9),
                    sim_hz=args.sim_hz if args.sim_hz is not None else config.get("sim_hz", 60),
                    bad_click_penalty=config.get("bad_click_penalty", 0.1))
    policy = scripted_action
    if args.model:
        from stable_baselines3 import PPO
        env = NormalizeObservation(env)
        model = PPO.load(args.model, device="cpu")
        if model.observation_space != env.observation_space or model.action_space != env.action_space:
            parser.error("Checkpoint interface does not match this environment; select its mode or train a new model")
        def policy(observation, env):
            return model.predict(observation, deterministic=True)[0]
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    try:
        results = evaluate(policy, range(args.seed, args.seed + args.episodes), env,
                           slider_diagnostics=args.slider_diagnostics)
    except (EvaluationCancelled, KeyboardInterrupt):
        print("Evaluation cancelled; no results saved.")
        return
    report_directory = args.output.resolve().parent if args.output else Path.cwd()
    results["path_base"] = "report_directory" if args.output else "working_directory"
    results["policy"] = relative_path(args.model, report_directory) if args.model else "scripted (privileged simulator state)"
    results["configuration"] = {"mode": mode, "slider_practice": practice, "beatmap": relative_path(env.unwrapped.beatmap_path, report_directory) if env.unwrapped.beatmap_path else None,
                                "sim_hz": env.unwrapped.sim_hz, "num_targets": env.unwrapped.num_targets}
    if practice:
        results["configuration"]["practice_profile"] = profile
    output = json.dumps(results, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
