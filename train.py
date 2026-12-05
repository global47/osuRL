# Train or continue a PPO MLP and save configuration and evaluation.
import argparse
from datetime import datetime
import json
from math import isfinite
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from evaluate import evaluate
from configPaths import portable_config, resolve_beatmap_path, resolve_config_paths
from osuEnv import osuAimEnv
from wrappers import NormalizeObservation, NearbyStart, SliderPracticeReward


def main():
    parser = argparse.ArgumentParser(description="Train or continue a PPO MLP and save configuration and evaluation.")
    parser.add_argument("--resume", type=Path, help="Continue this PPO checkpoint into a new output directory")
    parser.add_argument("--slider-practice", action=argparse.BooleanOptionalAction, default=None,
                        help="Train on short generated sliders and circles")
    parser.add_argument("--practice-profile", choices=["straight", "paths"],
                        help="Select generated short straight sliders or varied paths with repeats")
    parser.add_argument("--learning-rate", type=float, help="Override the PPO learning rate")
    parser.add_argument("--demo-episodes", type=int, default=0,
                        help="Warm up the resumed actor with scripted slider examples before PPO")
    parser.add_argument("--mode", choices=["circles", "mixed"])
    parser.add_argument("--beatmap", type=resolve_beatmap_path, help="Path to an .osu file or a filename in beatmaps/")
    parser.add_argument("--num-targets", type=int)
    parser.add_argument("--sim-hz", type=float)
    parser.add_argument("--timesteps", type=int, default=100000)
    parser.add_argument("--n-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=10000)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--start-distance", type=float)
    parser.add_argument("--bad-click-penalty", type=float)
    parser.add_argument("--output", type=Path, default=Path("runs") / datetime.now().strftime("ppo_%Y%m%d_%H%M%S_%f"))
    args = parser.parse_args()
    parent = {}
    if args.resume:
        if not args.resume.is_file():
            parser.error("--resume requires an existing model.zip")
        parent_path = args.resume.parent / "config.json"
        if parent_path.is_file():
            parent = resolve_config_paths(json.loads(parent_path.read_text()), parent_path)
    if args.practice_profile and (args.slider_practice is False or args.beatmap):
        parser.error("--practice-profile requires generated slider practice")
    if args.slider_practice is None:
        args.slider_practice = bool(args.practice_profile or (parent.get("slider_practice") and args.beatmap is None))
    if args.practice_profile is None:
        args.practice_profile = parent.get("practice_profile", "straight") if args.slider_practice else "straight"
    if args.learning_rate is not None and (not isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("--learning-rate must be finite and positive")
    lr_override = {} if args.learning_rate is None else {"learning_rate": args.learning_rate}
    if args.demo_episodes < 0 or (args.demo_episodes and not (args.resume and args.slider_practice)):
        parser.error("Positive --demo-episodes requires --resume and --slider-practice")
    if args.mode is None:
        args.mode = "mixed" if args.slider_practice else parent.get("mode", "circles")
    if args.slider_practice and (args.mode != "mixed" or args.beatmap):
        parser.error("--slider-practice uses generated objects and requires mixed mode")
    if not args.slider_practice and args.beatmap is None and parent.get("beatmap"):
        args.beatmap = Path(parent["beatmap"])
    for key, default in (("sim_hz", 60), ("n_steps", 256), ("batch_size", 64),
                         ("start_distance", 45), ("bad_click_penalty", 0.1), ("num_targets", 1)):
        if getattr(args, key) is None:
            setattr(args, key, parent.get(key, default))
    if min(args.timesteps, args.eval_episodes, args.num_targets) < 1 or min(args.n_steps, args.batch_size) < 2:
        parser.error("Counts must be positive; n-steps and batch-size must be at least 2")
    if args.batch_size > args.n_steps or args.n_steps % args.batch_size:
        parser.error("batch-size must divide n-steps")
    kwargs = dict(object_mode=args.mode, beatmap_path=args.beatmap, num_targets=args.num_targets,
                  sim_hz=args.sim_hz, bad_click_penalty=args.bad_click_penalty, slider_practice=args.slider_practice,
                  practice_profile=args.practice_profile)
    base = osuAimEnv(**kwargs)
    # Validate scenario and curriculum before creating output files.
    base.reset(seed=args.seed, options={"start_distance": args.start_distance})
    config = portable_config(vars(args), args.output / "config.json")
    config["interface_version"] = base.interface_version
    config["evaluation_start"] = "unrestricted; independent scenario seeds, no nearby-start wrapper"
    training_env = SliderPracticeReward(base) if args.slider_practice else base
    wrapped = NormalizeObservation(NearbyStart(training_env, distance=args.start_distance))
    if args.resume:
        # SB3 restores the actor, critic and optimizer, and verifies both spaces.
        model = PPO.load(args.resume, env=wrapped, device="cpu", seed=args.seed,
                         n_steps=args.n_steps, batch_size=args.batch_size, **lr_override)
        config["starting_timesteps"] = model.num_timesteps
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    env = Monitor(wrapped,
                  filename=str(args.output / "training"), info_keywords=("hits", "misses", "bad_clicks"))
    try:
        if args.resume:
            model.set_env(env)
            model.set_random_seed(args.seed)
        else:
            model = PPO("MlpPolicy", env, seed=args.seed, n_steps=args.n_steps,
                        batch_size=args.batch_size, device="cpu", verbose=1, **lr_override)
        if args.demo_episodes:
            from sliderDemonstrations import warm_up_actor
            demo_env = NormalizeObservation(osuAimEnv(**kwargs))
            try:
                demo = warm_up_actor(model, demo_env, args.demo_episodes, args.seed + 1_000_000)
            finally:
                demo_env.close()
            (args.output / "demonstrations.json").write_text(json.dumps(demo, indent=2) + "\n")
        model.learn(total_timesteps=args.timesteps, reset_num_timesteps=args.resume is None)
        model.save(args.output / "model")
        def policy(observation, env):
            return model.predict(observation, deterministic=True)[0]
        results = evaluate(policy, range(args.eval_seed, args.eval_seed + args.eval_episodes),
                           NormalizeObservation(osuAimEnv(**kwargs)), slider_diagnostics=args.slider_practice)
        results["training_timesteps"] = model.num_timesteps
        results["additional_timesteps"] = model.num_timesteps - config.get("starting_timesteps", 0)
        (args.output / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"Saved model, configuration and evaluation to {args.output}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
