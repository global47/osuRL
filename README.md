# osuRL

osuRL is a reinforcement learning project that trains an agent to aim and time
button presses in an osu!-style simulation. Built with Python, Gymnasium, and
Stable-Baselines3, it supports circles, sliders, and spinners using generated
scenarios or imported `.osu` beatmaps.

Mixed mode supports overlapping objects at their original times. Each fresh
press goes to the earliest eligible circle or slider head under the cursor.
Active sliders and spinners keep tracking the same cursor and held button
until their own end times. The model sees one target at a time. During playback,
upcoming circles and slider heads fade in at the map's Approach Rate. Their
outer rings shrink to the hit circle on the beat. Combo numbers show the order,
and a bright rim marks the model's current target.

## Setup

The pinned dependencies require **Python 3.12 or newer**. This project has
been tested with **Python 3.14.7**.

From the project directory, create and activate a Python virtual environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
```

On Windows, activate it with `.venv\Scripts\activate` instead.

Install the dependencies:

```sh
python -m pip install -r requirements.txt
```

Check the setup with a headless scripted demo:

```sh
python testEnv.py --synthetic --mixed --headless
```

## Training

Keep downloaded `.osu` files in `beatmaps/`. The training, evaluation, parser,
and demo commands accept either a path or a quoted filename. For a filename,
they check the current directory first, then the project's `beatmaps/` folder.

With the virtual environment active, train a new PPO model on a beatmap:

```sh
python train.py --mode mixed --beatmap "beatmaps/Bladee - Hero of my story 3style3 (Vanchanical) [Normal].osu" --timesteps 1000000 --n-steps 2048 --batch-size 64 --output runs/any_name
```

Use a new output directory for each run. Training saves the model when it
finishes. Pass `--resume path/to/model.zip` to continue PPO from a saved model.
On resume, `--timesteps` is an additional budget, rounded up to a full rollout.

The output directory contains:

- `model.zip`: trained model.
- `config.json`: settings needed to reproduce the run and evaluate the model.
- `training.monitor.csv`: training progress.
- `evaluation.json`: automatic evaluation on the training map with different
  starting-position seeds.

For a simpler single-circle experiment using generated scenarios:

```sh
python train.py --mode circles --num-targets 1 --timesteps 100000 --output runs/my_circle_run
```

### Slider practice

To reproduce the slider pilot, start from the Bladee checkpoint and run:

```sh
python train.py --resume runs/bladee_transfer_v1/model.zip --slider-practice --demo-episodes 256 --n-steps 512 --batch-size 64 --timesteps 65536 --eval-episodes 100 --output runs/my_slider_run
```

Each episode draws one short straight slider (70% probability) or circle (30%).
During training a valid slider head earns one extra point, and time spent holding
on the path after that press earns up to two more. Evaluation uses the standard
90% tracking requirement and normal scoring. The optional demonstration stage
teaches slider actions from the scripted player and uses the starting model's
circle actions as targets. Omit `--demo-episodes` to run PPO alone.
Further resumes inherit the practice setting. Pass `--beatmap` to return to a
full map. Each run saves its own checkpoint and records its parent in `config.json`.

### Path tracking

Continue from the slider demo to train on three-object sequences with circles,
straight lines, circular arcs, Bézier curves, and Catmull–Rom curves. Sliders
can reverse direction up to twice. To reproduce the path-tracking run:

```sh
python train.py --resume runs/bladee_slider_demo_v1/model.zip --practice-profile paths --num-targets 3 --demo-episodes 384 --learning-rate 0.00003 --n-steps 512 --batch-size 64 --timesteps 65536 --seed 74 --eval-seed 31400 --eval-episodes 100 --output runs/my_path_run
```

In 96 of the 384 demonstration episodes, the slider demo controls the cursor
and the scripted player labels what to do from the positions it reaches. This
provides examples of how to recover after drifting off a path. The other
episodes use the scripted player with occasional movement and button errors.
After 4,000 supervised updates, PPO practices for another 65,536 simulation
steps. The saved evaluation covers 100 independently generated sequences.

## Testing

To watch a trained model play, add `--render` and use one episode:

```sh
python evaluate_model.py --model runs/bladee_path_tracking_v1/model.zip --beatmap "beatmaps/UNDEAD CORPORATION - Everything will freeze (Ekoro) [Extra].osu" --episodes 1 --render
```

A Pygame window shows the cursor and targets. Close the window or press Ctrl+C
to stop; cancelled evaluations do not save partial results. Without `--render`,
evaluation runs headlessly. The `testEnv.py` demo uses a scripted player rather
than a trained model.

Evaluate the trained model on its training map:

```sh
python evaluate_model.py --model runs/any_name/model.zip --episodes 20 --seed 20000 --output runs/any_name/name_test.json
```

Test transfer to a different map with `--beatmap`:

```sh
python evaluate_model.py --model runs/any_name/model.zip --beatmap "beatmaps/FUNKIST - Snow fairy (TV Size) (Yumerios) [Easy].osu" --episodes 20 --seed 20000 --output runs/any_name/funkist_test.json
```

To measure where a trained model misses sliders, use `--slider-diagnostics`.
For example, evaluate the pilot on the Bladee map with:

```sh
python evaluate_model.py --model runs/bladee_slider_demo_v1/model.zip --beatmap "beatmaps/Bladee - Hero of my story 3style3 (Vanchanical) [Normal].osu" --episodes 1 --seed 20000 --slider-diagnostics --output runs/bladee_slider_demo_v1/diagnostics.json
```

The JSON includes each slider's head result, presses during the head window, and
milliseconds spent holding, on the path, doing both, and earning tracking credit.
Aggregate fractions are weighted by slider duration. Add `--render` to watch.

To compare any two mixed-mode checkpoints on the same path exercises, run this
command once per model, keeping the seed, episode count, and target count fixed:

```sh
python evaluate_model.py --model runs/bladee_path_tracking_v1/model.zip --practice-profile paths --num-targets 3 --episodes 100 --seed 31400 --slider-diagnostics --output runs/bladee_path_tracking_v1/paths_test.json
```

Keep `config.json` beside the model so evaluation uses the correct environment
settings. Saved configurations use paths relative to their own directory, so
you can move or clone the repository without editing paths. Keep maps in the
same relative locations; if you move a model separately, supply `--beatmap` to
choose its map. Command-line paths are relative to your current directory.
Saved evaluation reports use paths relative to the report file's directory.

Results include hit rate, accuracy, misses, incorrect presses, and
success by object type. Each episode varies the initial cursor position on the
same map. A circle-mode model evaluates only circles; use a mixed-mode model to
evaluate sliders and spinners too.

Run the automated simulator tests:

```sh
python -m pytest -q
```

## Downloading new beatmaps

To download new beatmaps:
1. Go to any beatmap hosting website. ([osu! offical](https://osu.ppy.sh/beatmapsets) (Account necessary) or [BeatConnect](https://beatconnect.io/) (no login needed))
2. Choose a song and download. (Only osu! Standard is supported)
3. Extract `.osz` archive.
4. Copy the `.osu` files for the difficulties you want into `beatmaps/`.
5. Pass the selected file to `--beatmap` when training or evaluating.

