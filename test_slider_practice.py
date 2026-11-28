import numpy as np
import pytest

from beatmapParser import HitObject
from evaluate import evaluate
from osuEnv import osuAimEnv
from policies import scripted_action
from wrappers import SliderPracticeReward


def test_score_and_diagnostic_times_include_the_final_partial_step():
    env = osuAimEnv(object_mode='mixed', num_targets=1, sim_hz=10)
    env.reset(seed=1)
    env.hit_objects = [HitObject(200, 200, 150, 2, 200, (210, 200))]
    env.cursor[:] = 200
    # Head accepted early at 100ms. Hold 50ms, release 100ms, hold last 50ms.
    for button in [1, 1, 0, 1]:
        _, _, done, _, info = env.step(np.array([0, 0, button], dtype=np.float32))
    event, = info['judgements']
    assert done and event['head_hit'] and event['judgement'] == 0
    assert event['head_window_presses'] == 1
    assert event['on_path_ms'] == 200
    assert event['held_ms'] == event['tracked_ms'] == event['held_on_path_ms'] == 100


def test_early_hold_without_a_head_is_not_tracking_credit():
    env = osuAimEnv(object_mode='mixed', num_targets=1, sim_hz=10)
    env.reset(seed=2)
    env.hit_objects = [HitObject(200, 200, 500, 2, 200, (205, 200))]
    env.cursor[:] = 200
    for _ in range(7):
        _, _, _, _, info = env.step(np.array([0, 0, 1], dtype=np.float32))
    event, = info['judgements']
    assert not event['head_hit'] and event['head_window_presses'] == 0
    assert event['held_on_path_ms'] == 200
    assert event['tracked_ms'] == 0


def test_practice_bonus_is_bounded_and_judgements_match_standard_evaluation():
    def practice():
        return osuAimEnv(object_mode='mixed', slider_practice=True)
    seeds = range(20)
    standard = evaluate(scripted_action, seeds, practice(), slider_diagnostics=True)
    shaped = evaluate(scripted_action, seeds, SliderPracticeReward(practice()))
    assert standard['by_type'] == shaped['by_type']
    assert standard['by_type']['circle']['hit_rate'] == standard['by_type']['slider']['hit_rate'] == 1
    assert all(row['targets'] == 1 for row in standard['episodes'])
    sliders = standard['slider_diagnostics']['objects']
    bonus = sum(1 + 2 * row['tracked_ms'] / row['duration_ms'] for row in sliders)
    assert shaped['mean_reward'] - standard['mean_reward'] == pytest.approx(bonus / len(seeds))


def test_tracking_sequences_are_replayable_and_have_curves_and_reversals():
    env = osuAimEnv(object_mode='mixed', slider_practice=True, practice_profile='paths', num_targets=3)
    sliders = []
    for seed in range(20):
        env.reset(seed=seed)
        sequence = env.hit_objects
        env.reset(seed=seed)
        assert env.hit_objects == sequence
        assert len(sequence) == 3
        sliders.extend(obj for obj in sequence if obj.kind == 'slider')
    assert {slider.spans for slider in sliders} == {1, 2, 3}
    assert any(len(slider.path.points) > 2 for slider in sliders)
    for slider in sliders:
        points = np.array(slider.path.points)
        assert (points >= 0).all() and (points <= [env.width, env.height]).all()
    results = evaluate(scripted_action, range(20), env)
    assert results['by_type']['slider']['hit_rate'] == results['by_type']['circle']['hit_rate'] == 1


def test_legacy_practice_keeps_its_single_object_scenarios():
    env = osuAimEnv(object_mode='mixed', slider_practice=True, num_targets=3)
    env.reset(seed=10)
    assert env.practice_profile == 'straight'
    assert len(env.hit_objects) == 1
