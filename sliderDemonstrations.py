# Optional supervised actor warm-up before resumed PPO slider practice.
import numpy as np
import torch
from torch.nn import functional as F

from policies import scripted_action


def warm_up_actor(model, env, episodes, seed):
    # Fit slider actions from a teacher and retain the source policy on circle states.
    # Collect observations from imperfect play so the actor also sees late presses
    # and cursor errors. Only the collection teacher can inspect the target path.
    rng = np.random.default_rng(seed)
    observations, targets, groups = [], [], []
    path_practice = env.unwrapped.practice_profile == 'paths'
    for episode in range(episodes):
        options = {'start_distance': 45} if episode % 2 else None
        obs, _ = env.reset(seed=seed + episode, options=options)
        while True:
            base = env.unwrapped
            circle = base.current_object.kind == 'circle'
            expert = scripted_action(obs, env)
            if circle:
                group = 'circle'
            elif base.head_hit:
                group = 'tracking'
            elif expert[2] == 1:
                group = 'head_press'
            else:
                group = 'approach'
            observations.append(obs)
            targets.append(expert)
            groups.append(group)
            action = expert.copy()
            # Miss some teacher presses and perturb motion to collect recovery states.
            if rng.random() < 0.40:
                action[:2] = rng.uniform(-1, 1, 2)
            if rng.random() < 0.15 or (group == 'head_press' and rng.random() < 0.5):
                action[2] = 1 - expert[2]
            # Label states the starting model actually visits, including missed
            # reversals and transitions from a held slider to the next object.
            if path_practice and episode % 4 == 0:
                action = model.predict(obs, deterministic=True)[0]
            obs, _, done, truncated, _ = env.step(action)
            if done or truncated:
                break

    groups = np.asarray(groups)
    batches = [np.flatnonzero(groups == label) for label in ('circle', 'approach', 'head_press', 'tracking')]
    if any(len(group) == 0 for group in batches):
        raise ValueError('Too few demonstration episodes to cover circles and slider phases')
    states = torch.tensor(np.stack(observations), device=model.device)
    labels = torch.tensor(np.stack(targets), device=model.device)
    actor = model.policy
    # Anchor the continuous action means for circles before updating the actor.
    with torch.no_grad():
        labels[batches[0]] = actor.get_distribution(states[batches[0]]).distribution.mean
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.0005)
    updates = 4000 if path_practice else 1200
    for _ in range(updates):
        # A valid head press occupies only one step in a successful trajectory.
        indices = np.concatenate([rng.choice(group, 32) for group in batches])
        means = actor.get_distribution(states[indices]).distribution.mean
        loss = F.smooth_l1_loss(means, labels[indices])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return {'episodes': episodes, 'supervised_updates': updates,
            'source_policy_rollouts': (episodes + 3) // 4 if path_practice else 0,
            'observations_by_phase': {label: int(np.sum(groups == label)) for label in np.unique(groups)}}
