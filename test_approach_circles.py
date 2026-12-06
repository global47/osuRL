import pygame
import pytest

from beatmapParser import HitObject
from osuEnv import ObjectState
from playfieldRenderer import BACKGROUND, PLAYFIELD_MARGIN, PlayfieldRenderer


@pytest.mark.parametrize("ar,lead_ms", [(0, 1800), (3.5, 1380), (5, 1200), (9.5, 525), (10, 450)])
def test_preview_ring_shrinks_with_map_approach_rate(ar, lead_ms):
    circle = HitObject(200, 100, 2000, 1)
    renderer = PlayfieldRenderer([circle], 20, ar)
    screen = pygame.Surface((400, 200))

    def right_edge(now):
        # This circle is still queued, even while its preview is visible.
        renderer.draw(screen, now, {}, 0, 0, (0, 0))
        return max((dx for dx in range(100)
                    if screen.get_at((200 + PLAYFIELD_MARGIN + dx, 100 + PLAYFIELD_MARGIN))[:3] != BACKGROUND),
                   default=None)

    assert right_edge(2000 - lead_ms) is None
    assert right_edge(2000 - lead_ms / 2) == pytest.approx(50, abs=1)
    assert right_edge(2000 - lead_ms / 4) == pytest.approx(35, abs=1)
    assert right_edge(2000) == pytest.approx(20, abs=1)


def test_early_slider_press_retires_ring_and_judged_objects_stay_hidden():
    objects = [HitObject(100, 100, 1000, 1), HitObject(250, 100, 1200, 2, 500, (310, 100))]
    renderer = PlayfieldRenderer(objects, 20, 5)
    screen = pygame.Surface((400, 200))
    state = ObjectState()
    active = {1: state}
    # A press can hit the slider early, when its ring is still outside the head.
    renderer.draw(screen, 1100, active, 2, 1, (0, 0))
    ring = (250 + PLAYFIELD_MARGIN, 75 + PLAYFIELD_MARGIN)
    assert screen.get_at(ring)[:3] != BACKGROUND
    state.head_hit = True
    renderer.draw(screen, 1100, active, 2, 1, (0, 0))
    assert screen.get_at(ring)[:3] == BACKGROUND
    assert screen.get_at((250 + PLAYFIELD_MARGIN, 100 + PLAYFIELD_MARGIN))[:3] != BACKGROUND
    assert screen.get_at((100 + PLAYFIELD_MARGIN, 100 + PLAYFIELD_MARGIN))[:3] == BACKGROUND
