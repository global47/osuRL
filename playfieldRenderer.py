from pathlib import Path

import pygame
from pygame import gfxdraw


BACKGROUND = (17, 19, 28)
PLAYFIELD_MARGIN = 48
COMBO_COLORS = ((103, 205, 236), (247, 147, 183), (154, 222, 173), (246, 192, 114))


def _ring(surface, center, radius, color, width=2):
    gfxdraw.aacircle(surface, *center, radius, color)
    pygame.draw.circle(surface, color, center, radius, width)


class PlayfieldRenderer:
    def __init__(self, objects, hit_radius, approach_rate):
        self.objects = objects
        self.radius = round(hit_radius)
        # osu!standard approach times are 1800, 1200 and 450 ms at AR 0, 5 and 10.
        self.approach_ms = 1200 + (5 - approach_rate) * (120 if approach_rate <= 5 else 150)
        # Bitmap digits keep playback independent of optional SDL font libraries.
        atlas = pygame.image.load(str(Path(__file__).parent / "assets" / "combo-digits.bmp"))
        height = max(12, round(self.radius * 0.94))
        self.digit_width = round(height * atlas.get_width() / (10 * atlas.get_height()))
        self.digits = pygame.transform.smoothscale(atlas, (10 * self.digit_width, height))
        self.layer = None
        self.combos = []
        self.slider_paths = {}
        color_index, number = 0, 0
        for i, obj in enumerate(objects):
            if obj.kind == "slider":
                self.slider_paths[i] = [(round(x + PLAYFIELD_MARGIN), round(y + PLAYFIELD_MARGIN))
                                        for x, y in obj.path.points]
            if i and (obj.object_type & 4 or objects[i - 1].kind == "spinner"):
                color_index = (color_index + 1 + ((obj.object_type >> 4) & 7)) % len(COMBO_COLORS)
                number = 0
            number += 1
            self.combos.append((pygame.Color(*COMBO_COLORS[color_index]), number))

    def draw(self, surface, now, active, next_index, focus_index, cursor):
        surface.fill(BACKGROUND)
        if self.layer is None or self.layer.get_size() != surface.get_size():
            self.layer = pygame.Surface(surface.get_size(), pygame.SRCALPHA)

        # Preview queued objects without opening their scoring windows. Resolved
        # objects are absent from both the active set and the remaining queue.
        horizon = now + self.approach_ms
        visible = [i for i in active if self.objects[i].time < horizon]
        for i in range(next_index, len(self.objects)):
            if self.objects[i].time >= horizon:
                break
            visible.append(i)

        # Later notes go underneath earlier ones. Keep the policy's focus on top.
        for i in sorted(visible, key=lambda i: (i == focus_index, -i)):
            obj = self.objects[i]
            remaining = obj.time - now
            opacity = min(1.0, (1 - remaining / self.approach_ms) * 1.5)
            target = surface
            if opacity < 1:
                target = self.layer
                target.fill((0, 0, 0, 0))
            state = active.get(i)
            self._draw_object(target, i, now, i == focus_index, state is not None and state.head_hit)
            if target is self.layer:
                self.layer.set_alpha(round(255 * opacity))
                surface.blit(self.layer, (0, 0))

        pos = tuple(round(v) + PLAYFIELD_MARGIN for v in cursor)
        pygame.draw.circle(surface, (32, 27, 34), pos, 7)
        pygame.draw.circle(surface, (255, 215, 120), pos, 5)
        pygame.draw.circle(surface, (255, 252, 231), pos, 2)

    def _draw_object(self, surface, index, now, focused, head_hit):
        obj = self.objects[index]
        color, number = self.combos[index]
        head = (round(obj.x) + PLAYFIELD_MARGIN, round(obj.y) + PLAYFIELD_MARGIN)
        border = (244, 247, 255) if focused else color
        radius = self.radius
        if obj.kind == "spinner":
            _ring(surface, head, 80, color, 3)
            _ring(surface, head, radius, border)
            return

        if obj.kind == "slider":
            points = self.slider_paths[index]
            track_radius = max(2, round(radius * 0.78))
            for size, shade in ((track_radius, color.lerp(BACKGROUND, 0.42)),
                                (track_radius - 2, color.lerp(BACKGROUND, 0.85))):
                pygame.draw.lines(surface, shade, False, points, 2 * size)
                for point in (points[0], points[-1]):
                    pygame.draw.circle(surface, shade, point, size)
            if head_hit or now >= obj.time:
                ball = tuple(round(v) + PLAYFIELD_MARGIN for v in obj.position_at(now))
                pygame.draw.circle(surface, color.lerp(BACKGROUND, 0.35), ball, track_radius)
                _ring(surface, ball, track_radius, border)
                pygame.draw.circle(surface, (244, 247, 255), ball, max(3, radius // 5))
                return

        pygame.draw.circle(surface, color.lerp(BACKGROUND, 0.56 if focused else 0.72), head, radius)
        _ring(surface, head, radius, border)
        digits = str(number)
        left = head[0] - len(digits) * self.digit_width // 2
        top = head[1] - self.digits.get_height() // 2
        for digit in digits:
            area = (int(digit) * self.digit_width, 0, self.digit_width, self.digits.get_height())
            surface.blit(self.digits, (left, top), area)
            left += self.digit_width

        if now < obj.time:
            fraction = (obj.time - now) / self.approach_ms
            _ring(surface, head, round(radius * (1 + 3 * fraction)), color)
