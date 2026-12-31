"""Light along real paths: energy, shadows and lamps against what can be computed by hand."""
import math
import os
import unittest
from unittest import mock

import numpy as np

EYE = np.array((0.0, -3.0, 1.6))
AIM = np.array((0.0, 0.0, 0.35))


def sphere(centre, radius, around=128, up=64):
    """Positions, normals and triangles of a smooth ball."""
    theta = np.linspace(0, math.pi, up + 1)[:, None]
    phi = np.linspace(0, 2 * math.pi, around + 1)[None, :]
    n = np.stack((np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta) * np.ones_like(phi)), -1)
    points = centre + radius * n
    i = np.arange((up + 1) * (around + 1)).reshape(up + 1, around + 1)
    a, b, c, d = i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]
    triangles = np.concatenate((np.stack((a, b, c), -1).reshape(-1, 3), np.stack((a, c, d), -1).reshape(-1, 3)))
    points, n = points.reshape(-1, 3), n.reshape(-1, 3)
    face = np.linalg.norm(np.cross(points[triangles[:, 1]] - points[triangles[:, 0]],
                                   points[triangles[:, 2]] - points[triangles[:, 0]]), axis=1)
    return points, n, triangles[face > 1e-12]


def floor(half=20.0):
    points = np.array(((-half, -half, 0), (half, -half, 0), (half, half, 0), (-half, half, 0)), float)
    return points, np.tile((0.0, 0, 1), (4, 1)), np.array(((0, 1, 2), (0, 2, 3)))


def camera(width, height, fov=35.0):
    forward = AIM - EYE
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    tan_y = math.tan(math.radians(fov) / 2)
    return dict(eye=EYE, forward=forward, right=right, up=up, tanY=tan_y, tanX=tan_y * width / height,
                fine=2 * tan_y / height)


def surface(colour, rough=1.0, metal=0.0, mirror=0.0, emission=0.0, thin=0.0, kind=1.0):
    return dict(colour=(*colour, rough), other=(metal, emission, mirror, thin), kind=kind)


class Traced(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ashen_core.paths import availability
        usable, why = availability()
        if not usable:
            raise unittest.SkipTest(f"Light along paths cannot run here: {why}")
        from ashen_core.paths.tracer import Tracer
        cls.tracer = Tracer()

    def scene(self, *bodies, env=None, lamps=None, width=192, height=128):
        """Bodies as (geometry, surface, mask)."""
        from ashen_core.paths.tracer import CASTS, SEEN
        t = self.tracer
        points, facing, colours, others, kinds, triangles, parts = [], [], [], [], [], [], []
        first_point = first_triangle = 0
        for (p, n, f), look, mask in bodies:
            points.append(p)
            facing.append(n)
            colours.append(np.tile(look["colour"], (len(p), 1)))
            others.append(np.tile(look["other"], (len(p), 1)))
            kinds.append(np.full(len(p), look["kind"]))
            triangles.append(f + first_point)
            parts.append((first_triangle, len(f), mask or CASTS | SEEN))
            first_point += len(p)
            first_triangle += len(f)
        t.scene(*(np.concatenate(a) for a in (points, facing, colours, others, kinds, triangles)), parts)
        t.target(width, height)
        if env is None:
            env = np.zeros((1, 1, 3))
        t.sky(env)
        t.lamps(np.zeros((0, 16)) if lamps is None else lamps)

    def draw(self, paths, smooth=False, width=192, height=128, **light):
        t = self.tracer
        view = camera(width, height)
        t.primary(**view, **{k: v for k, v in light.items() if k in ("sun", "sunCap", "beam")})
        t.walk(0, paths, paths, eye=view["eye"], fine=view["fine"], **light)
        return t.settle(paths, smooth)[..., :3]


class Structures(Traced):
    def test_a_part_holds_only_its_own_triangles(self):
        """A part with far fewer triangles than the scene has points must not reach into the parts after it."""
        from ashen_core.paths.tracer import CASTS, SEEN
        sun = np.array((0.0, 0, 1))
        plate = floor(8.0)
        plate = plate[0] + (0, 0, 10.0), plate[1], plate[2]         # high above, out of view, and casts nothing
        many = sphere((50.0, 50.0, 50.0), .1)                       # many points, all far away
        self.scene((floor(), surface((.5,) * 3), None), (plate, surface((.5,) * 3), SEEN), (many, surface((.5,) * 3), SEEN))
        image = self.draw(16, sun=sun, sunCap=1e-4, beam=np.array((2.0, 2.0, 2.0)))
        seen = self.tracer.layer("where")[..., 3] > 0
        self.assertGreater(float(image[seen].mean()), .2)

    def test_a_scene_the_card_could_not_walk_is_refused(self):
        points, normals, triangles = floor()
        ones = np.ones((4, 4))
        for wrong in (dict(triangles=triangles + 9), dict(points=points * np.nan), dict(parts=[(0, 3, 1)])):
            given = dict(points=points, triangles=triangles, parts=[(0, 2, 1)], **{})
            given.update(wrong)
            with self.subTest(sorted(wrong)), self.assertRaises(ValueError):
                self.tracer.scene(given["points"], normals, ones, ones, np.ones(4), given["triangles"], given["parts"])


class Furnace(Traced):
    def test_a_white_ball_in_even_light_is_gone(self):
        """Everything white under an even sky must show the sky's own light."""
        level = 0.5
        white = surface((1, 1, 1), rough=.6, mirror=.04)
        ball = sphere((0, 0, .5), .5)
        self.scene((floor(), surface((1, 1, 1)), None), (ball, white, None), env=np.full((8, 16, 3), level))
        image = self.draw(256)
        kind = self.tracer.layer("where")[..., 3]
        points = self.tracer.layer("where")[..., :3]
        on_ball = (kind > 0) & (np.linalg.norm(points - (0, 0, .5), axis=-1) < .52)
        self.assertGreater(on_ball.sum(), 500)
        self.assertAlmostEqual(float(image[on_ball].mean()), level, delta=level * .01)
        self.assertAlmostEqual(float(image.mean()), level, delta=level * .01)

    def test_a_white_rough_metal_keeps_the_energy_between_its_grains(self):
        level = 0.5
        metal = surface((1, 1, 1), rough=.6, metal=1.0)
        self.scene((sphere((0, 0, .5), .5), metal, None), env=np.full((8, 16, 3), level))
        image = self.draw(256)
        on_ball = self.tracer.layer("where")[..., 3] > 0
        self.assertAlmostEqual(float(image[on_ball].mean()), level, delta=level * .03)


    def test_skin_in_even_light_keeps_what_it_gets(self):
        """Light that wanders under skin, one way of the two at a time, loses none and makes none, channel by channel,
        also after the noise is taken out."""
        from ashen_core.paths.tracer import CASTS, SEEN, SKIN
        for colour in ((1, 1, 1), (.8, .45, .3)):
            means = []
            for kind in (1.0, 2.0):                                       # a thing, then skin
                look = surface(colour, rough=.5, mirror=.027, kind=kind)
                self.scene((sphere((0, 0, .5), .5), look, CASTS | SEEN | SKIN), env=np.full((8, 16, 3), .5))
                image = self.draw(48, smooth=True)
                means.append(image[self.tracer.layer("where")[..., 3] > 0].mean(0))
            with self.subTest(colour=colour):
                        np.testing.assert_allclose(means[1], means[0], rtol=.02)

    def test_a_dull_black_surface_stays_black_under_a_bright_sky(self):
        """What mirrors next to nothing head on does not mirror the whole sky at a slant either."""
        bright = []
        for mirror in (.04, .004):
            self.scene((floor(), surface((0, 0, 0), rough=.85, mirror=mirror), None), env=np.full((8, 16, 3), .5))
            image = self.draw(128)
            seen = self.tracer.layer("where")[..., 3] > 0
            bright.append(float(image[seen].mean()))
        self.assertLess(bright[1], .25 * bright[0])


def visible_sun(points, centre, radius, sun, angle, count=4000):
    """The share of the sun's disc that each point of the floor sees past one ball, by trying directions."""
    rng = np.random.default_rng(1)
    x = np.cross((0, 0, 1.0), sun)
    x /= np.linalg.norm(x)
    y = np.cross(sun, x)
    cap = 1 - math.cos(angle)
    h = cap * rng.random(count)
    t = 2 * math.pi * rng.random(count)
    d = (1 - h)[:, None] * sun + np.sqrt(h * (2 - h))[:, None] * (np.cos(t)[:, None] * x + np.sin(t)[:, None] * y)
    out = np.empty(len(points))
    for i in range(0, len(points), 512):
        to = np.asarray(centre) - points[i:i + 512]
        along = to @ d.T
        miss = (to * to).sum(1)[:, None] - along ** 2
        out[i:i + 512] = 1 - ((along > 0) & (miss < radius ** 2)).mean(1)
    return out


class Sun(Traced):
    def test_the_shadow_points_away_from_the_sun_and_is_as_soft_as_its_disc(self):
        sun = np.array((-.6, -.3, .74))
        sun /= np.linalg.norm(sun)
        angle = math.radians(6)
        irradiance = np.array((2.0, 2.0, 2.0))
        albedo = .5
        ball = sphere((0, 0, .5), .5)
        light = dict(sun=sun, sunCap=1 - math.cos(angle), beam=irradiance)
        # The floor alone, then with a black ball on it: their ratio is how much of the sun gets through.
        self.scene((floor(), surface((albedo,) * 3), None))
        alone = self.draw(512, **light)
        self.scene((floor(), surface((albedo,) * 3), None), (ball, surface((0, 0, 0)), None))
        image = self.draw(512, **light)
        points, kind = self.tracer.layer("where")[..., :3], self.tracer.layer("where")[..., 3]
        on_floor = (kind > 0) & (np.abs(points[..., 2]) < 1e-3)
        self.assertAlmostEqual(float(np.median(alone[on_floor, 0])) / (albedo * irradiance[0] * sun[2]), 1.0, delta=.03)
        measured = image[on_floor, 0] / np.maximum(alone[on_floor, 0], 1e-6)
        expected = visible_sun(points[on_floor].astype(float), (0, 0, .5), .5, sun, angle)
        self.assertGreater(((expected > .05) & (expected < .95)).sum(), 100, "no penumbra to measure")
        self.assertLess(float(np.abs(measured - expected).mean()), .006, float(np.abs(measured - expected).max()))
        # The middle of the shadow and its size, against the computed ones.
        where = points[on_floor][:, :2]
        for weight in (1 - measured, 1 - expected):
            weight[weight < .02] = 0
        centre = lambda w: (where * w[:, None]).sum(0) / w.sum()
        self.assertLess(float(np.linalg.norm(centre(1 - measured) - centre(1 - expected))), .02)
        self.assertAlmostEqual(float((1 - measured).sum() / (1 - expected).sum()), 1.0, delta=.02)

    def test_twice_the_paths_do_not_change_the_brightness(self):
        sun = np.array((-.6, -.3, .74))
        sun /= np.linalg.norm(sun)
        self.scene((floor(), surface((.6, .6, .6)), None),
                   (sphere((0, 0, .5), .5), surface((.7, .4, .3), rough=.45, mirror=.04), None),
                   env=np.full((8, 16, 3), .3))
        light = dict(sun=sun, sunCap=1 - math.cos(math.radians(.27)), beam=(3.0, 2.6, 2.2))
        first = self.draw(64, **light)
        second = self.draw(128, **light)
        self.assertAlmostEqual(float(second.mean() / first.mean()), 1.0, delta=.01)


class Lamps(Traced):
    def test_a_lamp_lights_as_it_does_without_paths(self):
        """A lamp gives a flat place albedo * energy * cos / distance², as core.glsl has it."""
        lamp = np.zeros(16, "f4")
        lamp[:4] = (.3, -.2, 1.5, .02)
        lamp[4:8] = (.3, -.2, 1.5, 0)
        lamp[8:12] = (1.5, 1.5, 1.5, 0)
        lamp[12:16] = (0, 0, -1, -1)
        self.scene((floor(), surface((.5, .5, .5)), None), lamps=lamp[None])
        image = self.draw(64)
        points, kind = self.tracer.layer("where")[..., :3], self.tracer.layer("where")[..., 3]
        d = lamp[:3] - points[kind > 0]
        d2 = (d * d).sum(-1)
        expected = .5 * 1.5 * (d[:, 2] / np.sqrt(d2)) / d2
        ratio = image[kind > 0, 0] / expected
        self.assertAlmostEqual(float(np.median(ratio)), 1.0, delta=.02)


class Bulbs(Traced):
    def test_a_lamp_does_not_light_its_own_bulb(self):
        """A glowing ball round a lamp must not take the lamp's light from within and hand it on as sparks."""
        from ashen_core.paths.tracer import CASTS, SEEN
        lamp = np.zeros((1, 16))
        lamp[0, :4] = lamp[0, 4:8] = 0, 0, 1.2, .15
        lamp[0, 4 + 3] = 0
        lamp[0, 8:12] = 3, 3, 3, 1
        lamp[0, 12:16] = 0, 0, 0, -1
        ground = (floor(), surface((.5,) * 3), None)
        levels = []
        for bulb in (False, True):
            bodies = [ground]
            if bulb:                                         # a white ball that glows next to nothing
                bodies.append((sphere((0, 0, 1.2), .147, 12, 8), surface((1, 1, 1), emission=1e-4), SEEN))
            self.scene(*bodies, lamps=lamp)
            image = self.draw(256, most=1e9)
            where = self.tracer.layer("where")
            levels.append(float(image[(where[..., 3] > 0) & (np.abs(where[..., 2]) < .01)].mean()))
        self.assertAlmostEqual(levels[1], levels[0], delta=levels[0] * .03)


class Eyes(Traced):
    def mirrored(self, radius):
        """A round eye under one lamp: the picture with and without the cap, and how far each dot's clean mirror way
        passes the lamp, in radians beyond its rim."""
        place = np.array((1.5, -2.0, 2.0))
        eye = surface((0, 0, 0), rough=.06, mirror=.04, kind=3.0)
        lamp = np.zeros((1, 16))
        lamp[0, :4] = lamp[0, 4:8] = *place, radius
        lamp[0, 4 + 3] = 0
        lamp[0, 8:12] = 3, 3, 3, 1
        lamp[0, 12:16] = 0, 0, -1, -1
        self.scene((sphere((0, 0, .35), .5), eye, None), lamps=lamp)
        free = self.draw(48, most=1e9)
        kept = self.draw(48, most=5.0)
        where = self.tracer.layer("where")
        point, seen = where[..., :3], where[..., 3] > 0
        n = point - (0, 0, .35)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        v = point - EYE
        v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
        way = v - 2 * np.sum(v * n, -1, keepdims=True) * n
        to = place - point
        far = np.linalg.norm(to, axis=-1)
        past = np.arccos(np.clip(np.sum(way * to, -1) / far, -1, 1)) - np.arcsin(np.minimum(1, radius / far))
        return free[seen], kept[seen], past[seen]

    def test_a_small_lamp_off_the_mirror_way_of_an_eye_leaves_no_dot(self):
        """Few paths off the grain of the front of an eye find such a lamp, and what one of them brings must not
        stand out. A flat eye mirrors a narrow fan of ways; the lamp hangs a little above it."""
        lamp = np.zeros((1, 16))
        lamp[0, :4] = lamp[0, 4:8] = 0, 28.8, 27.8, .6              # 44 degrees up, just past all it can mirror
        lamp[0, 4 + 3] = 0
        lamp[0, 8:12] = 30000, 30000, 30000, 1
        lamp[0, 12:16] = 0, 0, -1, -1
        self.scene((floor(), surface((0, 0, 0), rough=.095, mirror=.04, kind=3.0), None), lamps=lamp)
        free = self.draw(48, most=1e9)
        kept = self.draw(48, most=5.0)
        self.assertGreater(float(free.max()), .1)          # without the cap there are such dots
        self.assertLess(float(kept.max()), .05)

    def test_a_lamp_that_an_eye_truly_mirrors_keeps_its_catch_light(self):
        free, kept, past = self.mirrored(.3)
        inside = past < 0
        self.assertGreater(int(inside.sum()), 3)
        self.assertAlmostEqual(float(kept[inside].mean()), float(free[inside].mean()),
                               delta=float(free[inside].mean()) * .01)


class Settle(Traced):
    def test_settling_noise_keeps_the_brightness(self):
        sun = np.array((-.6, -.3, .74))
        sun /= np.linalg.norm(sun)
        self.scene((floor(), surface((.6, .6, .6)), None),
                   (sphere((0, 0, .5), .5), surface((.7, .4, .3), rough=.45, mirror=.04), None),
                   env=np.full((8, 16, 3), .3))
        light = dict(sun=sun, sunCap=1 - math.cos(math.radians(.27)), beam=(3.0, 2.6, 2.2))
        rough = self.draw(32, **light)
        smooth = self.draw(32, smooth=True, **light)
        self.assertTrue(np.isfinite(smooth).all())
        self.assertAlmostEqual(float(smooth.mean() / rough.mean()), 1.0, delta=.01)


def ball_on_floor(light=None, glass=False, **look):
    from studio.direct import Stage
    stage = Stage(0, 1)
    stage.camera((0, -3, 1.4), (0, 0, .3), 40)
    stage.light((-.5, -.4, .75), **(light or dict(power=1, ambient=.5, fog=0, horizon=(.55, .6, .7), zenith=(.2, .33, .6))))
    stage.add("box", "#8c8478", (0, 0, -.05), (8, 8, .1), roughness=.8)
    stage.add("sphere", look.pop("color", "#808080"), (0, 0, .5), .5, roughness=.6, **look)
    if glass:
        stage.add("sphere", "#ffffff", (.8, -.5, .3), .3, roughness=.05, transmission=1)
    return stage


def rendered(stage, paths=0, mode="gi", size=(192, 128), **look):
    from ashen_core import Renderer
    look = dict(dict(lighting=mode, gi_samples=2, subframes=4, bloom=0), **look)
    with Renderer(*size, 1024, 1, paths=paths, **look) as renderer:
        image = renderer.render(stage.scene, stage.view).copy()
        if renderer._along and renderer._along.tracer.size:
            traced = renderer._along.tracer
            where = traced.layer("where")
        else:
            where = None
        return image.astype(int)[..., :3], renderer.device, where


class WithoutPaths(unittest.TestCase):
    """What must hold on any machine, with or without ray tracing."""

    def test_the_count_of_paths_is_checked(self):
        from ashen_core import Renderer
        for paths in (1, 16385, 2.5, -4):
            with self.subTest(paths=paths), self.assertRaisesRegex(ValueError, "paths"):
                Renderer(16, 16, paths=paths)

    def test_the_shutter_stands_in_the_middle_of_each_share_of_paths(self):
        from ashen_core.renderer import _path_range, shutter_moment
        shares = [_path_range(10, 4, i) for i in range(4)]
        self.assertEqual(shares, [(3, 0), (3, 3), (2, 6), (2, 8)])
        self.assertAlmostEqual(shutter_moment(10, 4, 0), .15)
        self.assertAlmostEqual(shutter_moment(10, 4, 3), .9)
        self.assertAlmostEqual(shutter_moment(0, 4, 1), .375)

    def test_the_surface_programs_for_paths_compile(self):
        # Mesa holds GLSL to the letter, so this catches what a lenient driver lets pass.
        from ashen_core import Renderer
        for lifelike in (False, True):
            with Renderer(16, 16, 64, 1, lighting="gi", subframes=2, lifelike=lifelike) as renderer:
                for name in ("surface paths", "surface paint paths", *(f"surface life {k} paths" for k in (1, 2, 3, 4))):
                    with self.subTest(name=name, lifelike=lifelike):
                        renderer._program(name, "surface.vert", "surface.frag")

    def test_lighting_paths_keeps_the_quality_to_fall_back_on(self):
        from studio.quality import resolve
        from studio.schema import Problem
        plan, settings = resolve(dict(quality="high", lighting="paths"), "preview", "draft", 320, 180, 1, 24)
        self.assertEqual((plan["lighting"], settings["lighting"], settings["paths"], settings["samples"]),
                         ("paths", "gi", 128, 1))
        self.assertGreaterEqual(settings["subframes"], 2)
        plan, settings = resolve(dict(lighting="paths", paths=3), "preview", "draft", 320, 180, 1, 24)
        self.assertEqual((settings["lighting"], settings["subframes"]), ("raster", 3))
        for wrong in (dict(paths=64), dict(lighting="paths", paths=1), dict(lighting="paths", samples=4),
                      dict(quality="photo")):
            with self.subTest(wrong=wrong), self.assertRaises(Problem):
                resolve(wrong, "preview", "draft", 320, 180, 1, 24)

    def test_without_slangpy_the_renderer_says_why_and_draws_as_before(self):
        from unittest import mock
        import ashen_core.paths
        stage = ball_on_floor()
        before, _, _ = rendered(stage, 0)
        with mock.patch.object(ashen_core.paths, "_device", None), \
             mock.patch.object(ashen_core.paths, "_slangpy", side_effect=RuntimeError("SlangPy is not installed")), \
             self.assertWarnsRegex(UserWarning, "SlangPy is not installed"):
            after, device, _ = rendered(stage, 16)
        self.assertIn("SlangPy", device["paths"])
        np.testing.assert_array_equal(before, after)


class SkinMirrorsLess(Traced):
    def picture(self, kind, **walk):
        sun = np.array((-.4, -.6, .7)) / np.linalg.norm((-.4, -.6, .7))
        look = surface((.8, .15, .12), rough=.35, mirror=.027, kind=kind)
        self.scene((floor(), surface((.3,) * 3), None), (sphere((0, 0, .5), .5), look, None), env=np.full((8, 16, 3), (.7, .8, .9)))
        image = self.draw(64, sun=sun, sunCap=1e-3, beam=np.array((1.5, 1.4, 1.2)), **walk)
        where = self.tracer.layer("where")
        return image, (where[..., 3] > 0) & (np.abs(where[..., 2] - .5) < .5) & (where[..., 2] > .02)

    def test_a_weaker_mirror_keeps_more_of_the_colour_of_skin(self):
        usual, ball = self.picture(2.0)                       # K_SKIN of paths.slang
        np.testing.assert_array_equal(self.picture(2.0, skinMirror=1.0)[0], usual)
        weak = self.picture(2.0, skinMirror=.25)[0]
        red = lambda image: float((image[ball][:, 0] - image[ball][:, 2]).mean() / image[ball].sum(1).mean())
        self.assertGreater(red(weak), red(usual) + .01)

    def test_what_is_not_skin_mirrors_as_before(self):
        np.testing.assert_array_equal(self.picture(1.0, skinMirror=.25)[0], self.picture(1.0)[0])


class LipsAndOil(Traced):
    """The G-buffer says of skin where it is wet as lips are, and whether this sample takes the oil on it. Each may
    keep a share of its mirror of its own."""

    def picture(self, lips, oil, **walk):
        sun = np.array((-.4, -.6, .7)) / np.linalg.norm((-.4, -.6, .7))
        look = surface((.8, .15, .12), rough=.35, mirror=.027, kind=2.0)            # K_SKIN of paths.slang
        self.scene((floor(), surface((.3,) * 3), None), (sphere((0, 0, .5), .5), look, None), env=np.full((8, 16, 3), (.7, .8, .9)))
        light = dict(sun=sun, sunCap=1e-3, beam=np.array((1.5, 1.4, 1.2)))
        view = camera(192, 128)
        t = self.tracer
        t.primary(**view, **light)
        held = t.layer("round")
        held[..., 2], held[..., 3] = lips, oil
        t.gbuffer["round"].copy_from_numpy(held.reshape(-1, 4))
        t.walk(0, 64, 64, eye=view["eye"], fine=view["fine"], **light, **walk)
        image = t.settle(64, False)[..., :3]
        where = t.layer("where")
        return image, (where[..., 3] > 0) & (np.abs(where[..., 2] - .5) < .5) & (where[..., 2] > .02)

    @staticmethod
    def red(image, ball):
        return float((image[ball][:, 0] - image[ball][:, 2]).mean() / image[ball].sum(1).mean())

    def test_lips_have_a_mirror_of_their_own(self):
        usual, ball = self.picture(1.0, 0.0, skinMirror=.5, lipMirror=.5)
        np.testing.assert_array_equal(self.picture(0.0, 0.0, skinMirror=.5, lipMirror=.5)[0], usual)
        self.assertGreater(self.red(self.picture(1.0, 0.0, skinMirror=.5, lipMirror=.1)[0], ball), self.red(usual, ball) + .01)
        np.testing.assert_array_equal(self.picture(0.0, 0.0, skinMirror=.5, lipMirror=.1)[0], usual)

    def test_oily_samples_have_a_mirror_of_their_own(self):
        usual, ball = self.picture(0.0, 1.0, skinMirror=.5, oilMirror=.5)
        np.testing.assert_array_equal(self.picture(0.0, 0.0, skinMirror=.5, oilMirror=1.0)[0], usual)
        oily = self.picture(0.0, 1.0, skinMirror=.5, oilMirror=1.0)[0]
        self.assertGreater(float(oily[ball].mean()), float(usual[ball].mean()) * 1.005)

    def test_the_edge_of_skin_can_keep_its_whole_mirror(self):
        usual, ball = self.picture(0.0, 0.0, skinMirror=.25)
        np.testing.assert_array_equal(self.picture(0.0, 0.0, skinMirror=.25, skinEdge=0.0)[0], usual)
        edge = self.picture(0.0, 0.0, skinMirror=.25, skinEdge=1.0)[0]
        where = self.tracer.layer("where")
        away = np.array(camera(192, 128)["eye"]) - where[..., :3]
        away /= np.maximum(np.linalg.norm(away, axis=2, keepdims=True), 1e-9)
        slant = (away * (where[..., :3] - (0, 0, .5)) / .5).sum(2)       # 1 where the ball faces the eye
        gain = (edge - usual).sum(2)
        self.assertGreater(float(gain[ball & (slant < .35)].mean()), 5 * max(float(gain[ball & (slant > .85)].mean()), 1e-4))


class ThinSkinGlows(Traced):
    """What comes through thin skin from a sun behind it, the G-buffer can bring as the ordinary drawing found it.
    A ray says whether the sun reaches the far side."""

    def picture(self, glow, shaded=False, **walk):
        back = AIM - EYE
        back /= np.linalg.norm(back)
        side = np.cross(back, (0, 0, 1))
        side /= np.linalg.norm(side)
        up = np.cross(side, back)

        def pane(away, half, facing):
            points = np.array([AIM + away*back + half*(a*side + b*up) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            return points, np.tile(facing, (4, 1)), np.array(((0, 1, 2), (0, 2, 3)))

        from ashen_core.paths.tracer import CASTS, SEEN, SKIN
        look = surface((.8, .15, .12), rough=.5, mirror=.027, kind=2.0)             # K_SKIN of paths.slang
        flesh = [(pane(0, .3, -back), look, CASTS | SEEN | SKIN), (pane(.003, .3, back), look, CASTS | SEEN | SKIN)]
        if shaded:
            flesh.append((pane(.5, 1.5, -back), surface((.3,)*3), CASTS))
        self.scene(*flesh)
        light = dict(sun=back, sunCap=1e-4, beam=np.array((1.5, 1.4, 1.2)))
        view = camera(192, 128)
        t = self.tracer
        t.primary(**view, **light)
        held = t.layer("shares")
        held[..., 0], held[..., 1], held[..., 3] = glow
        t.gbuffer["shares"].copy_from_numpy(held.reshape(-1, 4))
        t.walk(0, 16, 16, eye=view["eye"], fine=view["fine"], **light, **walk)
        where = t.layer("where")
        return t.settle(16, False)[..., :3], (where[..., 3] == 2.0) & (np.abs(where[..., :3] - AIM).max(-1) < .2)

    def test_the_glow_of_the_ordinary_drawing_is_kept_where_the_sun_reaches(self):
        glow = (.5, .1, .05)
        dark, skin = self.picture((0, 0, 0), glows=1.0)
        self.assertGreater(int(skin.sum()), 500)
        lit = self.picture(glow, glows=1.0)[0]
        np.testing.assert_allclose((lit - dark)[skin].mean(0), glow, rtol=.03)
        # what stands between the sun and the far side takes it away
        behind = self.picture(glow, shaded=True, glows=1.0)[0] - self.picture((0, 0, 0), shaded=True, glows=1.0)[0]
        self.assertLess(float(np.abs(behind[skin]).max()), 1e-4)

    def test_the_glow_takes_the_place_of_what_paths_found_through_flesh(self):
        found = self.picture((0, 0, 0), through=.35)[0]
        kept, skin = self.picture((0, 0, 0), through=.35, glows=1.0)
        self.assertGreater(float((found - kept)[skin][:, 0].mean()), .01)
        np.testing.assert_allclose(kept[skin], self.picture((0, 0, 0))[0][skin], atol=1e-5)


class InTheEngine(Traced):
    def test_places_drawn_by_opengl_lie_where_rays_meet_the_scene(self):
        from ashen_core import Renderer
        stage = ball_on_floor()
        with Renderer(192, 128, 1024, 1, lighting="raster", subframes=2, bloom=0, paths=2) as renderer:
            renderer.render(stage.scene, stage.view)
            self.assertEqual(renderer.device["paths"], 2)
            along = renderer._along
            where = along.tracer.layer("where")
            along.tracer.walk(0, 1, 1, eye=along.last_eye, fine=along.last_fine, debug=5)
            off = along.tracer.settle(1, False)[..., 0]
        solid = where[..., 3] > 0
        self.assertGreater(solid.mean(), .3)
        far = np.quantile(off[solid], [.5, .999, 1])
        print(f"\n  drawn against met, mm: median {far[0]:.4f}, 99.9 % {far[1]:.4f}, most {far[2]:.3f}", flush=True)
        self.assertLess(float(far[1]), .1)

    def test_paths_light_the_picture_and_keep_the_sky(self):
        stage = ball_on_floor()
        raster, _, _ = rendered(stage, 0)
        traced, device, where = rendered(stage, 64)
        self.assertEqual(device["paths"], 64)
        solid = where[::-1, :, 3] > 0
        self.assertGreater(np.abs(traced - raster)[solid].mean(), 1)
        sky = ~solid
        sky[1:] &= sky[:-1].copy()
        sky[:-1] &= sky[1:].copy()
        if sky.any():
            self.assertLess(float(np.abs(traced - raster)[sky].mean()), 2)

    def test_a_white_top_under_an_even_sky_is_as_bright_as_the_sky(self):
        from studio.direct import Stage
        made = Stage(0, 1)
        made.camera((0, -4, 1.6), (0, 0, .9), 40)
        made.light((-.6, -.8, -.02), power=1, ambient=.5, fog=0, horizon=(.5, .5, .5), zenith=(.5, .5, .5))
        made.add("box", "#ffffff", (0, 0, 0), (2, 2, .1), roughness=1)
        picture, _, where = rendered(made, 64)
        where = where[::-1]
        top = (np.abs(where[..., 2] - .1) < 1e-3) & (where[..., 3] > 0)
        sky = picture[:picture.shape[0] // 8]
        self.assertGreater(int(top.sum()), 500)
        self.assertLess(abs(float(np.median(picture[top])) / float(np.median(sky)) - 1), .05)

    def test_what_a_surface_hook_adds_shines_on_traced_surfaces(self):
        from studio.direct import shader
        stage = ball_on_floor()
        plain, _, where = rendered(stage, 16)
        hooked, _, _ = rendered(stage, 16, source=shader({"GLSL_SURFACE": "rgb += vec3(0.0, 0.3, 0.0);"}).encode())
        solid = where[::-1, :, 3] > 0
        self.assertGreater(float((hooked - plain)[solid][:, 1].mean()), 10)      # the light added shows over the light followed
        self.assertLess(float(np.abs(hooked - plain)[solid][:, 0].mean()), 3)

    def test_a_floor_can_mirror_less_and_stay_dull_where_its_hook_says(self):
        """A mirroring floor may be wet in places only, and a polished mirror washes out what lies on it."""
        from ashen_core import Renderer
        from studio.direct import Stage, shader, triangles
        stage = Stage(0, 1)
        stage.camera((0, -3, 1.4), (0, 0, .3), 40)
        stage.light((-.5, -.4, .75), power=1, ambient=.5, fog=0, horizon=(.55, .6, .7), zenith=(.2, .33, .6))
        stage.scene.reflection_z = 0.
        ground = triangles(np.array([[-4, -4, 0], [4, -4, 0], [4, 4, 0], [-4, 4, 0]], float), np.array([[0, 1, 2], [0, 2, 3]]))
        stage.add(ground, "#8c8478", name="ground", roughness=.8, reflection=1, shadow=False)

        def floor_(hook, most=None):
            with mock.patch.dict(os.environ, {} if most is None else {"ASHEN_PATHS_FLOOR_MIRROR": most}), \
                    Renderer(192, 128, 1024, 1, lighting="gi", gi_samples=2, subframes=4, bloom=0, paths=2,
                             source=shader({"GLSL_SURFACE": hook}).encode()) as renderer:
                renderer.render(stage.scene, stage.view)
                traced = renderer._along.tracer
                where, shares, colour = (traced.layer(name) for name in ("where", "shares", "colour"))
            solid = where[..., 3] > 0
            dry, wet = solid & (where[..., 0] < -.2), solid & (where[..., 0] > .2)
            self.assertGreater(min(int(dry.sum()), int(wet.sum())), 1000)
            return (shares[dry][:, 2], colour[dry][:, 3]), (shares[wet][:, 2], colour[wet][:, 3])

        patches = "mirrorWeight = p.x < 0. ? 0. : .9;"
        dry, wet = floor_(patches)                          # as ever: polished all over
        self.assertGreater(float(min(dry[0].min(), wet[0].min())), .19)
        dry, wet = floor_(patches, "0.01")
        self.assertLess(float(dry[0].max()), .0101)
        self.assertGreater(float(dry[1].min()), .7)         # as rough as it was given
        np.testing.assert_allclose(wet[0], .01, atol=1e-4)
        self.assertLess(float(wet[1].max()), .1)
        dry, wet = floor_("// nothing", "0.01")             # without a hook the whole floor is wet
        np.testing.assert_allclose(np.concatenate((dry[0], wet[0])), .01, atol=1e-4)
        self.assertLess(float(max(dry[1].max(), wet[1].max())), .1)

    def test_haze_lifts_what_is_dark_as_much_as_without_paths(self):
        from studio.direct import Stage
        lifts = []
        for paths in (32, 0):
            pictures = []
            for fog in (0, .2):
                stage = Stage(0, 1)
                stage.camera((0, -4, 1.6), (0, 0, .2), 40)
                stage.light((-.6, -.8, .4), power=1, ambient=.5, fog=fog, horizon=(.86, .7, .6), zenith=(.36, .47, .72))
                stage.add("box", "#101010", (0, 0, 0), (3, 3, .1), roughness=1)
                picture, _, where = rendered(stage, paths)
                pictures.append(picture[..., :3].astype(float))
                if paths:
                    where_ = where[::-1]
            box = (where_[..., 3] > 0) & (np.abs(where_[..., 2] - .1) < 1e-3)
            self.assertGreater(int(box.sum()), 500)
            lifts.append(float((pictures[1] - pictures[0])[box].mean()))
        self.assertGreater(lifts[1], 10)
        self.assertLess(abs(lifts[0] / lifts[1] - 1), .25, f"paths {lifts[0]:.1f}, without {lifts[1]:.1f}")

    def test_what_paths_cannot_follow_is_drawn_as_before_and_said(self):
        stage = ball_on_floor(glass=True)
        before, _, _ = rendered(stage, 0)
        with self.assertWarnsRegex(UserWarning, "glass"):
            after, device, _ = rendered(stage, 16)
        self.assertTrue(device["paths"].startswith("not used"))
        np.testing.assert_array_equal(before, after)

    def test_copies_and_scenes_that_rays_pass_by_are_drawn_as_before_and_said(self):
        from studio.direct import Stage
        for shadow, said in ((True, "crowds"), (False, "no surface")):
            stage = Stage(0, 1)
            stage.camera((0, -3, 1.4), (0, 0, .3), 40)
            stage.light((-.5, -.4, .75), power=1, ambient=.5, fog=0)
            stage.add("sphere", "#808080", (0, 0, .5), .5, shadow=shadow, traced=False)
            before, _, _ = rendered(stage, 0)
            with self.subTest(said), self.assertWarnsRegex(UserWarning, said):
                after, device, _ = rendered(stage, 16)
            self.assertTrue(device["paths"].startswith("not used"))
            np.testing.assert_array_equal(before, after)

    def test_a_moving_thing_is_followed_at_every_moment(self):
        """The structures are built anew for each pose of a shutter while earlier work may still be running."""
        from ashen_core import Renderer
        def pose(x):
            stage = ball_on_floor()
            stage.add("sphere", "#c04040", (x, -.4, .3), .2)
            return stage.scene, stage.view
        with Renderer(96, 64, 512, 1, lighting="gi", gi_samples=2, subframes=4, bloom=0, paths=8) as renderer:
            image = renderer.submit((pose(x) for x in (-.6, -.3, 0, .3)), 0)()
            self.assertEqual(renderer.device["paths"], 8)
        self.assertGreater(float(image[..., :3].mean()), 20)

    def test_a_wet_floor_mirrors_what_stands_on_it(self):
        from studio.direct import Stage
        def stage(reflection):
            made = Stage(0, 1)
            made.camera((0, -3, 1.0), (0, 0, .3), 40)
            made.light((0, -.3, .95), power=1, ambient=.5, fog=0, horizon=(.5, .5, .5), zenith=(.5, .5, .5))
            made.scene.reflection_z = 0.
            made.add("box", "#101010", (0, 0, -.1), (8, 8, .1), roughness=.3, reflection=reflection)
            made.add("sphere", "#ff2000", (0, 0, .4), .4, roughness=.6)
            return made
        dry, _, _ = rendered(stage(0), 64)
        wet, _, where = rendered(stage(1), 64)
        floor_ = (np.abs(where[::-1, :, 2]) < 1e-3) & (where[::-1, :, 3] > 0)
        # A dry floor shows a faint, soft image of the ball at a slant. A wet one shows it clearly.
        red = lambda image: float(np.quantile((image[..., 0] - image[..., 2])[floor_], .98))
        print(f"\n  red of the ball in the floor, dry {red(dry):.0f}, wet {red(wet):.0f}", flush=True)
        self.assertGreater(red(wet), 1.5 * red(dry) + 10)

    def test_a_grey_ball_in_the_sun_is_as_bright_as_without_paths(self):
        """Direct sunlight on a ball is the same law both ways. A black sky, no ambient and a sun that does not
        light the ground below leave only that."""
        from studio.direct import Stage
        stage = Stage(0, 1)
        stage.camera((0, -3, .5), (0, 0, .5), 30)
        stage.light((-.6, -.8, -.02), power=1.5, ambient=0, fog=0, horizon=(0, 0, 0), zenith=(0, 0, 0))
        stage.add("sphere", "#808080", (0, 0, .5), .5, roughness=.8)
        raster, _, _ = rendered(stage, 0, mode="raster")
        traced, _, where = rendered(stage, 128)
        kind = where[::-1, :, 3]
        lit = (kind > 0) & (raster.mean(-1) > 60)
        self.assertGreater(lit.sum(), 500)
        linear = lambda image: (image / 255.0) ** 2.2
        ratio = linear(traced)[lit].mean() / linear(raster)[lit].mean()
        print(f"\n  grey ball, paths / raster {ratio:.3f}", flush=True)
        self.assertAlmostEqual(float(ratio), 1.0, delta=.05)

    def test_the_mirrors_of_lips_and_oil_are_shares(self):
        for name in ("ASHEN_PATHS_LIP_MIRROR", "ASHEN_PATHS_OIL_MIRROR", "ASHEN_PATHS_FLOOR_MIRROR"):
            with mock.patch.dict(os.environ, {name: "2"}), self.assertRaisesRegex(ValueError, name):
                rendered(ball_on_floor(), 16)

    def test_the_mirror_of_skin_is_a_share(self):
        with mock.patch.dict(os.environ, {"ASHEN_PATHS_SKIN_MIRROR": "1.5"}), self.assertRaisesRegex(ValueError, "SKIN_MIRROR"):
            rendered(ball_on_floor(), 16)

    def test_a_thing_past_white_is_seen_as_film_sees_it(self):
        """With ASHEN_PATHS_SEEN=1 each path takes what paths did not trace as film takes a sample: past white there is
        little more to gain. A thin bright thing then has the same soft edge as without paths instead of a spark."""
        stage = ball_on_floor(dict(power=.3, ambient=.1, fog=0, horizon=(.02, .02, .03), zenith=(.01, .01, .02)), color="#202020")
        for k in range(5):
            stage.add("sphere", "#ffffff", (-.6 + .3 * k, -.9, .5), .015, emission=16)
        film = rendered(stage, 0, "raster", subframes=16)[0]
        plain = rendered(stage, 16, subframes=16)[0]
        with mock.patch.dict(os.environ, {"ASHEN_PATHS_SEEN": "1"}):
            seen = rendered(stage, 16, subframes=16)[0]
        sparks = (np.abs(plain - film).max(2) > 24) & (film.max(2) > 100)      # the edges of the bright dots
        self.assertGreater(int(sparks.sum()), 10)
        self.assertLess(float(np.abs(seen - film)[sparks].mean()), .4 * float(np.abs(plain - film)[sparks].mean()))

    def test_seen_as_film_changes_nothing_that_is_not_past_white(self):
        stage = ball_on_floor()
        plain = rendered(stage, 16)[0]
        for white in ("1", "1000"):
            with mock.patch.dict(os.environ, {"ASHEN_PATHS_SEEN": white}):
                np.testing.assert_array_equal(rendered(stage, 16)[0], plain)
        with mock.patch.dict(os.environ, {"ASHEN_PATHS_SEEN": "-1"}), self.assertRaisesRegex(ValueError, "SEEN"):
            rendered(stage, 16)

    def test_a_larger_number_lets_more_through(self):
        """ASHEN_PATHS_SEEN=4 takes a sample as the eye does only from four times white on."""
        stage = ball_on_floor(dict(power=.3, ambient=.1, fog=0, horizon=(.02, .02, .03), zenith=(.01, .01, .02)), color="#202020")
        for k in range(5):
            stage.add("sphere", "#ffffff", (-.6 + .3 * k, -.9, .5), .015, emission=16)
        pictures = [rendered(stage, 16, subframes=16)[0]]
        for white in ("4", "1"):
            with mock.patch.dict(os.environ, {"ASHEN_PATHS_SEEN": white}):
                pictures.append(rendered(stage, 16, subframes=16)[0])
        plain, four, one = (float(x.mean()) for x in pictures)
        self.assertLess(one, four)
        self.assertLess(four, plain)


if __name__ == "__main__":
    unittest.main()
