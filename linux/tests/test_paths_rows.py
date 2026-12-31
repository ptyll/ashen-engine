"""Parts the card bends, followed along paths from the rows it draws (ASHEN_PATHS_CARD=1). See paths/rows.slang.

The same picture is made twice: with the parts bent on this side and followed from them, and with the parts bent on the
card and followed from the rows the card holds. Both must give the same scene to the rays and nearly the same picture."""
import os
import unittest
from unittest import mock

import numpy as np

from test_sculpt import BENT, STALK, Sculpted

WIDTH, HEIGHT = 160, 120
# The card bends in float32 and differs from the other side in the last bits, so a ray may meet an edge a hair apart.
MEAN, FAR = .3, 6        # of 255, the mean difference and that of the 99.9th percentile


class PathsRows(Sculpted):
    @classmethod
    def setUpClass(cls):
        from ashen_core.paths import availability
        usable, why = availability()
        if not usable:
            raise unittest.SkipTest(f"Light along paths cannot run here: {why}")
        super().setUpClass()
        cls.made.at(1.3, pose=BENT)             # ties the parts to the bones
        rng = np.random.default_rng(3)
        for name, most in (("fur", .5), ("collar", .1), ("strap", .1)):
            mesh = cls.made.meshes[name]
            cls.addClassCleanup(setattr, mesh, "bind", mesh.bind)       # the sculpture is built once for all tests
            bind = mesh.bind.copy()
            bind["loose"] = np.where(rng.random(len(bind)) < .3, 0, .4*rng.random(len(bind)))
            bind["fall"] = rng.uniform(.004, most, len(bind))
            bind["own"] = rng.integers(0, 65536, len(bind))
            mesh.bind = bind

    def renderer(self, card, follow=True, subframes=1, paths=4, skin=False):
        from ashen_core import cardhair
        from ashen_core.renderer import Renderer
        few = mock.patch.object(cardhair, "FACES", 100)
        few.start()
        self.addCleanup(few.stop)
        env = {"ASHEN_CARD_FACES": "1" if card else "", "ASHEN_CARD_HAIR": "1" if card else "",
               "ASHEN_PATHS_CARD": "1" if follow else "", "ASHEN_CARD_FROM": "",
               "ASHEN_CARD_SKIN": "1" if skin else "", "ASHEN_CARD_SHAPES": "1" if skin else ""}
        with mock.patch.dict(os.environ, env):
            r = Renderer(WIDTH, HEIGHT, 512, 1, lifelike=True, paths=paths, lighting="gi", gi_samples=2,
                         subframes=subframes, bloom=0)
        self.addCleanup(r.close)
        if card and r._card is None:
            self.skipTest("This OpenGL has no compute shaders")
        if r._along is None:
            self.skipTest(f"No paths here: {r.device.get('paths')}")
        return r

    def test_paths_can_light_the_figures_alone(self):
        """With ASHEN_PATHS_FIGURES=1 all but the figures is drawn exactly as without paths."""
        from ashen_core.renderer import Renderer
        stage = self.stage()
        stage.add("box", "#8c8478", (0, .2, -.06), (2, 2, .1), name="ground", roughness=.8)
        stage.camera((0, -.5, .16), (0, 0, .1), 30)          # close enough for the skin to fill some dots
        pictures = {}
        for name, paths, env in (("without", 0, ""), ("full", 8, ""), ("figures", 8, "1")):
            with mock.patch.dict(os.environ, {"ASHEN_PATHS_FIGURES": env}), \
                    Renderer(WIDTH, HEIGHT, 512, 1, lifelike=True, paths=paths, lighting="gi", gi_samples=2,
                             subframes=4, bloom=0) as r:
                stage.scene._static_token = None
                pictures[name] = np.asarray(r.render(stage.scene, stage.view), int)[..., :3].copy()
                if env:
                    self.assertEqual(r.device["paths"], 8)
                    kinds = r._along.tracer.layer("where")[::-1, :, 3]
        changed = np.abs(pictures["figures"] - pictures["without"]).max(-1)
        near = np.zeros(kinds.shape, bool)          # the figure moves and the view jitters between subframes
        for y, x in np.argwhere(kinds >= 1.5):
            near[max(0, y-4):y+5, max(0, x-4):x+5] = True
        self.assertGreater(int((kinds >= 1.5).sum()), 200)
        self.assertGreater(int((~near).sum()), 2000)
        self.assertEqual(int(changed[~near].max()), 0)
        self.assertGreater(int(np.abs(pictures["full"] - pictures["without"]).max(-1)[~near].max()), 4)
        inside = kinds >= 1.5
        apart = lambda a, b: float(np.abs(pictures[a] - pictures[b])[inside].mean())
        self.assertGreater(apart("figures", "without"), 1)
        self.assertLess(apart("figures", "full"), apart("figures", "without"))

    def test_a_dot_at_the_edge_of_a_figure_is_no_brighter_than_its_two_sides(self):
        """With ASHEN_PATHS_FIGURES=1 a figure covers the dots along its edge only in part. What paths found there is
        taken as the eye does before it is weighed by that part, or a bright edge would burn out to white."""
        from ashen_core.renderer import Renderer
        stage = self.stage()
        stage.add("box", "#808080", (0, .35, .1), (2, .1, 1), name="wall", roughness=.9)
        stage.camera((0, -.5, .16), (0, 0, .1), 30)
        stage.light((-.3, -.9, .35), power=25, ambient=.3, fog=0)     # both sides well past white
        pictures = {}
        for name, paths, env in (("without", 0, ""), ("full", 32, ""), ("figures", 32, "1")):
            with mock.patch.dict(os.environ, {"ASHEN_PATHS_FIGURES": env, "ASHEN_PATHS_SEEN": "2.4" if paths else ""}), \
                    Renderer(WIDTH, HEIGHT, 512, 1, lifelike=True, paths=paths, lighting="gi", gi_samples=2,
                             subframes=8, bloom=0) as r:
                stage.scene._static_token = None
                pictures[name] = np.asarray(r.render(stage.scene, stage.view), int)[..., :3].copy()

        def around(picture):        # the brightest within one dot, for the noise of paths and the jitter of views
            wide = np.pad(picture, ((1, 1), (1, 1), (0, 0)), mode="edge")
            return np.max([wide[y:y + HEIGHT, x:x + WIDTH] for y in range(3) for x in range(3)], axis=0)

        over = pictures["figures"] - np.maximum(around(pictures["without"]), around(pictures["full"]))
        self.assertLess(int((over.max(-1) > 16).sum()), 5)

    def test_the_gbuffer_tells_what_glows_through_thin_skin(self):
        """What OpenGL finds to come through skin from a sun behind it goes to the paths with the G-buffer."""
        from ashen_core.renderer import Renderer
        from studio.bones import Bent
        from studio.direct import Stage
        mesh = self.made.at(1.3, pose=BENT)[0]["skin"]
        stage = Stage(1.3, 2)
        flat = Bent(mesh.rest, None, mesh.bones.copy(), (mesh.rest.positions[:64], mesh.rest.bind[:64]))
        stage.add(flat, name="skin", scale=(1, .03, 1))      # about as thin as the rim of an ear
        stage.camera((0, -.3, .15), (0, 0, .12), 30)
        found = {}
        for name, sun in (("behind", (.25, .9, .35)), ("before", (-.3, -.9, .35))):
            stage.light(sun, power=1, ambient=.5, fog=0)
            with mock.patch.dict(os.environ, {"ASHEN_PATHS_FIGURES": "1"}), \
                    Renderer(WIDTH, HEIGHT, 512, 1, lifelike=True, paths=8, subframes=4, bloom=0) as r:
                self.picture(r, stage)
                skin = r._along.tracer.layer("where")[..., 3] == 2.0
                self.assertGreater(int(skin.sum()), 1000)
                found[name] = r._along.tracer.layer("shares")[skin][:, [0, 1, 3]].mean(0)
        self.assertGreater(float(found["behind"][0]), .01)
        self.assertGreater(float(found["behind"][0]), 5 * float(found["behind"][1]))     # red gets furthest
        self.assertLess(float(found["before"][0]), .002)

    def test_what_a_surface_hook_adds_to_the_shine_of_skin_reaches_the_paths(self):
        """A shot may let ears glow or down catch the sun by adding to `sheen`. The paths take what shows without them:
        with screen passes the hook runs twice and both additions show, in a plain film none does."""
        from ashen_core.renderer import Renderer
        from studio.bones import Bent
        from studio.direct import Stage, shader
        mesh = self.made.at(1.3, pose=BENT)[0]["skin"]
        stage = Stage(1.3, 2)
        stage.add(Bent(mesh.rest, None, mesh.bones.copy(), (mesh.rest.positions[:64], mesh.rest.bind[:64])), name="skin")
        stage.camera((0, -.3, .15), (0, 0, .12), 30)
        stage.light((-.3, -.9, .35), power=1, ambient=.5, fog=0)
        hook = "#if ASHEN_LIFE == 1\n  sheen += vec3(0.0, 0.3, 0.0);\n#endif\n"
        for lighting, adds in (("gi", .6), ("raster", 0.0)):
            with self.subTest(lighting=lighting):
                own = []
                for body in ("", hook):
                    with mock.patch.dict(os.environ, {"ASHEN_PATHS_FIGURES": "1"}), \
                            Renderer(WIDTH, HEIGHT, 512, 1, lifelike=True, lighting=lighting, gi_samples=2, paths=8,
                                     subframes=4, bloom=0, source=shader({"GLSL_SURFACE": body}).encode()) as r:
                        self.picture(r, stage)
                        skin = r._along.tracer.layer("where")[..., 3] == 2.0
                        self.assertGreater(int(skin.sum()), 1000)
                        own.append(r._along.tracer.layer("own")[skin][:, :3].mean(0))
                np.testing.assert_allclose(own[1] - own[0], (0, adds, 0), atol=.02)

    def stage(self, pose=BENT, gust=(3, 1, 0), shift=0.0):
        from studio.bones import Bent
        from studio.direct import Stage
        stage = Stage(1.3, 2)
        stage.light((-.5, -.4, .75), power=1, ambient=.5, fog=0)
        for name, mesh in self.made.at(1.3, pose=pose)[0].items():
            bones = mesh.bones.copy()
            bones[:, 14, :3] = gust
            posed = Bent(mesh.rest, None, bones, (mesh.rest.positions[:64], mesh.rest.bind[:64]))
            stage.add(posed, pos=(shift, 0, 0), name=name)
        stage.camera((0, -1.0, .25), (0, 0, .12), 30)
        return stage

    def picture(self, r, stage):
        stage.scene._static_token = None
        image = r.render(stage.scene, stage.view).copy()
        self.assertIsInstance(r.device["paths"], int, r.device["paths"])
        return np.asarray(image, float)[..., :3]

    @staticmethod
    def followed(r):
        """What the rays meet: for every corner of every part, its attributes, and the masks of the parts."""
        along = r._along
        tracer = along.tracer
        along.upload()
        corners = tracer.indices.to_numpy().view("u4")[:3 * tracer.triangles]
        rows = {name: getattr(tracer, name).to_numpy().view("f4").reshape(-1, 4)[corners] for name in
                ("positions", "normals", "colours", "others")}
        return rows, tracer.parts

    def test_off_unless_asked_for(self):
        stage = self.stage()
        r = self.renderer(True, follow=False)
        with self.assertWarnsRegex(UserWarning, "ASHEN_PATHS_CARD"):
            r.render(stage.scene, stage.view)
        self.assertTrue(r.device["paths"].startswith("not used"))

    def test_the_rays_meet_the_same_scene(self):
        stage = self.stage()
        usual, card = self.renderer(False), self.renderer(True)
        self.picture(usual, stage)
        self.picture(card, stage)
        self.assertGreater(card._along.from_card, 0)
        self.assertEqual(usual._along.from_card, 0)
        (a, parts_a), (b, parts_b) = self.followed(usual), self.followed(card)
        self.assertEqual(parts_a, parts_b)               # no part is missing
        np.testing.assert_allclose(b["positions"][:, :3], a["positions"][:, :3], rtol=0, atol=2e-5)
        np.testing.assert_allclose(b["normals"][:, :3], a["normals"][:, :3], rtol=0, atol=2e-3)
        np.testing.assert_array_equal(b["normals"][:, 3], a["normals"][:, 3])          # kinds
        np.testing.assert_allclose(b["colours"], a["colours"], rtol=0, atol=1e-6)
        np.testing.assert_allclose(b["others"], a["others"], rtol=0, atol=1e-6)

    def test_the_picture_is_nearly_the_same(self):
        stage = self.stage()
        pictures = [self.picture(self.renderer(on, paths=16), stage) for on in (False, True)]
        difference = np.abs(pictures[0] - pictures[1])
        print(f"\n  rows of the card against of this side: mean {difference.mean():.3f}, "
              f"99.9 % {np.percentile(difference, 99.9):.2f}, most {difference.max():.0f}", flush=True)
        self.assertLess(difference.mean(), MEAN)
        self.assertLess(np.percentile(difference, 99.9), FAR)

    def test_every_moment_of_the_shutter_follows_its_own_rows(self):
        usual, card = self.renderer(False, subframes=4, paths=8), self.renderer(True, subframes=4, paths=8)
        poses = [self.stage(pose={"neck": [0, a, 0]}, shift=.02 * k) for k, a in enumerate((30, 40, 50, 60))]
        pictures = [np.asarray(r.submit(((s.scene, s.view) for s in poses), 0)(), float)[..., :3] for r in (usual, card)]
        difference = np.abs(pictures[0] - pictures[1])
        self.assertLess(difference.mean(), MEAN)
        self.assertLess(np.percentile(difference, 99.9), FAR)
        (a, _), (b, _) = self.followed(usual), self.followed(card)
        np.testing.assert_allclose(b["positions"][:, :3], a["positions"][:, :3], rtol=0, atol=2e-5)

    def test_rows_written_again_on_the_card_are_followed(self):
        """What fills the rows in between poses on the card, such as a span, says so with rows_changed."""
        stage = self.stage()
        r = self.renderer(True)
        self.picture(r, stage)
        before, _ = self.followed(r)
        r._make_current()
        buffer = r._refilled["vertices"]
        rows = np.frombuffer(buffer.read(), "f4").reshape(-1, r._along.layout[1]).copy()
        rows[:, 0] += .25
        buffer.write(rows)
        r._along.rows_changed(r._loaded, buffer)
        after, _ = self.followed(r)
        np.testing.assert_allclose(after["positions"][:, :3] - before["positions"][:, :3], np.tile((.25, 0, 0), (len(before["positions"]), 1)),
                                   rtol=0, atol=2e-6)

    def test_a_span_is_followed_at_each_of_its_times(self):
        """A span fills in the rows on the card, at every time the paths must meet what is drawn there."""
        times, between = (-.5, 0, .5), (-.375, -.125, .125, .375)
        pose = lambda u: self.stage(pose={"neck": [0, 45 + 10 * u, 0]})
        for card in (False, True):
            with self.subTest(card=card):
                usual, r = self.renderer(card, subframes=4, paths=8), self.renderer(card, subframes=4, paths=8)
                if r.ctx.version_code < 430:
                    self.skipTest("This OpenGL has no compute shaders")
                exact = [pose(u) for u in between]
                for s in exact:
                    s.scene._static_token = object()
                wanted = np.asarray(usual.submit(((s.scene, s.view) for s in exact), 0)(), float)[..., :3]
                poses = [pose(u) for u in times]
                for s in poses:
                    s.scene._static_token = object()
                span = r.span([(s.scene, s.view) for s in poses], times)
                got = np.asarray(r.submit(((span.at(u), None) for u in between), 0)(), float)[..., :3]
                self.assertIsInstance(r.device["paths"], int, r.device["paths"])
                difference = np.abs(got - wanted)
                print(f"\n  span against poses, card {card}: mean {difference.mean():.3f}, "
                      f"99.9 % {np.percentile(difference, 99.9):.2f}", flush=True)
                self.assertLess(difference.mean(), MEAN)
                # What the rays meet are the rows that were drawn last, to the bit.
                r._make_current()
                rows = np.frombuffer(r._buffers[0].read(), "f4").reshape(-1, r._along.layout[1])
                (got_rows, parts), tracer = self.followed(r), r._along.tracer
                corners = tracer.indices.to_numpy().view("u4")[:3 * tracer.triangles]
                drawn = rows[corners, :3] - r._along.origin.astype("f4")
                np.testing.assert_array_equal(got_rows["positions"][:, :3], drawn)
                self.followed(usual)
                self.assertEqual(parts, usual._along.tracer.parts)

    def test_the_gbuffer_tells_lips_and_oil_of_skin_only(self):
        r = self.renderer(False, subframes=4, paths=8)
        stage = self.stage()
        stage.scene.objects = [o for o in stage.scene.objects if o.known_as == "skin"]     # nothing hides it
        stage.camera((0, -.45, .2), (0, 0, .12), 30)
        self.picture(r, stage)
        tracer = r._along.tracer
        kind, told = tracer.layer("where")[..., 3], tracer.layer("round")[..., 2:]
        skin = np.abs(kind - 2) < .01
        self.assertGreater(int(skin.sum()), 200)
        np.testing.assert_array_equal(told[~skin], 0)
        self.assertTrue(np.isin(told[..., 1], (0, 1)).all())                 # this sample takes the oil, or does not
        self.assertGreater(float(told[skin][:, 1].mean()), 0)
        self.assertTrue(((told[..., 0] >= 0) & (told[..., 0] <= 1)).all())

    def test_the_down_of_skin_can_catch_more_of_the_sun(self):
        pictures = []
        for share in (None, "1", "8"):
            with mock.patch.dict(os.environ, {"ASHEN_PATHS_SKIN_FUZZ": share or ""}):
                r = self.renderer(False, subframes=4, paths=8)
                stage = self.stage()
                stage.scene.objects = [o for o in stage.scene.objects if o.known_as == "skin"]
                stage.camera((0, -.45, .2), (0, 0, .12), 30)
                pictures.append(self.picture(r, stage))
        np.testing.assert_array_equal(pictures[1], pictures[0])
        self.assertGreater(float(pictures[2].mean()), float(pictures[0].mean()) + .05)
        with mock.patch.dict(os.environ, {"ASHEN_PATHS_SKIN_FUZZ": "9"}), self.assertRaisesRegex(ValueError, "SKIN_FUZZ"):
            self.picture(self.renderer(False), self.stage())

    def test_skin_bent_on_the_card_is_followed_too(self):
        """With ASHEN_CARD_SKIN the card bends skin as well and only the rows around the eyes come back."""
        stage = self.stage()
        usual, without, card = self.renderer(False), self.renderer(True), self.renderer(True, skin=True)
        pictures = [self.picture(r, stage) for r in (usual, without, card)]
        self.assertGreater(card._along.from_card, without._along.from_card, "the skin was not taken by the card")
        difference = np.abs(pictures[2] - pictures[0])
        print(f"\n  skin on the card against of this side: mean {difference.mean():.3f}, "
              f"99.9 % {np.percentile(difference, 99.9):.2f}", flush=True)
        self.assertLess(difference.mean(), MEAN)
        self.assertLess(np.percentile(difference, 99.9), FAR)
        (a, parts_a), (b, parts_b) = self.followed(usual), self.followed(card)
        self.assertEqual(parts_a, parts_b)
        np.testing.assert_allclose(b["positions"][:, :3], a["positions"][:, :3], rtol=0, atol=2e-5)
        np.testing.assert_array_equal(b["normals"][:, 3], a["normals"][:, 3])
        np.testing.assert_allclose(b["colours"], a["colours"], rtol=0, atol=2e-3)
        np.testing.assert_allclose(b["others"], a["others"], rtol=0, atol=2e-3)


if __name__ == "__main__":
    unittest.main()
