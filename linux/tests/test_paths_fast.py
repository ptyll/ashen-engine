"""Light along paths must not hand the G-buffer of every subframe through the processor, nor work out again for each pose
what stays between poses. Both only save time: the rays meet the same scene and are told the same about every dot."""
import unittest
from unittest import mock

import numpy as np

from test_paths import Traced, ball_on_floor

WIDTH, HEIGHT = 160, 112


class Counting:
    """numpy as engine.py sees it, counting how often it sorts the corners of parts."""

    def __init__(self):
        self.sorted = 0

    def __getattr__(self, name):
        return getattr(np, name)

    def unique(self, *a, **k):
        self.sorted += 1
        return np.unique(*a, **k)


def stage():
    made = ball_on_floor()
    picture = np.zeros((32, 48, 3), "u1")
    picture[:16], picture[16:] = (200, 40, 30), (30, 60, 200)
    picture.flags.writeable = False                 # as imported pictures are
    made.picture(picture, pos=(-.7, -.2, 0), width=.5)
    return made


class Fast(Traced):
    def renderer(self, subframes=4):
        from ashen_core.renderer import Renderer
        r = Renderer(WIDTH, HEIGHT, 512, 1, lighting="gi", gi_samples=2, subframes=subframes, bloom=0, paths=subframes)
        self.addCleanup(r.close)
        if r._along is None:
            self.skipTest(f"No paths here: {r.device.get('paths')}")
        return r

    def picture(self, r, made):
        made.scene._static_token = None                 # another pose of the same parts
        image = r.render(made.scene, made.view).copy()
        self.assertIsInstance(r.device["paths"], int, r.device["paths"])
        return np.asarray(image, int)[..., :3]

    @staticmethod
    def followed(r):
        """What the rays meet: for every corner of every part its attributes, and the masks of the parts."""
        along = r._along
        tracer = along.tracer
        along.upload()
        corners = tracer.indices.to_numpy().view("u4")[:3 * tracer.triangles]
        return ({name: getattr(tracer, name).to_numpy().view("f4").reshape(-1, 4)[corners]
                 for name in ("positions", "normals", "colours", "others")}, tracer.parts)

    def same_scene(self, a, b):
        (rows_a, parts_a), (rows_b, parts_b) = self.followed(a), self.followed(b)
        self.assertEqual(parts_a, parts_b)
        for name in rows_a:
            np.testing.assert_array_equal(rows_a[name], rows_b[name], err_msg=name)

    def drawn(self, r, made):
        """Draw once and give the G-buffer Vulkan holds and the one OpenGL drew, both of the last subframe."""
        from ashen_core.paths.engine import LAYERS, Along
        from ashen_core.renderer import AT
        with mock.patch.object(Along, "_gbuffer", autospec=True, side_effect=Along._gbuffer) as called:
            self.picture(r, made)
        along, main = r._along, called.call_args_list[-1].args[2]
        held, drew = {}, {}
        for k, (name, dtype) in enumerate(LAYERS):
            held[name] = along.tracer.layer(name)
            drew[name] = np.frombuffer(along.textures[k].read(), dtype).reshape(HEIGHT, WIDTH, 4).astype("f4")
        shift = main[AT.origin, :3].astype(float) - along.origin
        solid = drew["where"][..., 3] > 0
        if shift.any():
            drew["where"][solid, :3] += shift.astype("f4")
        self.assertGreater(solid.mean(), .2)
        return held, drew, shift

    def test_vulkan_holds_what_opengl_drew(self):
        held, drew, _ = self.drawn(self.renderer(), stage())
        for name in held:
            np.testing.assert_array_equal(held[name], drew[name], err_msg=name)

    def test_places_move_with_the_origin_of_the_scene(self):
        """The scene of a pose keeps its places near the eye of that pose. A subframe seen from another multiple of the
        grid gives its places moved by the difference."""
        from ashen_core.paths.engine import Along
        r = self.renderer()
        real = Along.gather

        def elsewhere(along, geometry, buffer=None):
            eye = along.eye
            along.eye = eye + (32.0, 0, 0)
            try:
                return real(along, geometry, buffer)
            finally:
                along.eye = eye

        with mock.patch.object(Along, "gather", elsewhere):
            held, drew, shift = self.drawn(r, stage())
        self.assertEqual(float(shift[0]), -32.0)
        for name in held:
            np.testing.assert_array_equal(held[name], drew[name], err_msg=name)

    def test_the_gbuffer_is_not_read_into_the_processor(self):
        import moderngl
        r, made = self.renderer(), stage()
        self.picture(r, made)
        ours = (r._along.target, r._along.sky_only)
        real, into = moderngl.Framebuffer.read, moderngl.Framebuffer.read_into
        with mock.patch.object(moderngl.Framebuffer, "read", autospec=True, side_effect=real) as read, \
                mock.patch.object(moderngl.Framebuffer, "read_into", autospec=True, side_effect=into) as read_into:
            self.picture(r, made)
        self.assertEqual(sum(call.args[0] in ours for call in read.call_args_list), 0)
        self.assertEqual(sum(call.args[0] in ours for call in read_into.call_args_list), 0)       # the card packs it
        self.assertRegex(r.device["paths_gbuffer"], "^(shared memory|copied: )")

    def test_what_stays_between_poses_is_worked_out_once(self):
        from ashen_core.paths import engine
        r, made = self.renderer(), stage()
        counting, real = Counting(), engine._linear
        with mock.patch.object(engine, "np", counting), \
                mock.patch.object(engine, "_linear", side_effect=real) as linear:
            self.picture(r, made)
            pictures = lambda: sum(np.ndim(call.args[0]) == 2 for call in linear.call_args_list)
            first = counting.sorted, pictures()
            self.picture(r, made)
            self.picture(r, made)
        self.assertGreater(first[0], 0)
        self.assertGreater(first[1], 0, "no part of this stage is painted")
        self.assertEqual((counting.sorted, pictures()), first)
        self.same_scene(r, self.fresh(made))

    def fresh(self, made):
        r = self.renderer()
        self.picture(r, made)
        return r

    def test_another_layout_is_laid_out_again(self):
        r, made = self.renderer(), stage()
        self.picture(r, made)
        made.add("sphere", "#c04040", (.7, -.4, .2), .2)                    # one part more
        self.picture(r, made)
        self.same_scene(r, self.fresh(made))
        made.scene.objects[-1].casts_shadow = False                         # the same corners under another mask
        self.picture(r, made)
        self.same_scene(r, self.fresh(made))
        made.scene.objects.pop(0)                                           # other corners
        self.picture(r, made)
        self.same_scene(r, self.fresh(made))


if __name__ == "__main__":
    unittest.main()
