"""Parts of a pose that stay as they were stay on the card: they are neither made nor sent again, and the rows on the
card, the bounds and the pictures are those of a renderer that makes every pose anew."""
import os
import unittest
from unittest import mock

import numpy as np

CUBE = np.float32([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


def grid(n=40, side=4.0, height=0.0):
    """A floor of n×n squares, rows enough to tell whether they were sent."""
    from ashen_core import Mesh
    at = np.linspace(-side, side, n+1, dtype="f4")
    square = np.float32([(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]).astype(int)
    points = np.array([(at[i+a], at[j+b], height) for i in range(n) for j in range(n) for a, b in square], "f4")
    return Mesh(points, np.tile(np.float32([0, 0, 1]), (len(points), 1)))


def box():
    from ashen_core import Mesh
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (1, 5, 7), (1, 7, 3), (0, 2, 6), (0, 6, 4)]
    points = CUBE[np.array(faces)]*.5
    normals = np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return Mesh(points.reshape(-1, 3), np.repeat(normals, 3, 0))


def painted(shade=200):
    """A flat square with a picture on it."""
    from studio.model import Solid
    from studio.paint import Paint
    picture = np.zeros((4, 4, 4), "u1")
    picture[..., 3] = 255
    picture[::2, ::2, :3] = shade
    picture[1::2, 1::2, 1] = shade
    picture.setflags(write=False)
    positions = np.float32([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
    normals = np.tile(np.float32([0, 0, 1]), (4, 1))
    wrap = np.zeros((4, 3), "f4")
    wrap[:, :2] = [(0, 0), (1, 0), (1, 1), (0, 1)]
    wrap[:, 2] = np.full(4, 0xffffffff, "u4").view("f4")
    numbers = np.float32([1, 1, 1, 1, .6, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0])
    return Solid(positions, normals, wrap, np.uint32([0, 1, 2, 0, 2, 3]), Paint([picture, None, None, None], numbers))


class Still(unittest.TestCase):
    """Each test draws the same poses with a renderer that keeps parts and with one that does not."""

    def setUp(self):
        self.floor, self.cube, self.picture = grid(), box(), painted()
        self.mover = box()

    def renderer(self, mib=None, subframes=3):
        from ashen_core import Renderer
        with mock.patch.dict(os.environ, {} if mib is None else {"ASHEN_STILL_MIB": str(mib)}):
            if mib is None:
                os.environ.pop("ASHEN_STILL_MIB", None)
            renderer = Renderer(96, 64, 256, subframes=subframes)
        self.addCleanup(renderer.close)
        return renderer

    def pose(self, *parts):
        """A scene of (name, mesh, position, settings) and the camera that looks at it. Every pose is a new scene."""
        from ashen_core import Camera
        from studio.direct import Stage
        stage = Stage(1.3, 2)
        for name, mesh, position, settings in parts:
            stage.add(mesh, pos=position, name=name, **settings)
        return stage.scene, Camera.look_at((3, -6, 5), (0, 0, 0))

    def usual(self, x=0.0, **also):
        """A floor, a box and a picture that stay, and a box that moves."""
        return self.pose(("floor", self.floor, (0, 0, 0), also.get("floor", {})),
                         ("cube", self.cube, also.get("cube", (1, 1, .5)), {"color": also.get("color", "#cc4422")}),
                         ("picture", self.picture, (-1.5, 0, .02), {}),
                         ("mover", self.mover, (x-1, -1, .6), {}))

    def draw(self, renderer, frames):
        """The pictures of the frames, each a list of poses, and what every pose put on the card and cost."""
        from ashen_core import renderer as linux
        from studio import flatten
        loads, pictures, made, sent = [], [], [], []
        load, plain_buffer, plain_write = renderer._load, type(renderer.ctx).buffer, linux.gl.Buffer.write
        counting = []

        def buffer(ctx, data=None, **k):
            if counting and data is not None:
                sent.append(memoryview(data).nbytes)
            return plain_buffer(ctx, data, **k)

        def write(target, data, offset=0):
            if counting:
                sent.append(memoryview(data).nbytes)
            return plain_write(target, data, offset)

        def watched(geometry):
            if renderer._loaded is geometry:
                return load(geometry)
            stays = getattr(geometry, "stays", None)
            rows = None if stays else geometry.vertices.copy()
            extra = None if stays or geometry.extra is None else geometry.extra.copy()
            sent.clear()
            counting.append(True)
            try:
                load(geometry)
            finally:
                counting.clear()
            if stays:
                rows = np.frombuffer(renderer._buffers[0].read(), "f4")
                extra = np.frombuffer(renderer._still.buffers["extra"].read(), "f4") if "extra" in renderer._still.buffers else None
            loads.append(dict(rows=rows.tobytes(), extra=None if extra is None else extra.tobytes(), sent=sum(sent), made=sum(made),
                              spheres=None if geometry.spheres is None else geometry.spheres.tobytes()))
            made.clear()

        def counted(work):
            def run(chunk, *a, **k):
                made.append(len(chunk))
                return work(chunk, *a, **k)
            return run

        with mock.patch.object(renderer, "_load", watched), mock.patch.object(type(renderer.ctx), "buffer", buffer), \
                mock.patch.object(linux.gl.Buffer, "write", write), mock.patch.object(flatten, "_single", counted(flatten._single)), \
                mock.patch.object(flatten, "_copies", counted(flatten._copies)), mock.patch.object(flatten, "_swarm", counted(flatten._swarm)):
            for poses in frames:
                made.clear()
                pictures.append(renderer.expose(iter(poses() if callable(poses) else poses), 0.0))
        return pictures, loads

    def same(self, frames, subframes=3):
        """Draw with and without keeping, require the same bits and give what the keeping renderer did."""
        plain_pictures, plain = self.draw(self.renderer(0, subframes), frames)
        pictures, kept = self.draw(self.renderer(None, subframes), frames)
        self.assertEqual(len(kept), len(plain))
        for k, (a, b) in enumerate(zip(plain, kept)):
            for name in ("rows", "extra", "spheres"):
                self.assertTrue(a[name] == b[name], f"{name} of pose {k} differ")
        for k, (a, b) in enumerate(zip(plain_pictures, pictures)):
            np.testing.assert_array_equal(a, b, f"picture {k}")
        return plain, kept

    def rows(self, *meshes):
        return sum(len(m.positions) if getattr(m, "corners", None) is None else len(m.corners) for m in meshes)

    def test_still_parts_are_made_and_sent_once(self):
        frames = [[self.usual(0), self.usual(.4), self.usual(.8)], [self.usual(1.2), self.usual(1.6), self.usual(2.0)]]
        plain, kept = self.same(frames)
        everything = self.rows(self.floor, self.cube, self.picture, self.mover)
        self.assertEqual([load["made"] for load in plain], [everything]*6)
        # Only the box that moves is made again, in later subframes and in the next frame.
        self.assertEqual([load["made"] for load in kept], [everything]+[self.rows(self.mover)]*5)
        for load in kept[1:]:
            self.assertLess(load["sent"], plain[0]["sent"]/20)

    def test_what_is_written_into_a_mesh_shows(self):
        def poses():
            yield self.usual()
            self.floor.positions[:600, 2] += .4                     # the same array, written in place
            yield self.usual()
            self.picture.wrap[:, :2] *= .5                          # what only the buffer beside the rows holds
            yield self.usual()

        def frames():
            floor, picture = self.floor.positions.copy(), self.picture.wrap.copy()
            def again():
                self.floor.positions[:] = floor
                self.picture.wrap[:] = picture
                return poses()
            return [again]

        _, kept = self.same(frames())
        self.assertEqual([load["made"] for load in kept[1:]], [self.rows(self.floor), self.rows(self.picture)])

    def test_parts_come_go_and_change_places(self):
        floor, cube, other = ("floor", self.floor, (0, 0, 0), {}), ("cube", self.cube, (1, 1, .5), {}), ("other", self.mover, (-1, 1, .5), {})
        last = ("picture", self.picture, (-1.5, 0, .02), {})
        frames = [[self.pose(floor, cube, last), self.pose(floor, other, cube, last), self.pose(floor, last)],
                  [self.pose(floor, cube, last), self.pose(cube, floor, last), self.pose(floor, cube, last)],
                  [self.pose(floor, cube, other, last), self.pose(), self.pose(floor, cube, last)]]
        _, kept = self.same(frames)
        # A part that comes or goes moves the later ones, which are copied on the card.
        self.assertEqual(kept[1]["made"], self.rows(self.mover))
        self.assertEqual(kept[2]["made"], 0)
        # With as many rows as before, what stands elsewhere is made again.
        self.assertEqual(kept[4]["made"], self.rows(self.floor, self.cube))

    def test_places_colours_and_finishes_tell_parts_apart(self):
        frames = [[self.usual(), self.usual(cube=(1, 1.5, .5)), self.usual(color="#2244cc")],
                  [self.usual(floor={"roughness": .2}), self.usual(), self.usual(floor={"scale": 1.1})]]
        _, kept = self.same(frames)
        self.assertEqual(kept[1]["made"], self.rows(self.cube, self.mover)-self.rows(self.mover))
        self.assertEqual(kept[2]["made"], self.rows(self.cube))

    def test_pictures_keep_their_place_in_the_palette_and_their_finish(self):
        second = painted(90)

        def pose(mask=0, first=False):
            parts = [("floor", self.floor, (0, 0, 0), {}), ("picture", self.picture, (-1.5, 0, .02), {}), ("second", second, (1.5, 0, .02), {})]
            if first:
                parts[1:3] = parts[2:0:-1]          # the two pictures change places in the palette
            scene, camera = self.pose(*parts)
            for item in scene.objects[1:]:
                item.finish_mask = mask
            return scene, camera

        _, kept = self.same([[pose(), pose(), pose(mask=3)], [pose(mask=3), pose(), pose(first=True)]])
        self.assertEqual(kept[1]["made"], 0)
        self.assertEqual(kept[3]["made"], 0)               # a finish added to the rows is not added again

    def test_copies_in_a_swarm(self):
        places = np.float32([(-2, -2, .3), (0, 2, .3), (2, -2, .3)])

        def pose(shift=0.0, count=3, shadow=True):
            from ashen_core import Camera
            from studio.direct import Stage
            stage = Stage(1.3, 2)
            stage.add(self.floor, name="floor")
            stage.swarm(self.cube, places[:count]+[shift, 0, 0], scale=.5, color="#cc7722", name="crowd", shadow=shadow)
            stage.add(self.mover, pos=(0, 0, .6), name="mover")
            return stage.scene, Camera.look_at((3, -6, 5), (0, 0, 0))

        _, kept = self.same([[pose(), pose(), pose(.5)], [pose(.5), pose(.5, 2), pose(.5)]])
        self.assertEqual(kept[1]["made"], 0)
        self.assertEqual(kept[2]["made"], 3*self.rows(self.cube))
        # Copies that cast no shadow are left out where the camera does not see them, before any rows are made.
        _, kept = self.same([[pose(shadow=False), pose(shadow=False), pose(.5, shadow=False)]])
        self.assertEqual(kept[1]["made"], 0)

    def test_beside_a_living_sculpture(self):
        """Its corners share rows, which an index names, and its buffers are written over from pose to pose."""
        from studio.sculpt import Figure
        rng = np.random.default_rng(3)
        positions = rng.random((12, 3)).astype("f4")
        normals = np.tile(np.float32([0, 0, 1]), (12, 1))
        surface = np.tile(np.float32([.5, .4, .3, .5, 0, 0]), (12, 1))

        def skin(lift):
            mesh = Figure(positions+np.float32([0, 0, lift]), normals.copy(), surface.copy(), np.arange(12, dtype="u4").repeat(1))
            mesh.alive = 9
            return mesh

        def pose(lift, extra=False):
            parts = [("skin", skin(lift), (0, 0, .2), {}), ("floor", self.floor, (0, 0, 0), {}), ("cube", self.cube, (1, 1, .5), {})]
            return self.pose(*parts, *([("other", self.mover, (-1, 1, .5), {})] if extra else []))

        _, kept = self.same([[pose(0), pose(.1), pose(.2)], [pose(.3, True), pose(.4, True), pose(.5)]])
        sculpted = kept[0]["made"]-self.rows(self.floor, self.cube)
        self.assertEqual([load["made"] for load in kept[1:3]], [sculpted]*2)
        self.assertEqual(kept[4]["made"], sculpted)

    def test_what_cannot_be_told_is_made_every_time(self):
        marked = box()
        marked.note = True                                  # something this does not know of

        def pose():
            return self.pose(("floor", self.floor, (0, 0, 0), {}), ("marked", marked, (1, 0, .5), {}), ("far", self.cube, (200, 0, .5), {}))

        _, kept = self.same([[pose(), pose(), pose()]])
        self.assertEqual([load["made"] for load in kept[1:]], [self.rows(marked, self.cube)]*2)

    def test_a_pose_over_the_ceiling_is_drawn_as_before(self):
        large = grid(60)                                    # over 1 MiB of rows

        def pose():
            return self.pose(("floor", large, (0, 0, 0), {}))

        plain_pictures, plain = self.draw(self.renderer(0), [[pose(), pose(), pose()]])
        renderer = self.renderer(1)
        # Nothing is spent on telling the parts apart where none of them can be kept.
        with mock.patch("ashen_core.still._print", side_effect=AssertionError("a print was taken")):
            pictures, capped = self.draw(renderer, [[pose(), pose(), pose()]])
        self.assertEqual([load["made"] for load in capped], [load["made"] for load in plain])
        self.assertEqual(renderer._still.buffers, {})
        np.testing.assert_array_equal(pictures[0], plain_pictures[0])

    def test_where_nothing_stays_the_pose_goes_to_new_buffers(self):
        """Writing into a buffer that is still being drawn from can make the processor wait for the card."""
        renderer = self.renderer()
        held = []

        def pose(shift):
            held.append(renderer._still.buffers.get("vertices"))     # what the pose before it left
            return self.pose(("cube", self.cube, (shift, 0, .5), {}), ("other", self.mover, (shift, 2, .5), {}))

        self.draw(renderer, [lambda: (pose(x) for x in (0, 0, .5))])
        held.append(renderer._still.buffers["vertices"])
        self.assertIs(held[2], held[1])             # all of it stayed
        self.assertIsNot(held[3], held[2])          # none of it did

    def test_without_room_on_the_card_every_pose_is_made(self):
        renderer = self.renderer()
        plain_buffer = type(renderer.ctx).buffer

        def full(ctx, data=None, **k):
            if data is None and k.get("reserve", 0) > 10000:
                raise MemoryError("no room")
            return plain_buffer(ctx, data, **k)

        with mock.patch.object(type(renderer.ctx), "buffer", full):
            pictures, loads = self.draw(renderer, [[self.usual(0), self.usual(.4), self.usual(.8)]])
        plain_pictures, plain = self.draw(self.renderer(0), [[self.usual(0), self.usual(.4), self.usual(.8)]])
        self.assertEqual([load["made"] for load in loads], [load["made"] for load in plain])
        np.testing.assert_array_equal(pictures[0], plain_pictures[0])


if __name__ == "__main__":
    unittest.main()
