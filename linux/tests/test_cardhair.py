"""Hair and what has faces, bent on the card, must look as bent the usual way, and give the same every time."""
from copy import copy
from types import SimpleNamespace
import os
import unittest
import weakref
from unittest import mock

import moderngl
import numpy as np

from test_sculpt import BENT, STALK, Sculpted


class CardHair(Sculpted):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # Fur lies close. Let locks of it hang loose and long, as the hair of a person does.
        cls.made.at(1.3, pose=BENT)         # ties the fur to the bones
        fur = cls.made.meshes["fur"]
        bind, rng = fur.bind.copy(), np.random.default_rng(3)
        bind["loose"] = np.where(rng.random(len(bind)) < .1, 0, rng.random(len(bind)))
        bind["fall"] = rng.uniform(.004, .5, len(bind))
        bind["own"] = rng.integers(0, 65536, len(bind))
        fur.bind = bind

    def renderer(self, card):
        from ashen_core.renderer import Renderer
        with mock.patch.dict(os.environ, {"ASHEN_CARD_HAIR": "1" if card else ""}):
            r = Renderer(160, 120, 512, lifelike=True)
        self.addCleanup(r.close)
        if card and r._card is None:
            self.skipTest("This OpenGL has no compute shaders")
        return r

    def stage(self, pose=BENT, gust=(3, 1, 0), turn=None, dot=None, more=()):
        """The sculpture in a pose, its hair blown by `gust` and swinging behind the bones."""
        from studio.bones import Bent
        from studio.direct import Stage
        stage = Stage(1.3, 2)
        for name, mesh in [*self.made.at(1.3, pose=pose)[0].items(), *dict(more).items()]:
            bones = mesh.bones.copy()
            bones[:, 14, :3] = gust
            bones[:, 4:13, 3] += np.tile(np.float32([.01, -.006, .004]), 3)*np.repeat(np.float32([1, 2, 3]), 3)
            posed = Bent(mesh.rest, None, bones, (mesh.rest.positions[:64], mesh.rest.bind[:64]))
            stage.add(posed if dot is None else posed.seen(dot), name=name)
        if turn is not None:
            for item in stage.scene.objects:
                item.transform, item.position = turn, np.array([.3, -.2, .1])
        return stage

    def rows(self, r, stage):
        """The rows the card holds for drawing, what goes beside them and the balls around the parts."""
        stage.scene._static_token = object()
        r._make_current()
        geometry = r._geometry(stage.scene, True, stage.view)
        spheres, kinds = geometry.spheres.copy(), sorted(geometry.life)
        r._load(geometry)
        rows = np.frombuffer(r._refilled["vertices"].read(), "f4").copy()
        still = np.frombuffer(r._refilled["still"].read(), "f4").reshape(-1, 4).copy()
        return rows.reshape(len(still), -1), still, spheres, kinds

    def close(self, a, b):
        rows, still, spheres, kinds = a
        self.assertEqual(kinds, b[3])
        self.assertEqual(rows.shape, b[0].shape)
        np.testing.assert_allclose(b[0][:, :3], rows[:, :3], rtol=0, atol=2e-5)        # metres
        np.testing.assert_allclose(b[0][:, 3:6], rows[:, 3:6], rtol=0, atol=2e-3)
        np.testing.assert_array_equal(b[0][:, 6:], rows[:, 6:])
        np.testing.assert_allclose(b[1], still, rtol=0, atol=2e-5)
        np.testing.assert_allclose(b[2], spheres, rtol=0, atol=2e-5)

    def test_it_is_off_unless_asked_for(self):
        r = self.renderer(False)
        self.assertIsNone(r._card)

    def test_a_context_with_compute_shaders_is_asked_for(self):
        """Some drivers give exactly the version that is asked for, and 4.1 has no compute shaders."""
        from ashen_core import renderer
        usual = renderer.create_standalone_context
        for on, refused, expected in ((False, 0, [410]), (True, 0, [430]), (True, 430, [430, 410])):
            asked = []

            def made(require):
                asked.append(require)
                if require == refused:
                    raise RuntimeError("This card has no such version")
                return usual(require=require)

            with mock.patch.object(renderer, "create_standalone_context", made):
                self._asks(on)
            self.assertEqual(asked, expected)

    def _asks(self, on):
        from ashen_core.renderer import Renderer
        with mock.patch.dict(os.environ, {"ASHEN_CARD_HAIR": "1" if on else ""}):
            self.addCleanup(Renderer(160, 120, 512, lifelike=True).close)

    def test_the_hair_of_this_sculpture_hangs_and_swings(self):
        """Else the tests below would not reach the hanging."""
        bind = self.made.meshes["fur"].bind
        self.assertGreater(((bind["loose"] > 0) & (bind["fall"] > 0)).mean(), .5)
        usual = self.renderer(False)
        self.assertFalse(np.array_equal(self.rows(usual, self.stage())[0], self.rows(usual, self.stage(gust=(-3, 0, 0)))[0]))

    def test_the_card_gives_the_rows_of_the_usual_way(self):
        from ashen_core import cardhair
        usual, card = self.renderer(False), self.renderer(True)
        turn = np.array([[0, -1.2, 0], [1.2, 0, 0], [0, 0, 1.2]])
        for settings in (dict(), dict(pose={"neck": [20, -40, 10]}, gust=(-8, 0, 2), turn=turn)):
            expected = self.rows(usual, self.stage(**settings))
            with mock.patch.object(cardhair.CardHair, "run", autospec=True, side_effect=cardhair.CardHair.run) as used:
                got = self.rows(card, self.stage(**settings))
            self.assertTrue(used.called)
            self.close(expected, got)

    def test_the_card_is_told_before_the_lids_are_found(self):
        """It works while this side finds the lids and makes its own rows, and is told only once. A driver may hold commands
        back until it is asked to send them."""
        from ashen_core import cardhair, openness
        card, seen = self.renderer(True), []
        lidded, start = openness.lidded, cardhair.CardHair.start

        def found(scene, *card):
            seen.append("lids")
            return lidded(scene, *card)

        def told(*args):
            seen.append("card")
            return start(*args)

        with mock.patch.object(openness, "lidded", found), mock.patch.object(cardhair.CardHair, "start", told), \
                mock.patch.object(cardhair, "_sent", lambda: seen.append("sent")):
            self.rows(card, self.stage())
        self.assertEqual(seen, ["card", "sent", "lids"])

    def test_telling_the_card_early_gives_the_same_rows(self):
        from ashen_core import deform
        early, late = self.renderer(True), self.renderer(True)
        turn = np.array([[0, -1.2, 0], [1.2, 0, 0], [0, 0, 1.2]])
        for settings in (dict(), dict(pose={"neck": [20, -40, 10]}, gust=(-8, 0, 2), turn=turn)):
            got = self.rows(early, self.stage(**settings))
            with mock.patch.object(deform.Spread, "ahead", lambda *args, **kwargs: []):
                expected = self.rows(late, self.stage(**settings))
            self.assertEqual(got[3], expected[3])
            for a, b in zip(got[:3], expected[:3]):
                self.assertEqual(a.tobytes(), b.tobytes())

    def test_rows_the_card_makes_are_not_measured_here(self):
        """The card gives the ends of its parts, so their rows here, which nothing fills, are not looked through."""
        from ashen_core import renderer
        r, usual = self.renderer(True), self.renderer(False)
        measured, whole, jobs, run = [], renderer._bounds, [], r._card.run

        def bounds(vertices, starts):
            measured.append(len(vertices))
            return whole(vertices, starts)

        def ran(some, wide):
            jobs.extend(some)
            return run(some, wide)

        with mock.patch.object(renderer, "_bounds", bounds), mock.patch.object(r._card, "run", ran):
            got = self.rows(r, self.stage())
        self.assertTrue(jobs)
        self.assertEqual(sum(measured), len(got[0])-sum(job["rows"] for job in jobs))
        self.close(self.rows(usual, self.stage()), got)

    def test_the_same_again_is_the_same_to_the_last_bit_and_a_change_is_seen(self):
        card = self.renderer(True)
        first = self.rows(card, self.stage())
        again = self.rows(card, self.stage())
        for a, b in zip(first[:3], again[:3]):
            self.assertEqual(a.tobytes(), b.tobytes())
        for other in (dict(gust=(-3, 0, 0)), dict(pose={"neck": [0, 49, 0]})):      # other bones
            self.assertFalse(np.array_equal(self.rows(card, self.stage(**other))[0], first[0]))
        # Other rows at rest: what the card holds from before must not come back.
        usual = self.renderer(False)
        fur = self.made.meshes["fur"]
        old = fur.positions
        self.addCleanup(setattr, fur, "positions", old)
        fur.positions = old*np.float32(1.05)
        changed = self.rows(card, self.stage())
        self.assertFalse(np.array_equal(changed[0], first[0]))
        self.close(self.rows(usual, self.stage()), changed)

    def moved(self):
        """The part whose points a new shape of a film frame moves."""
        return "fur"

    def test_new_points_upload_only_what_moves(self):
        """A new shape of the hair in each frame gives new points and normals. The rest of each row stays on the card."""
        from studio.shapes import Formed
        usual, card = self.renderer(False), self.renderer(True)
        name = self.moved()
        base = self.made.meshes[name]

        def shaped(much):
            step = np.asarray(base.positions, "f4")*np.float32(much)
            return Formed(base, [(1., np.arange(len(step)), step, np.zeros_like(step), None)])

        def put(mesh):
            self.made.meshes[name] = mesh
            self.made.last = (None, None)

        self.addCleanup(put, base)
        put(shaped(.01))
        self.rows(card, self.stage())
        first = card._card.held
        put(shaped(.02))
        moved = self.rows(card, self.stage())
        self.assertLessEqual(card._card.held-first, .3*first)
        self.close(self.rows(usual, self.stage()), moved)
        held = card._card.held
        for _ in range(2):
            self.made.last = (None, None)
            self.rows(card, self.stage())
        self.assertEqual(card._card.held, held, "the next poses of the same shape upload nothing")
        for much in (.03, .04, .05):
            put(shaped(much))
            self.rows(card, self.stage())
        self.assertLessEqual(card._card.held, held+(held-first), "old shapes do not stay on the card")

    def curves(self, mesh, K):
        """The part's points as pairs beside n curves of K points."""
        p = np.asarray(mesh.positions, "f4")
        return ((p[0::2]+p[1::2])/2).reshape(-1, K, 3)

    def ring(self, mesh):
        """How many points a strand of the part has."""
        return int(np.argmax(mesh.surface[2::2, 3] == 0)+1)

    def strands(self, much, base=None):
        """The part in the shape of a film frame: every curve waves to the side, the farther along the more."""
        from studio.shapes import Strands
        base = base or self.made.meshes[self.moved()]
        start = self.curves(base, self.ring(base))
        along = np.linspace(0, 1, start.shape[1], dtype="f4")[None, :, None]
        wave = np.float32([1, .5, 0])*much*along*np.sin(np.arange(len(start), dtype="f4"))[:, None, None]
        return Strands(base, start+wave, start)

    def put_shape(self, mesh):
        self.made.meshes[self.moved()] = mesh
        self.made.last = (None, None)

    def test_a_shape_of_strands_moves_each_point_with_its_curve(self):
        base = self.made.meshes[self.moved()]
        shaped, start = self.strands(.01), self.curves(base, self.ring(base))
        step = (shaped.curves-start).reshape(-1, 3)
        np.testing.assert_allclose(shaped.positions, base.positions+np.repeat(step, 2, 0), atol=1e-6)
        has_side = np.linalg.norm(base.normals, axis=1) > .5
        np.testing.assert_allclose(np.linalg.norm(shaped.normals, axis=1), has_side, atol=1e-5)
        self.assertGreater(np.abs(shaped.normals-base.normals).max(), .1, "normals turn with the curves")
        for a, b in ((self.strands(0).normals, base.normals), (self.strands(0).positions, base.positions)):
            np.testing.assert_allclose(a, b, atol=1e-5)
        few = base.positions[:10].copy()
        np.testing.assert_allclose(shaped.few(few, np.arange(10)), shaped.positions[:10], atol=1e-6)

    def test_the_card_makes_the_points_of_a_shape_of_strands(self):
        """Only the curves of a new frame come to the card."""
        usual, card = self.renderer(False), self.renderer(True)
        base = self.made.meshes[self.moved()]
        self.addCleanup(self.put_shape, base)
        self.put_shape(self.strands(.01))
        self.close(self.rows(usual, self.stage()), self.rows(card, self.stage()))
        first = card._card.held
        shaped = self.strands(.02, base)
        self.put_shape(shaped)
        moved = self.rows(card, self.stage())
        self.assertLessEqual(card._card.held-first, 1.01*shaped.curves.nbytes, [(k[0], v[2]) for k, v in card._card.rest.items()])
        self.assertNotIn("normals", vars(shaped), "the card makes them, not this side")
        self.close(self.rows(usual, self.stage()), moved)

    def test_fewer_strands_of_a_shape_move_as_all_of_them_do(self):
        from studio.clay import FINEST
        base = self.made.meshes[self.moved()]
        shaped, dot = self.strands(.01), FINEST*16
        level = base.seen(dot)
        self.assertLess(len(level.positions), len(base.positions))
        fewer = shaped.seen(dot)
        np.testing.assert_allclose(fewer.positions, shaped.positions[level.own], atol=1e-6)
        self.assertIs(fewer.seen(2*dot), fewer, "fewer points do not thin further, as for a part at rest")
        self.addCleanup(self.put_shape, base)
        self.put_shape(shaped)
        self.close(self.rows(self.renderer(False), self.stage(dot=dot)), self.rows(self.renderer(True), self.stage(dot=dot)))

    def test_telling_arrays_by_their_contents_does_not_hold_them(self):
        """Shapes can bring new arrays with every frame. Hundreds of megabytes each must not pile up."""
        card = self.renderer(True)._card
        array = np.arange(1000, dtype="f4")
        told, ref = card._print(array), weakref.ref(array)
        self.assertEqual(card._print(array.copy()), told)
        del array
        self.assertIsNone(ref())

    def test_the_bones_an_array_names_are_looked_up_once(self):
        """Every pose asks which bone a part names last. Reading all its points for that each time costs tens of milliseconds."""
        class Counted(np.ndarray):
            reads = 0

            def __getitem__(self, key):
                if isinstance(key, str):
                    type(self).reads += 1
                return super().__getitem__(key)

        card = self.renderer(True)._card
        bind = np.zeros(1000, [("bone", "u4"), ("rest", "f4", 8)])
        bind["bone"][7] = 5
        counted = bind.view(Counted)
        self.assertEqual((card.top_bone(counted), card.top_bone(counted)), (5, 5))
        self.assertEqual(Counted.reads, 1)
        other = bind.copy()
        other["bone"][3] = 9
        self.assertEqual(card.top_bone(other), 9)      # a new array is read again
        ref = weakref.ref(other)
        del other
        self.assertIsNone(ref())

    def test_the_picture_is_the_same(self):
        pictures = []
        for on in (False, True):
            r = self.renderer(on)
            stage = self.stage()
            pictures.append(np.asarray(r.render(stage.scene, stage.view), float)[..., :3])
        difference = np.abs(pictures[0]-pictures[1])
        self.assertLess(difference.mean(), .1)
        self.assertLess(np.percentile(difference, 99.9), 6)


class CardFaces(CardHair):
    """The same for what has faces, whose sums the card gathers to turn the normals where the body stretches."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # Let the collar and the strap hang and swing a little, as loose cloth does, and leave a few points without a side.
        cls.made.at(1.3, pose=BENT)
        rng = np.random.default_rng(5)
        for name in ("collar", "strap"):
            mesh = cls.made.meshes[name]
            bind = mesh.bind.copy()
            bind["loose"] = np.where(rng.random(len(bind)) < .3, 0, .4*rng.random(len(bind)))
            bind["fall"] = rng.uniform(.004, .1, len(bind))
            bind["own"] = rng.integers(0, 65536, len(bind))
            mesh.bind = bind
        collar = cls.made.meshes["collar"]
        collar.normals = collar.normals.copy()
        collar.normals[::97] = 0

    def renderer(self, card, shapes=False, skin=False, lids=False):
        from ashen_core import cardhair
        from ashen_core.renderer import Renderer
        few = mock.patch.object(cardhair, "FACES", 100)
        few.start()
        self.addCleanup(few.stop)
        with mock.patch.dict(os.environ, {"ASHEN_CARD_FACES": "1" if card else "", "ASHEN_CARD_HAIR": "",
                                          "ASHEN_CARD_SHAPES": "1" if shapes else "", "ASHEN_CARD_SKIN": "1" if skin else "",
                                          "ASHEN_CARD_LIDS": "1" if lids else ""}):
            r = Renderer(160, 120, 512, lifelike=True)
        self.addCleanup(r.close)
        if card and r._card is None:
            self.skipTest("This OpenGL has no compute shaders")
        return r

    def _asks(self, on):
        from ashen_core.renderer import Renderer
        with mock.patch.dict(os.environ, {"ASHEN_CARD_FACES": "1" if on else "", "ASHEN_CARD_HAIR": ""}):
            self.addCleanup(Renderer(160, 120, 512, lifelike=True).close)

    def moved(self):
        return "collar"

    def ring(self, mesh):
        pairs = len(mesh.positions)//2   # any points in pairs do for the sums
        return next(k for k in range(2, pairs+1) if pairs % k == 0)

    def jobs(self, r, stage):
        from ashen_core import cardhair
        with mock.patch.object(cardhair.CardHair, "run", autospec=True, side_effect=cardhair.CardHair.run) as used:
            got = self.rows(r, stage)
        return got, [job["mesh"] for call in used.call_args_list for job in call.args[1]]

    def test_what_the_card_made_can_be_read_back(self):
        """Another that draws or traces a part takes the same rows as are drawn, from the buffers of each job."""
        from ashen_core import cardhair
        r = self.renderer(True)
        with mock.patch.object(cardhair.CardHair, "run", autospec=True, side_effect=cardhair.CardHair.run) as used:
            rows, still, _, _ = self.rows(r, self.stage())
        jobs = [job for call in used.call_args_list for job in call.args[1]]
        self.assertTrue(jobs)
        for job in jobs:
            got, beside = r._card.read(job, rows.shape[1])
            here = slice(job["start"], job["start"]+job["rows"])
            self.assertEqual(got.tobytes(), rows[here].tobytes())
            self.assertEqual(beside.tobytes(), still[here].tobytes())

    def test_which_parts_go_and_how_much_stays_can_be_set(self):
        """Without settings only large parts with faces go to the card. ASHEN_CARD_FROM takes smaller ones too, and
        ASHEN_CARD_KEEP says how many MiB of parts at rest stay there."""
        from ashen_core import cardhair
        from ashen_core.renderer import Renderer
        for settings, expected, keeps in (({}, [], 2 << 30), ({"ASHEN_CARD_FROM": "100", "ASHEN_CARD_KEEP": "1"}, [0, 12], 1 << 20)):
            with mock.patch.dict(os.environ, {"ASHEN_CARD_FACES": "1", "ASHEN_CARD_HAIR": "", **settings}):
                r = Renderer(160, 120, 512, lifelike=True)
            self.addCleanup(r.close)
            if r._card is None:
                self.skipTest("This OpenGL has no compute shaders")
            self.assertEqual(r._card.keeps, keeps)
            got, meshes = self.jobs(r, self.stage())
            self.assertEqual(sorted(getattr(mesh, "alive", 0) for mesh in meshes), expected)
        self.close(self.rows(self.renderer(False), self.stage()), got)

    def test_the_card_bends_what_has_faces_and_leaves_skin_and_eyes(self):
        _, meshes = self.jobs(self.renderer(True), self.stage())
        kinds = sorted(getattr(mesh, "alive", 0) for mesh in meshes)
        self.assertEqual(kinds, [0, 12])                                            # the strap and the collar of cloth

    def test_what_the_card_cannot_bend_stays_on_this_side(self):
        from ashen_core.cardhair import takes
        from studio.bones import MARK as LEANS
        from studio.curtain import MARK as CURTAIN
        card = self.renderer(True)._card
        item = next(o for o in self.stage().scene.objects if o.mesh.rest is self.made.meshes["collar"])
        self.assertTrue(takes(item, card))
        posed = copy(item)
        posed.mesh = copy(item.mesh)
        posed.mesh.lit = True
        self.assertFalse(takes(posed, card), "lit")
        fur = next(o for o in self.stage().scene.objects if o.mesh.rest is self.made.meshes["fur"])
        with mock.patch.object(card, "hair", True):
            self.assertTrue(takes(fur, card))
            fur.mesh.amounts = ((0, 1, .5),)
            self.assertFalse(takes(fur, card), "hair moved before the bones")
        painted = copy(item)
        painted.finish_mask = 1
        self.assertFalse(takes(painted, card))
        for at, mark in (((0, 0), LEANS), ((16, 0), CURTAIN)):
            more = np.zeros((1, 18, 4), "f4")
            more[(0, *at)] = mark
            more[0, 16, 1] = 1
            posed = copy(item)
            posed.mesh = copy(item.mesh)
            posed.mesh.bones = np.concatenate((item.mesh.bones, more))
            self.assertFalse(takes(posed, card), mark)
        with mock.patch.object(item.mesh.rest, "join", (b"", b""), create=True):
            self.assertFalse(takes(item, card))

    def test_the_hair_of_this_sculpture_hangs_and_swings(self):
        collar = self.made.meshes["collar"]
        self.assertGreater(((collar.bind["loose"] > 0) & (collar.bind["fall"] > 0)).mean(), .5)
        usual = self.renderer(False)
        self.assertFalse(np.array_equal(self.rows(usual, self.stage())[0], self.rows(usual, self.stage(gust=(-3, 0, 0)))[0]))

    def test_the_same_again_is_the_same_to_the_last_bit_and_a_change_is_seen(self):
        card = self.renderer(True)
        first = self.rows(card, self.stage())
        again = self.rows(card, self.stage())
        for a, b in zip(first[:3], again[:3]):
            self.assertEqual(a.tobytes(), b.tobytes())
        for other in (dict(gust=(-3, 0, 0)), dict(pose={"neck": [0, 49, 0]})):
            self.assertFalse(np.array_equal(self.rows(card, self.stage(**other))[0], first[0]))
        usual = self.renderer(False)
        collar = self.made.meshes["collar"]
        old = collar.positions
        self.addCleanup(setattr, collar, "positions", old)
        collar.positions = old*np.float32(1.05)
        changed = self.rows(card, self.stage())
        self.assertFalse(np.array_equal(changed[0], first[0]))
        self.close(self.rows(usual, self.stage()), changed)

    def test_shapes_can_be_mixed_on_the_card(self):
        """With ASHEN_CARD_SHAPES the card adds the steps of the shapes to a part itself, and the rows come out as the
        usual way makes them. Without it this side mixes them."""
        from studio.shapes import Formed
        base, rng = self.made.meshes["collar"], np.random.default_rng(9)
        count = len(base.positions)

        def step(size, much):
            return (rng.random((size, 3))-.5).astype("f4")*np.float32(much)

        def change(much, share, coloured):
            at = np.sort(rng.choice(count, int(count*share), replace=False))
            return much, at, step(len(at), .003), step(len(at), .4), step(len(at), 1.5) if coloured else None

        def put(mesh):
            self.made.meshes["collar"] = mesh
            self.made.last = (None, None)

        self.addCleanup(put, base)
        usual, card = self.renderer(False), self.renderer(True, shapes=True)
        parts = [change(.7, .6, True), change(-.4, .5, False), change(1.3, .3, True)]
        for changes in (parts, [(.2, *parts[0][1:]), parts[2]], parts[1:2]):
            put(Formed(base, changes))
            expected = self.rows(usual, self.stage())
            here = Formed(base, changes)
            put(here)
            stage = self.stage()
            vars(here).pop("positions", None)              # this stage looks at a few of them itself
            got = self.rows(card, stage)
            self.assertNotIn("positions", vars(here), "mixed on this side as well")
            self.assertEqual(got[3], expected[3])
            rows, other = expected[0], got[0]
            self.assertLessEqual(np.abs(other[:, :3]-rows[:, :3]).max(), 1e-5)          # .01 mm
            lengths = np.linalg.norm(rows[:, 3:6], axis=1)*np.linalg.norm(other[:, 3:6], axis=1)
            cosine = np.einsum("ij,ij->i", rows[:, 3:6], other[:, 3:6])[lengths > 0]/lengths[lengths > 0]
            self.assertLessEqual(np.degrees(np.arccos(np.clip(cosine.astype("f8"), -1, 1))).max(), .1)
            self.assertLessEqual(np.abs(other[:, 6:9]-rows[:, 6:9]).max(), 1e-3)
            np.testing.assert_array_equal(other[:, 9:], rows[:, 9:])
            np.testing.assert_allclose(got[1], expected[1], rtol=0, atol=2e-5)
            np.testing.assert_allclose(got[2], expected[2], rtol=0, atol=2e-5)
        plain = Formed(base, parts)
        put(plain)
        stage = self.stage()
        vars(plain).pop("positions", None)
        self.rows(self.renderer(True), stage)
        self.assertIn("positions", vars(plain))

    def test_points_moved_before_the_bones_are_moved_on_the_card(self):
        """An elbow or a hand moves points by its `amounts` before the bones take them. The card moves them too, and
        measures the stretch of the faces from the part at rest, as the usual way does."""
        from ashen_core import cardhair
        from studio.muscles import CHANGE
        from studio.shapes import Formed
        base, rng = self.made.meshes["collar"], np.random.default_rng(13)
        count = len(base.positions)

        def run(share):
            rows = np.zeros(int(count*share), CHANGE)
            rows["at"] = np.sort(rng.choice(count, len(rows), replace=False))
            rows["p"] = (rng.random((len(rows), 3))-.5)*.01
            return rows

        first, second = run(.4), run(.2)
        looks = np.concatenate((first, second))
        amounts = [(0, len(first), .8), (len(first), len(second), -1.3)]
        tilted = (.7, first["at"], first["p"].copy(), first["p"]*40, None)

        def put(mesh):
            self.made.meshes["collar"] = mesh
            self.made.last = (None, None)

        def stage(moved):
            out = self.stage()
            for item in out.scene.objects:
                if moved and item.mesh.rest.corners is base.corners:
                    item.mesh.rest.looks, item.mesh.amounts = looks, moved
            return out

        self.addCleanup(put, base)
        usual, card = self.renderer(False), self.renderer(True, shapes=True)
        for formed in (False, True):
            for moved in (amounts, [(0, len(first), -.3)], amounts):
                put(Formed(base, [tilted]) if formed else base)
                plain = self.rows(usual, stage([]))[0]
                expected = self.rows(usual, stage(moved))
                self.assertFalse(np.array_equal(plain, expected[0]))
                got, meshes = self.jobs(card, stage(moved))
                self.assertTrue(any(vars(mesh).get("acts") for mesh in meshes), "bent on this side")
                rows, other = expected[0], got[0]
                self.assertEqual(got[3], expected[3])
                self.assertLessEqual(np.abs(other[:, :3]-rows[:, :3]).max(), 2e-5)
                self.assertLessEqual(np.abs(other[:, 3:6]-rows[:, 3:6]).max(), 2e-3)
                np.testing.assert_allclose(got[1], expected[1], rtol=0, atol=2e-5)
                np.testing.assert_allclose(got[2], expected[2], rtol=0, atol=2e-5)
            with mock.patch.object(cardhair.CardHair, "_acted", autospec=True, side_effect=AssertionError("moved for nothing")):
                self.rows(card, stage([]))

    def test_skin_can_be_bent_on_the_card(self):
        """With ASHEN_CARD_SKIN the card bends large skin too. It measures how far the lips are open, keeps the place of
        the pores, mixes the shapes and hands back the posed skin around the eyes, where the lids are found. All comes
        out as the usual way makes it."""
        from ashen_core import openness
        from studio.shapes import Formed
        base, rng = self.made.meshes["skin"], np.random.default_rng(11)
        count = len(base.positions)
        lipped, surface = copy(base), base.surface.copy()
        at = rng.choice(count, count//20, replace=False)
        surface[at, 3:5] = -1-rng.integers(0, count, (len(at), 2))        # the two points each is measured between
        surface[at, 5] = -9.43
        lipped.surface = surface

        def put(mesh):
            self.made.meshes["skin"] = mesh
            self.made.last = (None, None)

        def looked(r, stage):
            found, real = [], openness._away

            def away(eye, skins, *more):
                out = real(eye, skins, *more)
                found.append((out, sum(len(s.positions) for s in skins)))
                return out

            with mock.patch.object(openness, "_away", away):
                got, meshes = self.jobs(r, stage)
            return got, sorted(getattr(mesh, "alive", 0) for mesh in meshes), found

        self.addCleanup(put, base)
        usual, card = self.renderer(False), self.renderer(True, shapes=True, skin=True)
        moved = np.sort(rng.choice(count, count//2, replace=False))
        shape = moved, (rng.random((len(moved), 3))-.5).astype("f4")*.003, (rng.random((len(moved), 3))-.5).astype("f4")*.4, None
        for mesh in (lipped, Formed(lipped, [(.6, *shape)])):
            put(mesh)
            expected, _, lids = looked(usual, self.stage())
            got, kinds, near = looked(card, self.stage())
            self.assertEqual(kinds, [0, 9, 12])
            self.assertEqual(got[3], expected[3])
            rows, other = expected[0], got[0]
            self.assertEqual(rows.shape, other.shape)
            lip = rows[:, 9] == -1
            self.assertTrue(lip.any() and ((rows[lip, 10] > 0) & (rows[lip, 10] < 1)).any(), "no lips to compare")
            self.assertLessEqual(np.abs(other[:, :3]-rows[:, :3]).max(), 1e-5)          # .01 mm
            lengths = np.linalg.norm(rows[:, 3:6], axis=1)*np.linalg.norm(other[:, 3:6], axis=1)
            cosine = np.einsum("ij,ij->i", rows[:, 3:6], other[:, 3:6])[lengths > 0]/lengths[lengths > 0]
            self.assertLessEqual(np.degrees(np.arccos(np.clip(cosine.astype("f8"), -1, 1))).max(), .1)
            self.assertLessEqual(np.abs(other[:, 6:9]-rows[:, 6:9]).max(), 1e-3)
            np.testing.assert_allclose(other[:, 9:11], rows[:, 9:11], rtol=0, atol=2e-3)
            np.testing.assert_array_equal(other[:, 11:], rows[:, 11:])
            np.testing.assert_allclose(got[1], expected[1], rtol=0, atol=2e-5)
            np.testing.assert_allclose(got[2], expected[2], rtol=0, atol=2e-5)
            self.assertEqual(len(near), len(lids))
            self.assertTrue(any(away is not None and (away < .004).any() for away, _ in lids), "no eye near the skin")
            for (away, whole), (beside, some) in zip(lids, near):
                self.assertLess(some, whole, "the whole skin came back, not only what lies around the eye")
                np.testing.assert_allclose(beside, away, rtol=0, atol=2e-5)             # .02 mm

    def test_the_card_can_find_the_lids_itself(self):
        """With ASHEN_CARD_LIDS=1 how far each point of an eye is from the posed skin around it is found on the card and
        written beside the rows there. No skin is read back for it, and it comes out as this side finds it."""
        from ashen_core import cardhair, openness
        usual, card = self.renderer(True, skin=True), self.renderer(True, skin=True, lids=True)
        for pose in (BENT, dict(BENT, neck=[10, 25, -5])):
            expected = self.rows(usual, self.stage(pose=pose))
            with mock.patch.object(openness, "_away", side_effect=AssertionError("found on this side")), \
                    mock.patch.object(cardhair.CardHair, "around", side_effect=AssertionError("skin read back")):
                got = self.rows(card, self.stage(pose=pose))
            self.assertEqual(got[3], expected[3])
            np.testing.assert_array_equal(got[0], expected[0])
            np.testing.assert_array_equal(got[1][:, :3], expected[1][:, :3])
            np.testing.assert_allclose(got[1][:, 3], expected[1][:, 3], rtol=0, atol=1e-5)              # .01 mm
            self.assertTrue(((expected[1][:, 3] > 0) & (expected[1][:, 3] < .004)).any(), "no eye near the skin")

    def test_the_card_finds_the_lids_with_skin_it_does_not_bend(self):
        """One piece of skin by the eye is bent on this side and one on the card. The card finds the distances with both."""
        from studio.sculpture import build
        from ashen_core import openness
        patch = {"look": "skin", "color": "#c98f72", "ball": {"add": "ball", "at": [0, -3.2, 16], "size": .6}}
        made = build({"parts": {**STALK["parts"], "patch": patch}, "bones": STALK["bones"]})
        more = {"patch": made.at(1.3, pose=BENT)[0]["patch"]}
        large = len(more["patch"].rest.positions)
        self.assertLess(len(self.made.meshes["skin"].positions), large)         # so the stalk itself stays here
        with mock.patch.dict(os.environ, {"ASHEN_CARD_FROM": str(large)}):
            usual, card = self.renderer(True, skin=True), self.renderer(True, skin=True, lids=True)
        expected = self.rows(usual, self.stage(more=more))
        without = self.rows(usual, self.stage())
        with mock.patch.object(openness, "_away", side_effect=AssertionError("found on this side")):
            got = self.rows(card, self.stage(more=more))
        np.testing.assert_allclose(got[1][:, 3], expected[1][:, 3], rtol=0, atol=1e-5)
        both = len(without[1])
        self.assertTrue((np.abs(expected[1][:both, 3]-without[1][:, 3]) > 1e-4).any(), "the patch is nowhere near the eye")

    def test_the_lids_are_there_for_the_draw_that_reads_them(self):
        """A shader writes them into what the draw takes as an attribute, so the card has to be told to wait for that."""
        r = self.renderer(True, skin=True, lids=True)
        seen = []
        with mock.patch.object(r._card, "lids", wraps=r._card.lids) as lids, \
                mock.patch.object(r.ctx, "memory_barrier", side_effect=lambda bits=moderngl.ALL_BARRIER_BITS: seen.append(bits)):
            self.rows(r, self.stage())
        self.assertTrue(lids.called)
        self.assertTrue(seen[-1] & moderngl.VERTEX_ATTRIB_ARRAY_BARRIER_BIT)

    def test_how_far_the_card_finds_skin_from_points(self):
        """The same distances as ashen_near, the nearest of many places on each face, at most 4 mm. Where no face comes
        near the eye at all, each point keeps what it had."""
        from ashen_core import openness
        r = self.renderer(True, skin=True, lids=True)
        r._make_current()
        card = r._card
        rng = np.random.default_rng(7)
        eye = (rng.random((300, 3))*.012).astype("f4")
        skins = []
        for _ in range(2):
            centres = rng.random((200, 1, 3))*.02-.004
            points = (centres+rng.random((200, 3, 3))*.002).reshape(-1, 3).astype("f4")
            skins.append(SimpleNamespace(positions=points, corners=np.arange(len(points), dtype="u4")))
        kept = np.full(len(eye), .7, "f4")
        for shift, near in ((0, True), (1, False)):
            moved = [SimpleNamespace(positions=np.ascontiguousarray(m.positions+np.float32(shift)), corners=m.corners) for m in skins]
            parts = [(card.ctx.buffer(m.positions), m.corners) for m in moved]
            still = card.ctx.buffer(np.column_stack((np.zeros((len(eye), 3)), -1.-np.arange(len(eye)))).astype("f4"))
            card.lids([(eye, kept, 0, len(eye), parts)], still)
            got = np.frombuffer(still.read(), "f4").reshape(-1, 4)[:, 3]
            expected = openness._away(eye, moved)
            self.assertEqual(expected is not None, near)
            np.testing.assert_allclose(got, kept if expected is None else expected, rtol=0, atol=1e-6)

    def test_faces_back_to_back_leave_the_normals_to_the_bones(self):
        """Where each face lies on another turned the other way, the faces around a point add up to nothing and only the
        bones turn its normal. A product fused into a difference would leave a direction made of rounding there."""
        base = self.made.meshes["collar"]
        folded = copy(base)
        faces = np.asarray(base.corners).reshape(-1, 3)
        folded.corners = np.stack((faces, faces[:, [0, 2, 1]]), 1).reshape(-1).astype(base.corners.dtype)

        def put(mesh):
            self.made.meshes["collar"] = mesh
            self.made.last = (None, None)

        self.addCleanup(put, base)
        put(folded)
        rows = self.rows(self.renderer(False), self.stage())[0]
        got, meshes = self.jobs(self.renderer(True), self.stage())
        self.assertEqual(sorted(getattr(mesh, "alive", 0) for mesh in meshes), [0, 12])
        other = got[0]
        self.assertEqual(rows.shape, other.shape)
        lengths = np.linalg.norm(rows[:, 3:6], axis=1)*np.linalg.norm(other[:, 3:6], axis=1)
        cosine = np.einsum("ij,ij->i", rows[:, 3:6], other[:, 3:6])[lengths > 0]/lengths[lengths > 0]
        self.assertLessEqual(np.degrees(np.arccos(np.clip(cosine.astype("f8"), -1, 1))).max(), .1)

    def test_shapes_that_move_points_in_each_pose_reuse_what_meets_where(self):
        """A correction of a joint or folds give a part new points at rest in every pose. Its corners stay."""
        from studio import clay
        usual, card = self.renderer(False), self.renderer(True)
        collar = self.made.meshes["collar"]
        old = collar.positions
        self.addCleanup(setattr, collar, "positions", old)
        lib = clay._native()
        first = self.rows(card, self.stage())
        with mock.patch.object(lib, "ashen_meet", wraps=lib.ashen_meet) as met, mock.patch.object(clay, "_native", lambda: lib):
            collar.positions = old*np.float32(1.02)
            moved = self.rows(card, self.stage())
        self.assertEqual(met.call_count, 0)
        self.assertFalse(np.array_equal(moved[0], first[0]))
        self.close(self.rows(usual, self.stage()), moved)


if __name__ == "__main__":
    unittest.main()
