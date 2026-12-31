"""The arm share of a ready-made jacket, worked out along the cloth: a flat jacket with a sleeve that parts from the side
16 cm below the joint, and a share of the arm that has leaked into the side."""
import tempfile
import unittest
from copy import copy
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from studio.bones import BIND

from ashen_core import armshare

JOINT, STEP = np.array([15., 0., 131.]), .5


def sheet(side=1):
    """A front of a jacket in the x-z plane: the side up to x 14.5, the sleeve from x 16, sewn together above z 115."""
    x, z = np.arange(0, 22.01, STEP), np.arange(90, 136.01, STEP)
    points = np.array([[a*side, 0, b] for b in z for a in x])
    faces = []
    for j in range(len(z)-1):
        for i in range(len(x)-1):
            if z[j] < 115 and 14.5 <= x[i] < 16:
                continue
            a = j*len(x)+i
            faces += [[a, a+1, a+len(x)+1], [a, a+len(x)+1, a+len(x)]]
    faces = np.array(faces)
    used = np.unique(faces)
    index = np.full(len(points), -1)
    index[used] = np.arange(len(used))
    return points[used], index[faces].ravel().astype("u4")


class ArmShare(unittest.TestCase):
    def test_side_keeps_the_trunk_and_sleeve_the_arm(self):
        for side in (1, -1):
            points, corners = sheet(side)
            cloth = armshare.Cloth(points, corners)
            p = cloth.points
            old = np.where(p[:, 0]*side > 12, 1., 0.)
            new, depth = armshare.arm_share(cloth, old, JOINT*[side, 1, 1], side)
            self.assertAlmostEqual(depth, 16., delta=1.)
            self.assertTrue(np.isfinite(new).all())
            self.assertTrue((new <= old+1e-6).all() and (new >= -1e-6).all())
            x, z = p[:, 0]*side, p[:, 2]
            np.testing.assert_allclose(new[(x >= 16) & (z < 114)], old[(x >= 16) & (z < 114)], atol=1e-5)
            self.assertLess(new[(x <= 14.5) & (z < 103)].max(), .02)
            np.testing.assert_allclose(new[z > 130.5], old[z > 130.5], atol=1e-6)      # the shoulder stays as it was
            side_cloth = np.flatnonzero((x == 14.) & (z <= 115))
            run = new[side_cloth[np.argsort(z[side_cloth])]]
            self.assertTrue((np.diff(run) >= -1e-3).all(), "the arm fades evenly down the side")

    def test_a_lining_turned_inward_follows_its_own_side(self):
        points, _ = sheet()
        normals = np.tile([0., -1., 0.], (len(points), 1))
        values = np.where(points[:, 0] >= 16, 1., 0.)
        inner = points+[0, .8, 0]
        got = armshare.follow(inner, -normals, points, normals, values)
        self.assertTrue(np.isfinite(got).all())
        clear = (np.abs(points[:, 0]-15.25) > 1.5) & (points[:, 2] < 110)
        np.testing.assert_allclose(got[clear], values[clear], atol=1e-6)

    def test_saved_beside_the_parts_and_off_until_used(self):
        points, corners = sheet()
        other, more = sheet(-1)
        p = np.concatenate([points, other])
        c = np.concatenate([corners, more[::-1]+len(points)])

        def rameno(p, u, S, L, Z, z):
            return u.copy(), np.zeros(len(p)), np.tile(S, (len(p), 1))

        posing = SimpleNamespace(rameno=rameno, kloub_klicku=lambda S, z: S.copy())
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            parts, shares, old = folder/"parts", folder/"shares", folder/"cache"
            parts.mkdir()
            old.mkdir()
            for name, data in (("p", p.astype("f4")), ("n", np.tile([0., -1., 0.], (len(p), 1)).astype("f4")),
                               ("c", c.astype("u4")), ("vaha", np.where(np.abs(p[:, 0]) > 12, 1., 0.).astype("f4"))):
                np.save(parts/f"bunda-{name}.npy", data)
            before = {f.name: f.read_bytes() for f in parts.iterdir()}
            armshare.work_out(parts, shares/"a", JOINT, posing)
            self.assertEqual(before, {f.name: f.read_bytes() for f in parts.iterdir()}, "the parts are only read")
            share = np.load(shares/"a/bunda-share.npy")
            self.assertTrue(np.isnan(share[np.abs(p[:, 0]) < 3]).all())
            self.assertEqual(int(np.isfinite(share[p[:, 0] > 0]).sum()), int(np.isfinite(share[p[:, 0] < 0]).sum()))

            def binding(share):
                bind = np.zeros(len(share), BIND)
                bind["bone"] = [0, 1, 2, 3]
                bind["weight"][:, 0] = np.round((1-share)*65535)
                bind["weight"][:, 1] = np.round(share*65535)
                return bind

            class Mesh:
                def __init__(self, bind):
                    self.raw, self.tie, self.pick = p.copy(), lambda own: bind[own], np.arange(3)

            class Bent:
                def __init__(self, rest, bind, bones, some):
                    self.rest, self.bind, self.bones = rest, bind, bones

            S, L, Z = JOINT, JOINT+[0, 0, -26.], JOINT+[0, 0, -49.]

            class Figure:
                def __init__(self, kdo):
                    self.kdo = kdo
                    g = posing.rameno(p, self.podil(None, parts, "bunda"), S, L, Z, 1)[0]
                    self.shape = g.copy()
                    self.meshes = {"bunda": Mesh(binding(g))}

                def podil(self, po, D, j):
                    return np.load(D/f"{j}-vaha.npy").astype(float)

                def at(self, angle):
                    arm = np.array([np.sin(np.radians(angle)), 0, -np.cos(np.radians(angle))])
                    places = Places({"left_arm": np.zeros(3), "left_arm.1": arm, "right_arm": np.zeros(3), "right_arm.1": arm})
                    places.frames = {"body.2": np.eye(3)}
                    return {"bunda": Bent(SimpleNamespace(), self.meshes["bunda"].tie(np.arange(len(p))), None, None)}, places

            class Places(dict):
                pass

            build = lru_cache(maxsize=None)(lambda name: character.Detailni(name))
            character = SimpleNamespace(CACHE=old, Detailni=Figure, postava=build, Tvar=type("Tvar", (), {}))      # a character that fits no normals of its own
            (old/"a-bunda-1.npz").write_bytes(b"x")
            (old/"a-hands-1.npz").write_bytes(b"y")
            plain = np.load(parts/"bunda-vaha.npy").astype(float)
            first = character.postava("a")
            armshare.use(character, posing, shares, folder/"new-cache")
            second = character.postava("a")
            self.assertIsNot(second, first)
            self.assertEqual(character.CACHE, old)
            np.testing.assert_array_equal(second.shape, first.shape, "the shape is made with the shares as they were")
            before = binding(plain)
            for angle in (0., 12., armshare.RAISE[0]):
                got = second.at(angle)[0]["bunda"].bind
                self.assertEqual(got.tobytes(), before.tobytes(), "with the arms down nothing changes")
            expected = np.where(np.isfinite(share), share, plain)
            high = second.at(90.)[0]["bunda"].bind
            arm = (high["weight"]*(high["bone"] == 1)).sum(1)/65535
            np.testing.assert_allclose(arm, expected, atol=1e-4)
            half = second.at(sum(armshare.RAISE)/2)[0]["bunda"].bind
            np.testing.assert_allclose((half["weight"]*(half["bone"] == 1)).sum(1)/65535, (expected+plain)/2, atol=1e-4)
            np.testing.assert_allclose(half["weight"].sum(1)/65535, 1, atol=1e-4)
            made = list((folder/"new-cache").iterdir())
            self.assertEqual(len(made), 1)
            self.assertFalse((made[0]/"a-bunda-1.npz").exists(), "a binding with the old shares is not taken")
            self.assertTrue((made[0]/"a-hands-1.npz").exists())
            for a, b in zip(posing.rameno(p, plain, S, L, Z, 1), rameno(p, plain, S, L, Z, 1)):
                np.testing.assert_array_equal(a, b)

    def test_fewer_points_take_their_part_of_the_mixed_binding(self):
        class Bent:
            def __init__(self, bind):
                self.bind, self.rest = bind, SimpleNamespace(positions=np.zeros((len(bind), 3)))

            def seen(self, dot):
                if dot < 1:
                    return self
                out = copy(self)
                out.rest = SimpleNamespace(positions=np.zeros((2, 3)), own=np.array([3, 1]))
                return out

        mesh = armshare.mixed(Bent)(np.arange(5))
        self.assertIs(mesh.seen(0), mesh)
        self.assertEqual(mesh.seen(2).bind.tolist(), [3, 1])

    def test_what_is_worked_out_from_the_binding_takes_the_binding_of_the_pose(self):
        class Part:
            pass

        plain, fitted = Part(), Part()
        fitted.oprava, fitted.positions, fitted.bind = "joints", "worked out before", "old"
        self.assertIs(armshare.rebound(plain, "new", "pair"), plain)
        got = armshare.rebound(fitted, "new", "pair")
        self.assertEqual((got.bind, got.armshare, got.oprava, hasattr(got, "positions")), ("new", "pair", "joints", False))
        self.assertEqual(fitted.bind, "old")

    def test_a_mix_is_kept_while_the_arm_stays_where_it_was(self):
        old = np.zeros(2, [("bone", "u2", 4), ("weight", "u2", 4), ("middle", "f4", 3)])
        old["weight"][:, 0] = 65535
        new = old.copy()
        new["bone"][:, 0] = 1
        pair = armshare.Pair(old, new, np.array([True, False]))
        high = pair.mix(1.0, 1.0)
        self.assertIs(pair.mix(1.0, 1.0), high)
        self.assertEqual(high["bone"][:, 0].tolist(), [1, 1])
        self.assertEqual(pair.mix(1.0, 0.0)["bone"][:, 0].tolist(), [1, 0])

    def test_a_bone_in_both_bindings_is_kept_once(self):
        old, new = np.zeros(1, BIND), np.zeros(1, BIND)
        old["bone"], old["weight"] = [[5, 6, 7, 8]], [[40000, 25535, 0, 0]]
        new["bone"], new["weight"] = [[9, 5, 6, 0]], [[30000, 20000, 15535, 0]]
        got = armshare.Pair(old, new, [True]).mix(.5, 0)
        share = {int(b): w/65535 for b, w in zip(got["bone"][0], got["weight"][0]) if w}
        self.assertEqual(sorted(share), [5, 6, 9])
        self.assertAlmostEqual(share[5], (40000+20000)/2/65535, places=3)
        self.assertAlmostEqual(share[9], 15000/65535, places=3)
        self.assertEqual(armshare.Pair(old, new, [False]).mix(1, 0)["weight"].tolist(), old["weight"].tolist())


if __name__ == "__main__":
    unittest.main()
