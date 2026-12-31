"""What hangs on a sculpture: a skirt round two legs, moved as cloth."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np


def leg(x):
    return {"add": "limb", "path": [[x, 0, 52, 6], [x, 0, 28, 4.5], [x, 0, 4, 3]]}


# Two legs under a trunk, and round them a thin flared shell with both ends cut off.
SKIRT = {"look": "cloth", "color": "#7d1f3a", "finest": .4, "hangs": True,
         "form": {"add": "loft", "rows": [[6, 24, -19, 19], [35, 19, -15, 15], [62, 13, -11, 11]], "per": 120},
         "inside": {"hollow": 1.}, "top": {"cut": "plane", "at": [0, 0, 58], "away": [0, 0, -1]},
         "low": {"cut": "plane", "at": [0, 0, 8], "away": [0, 0, 1]}}
WALKER = {"parts": {"skin": {"look": "skin", "color": "#c98f72", "trunk": {"add": "limb", "path": [[0, 0, 52, 9], [0, 0, 70, 8], [0, 0, 86, 9]]},
                             "left": leg(8), "right": leg(-8)},
                    "skirt": SKIRT},
          "bones": {"body": [[0, 0, 52], [0, 0, 69], [0, 0, 86]],
                    "left_leg": {"points": [[8, 0, 52], [8, 0, 28], [8, 0, 4]], "on": "body", "as": "leg"},
                    "right_leg": {"points": [[-8, 0, 52], [-8, 0, 28], [-8, 0, 4]], "on": "body", "as": "leg"}}}
WALK = [{"move": "walk", "from": .2, "to": 1.6}]


def plain(doc):
    return {**doc, "parts": {**doc["parts"], "skirt": {k: v for k, v in doc["parts"]["skirt"].items() if k != "hangs"}}}


class Hanging(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from studio import clay
        kept = tempfile.TemporaryDirectory()
        cls.addClassCleanup(kept.cleanup)
        change = mock.patch.object(clay, "KEPT", Path(kept.name))
        change.start()
        cls.addClassCleanup(change.stop)
        from studio.sculpture import build
        cls.made, cls.stiff = build(WALKER), build(plain(WALKER))

    def fresh(self):
        self.made.__dict__.pop("_gowns", None)
        self.made.last = (None, None)
        return self.made

    def cloth(self, t, do=WALK):
        """Where every point of the skirt is at a time."""
        from studio.bones import bent
        part = self.made.at(t, do=do)[0]["skirt"]
        mesh = part.rest
        every = np.arange(len(mesh.raw))
        return bent(mesh.placed(mesh.raw), mesh.tie(every), part.bones)

    def test_nothing_hangs_unless_a_part_says_so(self):
        self.assertEqual(self.stiff.gowns, {})
        parts = self.stiff.at(.7, do=WALK)[0]
        self.assertIs(parts["skirt"].rest, self.stiff.meshes["skirt"])
        self.assertEqual(parts["skirt"].bones.shape, parts["skin"].bones.shape)

    def test_a_skirt_is_woven_in_rows_and_held_level_at_the_top(self):
        gown = self.fresh().gowns["skirt"]
        worn = gown.cloth.d
        self.assertIn("full", worn)                                  # the net of a gown, not the knots of a coat
        held = worn["knots"][worn["held"], 2]
        self.assertGreater(held.min(), self.made.meshes["skirt"].ends[1][2] + self.made.lift*.01 - .03)
        self.assertLess(np.ptp(held), .02)
        parts = self.made.at(.7, do=WALK)[0]
        self.assertEqual(len(parts["skirt"].bones), len(parts["skin"].bones) + gown.cloth.many)

    def test_it_follows_the_walk_and_stays_on_the_floor(self):
        self.fresh()
        before, after = self.cloth(.1), self.cloth(1.1)
        self.assertGreater(np.linalg.norm(after.mean(0) - before.mean(0)), .1)
        for t in (.1, .6, 1.1, 1.6, 2.2):
            x = self.cloth(t)
            self.assertTrue(np.isfinite(x).all())
            self.assertGreater(x[:, 2].min(), -.001)

    def test_the_same_again_is_the_same_bytes(self):
        self.fresh()
        first = [self.cloth(t).tobytes() for t in (.5, 1.3)]
        self.fresh()
        self.assertEqual([self.cloth(t).tobytes() for t in (.5, 1.3)], first)

    def test_a_setting_that_cannot_hang_is_refused(self):
        from studio.schema import Problem
        from studio.sculpture import settings
        settings("skirt", SKIRT)
        settings("skirt", {**SKIRT, "folds": 12})
        for wrong in ({**SKIRT, "hangs": "shoulders"}, {**SKIRT, "worn": ["skin"]}, {**SKIRT, "folds": 41},
                      {**plain(WALKER)["parts"]["skirt"], "folds": 12}):
            with self.assertRaises(Problem):
                settings("skirt", wrong)


if __name__ == "__main__":
    unittest.main()
