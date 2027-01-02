#!/usr/bin/env python3
"""Breaks copies of the files on purpose and expects check.py to say what is wrong.    python test_check.py"""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ("figure.glb", "hair.usda", "hair.json", "cloth.json", "collision.json")


class Broken(unittest.TestCase):
    def setUp(self):
        room = tempfile.TemporaryDirectory()
        self.addCleanup(room.cleanup)
        self.folder = Path(room.name)
        for name in FILES:
            shutil.copy(HERE/name, self.folder/name)

    def edit(self, name, change):
        spec = json.loads((self.folder/name).read_text())
        change(spec)
        (self.folder/name).write_text(json.dumps(spec))

    def text(self, name, old, new):
        path = self.folder/name
        text = path.read_text()
        self.assertIn(old, text)
        path.write_text(text.replace(old, new, 1))

    def expect(self, code, *words):
        run = subprocess.run([sys.executable, "-B", str(HERE/"check.py"), str(self.folder)], capture_output=True, text=True)
        self.assertEqual(run.returncode, code, run.stdout+run.stderr)
        for word in words:
            self.assertIn(word, run.stdout)
        self.assertEqual(run.stderr, "")

    def test_the_files_as_shipped(self):
        self.expect(0, "OK: 320 strands (40 guides), 429 cloth vertices, 9 collision shapes")

    def test_hair_without_cloth(self):
        (self.folder/"cloth.json").unlink()
        self.expect(0, "OK: 320 strands")

    def test_cloth_without_hair(self):
        (self.folder/"hair.usda").unlink()
        (self.folder/"hair.json").unlink()
        self.expect(0, "OK: 429 cloth vertices")

    def test_a_missing_shape(self):
        self.edit("collision.json", lambda s: s["shapes"].pop(1))
        self.expect(1, 'hair.json: collides_with names "neck", collision.json has no shape of that name',
                    'cloth.json, sheet "capelet": collides_with names "neck"')

    def test_a_missing_shape_name(self):
        self.edit("collision.json", lambda s: s["shapes"][1].pop("name"))
        self.expect(1, '"name" is missing')

    def test_a_wrong_strand_number(self):
        self.edit("hair.json", lambda s: s["guide_of_strand"].__setitem__(100, 999))
        self.expect(1, "hair.json: strand 100 follows strand 999, there are strands 0 to 319")

    def test_a_follower_as_guide(self):
        self.edit("hair.json", lambda s: s["guide_of_strand"].__setitem__(100, 101))
        self.expect(1, "hair.json: strand 100 follows strand 101, which is not a guide")

    def test_a_strand_too_few(self):
        self.edit("hair.json", lambda s: s["root_joint"].pop())
        self.expect(1, 'hair.json: "root_joint" has 319 entries, hair.usda has 320 strands')

    def test_a_setting_in_usd_as_well(self):
        self.text("hair.usda", 'uniform token wrap = "nonperiodic"',
                  'uniform token wrap = "nonperiodic"\n        float primvars:hair:dampingPerSecond = 0.4')
        self.expect(1, 'hair.usda: "primvars:hair:dampingPerSecond" is a hair setting, it is set only in hair.json')

    def test_a_setting_in_a_second_json(self):
        self.edit("collision.json", lambda s: s["shapes"][0].__setitem__("used_by", ["hair"]))
        self.expect(1, '"used_by" sets a second time what "collides_with"')

    def test_a_shape_repeated_in_cloth(self):
        self.edit("cloth.json", lambda s: s.__setitem__("shapes", []))
        self.expect(1, 'cloth.json: "shapes" does not belong here, it is set in collision.json')

    def test_a_setting_written_twice(self):
        self.text("hair.json", '"damping_per_s": 0.4,', '"damping_per_s": 0.4, "damping_per_s": 0.9,')
        self.expect(1, 'hair.json: "damping_per_s" is written twice')

    def test_a_missing_version(self):
        for name in ("hair.json", "cloth.json", "collision.json"):
            with self.subTest(name):
                self.setUp()
                self.edit(name, lambda s: s.pop("version"))
                self.expect(1, f'{name}: "version" is missing')

    def test_a_version_this_check_does_not_know(self):
        self.edit("cloth.json", lambda s: s.__setitem__("version", 2))
        self.expect(1, "cloth.json: version 2, this check knows version 1")

    def test_an_unknown_joint(self):
        self.edit("hair.json", lambda s: s["root_joint"].__setitem__(0, "Hat"))
        self.expect(1, 'hair.json: "Hat" is not a joint of figure.glb')

    def test_a_value_out_of_range(self):
        self.edit("cloth.json", lambda s: s["cloths"][0]["material"].__setitem__("friction", 35))
        self.expect(1, '"friction" is 35, expected 0 to 1')

    def test_a_pin_off_its_vertex(self):
        self.edit("cloth.json", lambda s: s["cloths"][0]["pins"][3].__setitem__("vertex", 40))
        self.expect(1, '"rest_position" of the pin on vertex 40 is not where figure.glb has that vertex')

    def test_broken_text(self):
        (self.folder/"hair.usda").write_text("#usda 1.0\ndef Xform \"Hair\" {\n")
        self.expect(1, "hair.usda: no whole BasisCurves prim at /Hair/Ponytail")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    unittest.main(verbosity=2)
