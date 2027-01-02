# Hair and cloth beside the .glb

A `.glb` has no strands and no cloth. This is a small proposal for carrying them next to it, on the figure of the
sample one folder up. The `.glb` works alone, with simple stand-ins. An engine with its own hair, cloth or both reads
a few more files. **Every setting is in exactly one file.**

| File | The only source for | Needed |
|---|---|---|
| `figure.glb` | body, skeleton, face, and the simple hair and cloth (`StandIn_Ponytail`, `StandIn_Capelet`) | always |
| `hair.usda` | the strands: points, thickness, colour (OpenUSD `BasisCurves`) | for hair |
| `hair.json` | the joint of each root, which guides lead which strands, stiffness, damping, friction | for hair |
| `cloth.json` | where the cloth is held, its weight, stiffness and friction | for cloth |
| `collision.json` | the body shapes that hair and cloth can touch, each with a name | for either |

`hair.json` and `cloth.json` only name the shapes they touch. Neither needs the other.

Also here: `check.py` and `test_check.py` (check the files), `ashen_shot.py` (loads them into Ashen on Linux),
`make_files.py` (writes the first five files from code), `reference-motion.usd` and `reference/` (to compare with).

## Using the files

All files use the frame of the `.glb`: metres, +Y up, the figure faces +Z. Gravity is 9.81 m/s² towards -Y.
Positions are in the rest pose. Whatever is bound to a joint moves rigidly with it:

    point(t) = jointWorld(t) * inverse(jointWorldAtRest) * point

1. Load `figure.glb` and play `notice`.
2. For hair, hide the node named by `replaces_node` in `hair.json` and draw the strands. The hair tie stays.
3. For cloth, hide the node named by `replaces_node` in `cloth.json` and simulate the sheet of `mesh_node`.
4. Collide each with the shapes it names in `collides_with`.

A reader may skip fields it does not know. A higher `version` may change the meaning of fields.

## hair.usda

`/Hair/Ponytail`: 320 linear curves of 14 points, root first, tip last. Linear, so that every reader puts root and tip
exactly on the first and last point.

| Property | Per | Unit |
|---|---|---|
| `points` | point | m |
| `widths` | point | m, drawn diameter. A curve stands for a small lock, so it is thicker than a hair |
| `primvars:displayColor` | strand | linear RGB, 0 to 1 |

## hair.json (`ashen-hair`, version 1)

| Field | Unit | Meaning |
|---|---|---|
| `curves` | | which prim of `hair.usda` these settings belong to |
| `replaces_node` | | node of the `.glb` to hide |
| `root_joint` | one per strand | joint of the `.glb` the root rides |
| `guide_of_strand` | one per strand | number of the guide a strand follows, from 0. A guide names itself |
| `pinned_points` | points | this many from the root move rigidly with the joint (3: root, one between, the tie) |
| `shape_hold_per_s2` (H), `shape_hold_tie_factor` (F) | 1/s², none | spring `H*(1+F*(1-s)^3)` towards the styled shape, s from 0 at the tie to 1 at the tip |
| `bend_compliance_times_mass_s2` | s² | give of the link between points two apart, four times this three apart |
| `damping_per_s` | 1/s | |
| `friction` | none, 0 to 1 | against the shapes; in Ashen, the share of sliding removed at each solver step |
| `collider_margin_m` | m | added to the radius of every shape for hair |
| `collides_with` | | names from `collision.json` |

Segments do not stretch. The stiffness values and `friction` are hints tuned for Ashen's solver, not physical units
that carry over. The styled shape is the hair **at rest under gravity**: a solver that pulls towards it should carry
the weight too (Ashen's loader lifts each spring target by `9.81 / spring` metres).

A strand that is not a guide is carried by its joint and then takes what its guide moved beyond that, point by point:
`p(t) = carried(p, t) + (guide(t) - carried(guideRest, t))`. Simulating all 320 is just as valid.

## cloth.json (`ashen-cloth`, version 1)

Each entry of `cloths` is one sheet. Its vertices and triangles are those of `mesh_node` in the `.glb` (429 and 768).

| Field | Unit | Meaning |
|---|---|---|
| `pins` | | `vertex`, `rest_position` (m), `joint`, `weight` (1 = fully held). The two top rows, 66 vertices |
| `material.areal_density_kg_per_m2` | kg/m² | weight |
| `material.stretch_stiffness_n_per_m`, `material.shear_stiffness_n_per_m` | N/m | |
| `material.bend_stiffness_n_m` | N·m | |
| `material.damping_per_s` | 1/s | |
| `material.friction` | none, 0 to 1 | |
| `material.thickness_m` | m | half of it is added to the radius of every shape for cloth |
| `collides_with` | | names from `collision.json` |
| `self_collision` | true or false | |

Match pins by `rest_position` if your importer reorders vertices. Ashen and Blender keep the order. The material
values are a plausible light wool. They are not measured.

## collision.json (`ashen-collision`, version 1)

`shapes` are tapered capsules: `name`, `joint`, ends `a` and `b` (m), `radius_a` and `radius_b` (m). Ashen solves them
in the order of `collides_with`.

## Check, load, rebuild

```
python check.py          # Python and numpy. Exit code 0, or 1 with one line for each problem
python test_check.py     # breaks copies on purpose and expects the right message
ASHEN=/path/to/ashen-engine python ashen_shot.py motion.usda [--only hair|cloth]    # motion and measurements
python linux/main.py shot /path/to/hair-and-cloth/ashen_shot.py render --size hd --fps 24    # film, from an Ashen checkout
python make_files.py     # figure.glb, hair.usda and the three .json files (numpy, scipy)
python make_files.py --pack motion.usda reference-motion.usd    # binary USD (usd-core)
```

For the film, `SAMPLE_ONLY=hair` or `SAMPLE_ONLY=cloth` runs one alone. `check.py` compares versions, names and numbers
across the files and `figure.glb`, looks for settings written twice or in the wrong file, and checks ranges. Unlike a
reader, it also reports fields it does not know.

## Where a few points should be

Metres. At 3 s use the last key; a looping player shows the pose of 0 s there.

| Point | 0 s | 1 s | 2 s | 3 s | Set by |
|---|---|---|---|---|---|
| root of strand 0 (first point) | 0.0009, 1.6148, -0.1119 | -0.0121, 1.6202, -0.1077 | -0.0655, 1.5948, -0.1010 | -0.0230, 1.6034, -0.0820 | the skeleton |
| tie point of strand 0 (third point) | 0.0004, 1.6197, -0.1140 | -0.0128, 1.6252, -0.1095 | -0.0668, 1.5996, -0.1030 | -0.0243, 1.6083, -0.0839 | the skeleton |
| capelet vertex 16 (collar, middle of the back) | 0.0000, 1.4460, -0.0818 | 0.0000, 1.4447, -0.0862 | -0.0278, 1.4300, -0.0737 | 0.0133, 1.4370, -0.0590 | the skeleton |
| tip of strand 0 (last point) | 0.0013, 1.3888, -0.1296 | -0.0088, 1.3949, -0.1387 | -0.0904, 1.3719, -0.0997 | -0.0428, 1.3778, -0.0836 | Ashen's solver |
| capelet vertex 412 (hem, middle of the back) | 0.0013, 1.1954, -0.1144 | 0.0010, 1.1938, -0.1157 | -0.0301, 1.1791, -0.1050 | 0.0116, 1.1865, -0.0927 | Ashen's solver |

The first three should agree to a millimetre in any engine. The last two will differ with the solver.

## What changed since the first version

- `hair.usda` holds only the strands. Points, widths and colours are the same; the `hair:` primvars are gone.
- `hair.json` is new. `isGuide` and `guideCurve` became one list, `guide_of_strand`. The hair friction, before a number
  inside the loader, and the hair margin, before in `cloth.json`, are here too.
- `collision.json` is new: the same nine capsules, taken out of `cloth.json`. Their `used_by` became the
  `collides_with` lists.
- `cloth.json` no longer holds the shapes, hair margin, gravity, frame and note.
- The loader runs hair, cloth or both. `check.py` and `test_check.py` are new.
- `figure.glb`, `reference-motion.usd` and `reference/` are unchanged. The captions in those pictures do not name the new files.

## The names of the formats

The three `.json` files are now `ashen-hair`, `ashen-cloth` and `ashen-collision`, all version 1, the names an engine
reads. Before they began with `ashen-sample-`, and `cloth.json` was version 2. Only `format` and `version` changed;
every other value, the geometry and the reference motion are the same.

## What was tried, and what was not

Tried with Ashen on Linux (commit 99c81541), on the processor:

- hair and cloth together give the same points as the first version in all 73 frames (difference 0 mm), and each alone
  gives the same points as together
- roots to scalp and pinned vertices to stand-in at most 0.01 mm; no capelet vertex under the shirt
- worst stretch over the clip: hair segments 0.03 %, capelet edges 2.6 %
- a still of each of the three runs, drawn in software (llvmpipe)
- `hair.usda`: the 30 validators of OpenUSD 26.11, no findings

**Not tried:** Windows and Mac, ray tracing, Unreal, Unity, Godot, any other hair or cloth solver. Blender and Ashen's
own `agent bring` were tried with the first version only.

## Licence

Everything here was made from nothing for this test, by code, and is dedicated to the public domain under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). No third-party models, textures, scans or motion data.
