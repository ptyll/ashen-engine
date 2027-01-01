# Hair and cloth beside the .glb

A `.glb` has no strands and no cloth. This is a small proposal for carrying them next to it, on the figure of the
sample one folder up. The `.glb` works alone, with simple stand-ins. An engine that has its own hair or cloth hides
the stand-ins and reads two more files.

| File | What it is | Needed |
|---|---|---|
| `figure.glb` | the sample figure, its ponytail split off as `StandIn_Ponytail`, plus a short capelet `StandIn_Capelet` (19,996 triangles) | yes |
| `hair.usda` | the same ponytail as 320 curves, OpenUSD `BasisCurves` | optional |
| `cloth.json` | the capelet as a sheet of fabric: pins, material, what it collides with | optional |
| `reference-motion.usd` | what Ashen on Linux computed for the 3 s clip, to compare with | never needed |
| `reference/` | four pictures and a 3 s video, stand-ins left, live hair and capelet right | never needed |
| `make_files.py` | writes the first three files from code | |
| `ashen_shot.py` | loads those three into Ashen, simulates and draws them, writes the motion | |

`hair.usda` and `cloth.json` do not depend on each other, except that the colliders for both are in `cloth.json`.

## Frame

All files use the frame of the `.glb`: metres, +Y up, the figure faces +Z. Positions in `hair.usda` and `cloth.json`
are in the rest pose. Anything bound to a joint moves rigidly with it:

    point(t) = jointWorld(t) * inverse(jointWorldAtRest) * point

## Joining them to the .glb

1. Load `figure.glb` and play `notice`.
2. If you draw `hair.usda`, hide node `StandIn_Ponytail` (named in `primvars:hair:replacesNode`). The hair tie
   stays. Each curve's root sits on the scalp and rides the joint in `primvars:hair:rootJoint` (`Head`).
3. If you simulate the capelet, hide node `StandIn_Capelet` and simulate its vertices and triangles.

## hair.usda

`/Hair/Ponytail`, 320 curves of 14 points, root first, tip last. The first 40 curves are guides.

The curves are **linear**. Root and tip are then exactly the first and last point in every reader, and a simulation's
particles are the points themselves. Cubic curves would be smoother with fewer points, but readers differ in how they
treat the ends of a cubic curve (`wrap`), and a root a few millimetres off the head is the error we want to rule out.

`widths` are drawn diameters in metres, thicker than a human hair: each curve stands for a small lock.
`displayColor` is linear RGB, one per curve.

| Primvar | Interpolation | Meaning | Needed |
|---|---|---|---|
| `hair:rootJoint` | uniform token | joint of the `.glb` the root rides | yes |
| `hair:isGuide` | uniform int | 1 for a curve to simulate | if you use guides |
| `hair:guideCurve` | uniform int | index of the guide a curve follows, a guide names itself | if you use guides |
| `hair:pinnedPoints` | constant int | this many points from the root move rigidly with the joint (3: root, one between, the tie) | yes, to simulate |
| `hair:shapeHoldPerSecondSquared`, `hair:shapeHoldTieFactor` | constant float | spring `H*(1+F*(1-s)^3)` towards the styled shape, s from 0 at the tie to 1 at the tip | hint |
| `hair:bendComplianceTimesMass`, `hair:dampingPerSecond` | constant float | stiffness over two points, and damping, as Ashen's solver takes them | hint |

The stiffness values are hints tuned for Ashen's solver. They are not physical units that carry over to another one.

**The styled shape is the hair at rest under gravity.** A solver that pulls towards it should carry the weight too:
Ashen's loader lifts each spring target by `9.81 / hold` metres.

**Followers.** A curve that is not a guide is carried by its joint and then takes what its guide moved beyond that:
`p(t) = carried(p, t) + (guide(t) - carried(guideRest, t))`, point by point. Simulating all 320 is just as valid.

## cloth.json

SI units. `version` is 1. **A reader skips fields it does not know.** A higher version may change meanings.

- `colliders`: capsules with a radius at each end, each on one joint. `used_by` says whether hair, cloth or both
  meet it. Hair adds `hair_collider_margin_m` to the radius, cloth adds half its thickness.
- `cloths[]`: `mesh_node` is the node in the `.glb` whose vertices and triangles are the sheet. `pins` are the two
  top rows (66 vertices), each on joint `Chest`. Match them by `rest_position` if your importer reorders vertices.
  Ashen and Blender keep the order.
- `material`: areal density (kg/m2), stretch and shear stiffness (N/m), bending stiffness (N m), damping (1/s),
  friction, thickness (m). The values are a plausible light wool. They are not measured.

### How the values go into Ashen

| cloth.json | Ashen |
|---|---|
| `areal_density_kg_per_m2`, `stretch_stiffness_n_per_m`, `shear_stiffness_n_per_m`, `bend_stiffness_n_m`, `friction`, `thickness_m` | one entry of `studio.fabrics.FABRICS` (`density`, `stretch`, `shear`, `bend`, `friction`, `thickness`), then `fabrics.fabric()` gives the links, hinges, weights and friction of `studio.cloth.Cloth` |
| `damping_per_s` | `Cloth(damping=)` |
| `pins` | `freedom = 0`, and the pin positions of each step |
| `colliders` | `step(bodies=)`, one row `ax ay az radius bx by bz radius` each |
| `gravity` | fixed in Ashen: 9.81 down |

Ashen is Z up, so the loader turns (x, y, z) into (x, -z, y). The capelet does not collide with itself.

## reference-motion.usd

73 samples at 24 per second: the **40 guide curves** and the capelet vertices. The other 280 curves follow from the
guide rule above, which keeps the file at 1 MB. It is one solver's result, not a target to match exactly.

## Where a few points should be

Metres. At 3 s use the last key; a looping player shows the pose of 0 s there.

| Point | 0 s | 1 s | 2 s | 3 s | Set by |
|---|---|---|---|---|---|
| root of curve 0 (first point) | 0.0009, 1.6148, -0.1119 | -0.0121, 1.6202, -0.1077 | -0.0655, 1.5948, -0.1010 | -0.0230, 1.6034, -0.0820 | the skeleton |
| tie point of curve 0 (third point) | 0.0004, 1.6197, -0.1140 | -0.0128, 1.6252, -0.1095 | -0.0668, 1.5996, -0.1030 | -0.0243, 1.6083, -0.0839 | the skeleton |
| capelet vertex 16 (collar, middle of the back) | 0.0000, 1.4460, -0.0818 | 0.0000, 1.4447, -0.0862 | -0.0278, 1.4300, -0.0737 | 0.0133, 1.4370, -0.0590 | the skeleton |
| tip of curve 0 (last point) | 0.0013, 1.3888, -0.1296 | -0.0088, 1.3949, -0.1387 | -0.0904, 1.3719, -0.0997 | -0.0428, 1.3778, -0.0836 | Ashen's solver |
| capelet vertex 412 (hem, middle of the back) | 0.0013, 1.1954, -0.1144 | 0.0010, 1.1938, -0.1157 | -0.0301, 1.1791, -0.1050 | 0.0116, 1.1865, -0.0927 | Ashen's solver |

The first three should agree to a millimetre in any engine. The last two will differ with the solver.

## What was tried

Measured at 0, 1, 2 and 3 s, in Ashen's Python and again in Blender after importing the files:

- roots to the scalp mesh: at most 0.01 mm
- pinned cloth vertices to the skinned stand-in: at most 0.01 mm
- capelet above the shirt: 0.6 to 1.6 mm at the closest vertex, about 14 mm in the middle, no vertex under it
- loose hair points to the capelet: 7 mm or more, none under it (Ashen only)
- worst stretch over the whole clip: hair segments 0.03 %, capelet edges 2.6 %

Checked with:

- `figure.glb`: Khronos glTF-Validator 2.0.0-dev.3.10, no errors, warnings, infos or hints
- `hair.usda`, `reference-motion.usd`: all 30 validators of OpenUSD 26.11 (`UsdValidation`), no findings. The
  `usdchecker` program itself was not run.
- Ashen on Linux (commit c69fc439, OpenGL): all three files loaded, simulated and drawn with `ashen_shot.py`
- Blender 5.3.1 (the `bpy` module): all files imported

**Not tried:** Ashen on Windows or Mac, ray tracing, Unreal, Unity, Godot, any other hair or cloth solver.

## What gets lost

- Ashen's own `agent bring hair.usda` makes the curves into thin tubes (49,920 triangles) of one colour. It drops the
  colour of each curve and all `hair:` primvars, so the hair is not bound to the head and does not move.
- `agent bring reference-motion.usd` keeps the capelet's motion as 72 shapes, but the curves stand still.
- Blender 5.3.1 imports the curves, widths, colours and the int primvars. It refuses `hair:rootJoint` (a token array),
  and the constant primvars are not among the curves' attributes.
- `ashen_shot.py` draws the capelet smoothed by one subdivision, so the picture differs slightly from the raw sheet.

So: geometry travels well in USD, the hair's binding and solver settings may not survive an importer. If that matters,
those few fields could move into a small JSON beside the curves, like `cloth.json`.

## Rebuild

```
python make_files.py                                    # figure.glb, hair.usda, cloth.json   (numpy, scipy)
ASHEN=/path/to/ashen-engine python ashen_shot.py motion.usda      # motion and measurements   (Ashen's Python)
python make_files.py --pack motion.usda reference-motion.usd      # binary USD                (usd-core)
cd /path/to/ashen-engine
python linux/main.py shot /path/to/hair-and-cloth/ashen_shot.py render --size hd --fps 24     # the film
```

`reference/` is that film scaled to 960 x 540 with ffmpeg, and four of its frames.

## Licence

Everything here was made from nothing for this test, by code, and is dedicated to the public domain under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). No third-party models, textures, scans or motion data.
