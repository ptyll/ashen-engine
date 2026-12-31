# Ashen sample figure

A small test file for checking what a glTF 2.0 importer loads: a skinned figure, four face shapes,
and one 3 second clip. It is a plain sample, not a finished character.

File: `ashen-sample-figure.glb`, 0.94 MB, 19,228 triangles, 11,110 vertices. No extensions, no textures,
no compression. At most 4 joint influences per vertex.

## Units and axes

- Metres. +Y up, the figure faces +Z (glTF convention). Its left is +X.
- Stands on the floor plane y = 0, height 1.700 m.
- All joints have identity rest rotation, so a joint's local axes are the world axes at rest.

## Clip

`notice`, 3.0 s, 73 keys at 24 per second (t = 0 to 3 s), LINEAR interpolation.

| Time (s) | What happens |
|---|---|
| 0.00 to 0.46 | stands and breathes |
| 0.46 to 0.62 | eyes move to its left |
| 0.72 to 1.50 | head and neck follow, eyes counter-rotate |
| 0.83 to 1.25 | blink, fully closed at 1.00 |
| 1.45 to 2.35 | smile grows |
| 1.15 to 2.95 | weight shifts, one small step of the left foot |
| 1.95 to 3.00 | lips part a little |
| whole clip | ponytail and fringe lag behind and settle (baked to joint keys, no physics needed) |

## Nodes

- `Rig`: parent of the joint tree
- skinned mesh nodes (scene roots, all use the one skin): `HeadMesh`, `EyeBall_L`, `EyeBall_R`, `Hair`, `Body`, `Clothes`, `Shoes`

## Joints

Rest positions in metres.

| Joint | Parent | x | y | z |
|---|---|---|---|---|
| Hips | (Rig) | 0.0000 | 0.9500 | -0.0050 |
| Spine | Hips | 0.0000 | 1.0600 | 0.0000 |
| Chest | Spine | 0.0000 | 1.2000 | -0.0050 |
| Neck | Chest | 0.0000 | 1.4300 | -0.0150 |
| Head | Neck | 0.0000 | 1.5000 | -0.0080 |
| Eye_L | Head | 0.0315 | 1.5780 | 0.0630 |
| Eye_R | Head | -0.0315 | 1.5780 | 0.0630 |
| Fringe | Head | 0.0120 | 1.6680 | 0.0450 |
| Ponytail_1 | Head | 0.0000 | 1.6170 | -0.1080 |
| Ponytail_2 | Ponytail_1 | 0.0000 | 1.5780 | -0.1460 |
| Ponytail_3 | Ponytail_2 | 0.0000 | 1.5080 | -0.1530 |
| Shoulder_L | Chest | 0.0450 | 1.3750 | -0.0120 |
| UpperArm_L | Shoulder_L | 0.1630 | 1.3550 | -0.0120 |
| Forearm_L | UpperArm_L | 0.2220 | 1.0900 | -0.0160 |
| Hand_L | Forearm_L | 0.2620 | 0.8520 | 0.0020 |
| Thigh_L | Hips | 0.0860 | 0.9000 | -0.0050 |
| Shin_L | Thigh_L | 0.0920 | 0.4900 | 0.0060 |
| Foot_L | Shin_L | 0.0960 | 0.0850 | -0.0120 |
| Toe_L | Foot_L | 0.0970 | 0.0260 | 0.0850 |
| Shoulder_R | Chest | -0.0450 | 1.3750 | -0.0120 |
| UpperArm_R | Shoulder_R | -0.1630 | 1.3550 | -0.0120 |
| Forearm_R | UpperArm_R | -0.2220 | 1.0900 | -0.0160 |
| Hand_R | Forearm_R | -0.2620 | 0.8520 | 0.0020 |
| Thigh_R | Hips | -0.0860 | 0.9000 | -0.0050 |
| Shin_R | Thigh_R | -0.0920 | 0.4900 | 0.0060 |
| Foot_R | Shin_R | -0.0960 | 0.0850 | -0.0120 |
| Toe_R | Foot_R | -0.0970 | 0.0260 | 0.0850 |

`Fringe` and `Ponytail_1..3` are extra joints for follow-through. An engine with its own hair
motion can ignore their keys and drive them itself.

## Face shapes (morph targets)

On mesh `HeadMesh`, on every primitive, with positions and normals. Names in `mesh.extras.targetNames`.

| Index | Name | Effect |
|---|---|---|
| 0 | blink_left | closes the left eye |
| 1 | blink_right | closes the right eye |
| 2 | smile | mouth corners, cheeks and lower lids rise |
| 3 | jaw_open | lower jaw and lip drop, teeth show |

The eyeballs are separate spheres, each skinned fully to `Eye_L` or `Eye_R`.

## Materials

Plain factors only. Colours below are sRGB; the file stores them as linear `baseColorFactor`.

| Material | sRGB | Roughness | Double sided |
|---|---|---|---|
| Skin | #d9a98c | 0.62 | no |
| Lips | #ac655e | 0.46 | no |
| Brow | #4a2f22 | 0.8 | no |
| Lash | #2a1a14 | 0.7 | yes |
| MouthInside | #4a1c1c | 0.8 | yes |
| Teeth | #e8e2d6 | 0.35 | yes |
| Sclera | #e6e2df | 0.22 | no |
| Iris | #4f6f68 | 0.18 | no |
| Pupil | #0d0b0b | 0.12 | no |
| Hair | #5a3524 | 0.48 | no |
| HairTie | #c4553a | 0.6 | no |
| Shirt | #2f7f86 | 0.85 | no |
| Trousers | #2c3447 | 0.88 | no |
| Shoes | #d8d4cc | 0.6 | no |
| Sole | #6d675f | 0.8 | no |

## Expected values

World positions of joints in metres, to check that the skeleton and clip load correctly.

| Joint | t = 0 s | t = 1 s | t = 2 s | t = 3 s |
|---|---|---|---|---|
| Hips | 0.0000, 0.9500, -0.0050 | 0.0000, 0.9500, -0.0050 | -0.0186, 0.9352, 0.0070 | 0.0220, 0.9410, 0.0170 |
| Head | 0.0000, 1.5000, -0.0080 | 0.0003, 1.4997, -0.0112 | -0.0175, 1.4852, -0.0028 | 0.0257, 1.4910, 0.0128 |
| Eye_L | 0.0315, 1.5780, 0.0630 | 0.0416, 1.5736, 0.0591 | 0.0492, 1.5638, 0.0359 | 0.0943, 1.5678, 0.0516 |
| Hand_L | 0.2620, 0.8520, 0.0020 | 0.2622, 0.8534, 0.0069 | 0.2640, 0.8484, 0.0363 | 0.2932, 0.8466, -0.0003 |
| Hand_R | -0.2620, 0.8520, 0.0020 | -0.2622, 0.8534, 0.0069 | -0.2927, 0.8448, 0.0558 | -0.2353, 0.8451, 0.0799 |
| Foot_L | 0.0960, 0.0850, -0.0120 | 0.0960, 0.0850, -0.0120 | 0.1407, 0.0905, 0.0426 | 0.1410, 0.0850, 0.0430 |
| Foot_R | -0.0960, 0.0850, -0.0120 | -0.0960, 0.0850, -0.0120 | -0.0960, 0.0850, -0.0120 | -0.0960, 0.0850, -0.0120 |
| Toe_L | 0.0970, 0.0260, 0.0850 | 0.0970, 0.0260, 0.0850 | 0.1697, 0.0419, 0.1410 | 0.1687, 0.0260, 0.1360 |
| Ponytail_3 | 0.0000, 1.5080, -0.1530 | -0.0070, 1.5166, -0.1558 | -0.0758, 1.4883, -0.1354 | -0.0667, 1.5022, -0.1212 |

| Value | t = 0 s | t = 1 s | t = 2 s | t = 3 s |
|---|---|---|---|---|
| weight blink_left | 0.000 | 1.000 | 0.000 | 0.000 |
| weight blink_right | 0.000 | 1.000 | 0.000 | 0.000 |
| weight smile | 0.000 | 0.000 | 0.564 | 0.900 |
| weight jaw_open | 0.000 | 0.000 | 0.005 | 0.070 |
| head forward (unit vector) | 0.000, 0.000, 1.000 | 0.135, -0.057, 0.989 | 0.515, 0.045, 0.856 | 0.534, 0.020, 0.845 |
| left eye gaze (unit vector) | 0.000, 0.000, 1.000 | 0.479, -0.010, 0.878 | 0.521, 0.017, 0.854 | 0.522, 0.019, 0.853 |

A player that loops the clip shows t = 0 again at exactly t = 3 s. Hold the last key to compare that column.
Khronos glTF-Validator 2.0.0-dev.3.10 reports no errors and no warnings for the shipped file.

## Reference pictures

`reference/` holds `notice-0.0s.png` to `notice-3.0s.png`, one every 0.5 s (full figure and face), and
`blink-closed.png` and `smile.png` close up. They were rendered in Blender (Cycles) from this file.
Lighting and shading will differ in other engines; compare poses and shapes, not colours.

## Rebuild

```
python make_sample.py
```

Python 3.10 or newer with numpy and scipy. The script writes the `.glb` and this file.

## Licence

The figure, its skeleton, shapes, animation and the script were made from nothing for this test, by code.
No third-party models, textures, scans or motion data were used. They are dedicated to the public domain
under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

`reference/ashen-linux.mp4` shows the same file in Ashen on Linux (OpenGL), with a light more from the front than the default one.
