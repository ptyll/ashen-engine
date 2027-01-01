#!/usr/bin/env python3
"""Checks the hair and cloth files of this folder against each other and against figure.glb. Needs Python and numpy.

    python check.py [folder]

Hair is hair.usda with hair.json, cloth is cloth.json. One of the two may be absent. collision.json and figure.glb
are needed. Exit code 0: nothing wrong. 1: problems, one on each line. 2: no such folder.
"""
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

VERSIONS = {"hair.json": 1, "cloth.json": 2, "collision.json": 1}
HEADER = {"format": str, "version": int, "licence": str, "units": str}
# A field is a type, "vec3", [type] for a list, or (lowest, highest) for a number.
HAIR = {"curves": str, "replaces_node": str, "pinned_points": int, "shape_hold_per_s2": (0, 1e4),
        "shape_hold_tie_factor": (0, 1e3), "bend_compliance_times_mass_s2": (0, 1), "damping_per_s": (0, 100),
        "friction": (0, 1), "collider_margin_m": (0, .05), "collides_with": [str], "root_joint": [str],
        "guide_of_strand": [int]}
CLOTH = {"cloths": [dict]}
SHEET = {"name": str, "mesh_node": str, "replaces_node": str, "topology": dict, "pins": [dict], "pin_rule": str,
         "material": dict, "collides_with": [str], "self_collision": bool}
TOPOLOGY = {"vertex_count": int, "triangle_count": int, "columns": int, "rows": int, "order": str}
PIN = {"vertex": int, "rest_position": "vec3", "joint": str, "weight": (0, 1)}
MATERIAL = {"areal_density_kg_per_m2": (.01, 5), "stretch_stiffness_n_per_m": (1, 1e6),
            "shear_stiffness_n_per_m": (0, 1e6), "bend_stiffness_n_m": (0, 1), "damping_per_s": (0, 100),
            "friction": (0, 1), "thickness_m": (1e-5, .02)}
COLLISION = {"rule": str, "shapes": [dict]}
SHAPE = {"name": str, "type": str, "joint": str, "a": "vec3", "radius_a": (.001, 1), "b": "vec3", "radius_b": (.001, 1)}
OWNERS = {"hair.json": (HAIR,), "cloth.json": (CLOTH, SHEET, TOPOLOGY, PIN, MATERIAL), "collision.json": (COLLISION, SHAPE)}
CURVE_PROPERTIES = {"curveVertexCounts", "points", "widths", "extent", "type", "wrap", "primvars:displayColor"}

problems = []


def problem(text):
    problems.append(text)


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and bool(np.isfinite(v))


def right(value, kind):
    if isinstance(kind, list):
        return isinstance(value, list) and all(right(v, kind[0]) for v in value)
    if kind == "vec3":
        return isinstance(value, list) and len(value) == 3 and all(map(is_number, value))
    if isinstance(kind, tuple):
        return is_number(value)
    return type(value) is kind


def fields(where, obj, spec):
    """Every field of spec is there, of its kind and in its range, and there is nothing else."""
    for key, kind in spec.items():
        if key not in obj:
            problem(f'{where}: "{key}" is missing')
        elif not right(obj[key], kind):
            problem(f'{where}: "{key}" has the wrong kind of value')
        elif isinstance(kind, tuple) and not kind[0] <= obj[key] <= kind[1]:
            problem(f'{where}: "{key}" is {obj[key]}, expected {kind[0]:g} to {kind[1]:g}')
    for key in sorted(obj.keys()-spec.keys()):
        homes = [name for name, specs in OWNERS.items() if any(key in s for s in specs)]
        if key == "used_by":
            problem(f'{where}: "used_by" sets a second time what "collides_with" in hair.json and cloth.json says')
        elif homes:
            problem(f'{where}: "{key}" does not belong here, it is set in {" or ".join(homes)}')
        else:
            problem(f'{where}: unknown field "{key}"')


def read_json(path):
    def once(pairs):
        seen = {}
        for key, value in pairs:
            if key in seen:
                problem(f'{path.name}: "{key}" is written twice')
            seen[key] = value
        return seen

    try:
        spec = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=once)
    except (OSError, ValueError) as error:
        return problem(f"{path.name}: cannot be read ({error})")
    if not isinstance(spec, dict):
        return problem(f"{path.name}: is not a JSON object")
    if "version" not in spec:
        problem(f'{path.name}: "version" is missing')
    elif spec["version"] != VERSIONS[path.name]:
        problem(f'{path.name}: version {spec["version"]}, this check knows version {VERSIONS[path.name]}')
    kind = "ashen-sample-"+path.stem
    if spec.get("format") != kind:
        problem(f'{path.name}: "format" should be "{kind}"')
    return spec


def read_usda(path, prim):
    """The properties of the curves prim of a text USD file, as written: {name: text of the value}."""
    try:
        data = path.read_bytes()
    except OSError as error:
        return problem(f"hair.usda: cannot be read ({error})")
    if not data.startswith(b"#usda"):
        return problem("hair.usda: is not text USD (usdcat can turn a binary file into text)")
    text = data.decode("utf-8")
    for name in sorted(set(re.findall(r"[\w:]*\bhair:\w+", text))):
        problem(f'hair.usda: "{name}" is a hair setting, it is set only in hair.json')
    body = re.search(r'def BasisCurves "%s"[^{}]*\{([^{}]*)\}' % re.escape(prim.split("/")[-1]), text)
    if not body:
        return problem(f'hair.usda: no whole BasisCurves prim at {prim}, which hair.json names in "curves"')
    line = r'^\s*(?:(?:custom|uniform|varying) )*[\w\[\]]+ ([\w:.]+) = (\[[^\]]*\]|"[^"]*"|\S+)'
    return dict(re.findall(line, body[1], re.M))


def numbers(value):
    return np.array(re.findall(r"[^\s,()\[\]]+", value), float)


def read_glb(path):
    """Joint names, and for each node with a mesh its vertices and number of triangles."""
    data = path.read_bytes()
    assert data[:4] == b"glTF", "figure.glb is not a .glb file"
    size = struct.unpack_from("<I", data, 12)[0]
    gltf, binary = json.loads(data[20:20+size]), data[28+size:]
    nodes = gltf["nodes"]
    joints = {nodes[j].get("name") for skin in gltf.get("skins", []) for j in skin["joints"]}

    def positions(accessor):
        a = gltf["accessors"][accessor]
        view = gltf["bufferViews"][a["bufferView"]]
        assert a["componentType"] == 5126 and a["type"] == "VEC3", "figure.glb: positions are not float vectors"
        step, start = view.get("byteStride", 12), view.get("byteOffset", 0)+a.get("byteOffset", 0)
        return np.array([struct.unpack_from("<3f", binary, start+i*step) for i in range(a["count"])])

    def mesh(node):
        parts = gltf["meshes"][node["mesh"]]["primitives"]
        return (np.concatenate([positions(p["attributes"]["POSITION"]) for p in parts]),
                sum(gltf["accessors"][p["indices"]]["count"]//3 for p in parts))

    return joints, {n.get("name"): (lambda n=n: mesh(n)) for n in nodes if "mesh" in n}


def check_strands(hair, got):
    for name in sorted(got.keys()-CURVE_PROPERTIES):
        if "hair:" not in name:
            problem(f'hair.usda: unexpected property "{name}", the file holds only the strands')
    try:
        counts = numbers(got["curveVertexCounts"]).astype(int)
        points = numbers(got["points"]).reshape(-1, 3)
        widths = numbers(got["widths"])
        colors = numbers(got["primvars:displayColor"]).reshape(-1, 3)
    except (KeyError, ValueError):
        return problem("hair.usda: curveVertexCounts, points, widths or displayColor is missing or malformed")
    n = len(counts)
    if not n or counts.min() < 2 or counts.sum() != len(points):
        return problem(f"hair.usda: curveVertexCounts add up to {counts.sum()}, there are {len(points)} points")
    if len(widths) != len(points):
        problem(f"hair.usda: {len(widths)} widths for {len(points)} points")
    if len(colors) != n:
        problem(f"hair.usda: {len(colors)} colours for {n} strands")
    if not (np.isfinite(points).all() and np.abs(points).max() < 10):
        problem("hair.usda: a point is not a number or more than 10 m from the origin")
    if not (widths.size and ((widths > 0) & (widths < .02)).all()):
        problem("hair.usda: a width is outside 0 to 0.02 m")
    if not ((colors >= 0) & (colors <= 1)).all():
        problem("hair.usda: a colour is outside 0 to 1")
    if not 1 <= hair["pinned_points"] < counts.min():
        problem(f'hair.json: "pinned_points" is {hair["pinned_points"]}, expected 1 to {counts.min()-1}')
    for key in ("root_joint", "guide_of_strand"):
        if len(hair[key]) != n:
            problem(f'hair.json: "{key}" has {len(hair[key])} entries, hair.usda has {n} strands')
    guide_of = hair["guide_of_strand"]
    for strand, guide in enumerate(guide_of[:n]):
        if not 0 <= guide < min(n, len(guide_of)):
            problem(f"hair.json: strand {strand} follows strand {guide}, there are strands 0 to {n-1}")
        elif guide_of[guide] != guide:
            problem(f"hair.json: strand {strand} follows strand {guide}, which is not a guide")
    return n, len({g for i, g in enumerate(guide_of) if g == i})


def check_cloth(sheet, meshes):
    where = f'cloth.json, sheet "{sheet["name"]}"'
    if sheet["mesh_node"] not in meshes:
        return problem(f'{where}: figure.glb has no mesh node "{sheet["mesh_node"]}"')
    vertices, triangles = meshes[sheet["mesh_node"]]()
    top = sheet["topology"]
    for key, there in (("vertex_count", len(vertices)), ("triangle_count", triangles)):
        if top[key] != there:
            problem(f'{where}: "{key}" is {top[key]}, figure.glb has {there}')
    if top["columns"]*top["rows"] != top["vertex_count"]:
        problem(f"{where}: columns times rows is not vertex_count")
    seen = set()
    for pin in sheet["pins"]:
        i = pin["vertex"]
        if not 0 <= i < len(vertices):
            problem(f"{where}: pin on vertex {i}, there are vertices 0 to {len(vertices)-1}")
        elif i in seen:
            problem(f"{where}: vertex {i} is pinned twice")
        elif np.linalg.norm(vertices[i]-pin["rest_position"]) > 1e-4:
            problem(f'{where}: "rest_position" of the pin on vertex {i} is not where figure.glb has that vertex')
        seen.add(i)


def check(folder):
    has_hair = (folder/"hair.usda").exists() or (folder/"hair.json").exists()
    has_cloth = (folder/"cloth.json").exists()
    if not has_hair and not has_cloth:
        return problem("there is neither hair nor cloth to check")
    collision = read_json(folder/"collision.json")
    hair = read_json(folder/"hair.json") if has_hair else None
    cloth = read_json(folder/"cloth.json") if has_cloth else None

    # Fields first: what follows relies on them.
    if collision:
        fields("collision.json", collision, HEADER | COLLISION)
        for i, shape in enumerate(collision.get("shapes") if right(collision.get("shapes"), [dict]) else []):
            fields(f'collision.json, shape "{shape.get("name", i)}"', shape, SHAPE)
    if hair:
        fields("hair.json", hair, HEADER | HAIR)
    sheets = []
    if cloth:
        fields("cloth.json", cloth, HEADER | CLOTH)
        sheets = cloth.get("cloths") if right(cloth.get("cloths"), [dict]) else []
        for sheet in sheets:
            where = f'cloth.json, sheet "{sheet.get("name")}"'
            fields(where, sheet, SHEET)
            for key, spec in (("topology", TOPOLOGY), ("material", MATERIAL)):
                if isinstance(sheet.get(key), dict):
                    fields(f"{where}, {key}", sheet[key], spec)
            for i, pin in enumerate(sheet.get("pins") if right(sheet.get("pins"), [dict]) else []):
                fields(f"{where}, pin {i}", pin, PIN)
    if problems:
        return

    joints, meshes = read_glb(folder/"figure.glb")
    names = [s["name"] for s in collision["shapes"]]
    for name in sorted({n for n in names if names.count(n) > 1}):
        problem(f'collision.json: two shapes are named "{name}"')
    users = ([("hair.json", hair)] if hair else [])+[(f'cloth.json, sheet "{s["name"]}"', s) for s in sheets]
    for where, user in users:
        for name in user["collides_with"]:
            if name not in names:
                problem(f'{where}: collides_with names "{name}", collision.json has no shape of that name')
            elif user["collides_with"].count(name) > 1:
                problem(f'{where}: collides_with names "{name}" twice')
        if user["replaces_node"] not in meshes:
            problem(f'{where}: figure.glb has no mesh node "{user["replaces_node"]}"')
    used = [(f'collision.json, shape "{s["name"]}"', s["joint"]) for s in collision["shapes"]]
    used += [("hair.json", j) for j in (hair["root_joint"] if hair else [])]
    used += [("cloth.json", pin["joint"]) for s in sheets for pin in s["pins"]]
    for where, joint in dict.fromkeys(used):
        if joint not in joints:
            problem(f'{where}: "{joint}" is not a joint of figure.glb')

    said = []
    curves = read_usda(folder/"hair.usda", hair["curves"]) if hair else None
    if curves is not None:
        counts = check_strands(hair, curves)
        if counts:
            said.append(f"{counts[0]} strands ({counts[1]} guides)")
    for sheet in sheets:
        check_cloth(sheet, meshes)
        said.append(f'{sheet["topology"]["vertex_count"]} cloth vertices')
    said.append(f"{len(names)} collision shapes")
    return ", ".join(said)


def main(args):
    folder = Path(args[0]) if args else Path(__file__).resolve().parent
    if not folder.is_dir():
        print(f"{folder}: no such folder")
        return 2
    problems.clear()
    try:
        summary = check(folder)
    except Exception as error:                                       # a broken file must end in words, not a traceback
        summary = problem(f"the files cannot be checked ({type(error).__name__}: {error})")
    for line in problems[:30]:
        print(line)
    if len(problems) > 30:
        print(f"and {len(problems)-30} more")
    if not problems:
        print(f"OK: {summary}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
