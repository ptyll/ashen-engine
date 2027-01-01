"""Loads figure.glb with hair and cloth files into Ashen on Linux, moves the hair and the capelet and draws them.

Hair is hair.usda with hair.json, cloth is cloth.json, and both meet the shapes of collision.json. It runs both, or
one alone: with SAMPLE_ONLY=hair or SAMPLE_ONLY=cloth the files of the other are not opened and its stand-in stays.

Draw it, from an Ashen checkout:

    python linux/main.py shot /path/to/hair-and-cloth/ashen_shot.py render --size hd --fps 24

Left is figure.glb as it is, with its stand-ins. Right is the same figure with the replaced stand-ins hidden and
the ponytail and capelet moved by Ashen's cloth solver.

Write the motion and print the measurements (ASHEN is the checkout):

    ASHEN=/path/to/ashen python ashen_shot.py motion.usda [--only hair|cloth]
"""
import json
import os
import sys
from functools import cache
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    engine = Path(os.environ["ASHEN"]).resolve()
    sys.path[:0] = [str(engine/"linux"), str(engine/"linux"/"lib"), str(engine/"Ashen Bridge"/"Bridge")]
    sys.path.append(str(engine/"mac"))

DURATION, ASPECT = 3, "wide"
HERE = Path(__file__).resolve().parent
FPS, FRAMES, PER_FRAME, STEPS, SETTLE = 24, 72, 4, 24, 1.5
CLIP = "notice"


def to_ashen(p):
    """The files are +Y up and face +Z. Ashen is +Z up and the figure faces -Y."""
    p = np.asarray(p, float)
    return np.stack((p[..., 0], -p[..., 2], p[..., 1]), -1)


def to_file(p):
    return np.stack((p[..., 0], p[..., 2], -p[..., 1]), -1)


def apply(M, p):
    return p @ M[:3, :3].T+M[:3, 3]


@cache
def figure():
    from studio import model
    path = HERE/"figure.glb"
    return model.Model(*model.read(path.read_bytes(), path))


def carry(t):
    """For each joint the matrix that takes a rest-pose point to time t."""
    made = figure()
    rest = made.stand(0, "none")[0]
    now = made.stand(min(t, DURATION-1e-6), CLIP)[0]
    return lambda joint: now[made.node(joint)] @ np.linalg.inv(rest[made.node(joint)])


def posed(t, clip=CLIP):
    """The named parts of the .glb at a time: {name: (vertices, triangles)} in Ashen's axes."""
    from studio.model import vertices
    parts, _ = figure().at(min(t, DURATION-1e-6), clip)
    return {name: (apply(M, vertices(mesh, slice(0, len(getattr(mesh, "rest", mesh).positions), 1))), np.asarray(getattr(mesh, "rest", mesh).corners).reshape(-1, 3))
            for name, mesh, M in parts}


def chosen():
    """What to simulate: ("hair", "cloth"), or one of them where SAMPLE_ONLY names it."""
    only = os.environ.get("SAMPLE_ONLY", "")
    if only not in ("", "hair", "cloth"):
        raise SystemExit("SAMPLE_ONLY is hair or cloth")
    return (only,) if only else ("hair", "cloth")


def read_json(name, version):
    spec = json.loads((HERE/name).read_text())
    kind = "ashen-sample-"+Path(name).stem
    assert spec["format"] == kind and spec["version"] == version, f"{name}: this loader reads {kind} version {version}"
    return spec


@cache
def hair_file():
    """The settings of hair.json with the strands of hair.usda, read with Ashen's own USD reader."""
    from studio import usd_read
    spec = read_json("hair.json", 1)
    composer = usd_read.Composer(HERE/"hair.usda", print)
    curves = usd_read.Prim(composer, composer.base(composer.root), "/", "")
    for name in spec["curves"].strip("/").split("/"):
        curves = curves.kids[name]
    get = lambda name: curves.get(name)
    counts = np.asarray(get("curveVertexCounts"), int)
    assert len(set(counts)) == 1, "this loader takes curves of one length"
    n, k = len(counts), int(counts[0])
    guide = np.asarray(spec["guide_of_strand"], int)
    assert len(spec["root_joint"]) == len(guide) == n, "hair.json and hair.usda have different numbers of strands"
    return dict(spec, points=to_ashen(np.asarray(get("points"), float).reshape(n, k, 3)),
                widths=np.asarray(get("widths"), float).reshape(n, k),
                color=np.asarray(get("primvars:displayColor"), float).reshape(n, 3),
                guide=guide, is_guide=guide == np.arange(n))              # a guide names itself


@cache
def cloth_file():
    return read_json("cloth.json", 2)


@cache
def collision_file():
    return {shape["name"]: shape for shape in read_json("collision.json", 1)["shapes"]}


def capsules(t, names, extra):
    """The named shapes of collision.json as rows of ax ay az radius bx by bz radius for Ashen's Cloth."""
    move, rows = carry(t), []
    for name in names:
        c = collision_file()[name]
        M = move(c["joint"])
        rows.append((*apply(M, to_ashen(c["a"])), c["radius_a"]+extra, *apply(M, to_ashen(c["b"])), c["radius_b"]+extra))
    return np.array(rows, "f4")


def capelet():
    """The sheet of cloth.json as an Ashen Cloth, and a function of time that gives its pins."""
    from studio import cloth, fabrics
    sheet = cloth_file()["cloths"][0]
    rest, tris = posed(0, "none")[sheet["mesh_node"]]
    assert len(rest) == sheet["topology"]["vertex_count"]
    held, joint = np.zeros(len(rest), bool), {}
    for pin in sheet["pins"]:                                     # by place, in case an importer reorders vertices
        d = np.linalg.norm(rest-to_ashen(pin["rest_position"]), axis=1)
        i = int(d.argmin())
        assert d[i] < 1e-4, "a pin has no vertex at its rest position"
        held[i], joint[i] = True, pin["joint"]
    mat = sheet["material"]
    fabrics.FABRICS["from_file"] = dict(density=mat["areal_density_kg_per_m2"], stretch=mat["stretch_stiffness_n_per_m"],
                                        shear=mat["shear_stiffness_n_per_m"], bend=mat["bend_stiffness_n_m"],
                                        friction=mat["friction"], thickness=mat["thickness_m"])
    args = fabrics.fabric("from_file", rest, tris, fixed=held)

    def pins(t):
        move, out = carry(t), rest.copy()
        for i, name in joint.items():
            out[i] = apply(move(name), rest[i])
        return out

    return cloth.Cloth(pins(0), **args, damping=mat["damping_per_s"]), pins, rest, tris, held


def guides():
    """The guide curves as Ashen strands: lengths that do not stretch, lengths over one and two points that resist bending."""
    from studio import cloth
    hair = hair_file()
    ids = np.flatnonzero(hair["is_guide"])
    rest = hair["points"][ids]
    n, k = rest.shape[:2]
    at = np.arange(n*k).reshape(n, k)
    links, give = [], []
    bend = hair["bend_compliance_times_mass_s2"]
    for span, soft in ((1, 0.), (2, bend), (3, 4*bend)):
        pairs = np.column_stack((at[:, :-span].ravel(), at[:, span:].ravel()))
        links.append(pairs)
        give.append(np.full(len(pairs), soft))
    first = hair["pinned_points"]
    free = np.ones((n, k))
    free[:, :first] = 0
    s = np.clip((np.arange(k)-first+1)/(k-first), 0, 1)           # 0 in the tie, 1 at the tip
    hold = np.tile(hair["shape_hold_per_s2"]*(1+hair["shape_hold_tie_factor"]*(1-s)**3), (n, 1))
    # The curves of the file are the hair at rest under gravity. Each target is lifted by 9.81 / hold metres, so that the
    # spring to it carries the weight there and the hair keeps its style until the figure moves.
    lift = np.where(free > 0, 9.81/hold, 0)

    def pins(t):
        move, out = carry(t), rest.copy()
        for i, curve in enumerate(ids):
            out[i] = apply(move(hair["root_joint"][curve]), rest[i])
        out[..., 2] += lift
        return out.reshape(-1, 3)

    start = pins(0)
    start[:, 2] -= lift.ravel()
    sim = cloth.Cloth(start, np.concatenate(links), freedom=free.ravel(), give=np.concatenate(give),
                      damping=hair["damping_per_s"], grip=hair["friction"], hold=hold.ravel())
    return sim, pins, ids


@cache
def motion():
    """Guide curves (73, 40, 14, 3) and capelet vertices (73, 429, 3), one pose for each frame of the clip.
    What is not simulated is None."""
    sims = []                                                     # the sheet and the strands never touch each other
    if "cloth" in chosen():
        sheet, sheet_pins, *_ = capelet()
        spec = cloth_file()["cloths"][0]
        sims.append(("cloth", sheet, sheet_pins, spec["collides_with"], spec["material"]["thickness_m"]/2))
    if "hair" in chosen():
        strands, strand_pins, ids = guides()
        hair = hair_file()
        sims.append(("hair", strands, strand_pins, hair["collides_with"], hair["collider_margin_m"]))
    dt = 1/(FPS*PER_FRAME)
    at = {who: [] for who, *_ in sims}
    for n in range(-round(SETTLE/dt), FRAMES*PER_FRAME+1):
        t = max(n*dt, 0.)
        for who, sim, pins, names, extra in sims:
            sim.step(t, dt, pins=pins(t), bodies=capsules(t, names, extra), steps=STEPS)
            if n >= 0 and n % PER_FRAME == 0:
                at[who].append(sim.p.copy())
    hair_at = cloth_at = None
    if "hair" in at:
        k = hair_file()["points"].shape[1]
        hair_at = np.array(at["hair"]).reshape(FRAMES+1, len(ids), k, 3)
    if "cloth" in at:
        cloth_at = np.array(at["cloth"])
    return hair_at, cloth_at


def between(frames, t):
    x = np.clip(t*FPS, 0, FRAMES)
    i = min(int(x), FRAMES-1)
    return frames[i]+(frames[i+1]-frames[i])*(x-i)


def all_strands(t):
    """Every curve of hair.usda at time t. A strand goes with its joint and takes what its guide moved beyond that."""
    hair, move = hair_file(), carry(t)
    ridden = np.array([apply(move(j), p) for j, p in zip(hair["root_joint"], hair["points"])])
    ids = np.flatnonzero(hair["is_guide"])
    beyond = between(motion()[0], t)-ridden[ids]
    row = {curve: i for i, curve in enumerate(ids)}
    return ridden+beyond[[row[g] for g in hair["guide"]]]


def build(s, t):
    from studio.cloth import Fabric
    from studio.hair import ribbons
    s.camera((0, -2.35, 1.68), (0, 0, 1.43), 22)
    s.light((-.45, -.75, .5), power=2.6, color=(1, .96, .92), ambient=.6, fog=0,
            horizon=(.62, .64, .68), zenith=(.35, .40, .50))
    s.floor("#8a8c90")
    heading = 128                                                 # turned so the back and one side show
    parallax = np.degrees(np.arctan2(.34, 2.35))                  # both figures are seen from the same side
    a = np.radians(heading-parallax)
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    glb = str(HERE/"figure.glb")
    s.model(glb, pos=(-.34, 0, 0), heading=heading+parallax, clip=CLIP, name="plain")
    live = s.model(glb, pos=(.34, 0, 0), heading=heading-parallax, clip=CLIP, name="live")
    sheet = cloth_file()["cloths"][0] if "cloth" in chosen() else None
    hair = hair_file() if "hair" in chosen() else None
    replaced = [spec["replaces_node"] for spec in (hair, sheet) if spec]
    for name, part in live.items():
        if name.split(".")[0] in replaced:
            s.scene.objects.remove(part)
    place = lambda p: p @ turn.T+np.array((.34, 0, 0))

    if sheet:
        rows, columns = sheet["topology"]["rows"], sheet["topology"]["columns"]
        ids = np.arange(rows*columns).reshape(rows, columns)
        quads = np.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), -1).reshape(-1, 4)
        fabric = Fabric(quads, len(ids.ravel()), rounds=1, thickness=sheet["material"]["thickness_m"])
        s.add(fabric.mesh(place(between(motion()[1], t)), "#7d2f3a"), name="capelet", roughness=.88)

    if hair:
        s.add(ribbons(place(all_strands(t))*100, hair["widths"]*100, hair["color"], taper=(1, 1)), name="ponytail")
    files = (["hair.usda", "hair.json"] if hair else [])+(["cloth.json"] if sheet else [])
    s.title("left: stand-ins in figure.glb     right: "+" + ".join(files), place="bottom", size=.035)


# ---------------------------------------------------------------------------- the motion file and the measurements
def write_motion(path):
    hair_at, cloth_at = motion()

    def vec(a):
        return "["+", ".join("(%.5f, %.5f, %.5f)" % tuple(p) for p in a)+"]"

    def samples(frames):
        return "{\n"+"".join(f"            {i}: {vec(to_file(f).reshape(-1, 3))},\n" for i, f in enumerate(frames))+"        }"

    def flat(a):
        return "["+", ".join(str(int(v)) for v in a)+"]"

    prims = []
    if hair_at is not None:
        ids = np.flatnonzero(hair_file()["is_guide"])
        prims.append(f'''    def BasisCurves "Guides"
    {{
        uniform token type = "linear"
        uniform token wrap = "nonperiodic"
        int[] curveVertexCounts = {flat([hair_at.shape[2]]*len(ids))}
        int[] primvars:hair:curve = {flat(ids)} (
            interpolation = "uniform"
        )
        float[] widths = [0.0015] (
            interpolation = "constant"
        )
        point3f[] points.timeSamples = {samples(hair_at)}
    }}
''')
    if cloth_at is not None:
        _, _, _, tris, _ = capelet()
        prims.append(f'''    def Mesh "Capelet"
    {{
        uniform token subdivisionScheme = "none"
        uniform bool doubleSided = true
        int[] faceVertexCounts = {flat([3]*len(tris))}
        int[] faceVertexIndices = {flat(tris.ravel())}
        point3f[] points.timeSamples = {samples(cloth_at)}
    }}
''')
    body = "\n".join(prims)
    path.write_text(f'''#usda 1.0
(
    defaultPrim = "Reference"
    doc = "Hair guides and capelet as Ashen on Linux computed them for the clip notice. For comparison only. CC0 1.0."
    metersPerUnit = 1
    upAxis = "Y"
    startTimeCode = 0
    endTimeCode = {FRAMES}
    timeCodesPerSecond = {FPS}
    framesPerSecond = {FPS}
)

def Xform "Reference"
{{
{body}}}
''')


def measure():
    from make_files import closest
    use = chosen()
    hair_at, cloth_at = motion()
    if "hair" in use:
        hair = hair_file()
    if "cloth" in use:
        sheet, pins, rest, tris, held = capelet()
        sheet_spec = cloth_file()["cloths"][0]
    out = {}
    for sec in (0, 1, 2, 3):
        t = min(float(sec), DURATION-1e-6)
        parts = posed(t)
        scalp = parts["Hair.Hair"][0][parts["Hair.Hair"][1]]
        shirt = parts["Clothes.Shirt"][0][parts["Clothes.Shirt"][1]]

        def gap(points, surface=shirt):
            """Distance to the surface, negative under it."""
            near, far, which = closest(points, surface)
            normal = np.cross(surface[which, 1]-surface[which, 0], surface[which, 2]-surface[which, 0])
            return far*np.where((((points-near)*normal).sum(1) < 0) & (far < .04), -1, 1)   # openings make no inside far away

        mm = lambda v: round(float(v)*1000, 2)
        at = lambda p: [round(float(v), 4) for v in to_file(p)]
        row_out, points = {}, {}
        if "hair" in use:
            strands = all_strands(sec)
            roots = closest(strands[:, 0], scalp)[1]
            loose = strands[:, hair["pinned_points"]:].reshape(-1, 3)
            hair_gap = gap(loose)
            row_out["root_to_scalp_mm"] = dict(max=mm(roots.max()), mean=mm(roots.mean()))
            row_out["strands_to_body_mm"] = dict(min=mm(hair_gap.min()), below_surface=int((hair_gap < 0).sum()))
            points.update(root_curve0=at(strands[0, 0]), tie_curve0=at(strands[0, hair["pinned_points"]-1]), tip_curve0=at(strands[0, -1]))
        if "cloth" in use:
            live, stand = cloth_at[sec*FPS], parts[sheet_spec["mesh_node"]][0]
            cloth_gap, stand_gap = gap(live), gap(stand)
            row_out["pin_to_skinned_vertex_mm"] = mm(np.linalg.norm(live[held]-stand[held], axis=1).max())
            row_out["capelet_to_body_mm"] = dict(min=mm(cloth_gap.min()), median=mm(np.median(cloth_gap)), below_surface=int((cloth_gap < 0).sum()))
            row_out["stand_in_to_body_mm"] = dict(min=mm(stand_gap.min()), median=mm(np.median(stand_gap)), below_surface=int((stand_gap < 0).sum()))
            row_out["capelet_off_stand_in_mm"] = dict(max=mm(np.linalg.norm(live-stand, axis=1).max()), mean=mm(np.linalg.norm(live-stand, axis=1).mean()))
            row = sheet_spec["topology"]
            hem = (row["rows"]-1)*row["columns"]+row["columns"]//2
            points.update(collar_back=at(live[row["columns"]//2]), hem_back=at(live[hem]))
        if len(use) == 2:
            over = gap(loose, live[tris])
            row_out["strands_to_capelet_mm"] = dict(min=mm(over.min()), below_surface=int((over < 0).sum()), of=len(loose))
        out[sec] = dict(row_out, points=points)
    stretch, step = {}, {}
    if "hair" in use:
        lengths = np.linalg.norm(np.diff(hair_at, axis=2), axis=3)
        rest_lengths = np.linalg.norm(np.diff(hair["points"][hair["is_guide"]], axis=1), axis=2)
        stretch["hair_segment_worst_percent"] = round(float(np.abs(lengths/rest_lengths[None]-1).max()*100), 2)
        step["guides"] = round(float(np.linalg.norm(np.diff(hair_at, axis=0), axis=-1).max()*1000), 2)
    if "cloth" in use:
        edges = np.unique(np.sort(np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]])), 1), axis=0)
        span = lambda p: np.linalg.norm(p[..., edges[:, 0], :]-p[..., edges[:, 1], :], axis=-1)
        stretch["capelet_edge_worst_percent"] = round(float(np.abs(span(cloth_at)/span(rest)-1).max()*100), 2)
        stretch["capelet_edge_99th_percent"] = round(float(np.percentile(np.abs(span(cloth_at)/span(rest)-1), 99)*100), 2)
        step["capelet"] = round(float(np.linalg.norm(np.diff(cloth_at, axis=0), axis=-1).max()*1000), 2)
    out["stretch"], out["largest_frame_step_mm"] = stretch, step
    return out


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE))
    args = sys.argv[1:]
    if "--only" in args:
        at = args.index("--only")
        os.environ["SAMPLE_ONLY"] = args[at+1]
        del args[at:at+2]
    write_motion(Path(args[0]))
    print(json.dumps(measure(), indent=1))
