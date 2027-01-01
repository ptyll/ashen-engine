#!/usr/bin/env python3
"""Writes figure.glb, hair.usda, hair.json, cloth.json and collision.json from code. Needs numpy and scipy, nothing else.

    python make_files.py [output folder]
    python make_files.py --pack motion.usda reference-motion.usd        (needs usd-core)

The figure is the one of ../make_sample.py. Here its ponytail is a node of its own, StandIn_Ponytail, and it wears
a short capelet, StandIn_Capelet. An engine without hair or cloth shows both as they are. An engine with hair hides
the first and draws the strands of hair.usda, moved as hair.json says. One with cloth hides the second and moves the
sheet of cloth.json. Both meet the shapes of collision.json. Every setting is in exactly one of these files. CC0 1.0.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import make_sample as m                                                   # noqa: E402

SEED = 7
HAIRS, GUIDES, POINTS = 320, 40, 14         # strands, strands a simulation moves, points of each strand
PINNED = 3                                  # root, one point on the way, the point in the hair tie
COLUMNS, ROWS, LENGTH = 33, 13, .255        # the capelet: points round, points down, metres down
OPEN = 158.                                 # degrees from the middle of the back to each front edge
CENTRE_Z, TOP, GAP = -.012, 1.446, .011
THICKNESS = .002


def unit(v):
    return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def closest(points, tris):
    """The nearest point of a triangle soup to each point, its distance and the triangle."""
    a, b, c = (tris[:, k] for k in range(3))
    ab, ac = b-a, c-a
    out, far, which = np.empty_like(points), np.empty(len(points)), np.empty(len(points), int)
    for i, p in enumerate(points):
        ap = p-a
        d00, d01, d11 = (ab*ab).sum(1), (ab*ac).sum(1), (ac*ac).sum(1)
        d20, d21 = (ap*ab).sum(1), (ap*ac).sum(1)
        den = np.maximum(d00*d11-d01*d01, 1e-18)
        v, w = (d11*d20-d01*d21)/den, (d00*d21-d01*d20)/den
        inside = (v >= 0) & (w >= 0) & (v+w <= 1)
        q = a+ab*v[:, None]+ac*w[:, None]
        best = np.where(inside, np.linalg.norm(p-q, axis=1), np.inf)         # a point of the plane outside the triangle does not count
        for s, e in ((a, ab), (a, ac), (b, c-b)):
            t = np.clip(((p-s)*e).sum(1)/np.maximum((e*e).sum(1), 1e-18), 0, 1)
            edge = s+e*t[:, None]
            d = np.linalg.norm(p-edge, axis=1)
            take = d < best
            q, best = np.where(take[:, None], edge, q), np.where(take, d, best)
        d = np.linalg.norm(p-q, axis=1)
        k = int(d.argmin())
        out[i], far[i], which[i] = q[k], d[k], k
    return out, far, which


def triangles_of(meshes):
    return np.concatenate([p["P"][p["T"]] for mesh in meshes for p in mesh.parts])


def samples(tris, step=.004):
    """Points spread over the triangles, close enough to fit the capelet to."""
    out = []
    for a, b, c in tris:
        n = max(1, int(np.ceil(max(np.linalg.norm(b-a), np.linalg.norm(c-a), np.linalg.norm(c-b))/step)))
        i, j = np.meshgrid(np.arange(n+1), np.arange(n+1))
        keep = i+j <= n
        u, v = i[keep]/n, j[keep]/n
        out.append(a+(b-a)*u[:, None]+(c-a)*v[:, None])
    return np.concatenate(out)


def clothes_of(mesh, material):
    """One material of a mesh, as a mesh of its own."""
    out = m.Mesh(material)
    out.parts = [p for p in mesh.parts if p["material"] == material]
    return out


# ---------------------------------------------------------------------------- the capelet
def capelet(body):
    """A sheet fitted over neck and shoulders: rows go down from the neckline, columns round from one front edge to the other."""
    cloud = samples(triangles_of(body))
    cloud = cloud[(cloud[:, 1] > 1.10) & (cloud[:, 1] < TOP+.01)]
    x, y, z = cloud.T
    angle, radius = np.arctan2(x, -(z-CENTRE_Z)), np.hypot(x, z-CENTRE_Z)
    theta = np.radians(np.linspace(-OPEN, OPEN, COLUMNS))
    heights = np.arange(TOP, 1.12, -.003)
    field = np.zeros((COLUMNS, len(heights)))
    for i, t in enumerate(theta):
        off = np.abs((angle-t+np.pi) % (2*np.pi)-np.pi)
        near = off < np.radians(6)
        for k, h in enumerate(heights):
            hit = near & (np.abs(y-h) < .007)
            field[i, k] = radius[hit].max() if hit.any() else 0
    field = np.maximum.accumulate(field, axis=1)                 # a cloth hangs down from the widest place above
    for _ in range(6):                                           # no corners where the sectors meet
        field[1:-1] = np.maximum(field[1:-1], (field[:-2]+2*field[1:-1]+field[2:])/4)
    field += GAP+.035*(TOP-heights)[None]
    P = np.zeros((ROWS, COLUMNS, 3))
    for i, t in enumerate(theta):
        line = np.column_stack((field[i], heights))
        line = np.vstack((line, (line[-1, 0]+.02, line[-1, 1]-.4)))
        for _ in range(12):
            line[1:-1] = (line[:-2]+2*line[1:-1]+line[2:])/4
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        at = np.linspace(0, LENGTH, ROWS)
        r, h = np.interp(at, run, line[:, 0]), np.interp(at, run, line[:, 1])
        P[:, i] = np.column_stack((r*np.sin(t), h, CENTRE_Z-r*np.cos(t)))
    ids = np.arange(ROWS*COLUMNS).reshape(ROWS, COLUMNS)
    P = P.reshape(-1, 3)
    quads = np.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), -1).reshape(-1, 4)
    T = np.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    face = np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]])
    middle = P[T].mean(1)
    away = middle-np.column_stack((0*middle[:, 0], np.full(len(T), 1.25), np.full(len(T), CENTRE_Z)))
    if (face*away).sum() < 0:
        T = T[:, ::-1]
        face = -face
    N = np.zeros_like(P)
    for k in range(3):
        np.add.at(N, T[:, k], face)
    return P, T, unit(N), ids


# ---------------------------------------------------------------------------- the hair
def ponytail_path():
    """The middle line and thickness of the stand-in ponytail, as in ../make_sample.py."""
    path = m.spline([(0, 1.612, -.092), (0, 1.619, -.122), (0, 1.590, -.146), (0, 1.545, -.156),
                     (0, 1.490, -.153), (0, 1.440, -.143), (0, 1.388, -.130)], 26)
    radius = m.curve([(0, .019), (.13, .0135), (.34, .030), (.60, .027), (.85, .016), (1, .0015)])
    return path, radius


def strands(cap):
    rng = np.random.default_rng(SEED)
    path, radius = ponytail_path()
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    share = np.linspace(0, 1, len(path))                         # v of the stand-in, along which radius is given
    golden = np.pi*(3-np.sqrt(5))
    k = np.arange(HAIRS)
    r, a = np.sqrt((k+.5)/HAIRS), k*golden
    disc = np.column_stack((r*np.cos(a), r*np.sin(a)))+rng.normal(0, .025, (HAIRS, 2))
    disc /= np.maximum(1, np.linalg.norm(disc, axis=1))[:, None]
    chosen = [0]
    while len(chosen) < GUIDES:
        d = np.linalg.norm(disc[:, None]-disc[chosen][None], axis=2).min(1)
        chosen.append(int(d.argmax()))
    order = chosen+[i for i in range(HAIRS) if i not in set(chosen)]
    disc = disc[order]
    ends = rng.uniform(.86, 1.0, HAIRS)
    ends[:GUIDES] = rng.uniform(.93, 1.0, GUIDES)                # a guide reaches as far as those it leads

    def across(v):
        i = min(int(v*(len(path)-1)), len(path)-2)
        along = unit(path[i+1]-path[i])
        a = np.array((1., 0, 0))
        return a, unit(np.cross(a, along))

    def at(v):
        return np.array([np.interp(v, share, path[:, c]) for c in range(3)])

    tie = share[3]
    P = np.zeros((HAIRS, POINTS, 3))
    ax, ay = across(0)
    start = path[0]+(disc[:, :1]*ax*1.12+disc[:, 1:]*ay*.80)*.016
    roots, _, _ = closest(start, cap)
    for i in range(HAIRS):
        u, w = disc[i]
        ax, ay = across(tie)
        knot = at(tie)+(u*ax*1.12+w*ay*.82)*.0102
        P[i, 0] = roots[i]
        P[i, 1] = (roots[i]+knot)/2+(at(tie/2)-(path[0]+knot)/2)*.5
        P[i, 2] = knot
        phase, wave = rng.uniform(0, 2*np.pi), rng.uniform(.0004, .0016)
        for j, s in enumerate(np.linspace(0, 1, POINTS-PINNED+1)[1:]):
            v = np.interp(np.interp(s, [0, 1], [run[3], np.interp(ends[i], share, run)]), run, share)
            ax, ay = across(v)
            thick = float(radius(v))*(1.08 if v > .2 else .8)
            wig = wave*np.sin(phase+9*v)*min(1, s*3)
            P[i, PINNED+j] = at(v)+(u*ax*1.12+w*ay*.80)*thick+ax*wig
    guide = np.arange(HAIRS)
    d = np.linalg.norm(disc[GUIDES:, None]-disc[:GUIDES][None], axis=2)
    guide[GUIDES:] = d.argmin(1)
    width = np.linspace(1, 0, POINTS)**.6*.0017+.0003
    width = np.tile(width, (HAIRS, 1))*rng.uniform(.85, 1.15, (HAIRS, 1))
    base = m.linear(m.MATERIALS["Hair"][0])
    color = base*np.exp(rng.normal(0, .2, (HAIRS, 1))+rng.normal(0, .04, (HAIRS, 3)))
    color[rng.random(HAIRS) < .07] *= 1.7
    return P, width, np.clip(color, 0, 1), guide


def usda(P, width, color):
    """The strands alone: where they run, how thick they are and their colour. How they move is in hair.json."""
    def vec(a, form="%.5f"):
        return "["+", ".join("("+", ".join(form % x for x in row)+")" for row in a)+"]"

    def flat(a, form):
        return "["+", ".join(form % x for x in a)+"]"

    every = P.reshape(-1, 3)
    half = float(width.max())/2
    n = len(P)
    return f'''#usda 1.0
(
    defaultPrim = "Hair"
    doc = "One ponytail as curves, for figure.glb. Same frame as the .glb: metres, +Y up, the figure faces +Z. CC0 1.0."
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "Hair" (
    kind = "component"
)
{{
    def BasisCurves "Ponytail"
    {{
        uniform token type = "linear"
        uniform token wrap = "nonperiodic"
        int[] curveVertexCounts = {flat([POINTS]*n, "%d")}
        point3f[] points = {vec(every)}
        float3[] extent = {vec([every.min(0)-half, every.max(0)+half])}
        float[] widths = {flat(width.ravel(), "%.5f")} (
            interpolation = "vertex"
        )
        color3f[] primvars:displayColor = {vec(color, "%.4f")} (
            interpolation = "uniform"
        )
    }}
}}
'''


# ---------------------------------------------------------------------------- what cloth and hair collide with
def capsules(cloth_points, shirt):
    """Tapered capsules in the rest pose. Each rides one joint. Across the torso they are fitted to the shirt;
    any radius shrinks until the capelet starts clear of it."""
    rows = [("head", "Head", (0, 1.578, -.006), .094, (0, 1.578, -.006), .094, ["hair"]),
            ("neck", "Neck", (0, 1.405, -.015), .048, (0, 1.505, -.012), .048, ["hair", "cloth"])]
    cloud = samples(triangles_of([shirt]))
    for name, joint, height, wide in (("shoulders", "Chest", 1.372, .165), ("upper_chest", "Chest", 1.335, .165),
                                      ("chest", "Chest", 1.29, .155), ("ribs", "Chest", 1.235, .15),
                                      ("waist", "Spine", 1.175, .15)):
        cut = cloud[(np.abs(cloud[:, 1]-height) < .008) & (np.abs(cloud[:, 0]) < .09)]
        low, high = float(cut[:, 2].min()), float(cut[:, 2].max())
        r = (high-low)/2+.001
        end, z = max(wide-r, .025), (high+low)/2
        rows.append((name, joint, (-end, height, z), r, (end, height, z), r, ["hair", "cloth"]))
    for side, x in (("left", 1), ("right", -1)):
        rows.append((f"upper_arm_{side}", f"UpperArm_{'L' if x > 0 else 'R'}", (.163*x, 1.352, -.012), .052,
                     (.215*x, 1.12, -.015), .038, ["cloth"]))
    out = []
    for name, joint, a, ra, b, rb, used in rows:
        a, b = np.array(a, float), np.array(b, float)
        if "cloth" in used:
            axis = b-a
            u = np.clip((cloth_points-a) @ axis/max(axis @ axis, 1e-12), 0, 1)
            d = np.linalg.norm(cloth_points-(a+u[:, None]*axis), axis=1)
            over = float(np.max(ra+(rb-ra)*u+THICKNESS/2+.0015-d))
            if over > 0:
                ra, rb = ra-over, rb-over
        out.append(dict(name=name, joint=joint, a=[round(float(v), 4) for v in a], radius_a=round(float(ra), 4),
                        b=[round(float(v), 4) for v in b], radius_b=round(float(rb), 4), used_by=used))
    return out


def hair_settings(guide, collides_with):
    return dict(
        format="ashen-sample-hair", version=1, licence="CC0 1.0", units="metres, kilograms, seconds",
        curves="/Hair/Ponytail",
        replaces_node="StandIn_Ponytail",
        pinned_points=PINNED,
        shape_hold_per_s2=20,
        shape_hold_tie_factor=15,
        bend_compliance_times_mass_s2=1e-4,
        damping_per_s=.4,
        friction=.15,
        collider_margin_m=.008,
        collides_with=collides_with,
        root_joint=["Head"]*len(guide),
        guide_of_strand=[int(g) for g in guide])


def text_of(value, depth=0):
    """JSON with each list of plain values on one line."""
    pad, inner = " "*depth, " "*(depth+1)
    if isinstance(value, dict) and value:
        return "{\n"+",\n".join(f"{inner}{json.dumps(k)}: {text_of(v, depth+1)}" for k, v in value.items())+f"\n{pad}}}"
    if isinstance(value, list) and any(isinstance(v, (dict, list)) for v in value):
        return "[\n"+",\n".join(inner+text_of(v, depth+1) for v in value)+f"\n{pad}]"
    return json.dumps(value)


def pack(text, binary):
    """The text motion file of ashen_shot.py as a binary .usd. Needs the usd-core package."""
    from pxr import Sdf
    Sdf.Layer.FindOrOpen(str(Path(text).resolve())).Export(str(Path(binary).resolve()), args=dict(format="usdc"))


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--pack":
        return pack(sys.argv[2], sys.argv[3])
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    out.mkdir(parents=True, exist_ok=True)
    head, hair, body, clothes, shoes = m.build_head(), m.build_hair(), m.build_body(), m.build_clothes(), m.build_shoes()
    eyes = [m.eyeball(1), m.eyeball(-1)]
    tail = [p for p in hair.parts if (p["W"][:, m.J["Ponytail_2"]] > 0).any()]
    assert len(tail) == 1, "the ponytail of the sample is one part"
    cap = hair.parts[0]
    stand = m.Mesh("StandIn_Ponytail")
    stand.parts = tail
    hair.parts = [p for p in hair.parts if p is not tail[0]]

    P, T, N, ids = capelet([body, clothes])
    m.MATERIALS["Capelet"] = ("7d2f3a", .88, True)
    cape = m.Mesh("StandIn_Capelet")
    cape.add("Capelet", P, T, m.weights(len(P), Chest=1), N=N)
    assert len(cape.parts[0]["P"]) == len(P) and np.allclose(cape.parts[0]["P"], P)

    meshes = [head, *eyes, hair, stand, body, clothes, shoes, cape]
    m.write(out/"figure.glb", meshes, m.animate())

    *curves, guide = strands(cap["P"][cap["T"]])
    (out/"hair.usda").write_text(usda(*curves))

    pinned = ids[:2].ravel()
    P32 = np.asarray(P, "f4")
    colliders = capsules(P32.astype(float), clothes_of(clothes, "Shirt"))
    touched = lambda who: [c["name"] for c in colliders if who in c["used_by"]]
    collision = dict(
        format="ashen-sample-collision", version=1, licence="CC0 1.0", units="metres",
        rule="A tapered capsule has its own radius at each end and is given in the rest pose. It moves rigidly with its "
             "joint: point(t) = jointWorld(t) * inverse(jointWorldAtRest) * point.",
        shapes=[dict(name=c["name"], type="tapered_capsule", **{k: c[k] for k in ("joint", "a", "radius_a", "b", "radius_b")})
                for c in colliders])
    cloth = dict(
        format="ashen-sample-cloth", version=2, licence="CC0 1.0", units="metres, kilograms, seconds, newtons",
        cloths=[dict(
            name="capelet",
            mesh_node="StandIn_Capelet",
            replaces_node="StandIn_Capelet",
            topology=dict(vertex_count=len(P), triangle_count=len(T), columns=COLUMNS, rows=ROWS,
                          order="row by row from the neckline down; vertex = row * columns + column"),
            pins=[dict(vertex=int(i), rest_position=[round(float(v), 6) for v in P32[i]], joint="Chest", weight=1.0) for i in pinned],
            pin_rule="A pinned vertex follows its skinned position. vertex counts in the accessor order of the .glb. An importer "
                     "that reorders vertices matches rest_position instead.",
            material=dict(areal_density_kg_per_m2=.18, stretch_stiffness_n_per_m=1500, shear_stiffness_n_per_m=120,
                          bend_stiffness_n_m=2.5e-5, damping_per_s=1.2, friction=.35, thickness_m=THICKNESS),
            collides_with=touched("cloth"),
            self_collision=False)])
    files = {"hair.json": hair_settings(guide, touched("hair")), "cloth.json": cloth, "collision.json": collision}
    for name, value in files.items():
        (out/name).write_text(text_of(value)+"\n")
    print(json.dumps(dict({name: (out/name).stat().st_size for name in ("figure.glb", "hair.usda", *files)},
                          capelet_vertices=len(P), capelet_triangles=len(T), stand_in_ponytail_triangles=len(tail[0]["T"]),
                          collision_shapes={c["name"]: (c["radius_a"], c["radius_b"]) for c in colliders})))


if __name__ == "__main__":
    main()
