"""Arm share of a ready-made jacket around the shoulder, worked out again along the cloth itself.

A sculpted jacket hangs with the sleeve against the side, and a share of the arm found by nearness leaks into the side there.
A raised arm then drags the side along as a wing from the sleeve nearly to the waist. Here the share is found along the
mesh: below the armpit the sleeve and the side are two pieces of cloth, so the sleeve keeps what it has, the side below a
run of `long` centimetres gets none, and between them it runs smoothly. The shoulder keeps what it has, and no point ever
gets more of the arm than before. Lengths are centimetres, x is to the side, z is up.
"""
import hashlib
from copy import copy
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree


def smooth(low, high, x):
    t = np.clip((np.asarray(x, float)-low)/(high-low), 0, 1)
    return t*t*(3-2*t)


class Cloth:
    """A mesh with the seams between its pieces sewn up: points closer than half a hundredth of a centimetre are one."""

    def __init__(self, points, corners):
        _, first, same = np.unique(np.round(points*200).astype(np.int64), axis=0, return_index=True, return_inverse=True)
        self.same, self.first = same.ravel(), first
        self.points = np.asarray(points, float)[first]
        faces = self.same[np.asarray(corners).reshape(-1, 3).astype(np.int64)]
        edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1), axis=0)
        self.edges = edges[edges[:, 0] != edges[:, 1]]

    def pieces(self, chosen):
        """A number for every point: which connected piece of the chosen part of the cloth it lies on."""
        e = self.edges[chosen[self.edges].all(1)]
        graph = coo_matrix((np.ones(len(e)), e.T), shape=(len(self.points),)*2)
        return connected_components(graph, directed=False)[1]


def sleeve_below(cloth, joint, side, depth):
    """The points of the sleeve more than `depth` below the joint, or None where the sleeve still runs into the side there."""
    p = cloth.points
    low = (p[:, 2] < joint[2]-depth) & (p[:, 0]*side > 0)
    if not low.any():
        return None
    label = cloth.pieces(low)
    ids, count = np.unique(label[low], return_counts=True)
    out = np.zeros(len(p), bool)
    for piece in ids[count > .02*low.sum()]:
        here = low & (label == piece)
        if np.min(p[here, 0]*side) > abs(joint[0])-1.5:
            out |= here
    side_cloth = low & ~out
    return out if out.any() and side_cloth.sum() > .1*low.sum() else None


def armpit(cloth, joint, side):
    """How far below the joint the sleeve parts from the side."""
    for depth in np.arange(8., 30., .5):
        if (found := sleeve_below(cloth, joint, side, depth)) is not None:
            return float(depth), found
    raise ValueError("The sleeve does not part from the side")


def arm_share(cloth, share, joint, side, long=12., inward=(6.5, 3.5), outward=5.):
    """New share of the arm for every point of the cloth, from the one it has, and how deep the armpit is.

    `inward` is how far inside the joint the arm may still be felt, at the height of the joint and at the armpit;
    `outward` how far beyond the joint the cloth is sleeve."""
    p = cloth.points
    depth, sleeve = armpit(cloth, joint, side)
    d = joint[2]-p[:, 2]
    v = p[:, 0]*side-abs(joint[0])
    here = (p[:, 0]*side > 0) & (d > -4)
    inside = inward[0]+(inward[1]-inward[0])*np.clip(d/depth, 0, 1)
    one = here & ((sleeve & (d > depth+.5)) | ((d < depth) & (v > outward)))
    none = here & ~one & ((v < -inside) | ((d > depth+long) & ~sleeve))
    free = here & ~one & ~none
    value = np.where(one, share, 0.)
    n = len(p)
    a, b = cloth.edges.T
    weight = 1./np.maximum(np.linalg.norm(p[a]-p[b], axis=1), .05)
    graph = coo_matrix((np.r_[weight, weight], (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    laplace = (diags(np.asarray(graph.sum(1)).ravel())-graph).tocsr()
    at = np.flatnonzero(free)
    if len(at):
        system = laplace[at][:, at]+diags(np.full(len(at), 1e-9))
        right = -(laplace[at] @ np.where(free, 0., np.where(here, value, share)))
        value[at], failed = cg(system, right, x0=np.clip(share[at], 0, 1), M=diags(1./system.diagonal()), rtol=1e-6, maxiter=20000)
        if failed:
            raise ValueError("The share of the arm did not settle")
    changed = smooth(1., 8., d)*here
    new = share*(1-changed)+np.minimum(share, np.clip(value, 0, 1))*changed
    return new, depth


def follow(points, normals, cloth_points, cloth_normals, values, near=4):
    """The values of the outer cloth for another layer of the same garment (lining, lapels, zips), from the nearest points
    facing the same way, so that a layer never takes its share from the cloth across a gap. A layer turned inward, as a
    lining, is turned round first; a layer with both faces takes either."""
    far, index = cKDTree(cloth_points).query(points, k=24, distance_upper_bound=8.)
    found = np.isfinite(far)
    index = np.where(found, index, 0)
    facing = np.einsum("ij,ikj->ik", normals, cloth_normals[index])
    close = facing[far < 1.5]
    inward = np.mean(close < 0) if len(close) else 0.
    facing = -facing if inward > .8 else np.abs(facing) if inward > .2 else facing
    good = found & (facing > .2)
    good &= np.cumsum(good, 1) <= near
    weight = np.where(good, 1./np.maximum(far, .05)**2, 0.)
    some = weight.sum(1) > 0
    out = np.full(len(points), np.nan)
    out[some] = (weight[some]*values[index[some]]).sum(1)/weight[some].sum(1)
    return out


OUTER, LAYERS = "bunda", ("podsivka", "limec", "zipy", "druky")      # the names of our ready-made parts of a jacket


def work_out(parts, out, joint, posing, **how):
    """The new share for every layer of one jacket, saved beside the parts, which are only read. NaN: as it was.
    `parts` is the folder with the parts, `out` the folder for the shares, `joint` the left shoulder, `posing` the module
    whose `rameno` turns the share saved with a part into the share the bones get."""
    parts, out = Path(parts), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    load = lambda name, what: np.load(parts/f"{name}-{what}.npy")
    p, n = load(OUTER, "p").astype(float), load(OUTER, "n").astype(float)
    cloth = Cloth(p, load(OUTER, "c"))
    u = load(OUTER, "vaha").astype(float)[cloth.first]
    new = np.full(len(cloth.points), np.nan)
    depths = {}
    for side in (1, -1):
        shoulder = np.asarray(joint, float)*[side, 1, 1]
        down = shoulder+[0, 0, -26.]
        half = cloth.points[:, 0]*side > 0
        old = np.zeros(len(cloth.points))
        old[half] = posing.rameno(cloth.points[half], u[half], shoulder, down, down+[0, 0, -23.], side)[0]
        value, depths[side] = arm_share(cloth, old, shoulder, side, **how)
        changed = half & (old-value > 1e-3)
        new[changed] = value[changed]
    np.save(out/f"{OUTER}-share.npy", new[cloth.same].astype("f4"))
    full = np.full(len(cloth.points), np.nan)
    for side in (1, -1):
        half = cloth.points[:, 0]*side > 0
        shoulder = np.asarray(joint, float)*[side, 1, 1]
        old = posing.rameno(cloth.points[half], u[half], shoulder, shoulder+[0, 0, -26.], shoulder+[0, 0, -49.], side)[0]
        full[half] = np.where(np.isfinite(new[half]), new[half], old)
    normals = n[cloth.first]
    for name in LAYERS:
        if not (parts/f"{name}-p.npy").is_file():
            continue
        q, qn = load(name, "p").astype(float), load(name, "n").astype(float)
        value = np.full(len(q), np.nan)
        for side in (1, -1):
            at = np.flatnonzero((q[:, 0]*side > 0) & (np.abs(q[:, 0]) > 3) & (q[:, 2] > joint[2]-40))
            half = cloth.points[:, 0]*side > 0
            if len(at):
                got = follow(q[at], qn[at], cloth.points[half], normals[half], full[half])
                changed = follow(q[at], qn[at], cloth.points[half], normals[half], np.isfinite(new[half])*1.)
                value[at] = np.where(changed > 0, got, np.nan)
        np.save(out/f"{name}-share.npy", value.astype("f4"))
    return depths


RAISE = (22., 55.)      # degrees of the upper arm from hanging: none of the new shares below, all of them above


class Pair:
    """The binding a part has and the one with the new shares, mixed by how high the arm on the point's side is."""

    def __init__(self, old, new, left):
        self.old, self.new = old, new
        differ = (old["bone"] != new["bone"]).any(1) | (old["weight"] != new["weight"]).any(1) | (np.abs(old["middle"]-new["middle"]) > 1e-6).any(1)
        self.at = at = np.flatnonzero(differ)
        self.left = np.asarray(left)[at]
        bones = np.concatenate([old["bone"][at], new["bone"][at]], 1).astype(np.int64)
        first = np.concatenate([old["weight"][at], np.zeros_like(new["weight"][at])], 1)/65535.
        then = np.concatenate([np.zeros_like(old["weight"][at]), new["weight"][at]], 1)/65535.
        for k in range(4, 8):      # a bone in both is kept once
            same = (bones[:, :4] == bones[:, k:k+1]) & (first[:, :4]+then[:, :4] > 0)
            row = np.flatnonzero(same.any(1) & (then[:, k] > 0))
            then[row, same[row].argmax(1)] += then[row, k]
            then[row, k] = 0
        self.bones, self.first, self.then = bones, first, then
        second = lambda bind: np.sort(bind["weight"], 1)[:, -2]      # how much the second bone of each point has
        self.both = old.copy()
        more = second(new) > second(old)
        self.both[more] = new[more]
        self.fit = None
        self.mixed = None      # the last mix, kept from pose to pose

    def mix(self, left, right):
        """The binding with `left` of the new shares on the left side of the body and `right` of them on the right."""
        if left <= 0 and right <= 0:
            return self.old
        if self.mixed is not None and self.mixed[0] == (left, right):      # the same while an arm stays high
            return self.mixed[1]
        out = self.old.copy()
        much = np.where(self.left, left, right)[:, None]
        weight = self.first*(1-much)+self.then*much
        most = np.argsort(-weight, axis=1, kind="stable")[:, :4]
        weight = np.take_along_axis(weight, most, 1)
        weight /= np.maximum(weight.sum(1, keepdims=True), 1e-9)
        out["bone"][self.at] = np.take_along_axis(self.bones, most, 1)
        out["weight"][self.at] = np.round(weight*65535)
        out["middle"][self.at] = self.old["middle"][self.at]*(1-much)+self.new["middle"][self.at]*much
        self.mixed = (left, right), out
        return out


def rebound(rest, bind, pair):
    """A copy of a part's rest shape that knows the binding of this pose, where the character works something out from the
    binding before the bones bend it (normals that fit the bent cloth, a twist spread along a bone)."""
    if "oprava" not in rest.__dict__ and "zkrut" not in rest.__dict__:
        return rest
    out = object.__new__(type(rest))
    out.__dict__.update({k: v for k, v in rest.__dict__.items() if k not in ("positions", "normals", "surface", "made", "mista")})
    out.__dict__.update(bind=bind, armshare=pair)
    return out


def fit_normals(rest, points, normals, joints, bones):
    """What the character's `opravene` does, with the binding of this pose in place of the part's own."""
    import normaly      # of the character code
    pair = rest.__dict__["armshare"]
    if pair.fit is None:      # which points bend: those that bend with either binding
        base = rest.dil()
        pair.fit = normaly.Sit(base.positions, base.normals, base.corners, pair.both, *joints)
    fit = copy(pair.fit)
    fit.bind = np.ascontiguousarray(rest.__dict__["bind"][fit.U])
    normaly.oprav(fit, points, normals, bones)


def raised(places, side):
    """How much of the new shares the arm on one side asks for."""
    down = places.frames["body.2"].T @ (np.asarray(places[side+"_arm.1"])-np.asarray(places[side+"_arm"]))
    angle = np.degrees(np.arccos(np.clip(-down[2]/np.linalg.norm(down), -1, 1)))
    return float(smooth(*RAISE, angle))


@lru_cache(maxsize=None)
def mixed(kind):
    """A bent mesh that carries a binding of its own also when a picture takes it in fewer points."""
    class Mixed(kind):
        def seen(self, dot):
            out = super().seen(dot)
            if out is not self and len(out.bind) != len(out.rest.positions):
                out.bind = self.bind[out.rest.own]
            return out
    return Mixed


def use(character, posing, shares, cache):
    """Switch the new shares on for characters built from now on. Off until called; nothing of the parts changes.

    Only the binding that bends a jacket changes, and only as far as an arm is raised: with the arms down it is the
    binding as it was, to the bit. The shape of a part stays the one made with the shares as they were. A character is
    built twice for it: once with the new shares, only for the bindings, then as before.

    `character` is the module with the class of our sculpted characters, `posing` the module whose `rameno` turns a saved
    share into the share the bones get, `shares` a folder with one folder per character, `cache` a folder for bindings:
    the old cache does not look at shares, so it cannot be shared, and every set of shares gets a folder of its own."""
    shares = Path(shares)
    digest = hashlib.sha1()
    for f in sorted(shares.glob("*/*-share.npy")):
        digest.update(f"{f.parent.name}/{f.name}".encode()+f.read_bytes())
    cache = Path(cache)/digest.hexdigest()[:12]
    cache.mkdir(parents=True, exist_ok=True)
    old = Path(character.CACHE)
    for f in old.iterdir():
        if f.is_file() and not any(f"-{name}-" in f.name for name in (OUTER, *LAYERS)) and not (cache/f.name).exists():
            (cache/f.name).symlink_to(f.resolve())
    share, shoulder = character.Detailni.podil, posing.rameno
    build, pose = character.postava.__wrapped__, character.Detailni.at
    marking = []

    def marked(self, po, parts, name):
        u = share(self, po, parts, name)
        file = shares/self.kdo/f"{name}-share.npy"
        if not marking or name not in (OUTER, *LAYERS) or not file.is_file():
            return u
        new = np.load(file)
        return np.where(np.isfinite(new), 2.+new, u)

    def rameno(p, u, S, L, Z, z):
        given = u >= 1.5
        if not given.any():
            return shoulder(p, u, S, L, Z, z)
        g, k, c = shoulder(p, np.where(given, 0., u), S, L, Z, z)
        g = np.where(given, u-2., g)
        # as posing.rameno goes on from the share of the arm
        k = (1-g)*smooth(3., 13., p[:, 0]*z)*smooth(S[2]-34, S[2]-3, p[:, 2])
        t = (p-L) @ ((Z-L)/np.linalg.norm(Z-L))
        collar = posing.kloub_klicku(S, z)
        a = smooth(0, .12, g)[:, None]
        b = smooth(-14, -7, t)[:, None]
        e = smooth(8, np.linalg.norm(Z-L)-6, t)[:, None]
        centre = collar+(S-collar)*a
        centre = centre+(L-centre)*b*a
        return g, k, centre+(Z-centre)*e*a*b

    @lru_cache(maxsize=None)
    def postava(kdo):
        names = [name for name in (OUTER, *LAYERS) if (shares/kdo/f"{name}-share.npy").is_file()]
        marking.append(True)
        character.CACHE = cache
        try:
            other = character.Detailni(kdo) if names else None
        finally:
            marking.clear()
            character.CACHE = old
        figure = build(kdo)
        figure.armshare = {}
        for name in names:
            if name in figure.meshes:
                mesh = figure.meshes[name]
                every = np.arange(len(mesh.raw))
                figure.armshare[name] = Pair(mesh.tie(every), other.meshes[name].tie(every), np.asarray(mesh.raw)[:, 0] > 0)
        return figure

    def at(self, *args, **more):
        parts, places = pose(self, *args, **more)
        pairs = getattr(self, "armshare", None)
        if not pairs:
            return parts, places
        much = raised(places, "left"), raised(places, "right")
        if max(much) <= 0:
            return parts, places
        parts = dict(parts)
        for name, pair in pairs.items():
            if (mesh := parts.get(name)) is not None:
                bind = pair.mix(*much)
                parts[name] = mixed(type(mesh))(rebound(mesh.rest, bind, pair), bind, mesh.bones, self.meshes[name].pick)
        return parts, places

    if hasattr(shaped := getattr(character, "Tvar", None), "opravene"):
        fix = shaped.opravene

        def opravene(self, points, normals, joints, bones):
            if "armshare" in self.__dict__:
                fit_normals(self, points, normals, joints, bones)
            else:
                fix(self, points, normals, joints, bones)

        shaped.opravene = opravene
    character.Detailni.podil, posing.rameno, character.postava, character.Detailni.at = marked, rameno, postava, at
