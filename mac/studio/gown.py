"""What hangs on a sculpture, a skirt or a gown, moved as cloth by drape.py.

A part says `hangs`. Its own shape is the cloth: knots are spread over it as over the coat of a figure from pictures. What
pictures tell there is read off the rest of the sculpture instead: the body under it from the other parts, and where its
folds run from the shape as it was modeled, or from the number of `folds` asked for."""
from copy import copy

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import drape
from .bones import BIND, lumps, outer
from .crew import hands
from .schema import Problem

DENSE = .0015      # metres between points along an open edge, at most, where drape.py looks for the top and the hem of each column
UNDER = 60000      # points of each other part that say what lies under, at most
RELIEF = .004      # metres that a modeled fold must stand out to count


def wanted(part):
    """Where a part is held when it says that it hangs, or nothing."""
    v = part.get("hangs")
    return "hips" if v is True or v == "hips" else None


def lying(sculpture):
    """A few points of all that does not hang and is no hair or eye, their places on the bones and the bone that holds each most."""
    points, binds = [], []
    for n, f in sculpture.meshes.items():
        q = sculpture.doc["parts"].get(n, {})
        if wanted(q) or q.get("grow") or "eye" in q: continue
        at = np.arange(0, len(f.raw), max(1, len(f.raw)//UNDER)); points.append(f.placed(f.raw[at])); binds.append(f.tie(at))
    p, b = np.concatenate(points), np.concatenate(binds)
    return p, b, b["bone"][np.arange(len(b)), b["weight"].argmax(1)]


def bones_of(skeleton, limbs):
    return np.array([k for i in limbs for k in range(skeleton.start[i], skeleton.start[i+1])], int)


def relief(p, n, axis, folds):
    """How light drape.py is to find each point, for it lays folds where cloth is light: along the crests of the modeled
    shape, or `folds` of them evenly round. A smooth shape is the same light all over."""
    d = p[:, :2]-axis; turn = np.arctan2(d[:, 0], -d[:, 1])
    if folds: return np.exp(.6*np.cos(folds*turn))
    r = np.linalg.norm(d, axis=1); out = (d*n[:, :2]).sum(1) > 0; W = 360
    u = ((turn/(2*np.pi)+.5)*W).astype(int) % W; v = ((p[:, 2]-p[:, 2].min())/.01).astype(int)
    total, many = np.zeros((v.max()+1, W)), np.zeros((v.max()+1, W)); np.add.at(total, (v[out], u[out]), r[out]); np.add.at(many, (v[out], u[out]), 1)

    def mean(wide):
        a, m = (gaussian_filter(q, (2, wide), mode=("nearest", "wrap")) for q in (total, many))
        return np.where(m > 1e-3, a/np.maximum(m, 1e-3), np.nan)
    stands = np.nan_to_num(mean(1.)-mean(10.))[v, u]; much = float(np.percentile(np.abs(stands[out]), 98)) if out.any() else 0.
    return np.exp(.6*np.clip(stands/much, -1, 1)) if much > RELIEF else np.ones(len(p))


def outside(p, n, tri, axis):
    """The points that knots are woven over: the large sheets that face away from the legs. A shell has an inner side, and a
    turned edge and scraps of the mesh are pieces of their own, which only go along."""
    piece = lumps(tri.ravel(), len(p)); size = np.bincount(piece); facing = np.bincount(piece, ((p[:, :2]-axis)*n[:, :2]).sum(1) > 0)/np.maximum(size, 1)
    big = size > .05*size.max(); return (big & (facing > .5))[piece] if (big & (facing > .5)).any() else big[piece]


def whole(p, n, tri, axis):
    """The largest piece of the mesh, less the outward points that no outward edge joins to the rest, such as the flecks along
    a cut edge, and what hangs on those alone. drape.py takes what goes all the way round only as one sheet."""
    out = ((p[:, :2]-axis)*n[:, :2]).sum(1) > 0; keep = np.ones(len(p), bool)

    def most(t, among):
        e = np.concatenate((t[:, :2], t[:, 1:], t[:, ::2])); part = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(p),)*2), False)[1]
        return part == np.bincount(part[among], minlength=1).argmax()
    for _ in range(8):
        t = tri[keep[tri].all(1)]; one = keep & most(t, keep); e = np.concatenate((t[:, :2], t[:, 1:], t[:, ::2])); e = e[(out & one)[e].all(1)]
        stray = out & one & ~most(np.c_[e, e[:, 1]], out & one); one &= ~stray
        if (one == keep).all(): break
        keep = one
    return keep


def levelled(p, tri, height):
    """The points with each level edge made quite level. drape.py takes an edge that doubles back for the side of a slit, and a
    mesh cut through does so in small steps all along."""
    e = np.sort(np.concatenate((tri[:, :2], tri[:, 1:], tri[:, ::2])), 1); e, many = np.unique(e, axis=0, return_counts=True); e = e[many == 1]
    if not len(e): return p
    loop = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(p),)*2), False)[1]; out = p.copy(); at = np.unique(e)
    for k in np.unique(loop[at]):
        rim = at[loop[at] == k]
        if np.ptp(p[rim, 2]) < .025*height: out[rim, 2] = p[rim, 2].mean()
    return out


def rimmed(p, n, tri):
    """With points close together along the open edges. drape.py reads how high and how low a shape reaches in each degree round
    the legs, and between the points of a mesh some degrees have none at the very edge."""
    for _ in range(3):      # a corner triangle has two open edges, taken one after the other
        e = np.stack((tri, np.roll(tri, -1, 1)), 2).reshape(-1, 2); _, into, many = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True)
        long = np.linalg.norm(p[e[:, 0]]-p[e[:, 1]], axis=1); k = np.flatnonzero((many[into.ravel()] == 1) & (long > DENSE)); k = k[np.unique(k//3, return_index=True)[1]]
        if not len(k): break
        cuts = np.ceil(long[k]/DENSE).astype(int); i = np.repeat(np.arange(len(k)), cuts); j = np.arange(len(i))-np.repeat(np.cumsum(cuts)-cuts, cuts)
        a, b = e[k][i].T; first = len(p)+np.repeat(np.cumsum(cuts-1)-(cuts-1), cuts)      # where the new points of each edge begin
        new = j > 0; way = (j/cuts[i])[new, None]; p = np.concatenate((p, p[a[new]]+(p[b[new]]-p[a[new]])*way)).astype("f4")
        m = n[a[new]]+(n[b[new]]-n[a[new]])*way; n = np.concatenate((n, m/np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9))).astype("f4")
        fan = np.stack((np.where(j == 0, a, first+j-1), np.where(j == cuts[i]-1, b, first+j), tri[k//3, (k % 3+2) % 3][i]), 1)
        tri = np.concatenate((np.delete(tri, k//3, 0), fan))
    return p, n, tri


class Gown:
    """One part that hangs: the cloth in motion, and the part tied to its knots."""

    def __init__(self, sculpture, name, under):
        s, q, f = sculpture.bones, sculpture.doc["parts"][name], sculpture.meshes[name]
        wrong = lambda why: Problem(f"set.{name}.hangs", why)
        legs = [l for l in s.limbs if "leg" in l.name]
        if len(legs) != 2: raise wrong("What hangs goes over two legs. This sculpture has not two")
        p, n, tri = f.placed(f.raw), np.asarray(f.normals, "f4"), np.asarray(f.corners, "i8").reshape(-1, 3)
        up, bind, most = under; trunk = s.order[0]
        arms = [i for i, l in enumerate(s.limbs) if l.kind in ("finger", "ulna") or "arm" in l.name]
        theirs = bones_of(s, arms); body = ~np.isin(most, theirs); on, b = up[body], bind[body]
        on_legs = np.isin(most, [s.start[trunk], *bones_of(s, [s.named[l.name] for l in legs])]); spots = up[on_legs]
        far = np.stack([l.near(spots)[0] for l in legs]).argmin(0); beneath = [(l, (spots[far == i], s.start[s.named[l.name]])) for i, l in enumerate(legs)]
        tree = cKDTree(on)

        def held(x):
            """What the body under each place moves with, the arms left out, so the edge that is held never leaves it."""
            away, i = tree.query(x, 24, workers=hands()); w = b["weight"][i]/65535./(away[..., None]+.004); w[np.isin(b["bone"][i], theirs)] = 0
            out = np.zeros((len(x), s.start[-1])); np.add.at(out, (np.arange(len(x))[:, None, None], b["bone"][i]), w); return out/np.maximum(out.sum(1, keepdims=True), 1e-9)

        axis = np.mean([l.joints[0][:2] for l in legs], 0); cloth = outside(p, n, tri, axis)
        used, t = np.unique(tri[cloth[tri].all(1)], return_inverse=True); t = t.reshape(-1, 3); v, m = p[used], n[used]
        v, m, t = rimmed(levelled(v, t, s.height), m, t)
        got = drape.made(v, m, t, whole(v, m, t, axis), held, beneath, s.start, s.height, tone=relief(v, m, axis, q.get("folds")))
        if got is None: raise wrong("No cloth can be woven over it. It takes a thin shell round both legs, such as a loft with hollow and both ends cut off")
        d, at, which, share, place = got
        if place: which, share, _ = place(p)      # rows and columns: every point lies between four knots
        else:
            near = cKDTree(v[at]).query(p, workers=hands())[1]; which, share = which[near], share[near]
        self.cloth = drape.Drape(d, s); first = s.start[-1]      # it moves over the legs alone, so arms in its motion cannot carry it off
        tied = np.zeros(len(p), BIND); w = np.round(share*65535).astype(int); w[np.arange(len(p)), share.argmax(1)] += 65535-w.sum(1)
        tied["bone"], tied["weight"], tied["middle"] = first+which, w, p; tied.setflags(write=False)
        self.mesh = m = copy(f); [m.__dict__.pop(k, None) for k in ("bind", "made", "some")]
        m.tie = lambda own, b=tied: b[own]; m.pick = some = outer(f.raw, tied, first+self.cloth.many); m.some = m.placed(m.raw[some]), tied[some]

    def bones(self, moving, t, do, pose, life, heading, wind, carry, R, T):
        """Its knots as the bones of this part, after those of the body."""
        x = self.cloth.at(t, do, pose, life, heading, wind, carry) if moving else self.cloth.lies(R, T)
        out = self.cloth.told(x)
        out[:, 17, 1:3] = 0      # its light comes from its own shape, not from folds in a picture
        return out


def made(sculpture):
    """All of a sculpture that hangs, by the name of the part."""
    names = [n for n in sculpture.meshes if wanted(sculpture.doc["parts"].get(n, {}))]
    if not names or sculpture.bones is None: return {}
    sculpture.hung(); under = lying(sculpture)
    return {n: Gown(sculpture, n, under) for n in names}
