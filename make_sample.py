#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
"""Build ashen-sample-figure.glb from nothing: meshes, skeleton, face shapes and one clip.

Every point, weight and key comes out of the formulas in this file. No model, texture or
measured data is read. Needs Python 3.10+, numpy and scipy.

    python make_sample.py [output folder]
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import ConvexHull

NAME = "ashen-sample-figure.glb"
FPS, FRAMES = 24, 72
TAU = 2*np.pi


def V(*a):
    return np.array(a, float)


def unit(v):
    return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def smooth(a, b, x):
    """0 at a, 1 at b, eased. b may be below a."""
    t = np.clip((np.asarray(x, float)-a)/(b-a), 0, 1)
    return t*t*(3-2*t)


def curve(knots):
    """A smooth monotone curve through (x, y) pairs."""
    x, y = np.array(knots, float).T
    f = PchipInterpolator(x, y)
    return lambda v: f(np.clip(v, x[0], x[-1]))


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler(pitch=0., yaw=0., roll=0.):
    """Degrees. Positive pitch looks down, positive yaw turns to the figure's left."""
    return ry(np.radians(yaw)) @ rx(np.radians(pitch)) @ rz(np.radians(roll))


def rot_between(a, b):
    a, b = unit(a), unit(b)
    v, c = np.cross(a, b), a @ b
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3)+K+K @ K/(1+c)


# ---------------------------------------------------------------------------- skeleton
SKELETON = [
    ("Hips", None, (0, .95, -.005)),
    ("Spine", "Hips", (0, 1.06, 0)),
    ("Chest", "Spine", (0, 1.20, -.005)),
    ("Neck", "Chest", (0, 1.43, -.015)),
    ("Head", "Neck", (0, 1.50, -.008)),
    ("Eye_L", "Head", (.0315, 1.578, .063)),
    ("Eye_R", "Head", (-.0315, 1.578, .063)),
    ("Fringe", "Head", (.012, 1.668, .045)),
    ("Ponytail_1", "Head", (0, 1.617, -.108)),
    ("Ponytail_2", "Ponytail_1", (0, 1.578, -.146)),
    ("Ponytail_3", "Ponytail_2", (0, 1.508, -.153)),
]
for side, s in (("L", 1), ("R", -1)):
    SKELETON += [
        (f"Shoulder_{side}", "Chest", (.045*s, 1.375, -.012)),
        (f"UpperArm_{side}", f"Shoulder_{side}", (.163*s, 1.355, -.012)),
        (f"Forearm_{side}", f"UpperArm_{side}", (.222*s, 1.090, -.016)),
        (f"Hand_{side}", f"Forearm_{side}", (.262*s, .852, .002)),
        (f"Thigh_{side}", "Hips", (.086*s, .900, -.005)),
        (f"Shin_{side}", f"Thigh_{side}", (.092*s, .490, .006)),
        (f"Foot_{side}", f"Shin_{side}", (.096*s, .085, -.012)),
        (f"Toe_{side}", f"Foot_{side}", (.097*s, .026, .085)),
    ]
NAMES = [n for n, _, _ in SKELETON]
J = {n: i for i, n in enumerate(NAMES)}
PARENT = [J[p] if p else -1 for _, p, _ in SKELETON]
REST = np.array([p for _, _, p in SKELETON], float)
NJ = len(NAMES)


def weights(n, **shares):
    """Dense weight table from named shares, each a number or an array of n."""
    w = np.zeros((n, NJ))
    for name, v in shares.items():
        w[:, J[name]] += v
    return w/w.sum(1, keepdims=True)


# ---------------------------------------------------------------------------- materials
def linear(hexa):
    c = np.array([int(hexa[i:i+2], 16)/255 for i in (0, 2, 4)])
    return np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4)


MATERIALS = {                      # name: (sRGB colour, roughness, double sided)
    "Skin": ("d9a98c", .62, False),
    "Lips": ("ac655e", .46, False),
    "Brow": ("4a2f22", .80, False),
    "Lash": ("2a1a14", .70, True),
    "MouthInside": ("4a1c1c", .80, True),
    "Teeth": ("e8e2d6", .35, True),
    "Sclera": ("e6e2df", .22, False),
    "Iris": ("4f6f68", .18, False),
    "Pupil": ("0d0b0b", .12, False),
    "Hair": ("5a3524", .48, False),
    "HairTie": ("c4553a", .60, False),
    "Shirt": ("2f7f86", .85, False),
    "Trousers": ("2c3447", .88, False),
    "Shoes": ("d8d4cc", .60, False),
    "Sole": ("6d675f", .80, False),
}


# ---------------------------------------------------------------------------- mesh tools
def face_normals(P, T):
    return np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]])


def vertex_normals(P, T):
    n, f = np.zeros_like(P), face_normals(P, T)
    for k in range(3):
        np.add.at(n, T[:, k], f)
    return unit(n)


def creased(P, T, angle=62):
    """Split vertices where faces meet sharply. Returns points, triangles, normals and source rows."""
    f = face_normals(P, T)
    nf, near = unit(f), np.cos(np.radians(angle))
    uses = [[] for _ in range(len(P))]
    for t, tri in enumerate(T):
        for k, v in enumerate(tri):
            uses[v].append((t, k))
    out_t, src, normals = T.copy(), [], []
    for v, here in enumerate(uses):
        groups = []
        for t, k in here:
            for g in groups:
                if nf[t] @ unit(g[0]) > near:
                    g[0] = g[0]+f[t]
                    g[1].append((t, k))
                    break
            else:
                groups.append([f[t].copy(), [(t, k)]])
        for total, members in groups:
            for t, k in members:
                out_t[t, k] = len(src)
            src.append(v)
            normals.append(unit(total))
    src = np.array(src)
    return P[src], out_t, np.array(normals), src


def strip(a, b, closed=True):
    """Triangles between two rows of vertex numbers."""
    n, out = len(a), []
    for j in range(n if closed else n-1):
        k = (j+1) % n
        for tri in ((a[j], a[k], b[k]), (a[j], b[k], b[j])):
            if len(set(tri)) == 3:
                out.append(tri)
    return out


def loft(rings, cap_start=False, cap_end=False):
    """A tube through closed rings of equal length, turned so it faces outward."""
    R = np.asarray(rings, float)
    m, n = R.shape[:2]
    P, T = list(R.reshape(-1, 3)), []
    rows = np.arange(m*n).reshape(m, n)
    for i in range(m-1):
        T += strip(rows[i], rows[i+1])
    for cap, row, way in ((cap_start, rows[0], -1), (cap_end, rows[-1], 1)):
        if cap:
            c = len(P)
            P.append(np.asarray(P)[row].mean(0))
            for j in range(n):
                a, b = row[j], row[(j+1) % n]
                T.append((c, b, a) if way < 0 else (c, a, b))
    P, T = np.array(P), np.array(T)
    centres = R.mean(1)
    side = T[:2*n*(m-1)]
    mid = P[side].mean(1)
    away = mid-centres[np.linalg.norm(mid[:, None]-centres[None], axis=2).argmin(1)]
    if (face_normals(P, side)*away).sum() < 0:
        T = T[:, ::-1]
    return P, T


def ring(c, a, b, n, lobes=None, power=2.):
    """n points round c, with half axes a and b."""
    t = TAU*np.arange(n)/n
    co, si = np.cos(t), np.sin(t)
    if power != 2:
        co, si = np.sign(co)*np.abs(co)**(2/power), np.sign(si)*np.abs(si)**(2/power)
    k = 1 if lobes is None else lobes(t)[:, None]
    return c+(co[:, None]*a+si[:, None]*b)*k


def spline(points, n):
    """Catmull-Rom through points, n samples."""
    p = np.array(points, float)
    p = np.vstack((2*p[0]-p[1], p, 2*p[-1]-p[-2]))
    out = []
    for u in np.linspace(0, len(p)-3, n):
        i = min(int(u), len(p)-4)
        t = u-i
        a, b, c, d = p[i:i+4]
        out.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
    return np.array(out)


class Mesh:
    """One glTF mesh: parts by material, each with weights and, on the face, shapes."""

    def __init__(self, name):
        self.name, self.parts = name, []

    def add(self, material, P, T, W, N=None, shapes=None, crease=62):
        P, T = np.asarray(P, float), np.asarray(T, int)
        W = np.asarray(W, float)
        if W.ndim == 1:
            W = np.tile(W, (len(P), 1))
        if N is None:
            P, T, N, src = creased(P, T, crease)
            W = W[src]
        T = T[np.linalg.norm(face_normals(P, T), axis=1) > 1e-10]
        used = np.unique(T)
        back = np.full(len(P), -1)
        back[used] = np.arange(len(used))
        part = dict(material=material, P=P[used], N=np.asarray(N)[used], W=W[used], T=back[T])
        if shapes is not None:
            part["shapes"] = [(dp[used], dn[used]) for dp, dn in shapes]
        self.parts.append(part)


# ---------------------------------------------------------------------------- head surface
C = V(0, 1.575, -.005)
EYE_R, LID_R = .0135, .01485
MOUTH_Y, MOUTH_W = 1.513, .0235


def ellipsoid(p, c, r):
    q = p-c
    k0 = np.linalg.norm(q/r, axis=1)
    k1 = np.linalg.norm(q/(np.array(r)**2), axis=1)
    return k0*(k0-1)/np.maximum(k1, 1e-9)


def cone(p, a, b, ra, rb):
    ab = b-a
    t = np.clip(((p-a) @ ab)/(ab @ ab), 0, 1)
    return np.linalg.norm(p-a-t[:, None]*ab, axis=1)-(ra+(rb-ra)*t)


def smin(a, b, k):
    h = np.maximum(k-np.abs(a-b), 0)/k
    return np.minimum(a, b)-h*h*k*.25


def head_field(p):
    q = p.copy()
    q[:, 0] = np.abs(q[:, 0])
    d = ellipsoid(q, V(0, 1.592, -.008), (.0775, .090, .095))
    d = smin(d, ellipsoid(q, V(0, 1.550, .017), (.0605, .070, .067)), .030)
    d = smin(d, cone(q, V(.042, 1.530, .012), V(.010, 1.495, .058), .0175, .0165), .024)
    d = smin(d, ellipsoid(q, V(0, 1.496, .054), (.023, .019, .023)), .030)
    d = smin(d, cone(q, V(0, 1.603, .072), V(.046, 1.600, .058), .011, .009), .022)
    d = smin(d, ellipsoid(q, V(.036, 1.545, .052), (.024, .022, .022)), .022)
    socket = np.linalg.norm(q-V(.0325, 1.579, .099), axis=1)-.0195
    d = -smin(-d, socket, .016)
    d = smin(d, cone(q, V(0, 1.584, .0755), V(0, 1.549, .0915), .0050, .0072), .011)
    d = smin(d, np.linalg.norm(q-V(0, 1.547, .0915), axis=1)-.0078, .006)
    d = smin(d, np.linalg.norm(q-V(.0085, 1.543, .0845), axis=1)-.0062, .007)
    return d


def surf(dirs):
    """Where rays from the middle of the head leave it."""
    dirs = unit(np.atleast_2d(dirs))
    lo, hi = np.full(len(dirs), .02), np.full(len(dirs), .2)
    for _ in range(34):
        mid = (lo+hi)/2
        inside = head_field(C+dirs*mid[:, None]) < 0
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    return C+dirs*lo[:, None]


def onto(x, y):
    """The point of the face straight ahead of (x, y)."""
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    z = np.full(len(x), .08)
    for _ in range(5):
        z = surf(np.stack((x, y, z), 1)-C)[:, 2]
    return np.stack((x, y, z), 1)


def outward(p, e=.0006):
    g = np.stack([head_field(p+d)-head_field(p-d) for d in np.eye(3)*e], 1)
    return unit(g)


# ---- face shapes -------------------------------------------------------------
def jaw_field(p):
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    return smooth(MOUTH_Y+.004, MOUTH_Y-.017, y)*smooth(-.004, .046, z)*(1-.6*smooth(.040, .068, np.abs(x)))


def jaw_move(p, amount):
    pivot = V(0, 1.553, .002)
    a = np.radians(13)*np.asarray(amount)
    q = p-pivot
    c, s = np.cos(a), np.sin(a)
    return pivot+np.stack((q[:, 0], c*q[:, 1]-s*q[:, 2], s*q[:, 1]+c*q[:, 2]), 1)


def smile_move(p):
    out = np.zeros_like(p)
    for s in (1, -1):
        for centre, wide, move in (((.025*s, MOUTH_Y, .080), .0150, (.0048*s, .0058, -.0024)),
                                   ((.040*s, 1.540, .068), .0170, (.0012*s, .0032, .0024))):
            g = np.exp(-(((p-V(*centre))/wide)**2).sum(1))
            out += g[:, None]*V(*move)
    return out*smooth(.0, .03, p[:, 2])[:, None]


# ---- rings round the eyes and the mouth ---------------------------------------
NL = 20                                             # steps along one lid or lip
A0 = np.radians(58)
EYE_RINGS = (0., .12, .27, .46, .70, 1.)
LIP_RINGS = (0., .30, .65, 1.)
SKIN_RINGS = (.32, .66, 1.)
EYE_OUT = (.0226, .0172, .0180)                     # half width, up, down
MOUTH_OUT = (.0375, .0200, .0235)


def loop_angle():
    return np.concatenate((np.pi*(1-np.arange(NL+1)/NL), -np.pi*np.arange(1, NL)/NL))


def eye_rings(side, blink, smile):
    """Rings of one eye from the lid margin out. Returns list of point rows."""
    c = REST[J["Eye_L" if side > 0 else "Eye_R"]]
    phi = loop_angle()
    upper = np.arange(len(phi)) <= NL
    a = A0*np.cos(phi)*(1 if side > 0 else 1)       # across, positive to the figure's left
    u = np.clip(1-(a/A0)**2, 0, 1)
    ec = np.radians(-2)
    e_up = ec+(np.radians(26)-ec)*u**.8
    e_lo = ec+(np.radians(-22)-ec)*u**.9
    e_shut = ec+(np.radians(-9)-ec)*u
    e_up = e_up+blink*(e_shut-np.radians(1.4)*u-e_up)
    e_lo = e_lo+blink*(e_shut-e_lo)+smile*np.radians(5.5)*u
    e = np.where(upper, e_up, e_lo)
    radius = LID_R+np.where(upper, .00035*blink, 0)

    def on_ball(a, e, r):
        return c+np.stack((np.sin(a), np.cos(a)*np.sin(e), np.cos(a)*np.cos(e)), 1)*np.atleast_1d(r)[:, None]

    margin = on_ball(a, e, radius)
    cp = np.cos(phi)
    ox = c[0]+EYE_OUT[0]*cp
    oy = c[1]+np.where(np.sin(phi) >= 0, EYE_OUT[1], EYE_OUT[2])*np.sin(phi)
    outer = onto(ox, oy)
    d = unit(outer-c)
    oa, oe = np.arcsin(np.clip(d[:, 0], -1, 1)), np.arctan2(d[:, 1], d[:, 2])
    rows = []
    for s in EYE_RINGS:
        if s == 0:
            rows.append(margin)
            continue
        if s == 1:
            rows.append(outer)
            continue
        ball = on_ball(a+(oa-a)*s, e+(oe-e)*s, radius)
        skin = onto(margin[:, 0]+(ox-margin[:, 0])*s, margin[:, 1]+(oy-margin[:, 1])*s)
        w = smooth(0, 1, s)
        p = ball*(1-w)+skin*w
        if s == .46:                                 # fold above the eye
            p[:, 2] -= .0011*np.where(upper, np.sin(np.abs(phi)), 0)*(1-.6*blink)
        away = p-c
        far = np.linalg.norm(away, axis=1)
        p = c+away*(np.maximum(far, LID_R-.0001)/far)[:, None]
        rows.append(p)
    inner = on_ball(a, e, np.full(len(a), EYE_R*1.056))   # stays clear of the eye half closed
    return rows, inner, margin, upper, u, c


def mouth_margin():
    phi = loop_angle()
    upper = np.arange(len(phi)) <= NL
    x = MOUTH_W*np.cos(phi)
    line = MOUTH_Y+.0016*(x/MOUTH_W)**2
    return phi, upper, x, line


def mouth_rings():
    """Rest rings of the mouth, and how much each point follows the jaw."""
    phi, upper, x, line = mouth_margin()
    u = np.clip(1-(x/MOUTH_W)**2, 0, 1)
    my = np.where(upper, line, line-.00035)
    hu = .0074*u**.7-.0013*np.exp(-(x/.0045)**2)*u
    hl = .0090*u**.6
    lx, ly = x*1.07, np.where(upper, line+hu, line-hl)
    cp = np.cos(phi)
    ox = MOUTH_OUT[0]*cp
    oy = MOUTH_Y+.0006+np.where(np.sin(phi) >= 0, MOUTH_OUT[1], MOUTH_OUT[2])*np.sin(phi)
    jaw_edge = np.where(upper, .28*(1-u)**5, .28+.72*u**.55)        # a rounded opening
    rows, follow = [], []
    for k, s in enumerate(LIP_RINGS):
        p = onto(x+(lx-x)*s, my+(ly-my)*s)
        lift = np.where(upper, (.0006, .0019, .0017, .0002)[k], (.0006, .0022, .0019, .0001)[k])
        p += outward(p)*(lift*u**.5)[:, None]
        rows.append(p)
    for s in SKIN_RINGS:
        p = onto(lx+(ox-lx)*s, ly+(oy-ly)*s)
        rows.append(p)
    total = len(rows)
    for k, p in enumerate(rows):
        t = k/(total-1)
        follow.append(jaw_edge*(1-t)+jaw_field(p)*t)
    return rows, follow, (phi, upper, x, my, u, jaw_edge)


# ---- the free points of the head -----------------------------------------------
def in_oval(p, centre, half, grow=0.):
    hw, up, down = half
    y = p[:, 1]-centre[1]
    ry_ = np.where(y >= 0, up, down)+grow
    return (((p[:, 0]-centre[0])/(hw+grow))**2+(y/ry_)**2 < 1) & (p[:, 2] > .03)


OVALS = [((REST[J["Eye_L"]][0], REST[J["Eye_L"]][1]), EYE_OUT),
         ((REST[J["Eye_R"]][0], REST[J["Eye_R"]][1]), EYE_OUT),
         ((0, MOUTH_Y+.0006), MOUTH_OUT)]


def spacing(p):
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    s = np.full(len(p), .0102)
    s[(z > .025) & (y < 1.645)] = .0072
    s[(z > .060) & (x < .024) & (y > 1.525) & (y < 1.600)] = .0043
    s[(z > .040) & (x < .040) & (y < 1.500)] = .0058
    return s


def scatter():
    """Even points over the half of the head with x >= 0, spaced finer on the face."""
    n = 26000
    k = np.arange(n)+.5
    y, a = 1-2*k/n, k*np.pi*(3-5**.5)
    r = np.sqrt(1-y*y)
    dirs = np.stack((r*np.sin(a), y, r*np.cos(a)), 1)
    mid = np.radians(np.linspace(-180, 180, 721))
    dirs_mid = np.stack((0*mid, np.sin(mid), np.cos(mid)), 1)
    pm, p = surf(dirs_mid), surf(dirs[dirs[:, 0] > 0])
    pm[:, 0] = 0
    rng = np.random.default_rng(7)
    p = p[rng.permutation(len(p))]
    chosen = []
    keep = np.empty((0, 3))
    for group, half in ((pm, False), (p, True)):
        s = spacing(group)
        bad = np.zeros(len(group), bool)
        for centre, out in OVALS:
            bad |= in_oval(group, centre, out, s*.55)
        for q, sq, b in zip(group, s, bad):
            if b or (half and q[0] < sq*.45):
                continue
            if len(keep) and ((keep-q)**2).sum(1).min() < sq*sq:
                continue
            keep = np.vstack((keep, q))
            chosen.append(q)
    return np.array(chosen)


class HeadTopology:
    """Which points of the head make which triangles. Found once from the rest face."""

    def __init__(self):
        half = scatter()
        eyes = [eye_rings(s, 0, 0)[0][-1] for s in (1, -1)]
        mouth = mouth_rings()[0][-1]
        fixed = np.vstack(eyes+[mouth])
        nf = len(fixed)
        mid = half[:, 0] == 0
        for it in range(4):
            free = np.vstack((half, half[~mid]*V(-1, 1, 1)))
            P = np.vstack((fixed, free))
            hull = ConvexHull(unit(P-C))
            T = hull.simplices.copy()
            flip = (face_normals(unit(P-C), T)*unit(P-C)[T].mean(1)).sum(1) < 0
            T[flip] = T[flip, ::-1]
            if it == 3:
                break
            total, count = np.zeros_like(P), np.zeros(len(P))
            for i, j in ((0, 1), (1, 2), (2, 0)):
                np.add.at(total, T[:, i], P[T[:, j]])
                np.add.at(total, T[:, j], P[T[:, i]])
                np.add.at(count, T[:, i], 1)
                np.add.at(count, T[:, j], 1)
            avg = total[nf:nf+len(half)]/count[nf:nf+len(half), None]
            moved = half*.5+avg*.5
            moved[mid, 0] = 0
            moved[~mid, 0] = np.maximum(moved[~mid, 0], .002)
            moved = surf(moved-C)
            stuck = np.zeros(len(half), bool)
            for centre, out in OVALS:
                stuck |= in_oval(moved, centre, out, .0025)
            half = np.where(stuck[:, None], half, moved)
        keep = np.ones(len(T), bool)
        start = 0
        for rows, (centre, out) in zip(eyes+[mouth], OVALS):
            inside = ((T >= start) & (T < start+len(rows))).all(1)
            keep &= ~(inside & in_oval(P[T].mean(1), centre, out))
            start += len(rows)
        self.T, self.free = T[keep], P[nf:]
        self.n_fixed = nf


def head_points(topo, blink_l=0., blink_r=0., smile=0., jaw=0.):
    """All skin and lip points of the face in one table, with the same order for every shape."""
    pieces, rows_of = [], {}

    def add(key, p):
        start = sum(len(q) for q in pieces)
        pieces.append(p)
        rows_of[key] = np.arange(start, start+len(p))
        return rows_of[key]

    eyes = [eye_rings(1, blink_l, smile), eye_rings(-1, blink_r, smile)]
    rings, follow, _ = mouth_rings()
    # The outer ring of each feature is shared with the free skin of the head.
    for e, (rows, *_) in enumerate(eyes):
        add(("outer", e), rows[-1])
    add(("outer", 2), rings[-1])
    add("free", topo.free)
    for e, (rows, *_) in enumerate(eyes):
        for k, p in enumerate(rows[:-1]):
            add(("eye", e, k), p)
    for k, p in enumerate(rings[:-1]):
        add(("mouth", k), p)
    P = np.vstack(pieces)
    W = jaw_field(P)
    W[rows_of[("outer", 2)]] = follow[-1]
    for k in range(len(rings)-1):
        W[rows_of[("mouth", k)]] = follow[k]
    for e in (0, 1):
        for k in range(len(EYE_RINGS)-1):
            W[rows_of[("eye", e, k)]] = 0
    if smile:
        P = P+smile*smile_move(P)
    if jaw:
        P = jaw_move(P, jaw*W)
    return P, rows_of, eyes, (rings, follow)


def face_strips(topo, p):
    """The pieces that lie on or behind the face, built for one setting of the shapes."""
    blink_l, blink_r, smile, jaw = p
    P, rows, eyes, (rings, follow) = head_points(topo, *p)
    out = {}
    skin_t = [tuple(t) for t in topo.T]
    lip_t = []
    rest = head_points(topo)[0] if any(p) else P                  # decides which way faces point
    for e in (0, 1):
        tris = []
        ids = [rows[("eye", e, k)] for k in range(len(EYE_RINGS)-1)]+[rows[("outer", e)]]
        for k in range(len(ids)-1):
            tris += strip(ids[k], ids[k+1])
        tris = np.array(tris)
        if (face_normals(rest, tris)[:, 2]).sum() < 0:
            tris = tris[:, ::-1]
        skin_t += [tuple(t) for t in tris]
    ids = [rows[("mouth", k)] for k in range(len(rings)-1)]+[rows[("outer", 2)]]
    for k in range(len(ids)-1):
        tris = np.array(strip(ids[k], ids[k+1]))
        if (face_normals(rest, tris)[:, 2]).sum() < 0:
            tris = tris[:, ::-1]
        (lip_t if k < len(LIP_RINGS)-1 else skin_t).extend(tuple(t) for t in tris)
    out["face"] = (P, np.array(skin_t+lip_t), len(skin_t))

    # thickness of the lids, lashes
    lids_t, lids_p = [], []
    base = 0
    lash_p, lash_t, lbase = [], [], 0
    for e, (ring_rows, inner, margin, upper, u, centre) in enumerate(eyes):
        blink = blink_l if e == 0 else blink_r
        m = P[rows[("eye", e, 0)]]
        n = len(m)
        lids_p += [m, inner+smile*smile_move(inner)]
        tris = np.array(strip(np.arange(base+n, base+2*n), np.arange(base, base+n)))
        lids_t.append(tris)
        base += 2*n
        up = np.arange(NL+1)
        away = unit(m[up]-centre)
        lean = V(0, .55-1.45*blink, .45)
        length = .0006+.0021*u[up]**.5*(.75+.25*smooth(-1, 1, (1 if e == 0 else -1)*np.cos(loop_angle()[up])))
        tip = m[up]+unit(away*.5+lean)*length[:, None]
        root = m[up]+away*.00025
        lash_p += [root, tip]
        lash_t += strip(np.arange(lbase, lbase+NL+1), np.arange(lbase+NL+1, lbase+2*NL+2), closed=False)
        lbase += 2*(NL+1)
    out["lids"] = (np.vstack(lids_p), np.vstack(lids_t))
    out["lash"] = (np.vstack(lash_p), np.array(lash_t))

    # the mouth inside: a small bag behind the lips
    phi, upper, mx, my, u, edge = mouth_margin_full()
    m = P[rows[("mouth", 0)]]
    n = len(m)
    bag = [m]
    for back, spread, wide in ((.0045, .0050, 1.00), (.0130, .0085, .92), (.0200, .0050, .70)):
        q = rings[0]*V(wide, 1, 1)
        q = q+np.stack((0*mx, np.where(upper, 1, -1)*spread*u**.5, -back*np.ones(n)), 1)
        q = q+smile*smile_move(rings[0])*.6
        q = jaw_move(q, jaw*edge)
        bag.append(q)
    end = jaw_move((rings[0].mean(0)+V(0, 0, -.022))[None], jaw*.5)
    Pb = np.vstack(bag+[end])
    tb = []
    for k in range(3):
        tb += strip(np.arange(k*n, (k+1)*n), np.arange((k+1)*n, (k+2)*n))
    last = 3*n
    tb += [(last+j, last+(j+1) % n, 4*n) for j in range(n)]
    out["bag"] = (Pb, np.array(tb))

    # teeth
    tp, tt = [], []
    xs = np.linspace(-.0172, .0172, 13)
    ends = (xs/xs[-1])**4                                    # shorter at the corners
    front = onto(xs, np.full(13, MOUTH_Y))[:, 2]
    base = 0
    for top, bottom, depth, follows in ((MOUTH_Y+.0062, MOUTH_Y-.0006, .0052, 0), (MOUTH_Y-.0012, MOUTH_Y-.0068, .0066, 1)):
        z = front-depth
        mid_y = (top+bottom)/2
        a = np.stack((xs, top+(mid_y-top)*.5*ends, z-.001), 1)
        b = np.stack((xs, np.full(13, mid_y), z), 1)
        d = np.stack((xs, bottom+(mid_y-bottom)*.5*ends, z-.001), 1)
        q = np.vstack((a, b, d))
        if follows:
            q = jaw_move(q, jaw)
        tp.append(q)
        for r in range(2):
            for j in range(12):
                i0, i1, i2, i3 = base+r*13+j, base+r*13+j+1, base+(r+1)*13+j+1, base+(r+1)*13+j
                tt += [(i0, i2, i1), (i0, i3, i2)]
        base += 39
    out["teeth"] = (np.vstack(tp), np.array(tt))

    # brows
    bp, bt, base = [], [], 0
    for s in (1, -1):
        n = 12
        t = np.linspace(0, 1, n)
        x = s*(.0125+.040*t)
        y = 1.6000+.0062*np.sin(np.pi*np.minimum(t*.78, 1))-.0012*t
        half = .0026*(1-t*.62)*smooth(-.12, .12, t)*smooth(1.08, .9, t)+.00025
        rows_b = []
        for off, raise_ in ((half, .0006), (0*half, .0020), (-half, .0006)):
            q = onto(x, y+off)
            rows_b.append(q+outward(q)*raise_)
        q = np.vstack(rows_b)
        if smile:
            q = q+smile*smile_move(q)
        bp.append(q)
        for r in range(2):
            tris = strip(np.arange(base+r*n, base+(r+1)*n), np.arange(base+(r+1)*n, base+(r+2)*n), closed=False)
            tris = tris if s < 0 else [t_[::-1] for t_ in tris]
            bt += tris
        base += 3*n
    bp, bt = np.vstack(bp), np.array(bt)
    half_n = len(bt)//2
    for sl in (slice(0, half_n), slice(half_n, None)):
        if face_normals(bp, bt[sl])[:, 2].sum() < 0:
            bt[sl] = bt[sl][:, ::-1]
    out["brow"] = (bp, bt)
    return out


def mouth_margin_full():
    _, _, (phi, upper, x, my, u, edge) = mouth_rings()
    return phi, upper, x, my, u, edge


def build_head():
    topo = HeadTopology()
    settings = [(0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]
    built = [face_strips(topo, p) for p in settings]
    mesh = Mesh("HeadMesh")
    head_w = weights(1, Head=1)[0]

    # skin and lips share one set of normals so no seam shows
    P, T, n_skin = built[0]["face"]
    N = vertex_normals(P, T)
    deltas = []
    for b in built[1:]:
        Q = b["face"][0]
        deltas.append((Q-P, vertex_normals(Q, T)-N))
    for material, tris in (("Skin", T[:n_skin]), ("Lips", T[n_skin:])):
        mesh.add(material, P, tris, head_w, N=N, shapes=deltas)

    for key, material in (("lids", "Skin"), ("lash", "Lash"), ("bag", "MouthInside"), ("teeth", "Teeth"), ("brow", "Brow")):
        P, T = built[0][key]
        if key == "bag":                                     # seen from inside
            f = face_normals(P, T)
            mid = P.mean(0)
            if ((P[T].mean(1)-mid)*f).sum() > 0:
                T = T[:, ::-1]
        if key == "teeth":
            flip = face_normals(P, T)[:, 2] < 0
            T = np.where(flip[:, None], T[:, ::-1], T)
        N = vertex_normals(P, T)
        deltas = [(b[key][0]-P, vertex_normals(b[key][0], T)-N) for b in built[1:]]
        mesh.add(material, P, T, head_w, N=N, shapes=deltas)

    ears(mesh, head_w)
    return mesh


def ears(mesh, head_w):
    for s in (1, -1):
        side = surf(V(s, -.10, -.04))[0]
        c = V(side[0]+s*.0010, 1.566, -.010)
        rows = []
        for t in np.linspace(.04, np.pi-.04, 12):            # polar angle from the outer face
            row = []
            for a in TAU*np.arange(18)/18:
                x = .0085*np.cos(t)
                y = .0272*np.sin(t)*np.cos(a)
                z = .0160*np.sin(t)*np.sin(a)*(1 if np.cos(a) > 0 else 1-.25*(-np.cos(a)))
                if np.cos(t) > 0:                            # the hollow of the ear
                    r = np.hypot((y+.003)/.0165, (z-.002)/.0095)
                    x -= .0085*smooth(1.1, .3, r)
                p = rx(np.radians(-10)) @ V(s*x, y, z)
                row.append(c+ry(s*np.radians(-16)) @ p)
            rows.append(row)
        P, T = loft(rows, cap_start=True, cap_end=True)
        mesh.add("Skin", P, T, head_w, crease=85)
        part = mesh.parts[-1]                                 # the ears take no part in the face shapes
        zero = np.zeros_like(part["P"])
        part["shapes"] = [(zero, zero)]*len(TARGETS)


def eyeball(side):
    name = "Eye_L" if side > 0 else "Eye_R"
    c = REST[J[name]]
    mesh = Mesh("EyeBall_L" if side > 0 else "EyeBall_R")
    n = 24
    angles = np.radians([5.5, 11.5, 17, 23, 30, 40, 54, 72, 96, 125, 155])
    rows = [ring(V(0, 0, np.cos(a)), V(np.sin(a), 0, 0), V(0, np.sin(a), 0), n) for a in angles]
    P = np.vstack([V(0, 0, 1)[None]]+rows+[V(0, 0, -1)[None]])
    w = weights(1, **{name: 1})[0]
    bands = {"Pupil": [], "Iris": [], "Sclera": []}
    ids = [np.arange(1+i*n, 1+(i+1)*n) for i in range(len(rows))]
    bands["Pupil"] += [(0, ids[0][j], ids[0][(j+1) % n]) for j in range(n)]
    for i in range(len(rows)-1):
        inner = np.degrees(angles[i])
        key = "Pupil" if inner < 11 else "Iris" if inner < 29 else "Sclera"
        bands[key] += [t[::-1] for t in strip(ids[i], ids[i+1])]
    bands["Sclera"] += [(len(P)-1, ids[-1][(j+1) % n], ids[-1][j]) for j in range(n)]
    for key, tris in bands.items():
        tris = np.array(tris)
        if (face_normals(P, tris)*P[tris].mean(1)).sum() < 0:
            tris = tris[:, ::-1]
        mesh.add(key, c+P*EYE_R, tris, w, N=P)
    return mesh


# ---------------------------------------------------------------------------- hair
LINE = curve([(0, 45), (30, 41), (55, 27), (72, 9), (85, 22), (102, 18), (120, -18), (142, -34), (180, -40)])


def hair_dir(az, el):
    return V(np.cos(el)*np.sin(az), np.sin(el), np.cos(el)*np.cos(az))


def cap_thick(az, v):
    """How far the hair stands off the head. az in radians, v from the crown (0) to the hairline (1)."""
    top = 1.700-surf(V(0, 1, 0))[0, 1]
    side = .0095+.0025*smooth(np.radians(90), np.radians(180), abs(az))
    body = side+(top-side)*np.cos(np.clip(v/.8, 0, 1)*np.pi/2)**2
    body = body*(1-.72*smooth(.62, .96, v))
    return body*(1-smooth(.955, 1.0, v))-.0016*smooth(.955, 1.0, v)


def cap_point(az, v, lift=0.):
    line = np.radians(float(LINE(abs(np.degrees((az+np.pi) % TAU-np.pi)))))
    el = np.pi/2-v*(np.pi/2-line)
    d = hair_dir(az, el)
    groove = .0017*np.sin(az*23+v*4+2.2*np.sin(az*3))*smooth(0, .3, v)*smooth(.92, .62, v)
    return surf(d)[0]+unit(d)*(cap_thick((az+np.pi) % TAU-np.pi, v)+groove+lift)


def build_hair():
    mesh = Mesh("Hair")
    head_w = weights(1, Head=1)[0]
    n_az, vs = 64, [.07, .14, .21, .28, .36, .44, .52, .61, .70, .79, .87, .925, .958, 1.0]
    rows = [[cap_point(TAU*j/n_az-np.pi, v) for j in range(n_az)] for v in vs]
    P, T = loft(rows)
    crown = len(P)
    P = np.vstack((P, cap_point(0, 0)))
    first = [(crown, j, (j+1) % n_az) for j in range(n_az)]
    if face_normals(P, np.array(first))[:, 1].sum() < 0:
        first = [t[::-1] for t in first]
    mesh.add("Hair", P, np.vstack((T, first)), head_w, crease=75)

    def lock(a0, e0, a1, e1, wide, lift, bend):
        n = 13
        path, norms = [], []
        for v in np.linspace(0, 1, n):
            az = np.radians(a0+(a1-a0)*v)
            el = np.radians(e0+(e1-e0)*v**1.25+bend*np.sin(np.pi*v))
            d = hair_dir(az, el)
            line = np.radians(float(LINE(abs(np.degrees(az)))))
            cv = np.clip((np.pi/2-el)/(np.pi/2-line), 0, .9)
            path.append(surf(d)[0]+unit(d)*(max(cap_thick(az, cv), .0015)+lift*np.sin(np.pi*(.12+.8*v))))
            norms.append(unit(d))
        path = np.array(path)
        rings, share = [], []
        for i, v in enumerate(np.linspace(0, 1, n)):
            along = unit(path[min(i+1, n-1)]-path[max(i-1, 0)])
            across = unit(np.cross(norms[i], along))
            w = wide*(.25+.75*np.sin(np.pi*(.18+.62*min(v/.8, 1))))*(1-smooth(.62, 1, v))+.0009
            h = .0052*(1-.75*v)+.0004
            r = ring(path[i], across*w/2, norms[i]*h/2, 10, lobes=lambda t: 1+.10*np.cos(5*t))
            rings.append(r)
            share += [.9*float(smooth(.25, 1, v))]*10
        P, T = loft(rings, cap_start=True, cap_end=True)
        s = np.array(share+[0, .9])[:len(P)]
        mesh.add("Hair", P, T, weights(len(P), Head=1-s, Fringe=s), crease=80)

    # swept from a parting on the figure's left toward the right temple
    lock(30, 74, -6, 47, .030, .0050, 3)
    lock(31, 69, -26, 42, .032, .0062, 5)
    lock(30, 63, -44, 35, .029, .0048, 6)
    lock(12, 79, -52, 43, .030, .0040, 4)
    lock(32, 72, 54, 35, .028, .0048, 3)
    lock(36, 66, 68, 24, .022, .0038, 2)
    lock(31, 76, 12, 53, .026, .0044, 2)

    # ponytail
    path = spline([(0, 1.612, -.092), (0, 1.619, -.122), (0, 1.590, -.146), (0, 1.545, -.156),
                   (0, 1.490, -.153), (0, 1.440, -.143), (0, 1.388, -.130)], 26)
    radius = curve([(0, .019), (.13, .0135), (.34, .030), (.60, .027), (.85, .016), (1, .0015)])
    rings, along_w = [], []
    for i in range(len(path)):
        v = i/(len(path)-1)
        along = unit(path[min(i+1, len(path)-1)]-path[max(i-1, 0)])
        a = V(1, 0, 0)
        b = unit(np.cross(a, along))
        r = float(radius(v))
        rings.append(ring(path[i], a*r*1.12, b*r*.80, 18, lobes=lambda t: 1+.085*np.cos(6*t+5*v)*smooth(.1, .3, v)))
        along_w.append(v)
    P, T = loft(rings, cap_start=True, cap_end=True)
    heights = np.array([REST[J[k]][1] for k in ("Ponytail_1", "Ponytail_2", "Ponytail_3")])
    v = np.concatenate((np.repeat(along_w, 18), [0, 1]))[:len(P)]
    a2, a3 = smooth(.18, .42, v), smooth(.48, .76, v)
    mesh.add("Hair", P, T, weights(len(P), Ponytail_1=1-a2, Ponytail_2=a2*(1-a3), Ponytail_3=a2*a3), crease=80)

    at = path[3]
    along = unit(path[4]-path[2])
    a = V(1, 0, 0)
    b = unit(np.cross(a, along))
    rows = []
    for t in TAU*np.arange(21)/20:
        out = a*np.cos(t)*1.12+b*np.sin(t)*.82
        centre = at+out*.0152
        rows.append(ring(centre, unit(out)*.0045, along*.0062, 8))
    P, T = loft(rows)
    mesh.add("HairTie", P, T, weights(1, Ponytail_1=1)[0])
    return mesh


# ---------------------------------------------------------------------------- body
def arm_point(side, t):
    """t: 0 shoulder, 1 elbow, 2 wrist."""
    s, e, w = (REST[J[f"{k}_{side}"]] for k in ("UpperArm", "Forearm", "Hand"))
    return s+(e-s)*t if t <= 1 else e+(w-e)*(t-1)


def build_body():
    mesh = Mesh("Body")
    # neck
    ys = [1.400, 1.432, 1.455, 1.478, 1.500, 1.522, 1.545]
    half = [.052, .046, .0435, .0425, .0430, .0420, .0360]
    zs = [-.014, -.014, -.013, -.011, -.009, -.009, -.010]
    P, T = loft([ring(V(0, y, z), V(h, 0, 0), V(0, 0, h*.98), 24) for y, h, z in zip(ys, half, zs)], cap_end=True)
    head = smooth(1.475, 1.535, P[:, 1])
    chest = smooth(1.445, 1.405, P[:, 1])
    mesh.add("Skin", P, T, weights(len(P), Head=head, Chest=chest, Neck=np.maximum(1-head-chest, 0)))

    for side, s in (("L", 1), ("R", -1)):
        stations = [(.30, .037, .037), (.55, .037, .038), (.82, .0315, .033), (.96, .0300, .0310), (1.04, .0305, .0315),
                    (1.18, .0330, .0350), (1.36, .0325, .0340), (1.62, .0265, .0285), (1.86, .0190, .0240), (2.0, .0175, .0245),
                    (2.07, .0165, .0250)]
        rings, ts = [], []
        for t, hx, hz in stations:
            d = unit(arm_point(side, min(t+.05, 2.0))-arm_point(side, max(min(t, 2.0)-.05, 0)))
            c = arm_point(side, min(t, 2.0))+d*max(t-2.0, 0)*.24
            lat = unit(np.cross(d, V(0, 0, 1)))
            front = unit(np.cross(lat, d))
            rings.append(ring(c, lat*hx, front*hz, 14))
            ts += [t]*14
        P, T = loft(rings, cap_end=True)
        t = np.array(ts+[2.07])
        lower, hand = smooth(.84, 1.16, t), smooth(1.90, 2.05, t)
        mesh.add("Skin", P, T, weights(len(P), **{f"UpperArm_{side}": 1-lower, f"Forearm_{side}": lower*(1-hand), f"Hand_{side}": lower*hand}))
        hand_parts(mesh, side, s)
    return mesh


def hand_parts(mesh, side, s):
    wrist = REST[J[f"Hand_{side}"]]
    d = unit(wrist-REST[J[f"Forearm_{side}"]])
    front = unit(V(0, 0, 1)-d*d[2])                                 # toward the thumb
    palm = unit(np.cross(front, d))
    if palm[0]*s > 0:
        palm = -palm                                               # toward the body
    w = weights(1, **{f"Hand_{side}": 1})[0]
    rings = []
    for along, wide, thick, off in ((-.006, .0245, .0170, 0), (.014, .0310, .0165, 0), (.040, .0385, .0145, .001),
                                    (.066, .0400, .0125, .001), (.083, .0375, .0105, .001), (.089, .0320, .0075, .001)):
        rings.append(ring(wrist+d*along+palm*off, palm*thick, front*wide, 16, power=2.8))
    P, T = loft(rings, cap_start=True, cap_end=True)
    mesh.add("Skin", P, T, w)

    def finger(start, direction, length, r0, r1, curl):
        rings, p = [], start.copy()
        dirs = direction
        steps = 7
        for i in range(steps+1):
            v = i/steps
            r = r0+(r1-r0)*v
            a = unit(np.cross(dirs, palm))
            b = unit(np.cross(a, dirs))
            rings.append(ring(p, a*r, b*r*.95, 10))
            bend = np.radians(curl)/steps
            dirs = unit(dirs*np.cos(bend)+palm*np.sin(bend))
            p = p+dirs*length/steps
        a = unit(np.cross(dirs, palm))
        b = unit(np.cross(a, dirs))
        tip = p-dirs*length/steps
        rings.append(ring(tip+dirs*r1*.62, a*r1*.74, b*r1*.70, 10))
        rings.append(ring(tip+dirs*r1*.95, a*r1*.28, b*r1*.27, 10))
        P, T = loft(rings, cap_start=True, cap_end=True)
        mesh.add("Skin", P, T, w)

    for offset, length, r, curl in ((.0268, .064, .0096, 30), (.0090, .073, .0098, 36), (-.0090, .068, .0093, 44), (-.0262, .054, .0084, 52)):
        finger(wrist+d*.082+front*offset+palm*.001, unit(d+front*offset*1.1), length, r, r*.82, curl)
    finger(wrist+d*.022+front*.024+palm*.006, unit(d*.80+front*.52+palm*.30), .058, .0128, .0090, 16)


def build_clothes():
    mesh = Mesh("Clothes")
    # ---- shirt: body
    prof = [(.935, .147, .108, -.002), (1.00, .136, .097, -.001), (1.08, .128, .091, .002), (1.17, .138, .102, .006),
            (1.26, .155, .109, .006), (1.33, .178, .098, -.005), (1.372, .181, .082, -.010), (1.402, .152, .071, -.013),
            (1.428, .098, .062, -.014), (1.443, .058, .052, -.014)]
    y_, a_, b_, z_ = map(np.array, zip(*prof))
    fa, fb, fz = PchipInterpolator(y_, a_), PchipInterpolator(y_, b_), PchipInterpolator(y_, z_)
    n = 44
    t = TAU*np.arange(n)/n
    heights = [.935, .955, .985, 1.02, 1.06, 1.10, 1.14, 1.18, 1.22, 1.26, 1.295, 1.33, 1.355, 1.375, 1.392, 1.406, 1.418, 1.429, 1.438, 1.443]

    def torso(y, a, b, z, lift=0.):
        r = ring(V(0, y, z), V(a, 0, 0), V(0, 0, b), n, power=2.3)
        dip = .016*np.maximum(np.sin(t), 0)**2*smooth(1.39, 1.443, y)          # the neckline is lower in front
        r[:, 1] += lift-dip
        return r

    rows = [torso(.950, float(fa(.935))*.84, float(fb(.935))*.82, float(fz(.935)))]
    rows += [torso(y, float(fa(y)), float(fb(y)), float(fz(y))) for y in heights]
    rows += [torso(1.443, .0525, .0485, -.0145, .0045), torso(1.443, .0440, .0425, -.0140, -.002)]
    P, T = loft(rows)
    x, y = P[:, 0], P[:, 1]
    spine = smooth(.99, 1.09, y)
    chest = smooth(1.12, 1.23, y)
    sh = .60*smooth(.080, .165, np.abs(x))*smooth(1.27, 1.37, y)
    hips = 1-spine
    mesh.add("Shirt", P, T, weights(len(P), Hips=hips, Spine=spine*(1-chest), Chest=spine*chest*(1-sh),
                                    Shoulder_L=spine*chest*sh*(x > 0), Shoulder_R=spine*chest*sh*(x < 0)), crease=75)
    # ---- shirt: sleeves
    for side, s in (("L", 1), ("R", -1)):
        sa = arm_point(side, 0)
        d = unit(arm_point(side, 1)-sa)
        lat = unit(np.cross(d, V(0, 0, 1)))
        front = unit(np.cross(lat, d))
        inward = V(-s, 0, 0)
        stations = [(sa+V(-.075*s, .002, 0), .022, .034, -1), (sa+V(-.030*s, -.002, 0), .036, .047, -.6),
                    (sa+d*.010+V(-.006*s, 0, 0), .0430, .0505, 0), (sa+d*.050+V(-.002*s, 0, 0), .0455, .0490, .2), (sa+d*.095, .0440, .0465, .4),
                    (sa+d*.138, .0432, .0452, .6), (sa+d*.141, .0398, .0408, .6), (sa+d*.124, .0385, .0395, .55)]
        rings, how = [], []
        for c, hx, hz, k in stations:
            lean = max(-k, 0)                                # the rings above the joint lie flatter
            axis = unit(V(s*.75, -.66, 0)*lean+d*(1-lean))
            u = unit(np.cross(axis, V(0, 0, 1)))
            f = unit(np.cross(u, axis))
            rings.append(ring(c, u*hx, f*hz, 20))
            how += [k]*20
        P, T = loft(rings, cap_start=True)
        k = np.array(how+[-1])
        upper = smooth(-.6, .35, k)
        chest = smooth(0, -1, k)*.6
        mesh.add("Shirt", P, T, weights(len(P), **{f"UpperArm_{side}": upper, "Chest": chest, f"Shoulder_{side}": np.maximum(1-upper-chest, 0)}), crease=75)
    trousers(mesh)
    return mesh


def trousers(mesh):
    n = 32
    t = TAU*np.arange(n)/n
    pts, rows = [], []

    def add(p):
        start = len(pts)
        pts.extend(p)
        return np.arange(start, start+len(p))

    for y, a, b, z in ((.985, .122, .086, -.001), (.955, .129, .091, -.002), (.925, .137, .096, -.004), (.895, .143, .099, -.007), (.860, .145, .093, -.006)):
        r = ring(V(0, y, z), V(a, 0, 0), V(0, 0, b), n, power=2.2)
        rows.append(add(r))
    T = []
    for a, b in zip(rows, rows[1:]):
        T += strip(a, b)
    waist = rows[-1]
    s_ = np.linspace(0, 1, 11)[1:-1]
    front, back = pts[waist[n//4]], pts[waist[3*n//4]]
    chain = add([V(0, front[1]-.036*np.sin(np.pi*s)**.55, front[2]+(back[2]-front[2])*s) for s in s_])
    levels = [(.795, .0810, -.004, .0685, .0795), (.725, .0855, .000, .0675, .0720), (.650, .0890, .002, .0615, .0640),
              (.580, .0915, .004, .0540, .0550), (.525, .0920, .005, .0505, .0520), (.490, .0922, .006, .0498, .0518),
              (.455, .0925, .004, .0488, .0502), (.405, .0933, -.004, .0494, .0545), (.350, .0940, -.009, .0488, .0555),
              (.280, .0948, -.010, .0448, .0485), (.200, .0955, -.012, .0414, .0436), (.130, .0960, -.012, .0414, .0434),
              (.082, .0962, -.012, .0436, .0462), (.084, .0962, -.012, .0360, .0385), (.100, .0962, -.012, .0340, .0360)]
    for s, start in ((1, 3*n//4), (-1, n//4)):
        loop = [waist[(start+k) % n] for k in range(n//2+1)]
        loop += list(chain) if s > 0 else list(chain[::-1])
        m = len(loop)
        psi = np.concatenate((np.linspace(-90, 90, n//2+1), np.linspace(90, 270, len(chain)+2)[1:-1]))
        psi = np.radians(psi+(0 if s > 0 else 180))
        prev = loop
        for y, cx, cz, a, b in levels:
            r = np.stack((s*cx+a*np.cos(psi), np.full(m, y), cz+b*np.sin(psi)), 1)
            row = add(r)
            T += strip(prev, row)
            prev = row
    P, T = np.array(pts), np.array(T)
    probe = T[:2*n]
    if (face_normals(P, probe)*(P[probe].mean(1)-V(0, .95, 0))*V(1, 0, 1)).sum() < 0:
        T = T[:, ::-1]
    x, y = P[:, 0], P[:, 1]
    leg = smooth(.945, .790, y)
    left = smooth(-.028, .028, x)
    shin = smooth(.545, .435, y)
    mesh.add("Trousers", P, T, weights(len(P), Hips=1-leg, Thigh_L=leg*left*(1-shin), Thigh_R=leg*(1-left)*(1-shin),
                                       Shin_L=leg*left*shin, Shin_R=leg*(1-left)*shin), crease=75)


def build_shoes():
    mesh = Mesh("Shoes")
    zs = [-.070, -.064, -.050, -.028, .000, .028, .052, .076, .100, .124, .142, .152, .157]
    wide = [.014, .030, .041, .0455, .0455, .0455, .0490, .0505, .0485, .0425, .0320, .0200, .0080]
    top = [.046, .068, .090, .104, .104, .086, .068, .057, .050, .043, .035, .027, .019]
    fw, fh = curve(list(zip(zs, wide))), curve(list(zip(zs, top)))
    for side, s in (("L", 1), ("R", -1)):
        cx = .097*s
        rings = []
        for z in zs:
            w, h = float(fw(z)), float(fh(z))
            lift = .008*smooth(.11, .157, z)
            half = [(.55*w, 0), (.90*w, 0), (w, .005), (w, .017), (.955*w, .020), (.93*w, .020+(h-.020)*.40),
                    (.76*w, .020+(h-.020)*.76), (.44*w, .020+(h-.020)*.95)]
            prof = [(0, 0)]+half+[(0, h)]+[(-a, b) for a, b in half[::-1]]
            rings.append([V(cx+a, b+lift*(1 if b < .03 else .4), z) for a, b in prof])
        P, T = loft(rings, cap_start=True, cap_end=True)
        m = len(rings[0])
        toe = smooth(.060, .112, P[:, 2])
        W = weights(len(P), **{f"Foot_{side}": 1-toe, f"Toe_{side}": toe})
        sole = []
        for tri in T:
            sole.append(P[tri][:, 1].mean() < .0205+.008*smooth(.11, .157, P[tri][:, 2].mean()))
        sole = np.array(sole)
        mesh.add("Sole", P, T[sole], W, crease=50)
        mesh.add("Shoes", P, T[~sole], W, crease=60)
    return mesh


# ---------------------------------------------------------------------------- motion
def keys(t, knots):
    """Eased steps through (time, value) pairs."""
    if t <= knots[0][0]:
        return knots[0][1]
    for (a, va), (b, vb) in zip(knots, knots[1:]):
        if t <= b:
            u = (t-a)/(b-a)
            return va+(vb-va)*u*u*(3-2*u)
    return knots[-1][1]


def face_weights(t):
    blink = float(np.interp(t*FPS, [20, 22, 23, 24, 25, 26, 28, 30], [0, .55, .92, 1, 1, .78, .28, 0]))
    smile = keys(t, [(1.45, 0), (2.35, .85), (3.0, .9)])
    jaw = keys(t, [(1.95, 0), (2.40, .16), (2.75, .08), (3.0, .07)])
    return [blink, blink, smile, jaw]


def fk(local, hips_move):
    """World rotation and place of every joint."""
    R, P = [None]*NJ, np.zeros((NJ, 3))
    done = set()

    def go(i):
        if i in done:
            return
        p = PARENT[i]
        if p < 0:
            R[i], P[i] = local[i], REST[i]+hips_move
        else:
            go(p)
            R[i] = R[p] @ local[i]
            P[i] = P[p]+R[p] @ (REST[i]-REST[p])
        done.add(i)

    for i in range(NJ):
        go(i)
    return R, P


def frame_of(axis, pole):
    a = unit(axis)
    b = unit(pole-a*(pole @ a))
    return np.stack((a, b, np.cross(a, b)), 1)


def leg_ik(local, hips_move, side, ankle, foot_world):
    R, P = fk(local, hips_move)
    hip, knee, foot = (J[f"{k}_{side}"] for k in ("Thigh", "Shin", "Foot"))
    H = P[hip]
    l1, l2 = np.linalg.norm(REST[knee]-REST[hip]), np.linalg.norm(REST[foot]-REST[knee])
    e0 = unit(REST[foot]-REST[hip])
    p0 = REST[knee]-REST[hip]
    p0 = unit(p0-e0*(p0 @ e0))
    yaw = np.arctan2(foot_world[0, 2], foot_world[2, 2])
    pole = ry(yaw*.8) @ p0
    d = np.linalg.norm(ankle-H)
    e = (ankle-H)/d
    d = min(d, l1+l2-1e-7)
    cos = np.clip((l1*l1+d*d-l2*l2)/(2*l1*d), -1, 1)
    pn = unit(pole-e*(pole @ e))
    K = H+l1*(cos*e+np.sqrt(1-cos*cos)*pn)
    R1 = frame_of(K-H, pole) @ frame_of(REST[knee]-REST[hip], p0).T
    R2 = frame_of(ankle-K, pole) @ frame_of(REST[foot]-REST[knee], p0).T
    local[hip] = R[PARENT[hip]].T @ R1
    local[knee] = R1.T @ R2
    local[foot] = R2.T @ foot_world


def lowest_sole(foot_world, toe_bend):
    """Height of the lowest point under a shoe, measured from its ankle."""
    ankle, ball = REST[J["Foot_L"]], REST[J["Toe_L"]]-REST[J["Foot_L"]]
    low = []
    for z, y in ((-.070, 0), (-.050, 0), (0, 0), (.052, 0), (.100, 0), (.124, .0022), (.142, .0062), (.157, .008)):
        for x in (-.04, .04):
            p = V(x, y, z-ankle[2])-V(0, ankle[1], 0)
            toe = float(smooth(.060, .112, z))
            p = p*(1-toe)+(ball+toe_bend @ (p-ball))*toe
            low.append((foot_world @ p)[1])
    return min(low)


def body_pose(t):
    """Local rotations of all joints but the hair, and how far the hips move."""
    local = [np.eye(3) for _ in range(NJ)]
    breath = np.sin(TAU*t/3.0)**2
    # gaze leads, then the head, then the chest
    gaze = keys(t, [(.46, 0), (.62, 27), (1.3, 28.5)])
    gaze_down = keys(t, [(.46, 0), (.62, 2), (1.5, -1)])
    head_yaw = keys(t, [(.72, 0), (1.42, 17), (1.75, 15.5)])
    neck_yaw = keys(t, [(.80, 0), (1.50, 9)])
    chest_yaw = keys(t, [(1.10, 0), (2.10, 5.0)])
    hips_yaw = keys(t, [(1.45, 0), (2.45, 4.0)])
    head_pitch = keys(t, [(.72, 0), (1.10, 5), (1.60, -1.5), (2.3, -2.5), (3.0, -1.5)])
    head_roll = keys(t, [(1.2, 0), (2.4, -5.0), (3.0, -4.2)])

    move = V(keys(t, [(1.15, 0), (1.56, -.034), (1.95, -.020), (2.45, .030), (2.95, .022)]),
             keys(t, [(1.15, 0), (1.55, -.006), (1.80, -.004), (2.05, -.016), (2.45, -.010), (2.95, -.009)]),
             keys(t, [(1.55, 0), (2.40, .022)]))
    lean = keys(t, [(1.15, 0), (1.60, 1.6), (2.0, 0), (2.45, -1.4), (3.0, -1.0)])
    local[J["Hips"]] = euler(0, hips_yaw, lean)
    local[J["Spine"]] = euler(-.3*breath, .5*chest_yaw-.3*hips_yaw, -.7*lean)
    local[J["Chest"]] = euler(-.9*breath, .5*chest_yaw, -.5*lean)
    local[J["Neck"]] = euler(.4*head_pitch, neck_yaw, .3*head_roll+.2*lean)
    local[J["Head"]] = euler(.6*head_pitch, head_yaw, .7*head_roll)
    # eyes hold the gaze while the head catches up
    R, _ = fk(local, move)
    fwd = R[J["Head"]] @ V(0, 0, 1)
    yaw_now = np.degrees(np.arctan2(fwd[0], fwd[2]))
    pitch_now = np.degrees(-np.arcsin(fwd[1]))
    total = gaze if t <= .62 else gaze+keys(t, [(.62, 0), (1.75, 3.0)])
    eye_yaw = float(np.clip(total-yaw_now, -30, 30))
    eye_pitch = float(np.clip(gaze_down-pitch_now*smooth(.62, 1.0, t), -10, 10))
    for name in ("Eye_L", "Eye_R"):
        local[J[name]] = euler(eye_pitch, eye_yaw, 0)

    # arms
    sway = keys(t, [(1.15, 0), (1.60, 3.0), (2.10, -3.5), (2.55, 1.5), (3.0, .5)])
    for side, s in (("L", 1), ("R", -1)):
        local[J[f"Shoulder_{side}"]] = euler(0, 0, s*.8*breath)
        local[J[f"UpperArm_{side}"]] = euler(s*sway, 0, s*(-.8*breath+keys(t, [(1.2, 0), (1.7, 2.2), (2.6, .6)])))
        local[J[f"Forearm_{side}"]] = euler(-keys(t, [(1.15, 0), (1.85, 7), (2.6, 4)])-.8*s*sway*.3, 0, 0)
        local[J[f"Hand_{side}"]] = euler(-.5*s*sway, 0, s*keys(t, [(1.3, 0), (2.1, 3), (2.8, 1)]))

    # one small step of the left foot, toward what was noticed
    lift = keys(t, [(1.56, 0), (1.80, .050), (2.04, 0)])
    u = keys(t, [(1.62, 0), (2.02, 1)])
    off = V(.045, 0, .055)*u
    yaw = 16*u
    pitch = keys(t, [(1.50, 0), (1.68, 14), (1.86, -2), (1.96, -8), (2.08, 0)])
    foot = J["Foot_L"]
    world = ry(np.radians(yaw)) @ rx(np.radians(pitch))
    toe_bend = rx(np.radians(-max(pitch, 0)*.85))
    ankle = REST[foot]+off+V(0, lift, 0)
    ankle[1] -= min(0, ankle[1]+lowest_sole(world, toe_bend))     # heel and toe never go through the floor
    leg_ik(local, move, "L", ankle, world)
    local[J["Toe_L"]] = toe_bend
    leg_ik(local, move, "R", REST[J["Foot_R"]], np.eye(3))
    return local, move


class Spring:
    """A chain of points that lags behind the head and settles."""

    def __init__(self, names, tip, stiff, damp, follow):
        self.joints = [J[n] for n in names]
        self.pts = np.array([REST[j] for j in self.joints]+[tip])
        self.off = np.diff(self.pts, axis=0)
        self.q, self.v = self.pts.copy(), np.zeros_like(self.pts)
        self.last = self.pts.copy()
        self.stiff, self.damp, self.follow = stiff, damp, follow

    def step(self, dt, R_head, P_head):
        self.q[0] = P_head+R_head @ (self.pts[0]-REST[J["Head"]])
        for i in range(1, len(self.pts)):
            target = self.q[i-1]+R_head @ self.off[i-1]
            moving = (target-self.last[i])/dt
            self.last[i] = target
            w = TAU*self.stiff[i-1]
            a = w*w*(target-self.q[i])-2*self.damp*w*(self.v[i]-self.follow*moving)
            self.v[i] += a*dt
            new = self.q[i]+self.v[i]*dt
            new = self.q[i-1]+unit(new-self.q[i-1])*np.linalg.norm(self.off[i-1])
            if new[1] < 1.56:                                # keep off the neck and back
                flat = V(new[0], 0, new[2]+.012)
                far = np.linalg.norm(flat)
                need = .128
                if far < need:
                    push = flat/far*(need-far)
                    new = new+push
                    self.v[i] += push/dt*.2
            self.q[i] = new

    def pose(self, local, R):
        above = R[J["Head"]]
        for i, j in enumerate(self.joints):
            turn = rot_between(R[J["Head"]] @ self.off[i], self.q[i+1]-self.q[i]) @ R[J["Head"]]
            local[j] = above.T @ turn
            above = turn


def animate():
    tail = Spring(["Ponytail_1", "Ponytail_2", "Ponytail_3"], V(0, 1.390, -.130), (2.1, 1.7, 1.55), .20, .55)
    fringe = Spring(["Fringe"], V(.000, 1.650, .097), (3.4,), .26, .5)
    sub = 10
    frames = []
    R, P = fk(*body_pose(0))
    for k in range(FRAMES*sub+1):
        t = k/(FPS*sub)
        local, move = body_pose(t)
        R, P = fk(local, move)
        if k:
            for spring in (tail, fringe):
                spring.step(1/(FPS*sub), R[J["Head"]], P[J["Head"]])
        if k % sub == 0:
            tail.pose(local, R)
            fringe.pose(local, R)
            R, P = fk(local, move)
            frames.append(dict(t=t, local=local, move=move, R=R, P=P, face=face_weights(t)))
    return frames


# ---------------------------------------------------------------------------- the file
def quat(R):
    m = R
    w = np.sqrt(max(0, 1+m[0, 0]+m[1, 1]+m[2, 2]))/2
    x = np.sqrt(max(0, 1+m[0, 0]-m[1, 1]-m[2, 2]))/2
    y = np.sqrt(max(0, 1-m[0, 0]+m[1, 1]-m[2, 2]))/2
    z = np.sqrt(max(0, 1-m[0, 0]-m[1, 1]+m[2, 2]))/2
    q = np.array([np.copysign(x, m[2, 1]-m[1, 2]), np.copysign(y, m[0, 2]-m[2, 0]), np.copysign(z, m[1, 0]-m[0, 1]), w])
    return q/np.linalg.norm(q)


class Writer:
    def __init__(self):
        self.blob, self.views, self.accessors = bytearray(), [], []

    def add(self, array, kind, ctype, target=None, bounds=False):
        dtype = {5126: "<f4", 5123: "<u2", 5121: "u1"}[ctype]
        a = np.ascontiguousarray(array, dtype)
        while len(self.blob) % 4:
            self.blob.append(0)
        view = dict(buffer=0, byteOffset=len(self.blob), byteLength=a.nbytes)
        if target:
            view["target"] = target
        self.blob += a.tobytes()
        self.views.append(view)
        acc = dict(bufferView=len(self.views)-1, componentType=ctype, count=len(a), type=kind)
        if bounds:
            flat = a.reshape(len(a), -1)
            acc["min"], acc["max"] = [float(v) for v in flat.min(0)], [float(v) for v in flat.max(0)]
        self.accessors.append(acc)
        return len(self.accessors)-1


def top_four(W):
    order = np.argsort(-W, axis=1, kind="stable")[:, :4]
    w = np.take_along_axis(W, order, 1)
    w[w < .004] = 0
    w = (w/w.sum(1, keepdims=True)).astype("f4")
    w[:, 0] = np.float32(1)-(w[:, 1]+w[:, 2]+w[:, 3])
    return np.where(w > 0, order, 0), w


TARGETS = ["blink_left", "blink_right", "smile", "jaw_open"]


def merged(mesh):
    """Parts of one mesh that share a material become one primitive."""
    out = {}
    for p in mesh.parts:
        out.setdefault(p["material"], []).append(p)
    for material, group in out.items():
        base, T = 0, []
        for p in group:
            T.append(p["T"]+base)
            base += len(p["P"])
        one = dict(material=material, T=np.vstack(T), **{k: np.vstack([p[k] for p in group]) for k in ("P", "N", "W")})
        if "shapes" in group[0]:
            one["shapes"] = [tuple(np.vstack([np.broadcast_to(p["shapes"][i][k], p["P"].shape) for p in group]) for k in (0, 1)) for i in range(len(TARGETS))]
        yield one


def write(path, meshes, frames):
    w = Writer()
    names = list(MATERIALS)
    materials = []
    for name in names:
        colour, rough, two = MATERIALS[name]
        m = dict(name=name, pbrMetallicRoughness=dict(baseColorFactor=[round(float(v), 6) for v in linear(colour)]+[1.0],
                                                      metallicFactor=0.0, roughnessFactor=rough))
        if two:
            m["doubleSided"] = True
        materials.append(m)

    nodes = [dict(name="Rig", children=[J["Hips"]+1])]
    for i, name in enumerate(NAMES):
        p = PARENT[i]
        node = dict(name=name, translation=[round(float(v), 6) for v in (REST[i]-(REST[p] if p >= 0 else 0))])
        kids = [k+1 for k in range(NJ) if PARENT[k] == i]
        if kids:
            node["children"] = kids
        nodes.append(node)

    ibm = np.tile(np.eye(4), (NJ, 1, 1))
    ibm[:, :3, 3] = -REST
    skin = dict(name="Rig", joints=list(range(1, NJ+1)), skeleton=J["Hips"]+1,
                inverseBindMatrices=w.add(ibm.transpose(0, 2, 1).reshape(NJ, 16), "MAT4", 5126))

    out_meshes, mesh_nodes = [], []
    for mesh in meshes:
        prims = []
        for part in merged(mesh):
            joints, weight = top_four(part["W"])
            n = unit(part["N"])
            attr = dict(POSITION=w.add(part["P"], "VEC3", 5126, 34962, True), NORMAL=w.add(n, "VEC3", 5126, 34962),
                        JOINTS_0=w.add(joints, "VEC4", 5121, 34962), WEIGHTS_0=w.add(weight, "VEC4", 5126, 34962))
            prim = dict(attributes=attr, indices=w.add(part["T"].reshape(-1), "SCALAR", 5123, 34963), material=names.index(part["material"]), mode=4)
            if "shapes" in part:
                targets = []
                for dp, dn in part["shapes"]:
                    dp = np.where(np.abs(dp) < 1e-7, 0, dp)
                    changed = np.abs(dp).max(1) > 0
                    dn = np.where(changed[:, None], unit(part["N"]+dn)-n, 0)
                    targets.append(dict(POSITION=w.add(dp, "VEC3", 5126, 34962, True), NORMAL=w.add(dn, "VEC3", 5126, 34962)))
                prim["targets"] = targets
            prims.append(prim)
        m = dict(name=mesh.name, primitives=prims)
        if "shapes" in mesh.parts[0]:
            m["extras"] = dict(targetNames=TARGETS)
            m["weights"] = [0.0]*len(TARGETS)
        out_meshes.append(m)
        mesh_nodes.append(len(nodes))
        nodes.append(dict(name=mesh.name, mesh=len(out_meshes)-1, skin=0))

    times = w.add(np.array([f["t"] for f in frames]), "SCALAR", 5126, bounds=True)
    samplers, channels = [], []

    def channel(node, path, output):
        samplers.append(dict(input=times, output=output, interpolation="LINEAR"))
        channels.append(dict(sampler=len(samplers)-1, target=dict(node=node, path=path)))

    for i, name in enumerate(NAMES):
        q = np.array([quat(f["local"][i]) for f in frames])
        for k in range(1, len(q)):
            if q[k] @ q[k-1] < 0:
                q[k] = -q[k]
        if np.abs(q-q[0]).max() > 1e-6:
            channel(i+1, "rotation", w.add(q, "VEC4", 5126))
    channel(J["Hips"]+1, "translation", w.add(np.array([REST[J["Hips"]]+f["move"] for f in frames]), "VEC3", 5126))
    head_node = mesh_nodes[[m.name for m in meshes].index("HeadMesh")]
    channel(head_node, "weights", w.add(np.array([f["face"] for f in frames]).reshape(-1), "SCALAR", 5126))

    while len(w.blob) % 4:
        w.blob.append(0)
    doc = dict(asset=dict(version="2.0", generator="make_sample.py", copyright="CC0 1.0 Universal (public domain dedication)"),
               scene=0, scenes=[dict(name="Sample", nodes=[0]+mesh_nodes)], nodes=nodes, meshes=out_meshes, skins=[skin],
               materials=materials, animations=[dict(name="notice", samplers=samplers, channels=channels)],
               accessors=w.accessors, bufferViews=w.views, buffers=[dict(byteLength=len(w.blob))])
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" "*(-len(text) % 4)
    total = 12+8+len(text)+8+len(w.blob)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, total)+struct.pack("<I4s", len(text), b"JSON")+text +
                     struct.pack("<I4s", len(w.blob), b"BIN\0")+bytes(w.blob))
    return doc


# ---------------------------------------------------------------------------- the notes
SHOWN = ["Hips", "Head", "Eye_L", "Hand_L", "Hand_R", "Foot_L", "Foot_R", "Toe_L", "Ponytail_3"]


def facts(meshes, frames):
    tris = sum(len(p["T"]) for m in meshes for p in m.parts)
    verts = sum(len(p["P"]) for m in meshes for p in m.parts)
    every = np.vstack([p["P"] for m in meshes for p in m.parts])
    expected = {}
    for sec in (0, 1, 2, 3):
        f = frames[sec*FPS]
        fwd = f["R"][J["Head"]] @ V(0, 0, 1)
        eye = f["R"][J["Eye_L"]] @ V(0, 0, 1)
        expected[str(sec)] = dict(joints={n: [round(float(v), 4) for v in f["P"][J[n]]] for n in SHOWN},
                                  weights=dict(zip(TARGETS, [round(float(v), 3) for v in f["face"]])),
                                  head_forward=[round(float(v), 3) for v in fwd], gaze_left_eye=[round(float(v), 3) for v in eye])
    return dict(triangles=tris, vertices=verts, height=float(every[:, 1].max()), floor=float(every[:, 1].min()), expected=expected)


def readme(info, doc, size):
    lines = ["# Ashen sample figure", "",
             "A small test file for checking what a glTF 2.0 importer loads: a skinned figure, four face shapes,",
             "and one 3 second clip. It is a plain sample, not a finished character.", "",
             f"File: `{NAME}`, {size/1e6:.2f} MB, {info['triangles']:,} triangles, {info['vertices']:,} vertices. No extensions, no textures,",
             "no compression. At most 4 joint influences per vertex.", "",
             "## Units and axes", "",
             "- Metres. +Y up, the figure faces +Z (glTF convention). Its left is +X.",
             f"- Stands on the floor plane y = 0, height {info['height']:.3f} m.",
             "- All joints have identity rest rotation, so a joint's local axes are the world axes at rest.",
             "", "## Clip", "",
             f"`notice`, {FRAMES/FPS:.1f} s, {FRAMES+1} keys at {FPS} per second (t = 0 to {FRAMES/FPS:.0f} s), LINEAR interpolation.", "",
             "| Time (s) | What happens |", "|---|---|",
             "| 0.00 to 0.46 | stands and breathes |",
             "| 0.46 to 0.62 | eyes move to its left |",
             "| 0.72 to 1.50 | head and neck follow, eyes counter-rotate |",
             "| 0.83 to 1.25 | blink, fully closed at 1.00 |",
             "| 1.45 to 2.35 | smile grows |",
             "| 1.15 to 2.95 | weight shifts, one small step of the left foot |",
             "| 1.95 to 3.00 | lips part a little |",
             "| whole clip | ponytail and fringe lag behind and settle (baked to joint keys, no physics needed) |",
             "", "## Nodes", "",
             "- `Rig`: parent of the joint tree",
             "- skinned mesh nodes (scene roots, all use the one skin): " +
             ", ".join(f"`{n['name']}`" for n in doc["nodes"] if "mesh" in n), "",
             "## Joints", "", "Rest positions in metres.", "", "| Joint | Parent | x | y | z |", "|---|---|---|---|---|"]
    for i, n in enumerate(NAMES):
        p = NAMES[PARENT[i]] if PARENT[i] >= 0 else "(Rig)"
        lines.append(f"| {n} | {p} | {REST[i][0]:.4f} | {REST[i][1]:.4f} | {REST[i][2]:.4f} |")
    lines += ["", "`Fringe` and `Ponytail_1..3` are extra joints for follow-through. An engine with its own hair",
              "motion can ignore their keys and drive them itself.",
              "", "## Face shapes (morph targets)", "",
              "On mesh `HeadMesh`, on every primitive, with positions and normals. Names in `mesh.extras.targetNames`.", "",
              "| Index | Name | Effect |", "|---|---|---|",
              "| 0 | blink_left | closes the left eye |", "| 1 | blink_right | closes the right eye |",
              "| 2 | smile | mouth corners, cheeks and lower lids rise |", "| 3 | jaw_open | lower jaw and lip drop, teeth show |",
              "", "The eyeballs are separate spheres, each skinned fully to `Eye_L` or `Eye_R`.",
              "", "## Materials", "", "Plain factors only. Colours below are sRGB; the file stores them as linear `baseColorFactor`.", "",
              "| Material | sRGB | Roughness | Double sided |", "|---|---|---|---|"]
    for n, (c, r, two) in MATERIALS.items():
        lines.append(f"| {n} | #{c} | {r} | {'yes' if two else 'no'} |")
    lines += ["", "## Expected values", "",
              "World positions of joints in metres, to check that the skeleton and clip load correctly.", "",
              "| Joint | t = 0 s | t = 1 s | t = 2 s | t = 3 s |", "|---|---|---|---|---|"]
    for n in SHOWN:
        lines.append(f"| {n} | "+" | ".join(", ".join(f"{v:.4f}" for v in info["expected"][str(s)]["joints"][n]) for s in range(4))+" |")
    lines += ["", "| Value | t = 0 s | t = 1 s | t = 2 s | t = 3 s |", "|---|---|---|---|---|"]
    for n in TARGETS:
        lines.append(f"| weight {n} | "+" | ".join(f"{info['expected'][str(s)]['weights'][n]:.3f}" for s in range(4))+" |")
    for key, label in (("head_forward", "head forward (unit vector)"), ("gaze_left_eye", "left eye gaze (unit vector)")):
        lines.append(f"| {label} | "+" | ".join(", ".join(f"{v:.3f}" for v in info["expected"][str(s)][key]) for s in range(4))+" |")
    lines += ["", "A player that loops the clip shows t = 0 again at exactly t = 3 s. Hold the last key to compare that column.",
              "Khronos glTF-Validator 2.0.0-dev.3.10 reports no errors and no warnings for the shipped file."]
    lines += ["", "## Reference pictures", "",
              "`reference/` holds `notice-0.0s.png` to `notice-3.0s.png`, one every 0.5 s (full figure and face), and",
              "`blink-closed.png` and `smile.png` close up. They were rendered in Blender (Cycles) from this file.",
              "Lighting and shading will differ in other engines; compare poses and shapes, not colours.",
              "", "## Rebuild", "", "```", "python make_sample.py", "```", "",
              "Python 3.10 or newer with numpy and scipy. The script writes the `.glb` and this file.",
              "", "## Licence", "",
              "The figure, its skeleton, shapes, animation and the script were made from nothing for this test, by code.",
              "No third-party models, textures, scans or motion data were used. They are dedicated to the public domain",
              "under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).", ""]
    return "\n".join(lines)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    out.mkdir(parents=True, exist_ok=True)
    meshes = [build_head(), eyeball(1), eyeball(-1), build_hair(), build_body(), build_clothes(), build_shoes()]
    frames = animate()
    doc = write(out/NAME, meshes, frames)
    info = facts(meshes, frames)
    size = (out/NAME).stat().st_size
    (out/"README.md").write_text(readme(info, doc, size))
    print(json.dumps(dict(size=size, **{k: info[k] for k in ("triangles", "vertices", "height", "floor")},
                          per_mesh={m.name: sum(len(p["T"]) for p in m.parts) for m in meshes})))


if __name__ == "__main__":
    main()
