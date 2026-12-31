"""Light along paths inside the renderer.

OpenGL draws what every surface is (the "surface ... paths" programs, ASHEN_TRACED in core.glsl) and the sky,
Vulkan follows the light from those surfaces, and the finished linear picture goes back into the usual finish.
The geometry is the same rows that OpenGL draws, gathered before they leave the processor. Parts whose rows the card
makes (cardhair.py) are followed only with ASHEN_PATHS_CARD=1: their rows are handed to Vulkan (interop.py) and
rows.slang derives from them what this side derives from its own rows. G-buffer and sky still go through the processor.
"""
import math
import os

import moderngl as gl
import numpy as np

from . import interop
from .tracer import CASTS, SEEN, SKIN, Tracer, THING, SKIN_KIND, EYE, CLOTH, MOUTH

# Attachments of the G-buffer of one subframe and what each holds, as paths.slang reads them.
LAYERS = (("own", "f2"), ("where", "f4"), ("colour", "f2"), ("ways", "f4"), ("round", "f4"), ("shares", "f2"))
PANORAMA = (1024, 512)
# The card packs the layers of the G-buffer as floats into one buffer, one after another. Reading them into a buffer
# through OpenGL instead took 0.1 s for each subframe at 1080p. Unit and binding are ones nothing else uses.
PACK_UNIT, PACK_BINDING = 30, 12
KINDS_UNIT = 31         # where each dot of the G-buffer is, and in w what kind of surface
PACK = """#version 430
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = %d) uniform sampler2D layer_;
layout(std430, binding = %d) writeonly buffer Packed { vec4 dots[]; };
uniform uint first;
layout(binding = %d) uniform sampler2D kinds_;
uniform int figures; // 1: only skin, eyes, cloth and mouths are handed on, all else is left black
void main() {
    ivec2 at = ivec2(gl_GlobalInvocationID.xy), size = textureSize(layer_, 0);
    if (at.x >= size.x || at.y >= size.y) return;
    vec4 dot_ = texelFetch(layer_, at, 0);
    if (figures == 1 && texelFetch(kinds_, at, 0).w < 1.5) dot_ = vec4(0.0);
    dots[first + uint(at.y * size.x + at.x)] = dot_;
}
""" % (PACK_UNIT, PACK_BINDING, KINDS_UNIT)
# Skin lets some of the light through from the far side, as ears do against the sun.
THROUGH = 0.35


def geometry_reason(renderer, geometry, card=False):
    """Why the paths cannot light this geometry, or None. With `card`, rows made on the card are followed too."""
    if not len(geometry.starts):
        return "there is no surface to follow light from"
    if not renderer._stays:
        return "a MOVE hook moves points on the card"
    if geometry.card and not card:
        return ("hair and faces made on the card (ASHEN_CARD_HAIR, ASHEN_CARD_FACES) are followed only with "
                "ASHEN_PATHS_CARD=1")
    if geometry.glass.any():
        return "glass is not followed yet"
    if geometry.light.any() or geometry.smoky.any():
        return "smoke and pictures of light are not followed yet"
    if geometry.nature or geometry.grow is not None or geometry.city is not None or geometry.batches:
        return "towns, growing leaves, water and snow are not followed yet"
    if (geometry.untraced & geometry.casts).any():
        return "crowds and swarms that rays pass by are not followed yet"
    if not ((geometry.sizes >= 3) & ~geometry.untraced).any():
        return "no surface of this shot is met by rays"
    return None


def scene_reason(scene):
    if getattr(scene, "daylight", 0):
        return "the natural sky of a place and time is not followed yet"
    if getattr(scene, "air", 0) > 0:
        return "beams in dusty air are not followed yet"
    return None


def _linear(rgb):
    return np.power(np.clip(rgb, 0, None), 2.2)


def _plain(vertices):
    """Normals, colours and others of rows, as far as their finish says them. rows.slang does the same."""
    rows = len(vertices)
    finish = vertices[:, 9:12]
    x, z = finish[:, 0].copy(), finish[:, 2].copy()
    normals = vertices[:, 3:6].astype("f4").copy()
    colours = np.zeros((rows, 4), "f4")
    colours[:, :3] = vertices[:, 6:9]
    others = np.zeros((rows, 4), "f4")
    others[:, 1] = np.clip(vertices[:, 13], 0, None)

    # Plain surfaces say their roughness and metal. A figure (z below zero) is rough as its part says.
    figure = z < 0
    flesh = figure & (z > -2.5)
    colours[:, 3] = np.where(figure, np.where(flesh, .48, np.where(z > -3.5, .6, np.where(z > -4.5, .08, .85))), np.clip(x, 0, 1))
    others[:, 0] = np.where(figure, 0, np.clip(finish[:, 1], 0, 1))
    others[:, 2] = np.where(flesh, .027, .04)
    return normals, colours, others


def _joined(ranges):
    """Ranges of rows (first, after last) in order, with those that touch made one."""
    out = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1]:
            out[-1] = out[-1][0], max(out[-1][1], b)
        else:
            out.append((a, b))
    return out


def _share(name, usual, most=1):
    share = float(os.environ.get(name) or usual)
    if not 0 <= share <= most:
        raise ValueError(f"{name} is a share from 0 to {most}")
    return share


class _Laid:
    """What _lay_out made of a pose, and what tells whether the next one is laid out the same."""

    def __init__(self, shape, parts, triangles, groups, slices):
        self.shape, self.parts, self.triangles, self.groups = shape, parts, triangles, groups
        self.slices = slices            # (first corner in the index, first in the triangles, count) of each part

    def holds(self, index):
        """Whether the index still has the corners the triangles were made of. It is written over in place."""
        if index is None or self.triangles is None:
            return True
        corners = self.triangles.reshape(-1)
        return all(np.array_equal(index[start:start + n], corners[at:at + n]) for start, at, n in self.slices)


class Along:
    """The part of one Renderer that follows light along paths."""

    def __init__(self, renderer, paths):
        self.renderer = renderer
        self.paths = paths
        self.tracer = Tracer()
        self.scene = None           # gathered rows of a pose, until they are on the card
        self.follows_card = os.environ.get("ASHEN_PATHS_CARD") == "1"
        self.seen = float(os.environ.get("ASHEN_PATHS_SEEN") or 0)     # from how many times white on, see LINUX.md
        if not self.seen >= 0:
            raise ValueError("ASHEN_PATHS_SEEN is a positive number")
        self.skin_mirror = _share("ASHEN_PATHS_SKIN_MIRROR", 1)
        self.lip_mirror = _share("ASHEN_PATHS_LIP_MIRROR", self.skin_mirror)
        self.oil_mirror = _share("ASHEN_PATHS_OIL_MIRROR", self.skin_mirror)
        self.skin_edge = _share("ASHEN_PATHS_SKIN_EDGE", 0)
        self.down = _share("ASHEN_PATHS_SKIN_FUZZ", 1, 8)
        self.floor = _share("ASHEN_PATHS_FLOOR_MIRROR", 0, .2)
        # Paths light the figures alone. All else is drawn as without paths, and the two are added up before the finish.
        self.figures = os.environ.get("ASHEN_PATHS_FIGURES") == "1"
        self.transport = None       # hands rows made on the card to Vulkan, once one has to be
        self.hand = None            # hands the G-buffer of each subframe to Vulkan
        self.pixels = self.packer = None    # the buffer of OpenGL the G-buffer is packed in for that, and what packs it
        self.laid = None            # what of the last gathered pose stays while its parts do, see _lay_out
        self.painted = {}           # mean colours of the pictures of the last gathered pose
        self.drawn = None           # the buffer of OpenGL those rows are in, until they are handed over
        self.layout = None          # what each part of the last gathered pose is, to read its rows again
        self.from_card = 0          # rows of the last gathered pose that are read on the card
        self.eye = np.zeros(3)
        self.origin = np.zeros(3)
        self.target = None
        self.sky_key = None
        self.done = 0

    @property
    def total(self):
        # Every subframe gets at least one path, as on the Mac.
        return max(self.paths, self.renderer._subframes)

    def close(self):
        """With the OpenGL context current."""
        self.tracer.close()
        for transport in (self.transport, self.hand):
            if transport is not None:
                transport.close()
        self.transport = self.hand = self.laid = None
        self.painted = {}

    def reason(self, geometry, scene=None):
        """Why paths cannot light this pose, or None."""
        return (geometry_reason(self.renderer, geometry, self.follows_card)
                or (scene_reason(scene) if scene is not None else None))

    # --- the scene

    def gather(self, geometry, buffer=None):
        """Read the rows of a pose before they leave the processor. `buffer` of OpenGL holds them as drawn, with
        those the card makes."""
        # Places are kept near the eye, as OpenGL draws them.
        origin = np.rint(np.asarray(self.eye, float) / 16) * 16
        vertices = geometry.vertices
        rows = len(vertices)
        self.from_card, self.drawn, self.layout = 0, None, None
        if not rows:
            self.scene = None
            return
        # Rows the card made are only on the card. This side holds the first row of each such part, for its look.
        made = sorted((job["start"], job["start"] + job["rows"]) for job in geometry.card[0]) if geometry.card else []
        if made:
            normals, colours, others = np.zeros((rows, 3), "f4"), np.zeros((rows, 4), "f4"), np.zeros((rows, 4), "f4")
        else:
            normals, colours, others = _plain(vertices)
        kinds = np.full(rows, THING, "f4")
        finish = vertices[:, 9:12]

        laid = self._lay_out(geometry, made, rows)
        ranges, card, here, painted = [], [], [], {}
        for k, first, last, life, on_card, own in laid.parts:
            paint = geometry.paints[geometry.paint[k]] if geometry.paint is not None and geometry.paint[k] >= 0 else None
            factors = []
            if paint is not None:
                picture = paint.pictures[0]
                if picture is not None and not isinstance(picture, tuple):
                    factors.append(self._mean_colour(paint, picture, painted))
                factors.append(np.asarray(paint.numbers[:3], "f4"))
            ranges.append((first, last - first, life, np.prod(factors, axis=0) if factors else np.ones(3, "f4")))
            if on_card:
                card.append(ranges[-1])
                continue
            if made:
                here.append((first, last))
                normals[first:last], colours[first:last], others[first:last] = _plain(vertices[first:last])
            if life == 1:
                x, z = finish[own, 0], finish[own, 2]
                mouth = (x < 0) & ((np.abs(z + 9.43) < .065) | (np.abs(z + 2.43) < .065))
                kinds[own] = np.where(mouth, MOUTH, SKIN_KIND)
                colours[own, 3] = np.where(mouth, .2, .48)
                others[own, 0] = 0
                others[own, 2] = np.where(mouth, .05, .027)
            elif life == 2:
                kinds[own] = EYE
                colours[own, 3], others[own, 0], others[own, 2] = .08, 0, .027
            elif life == 3:
                # The normal of a strand runs along it. Bounced light meets its flat ribbon.
                normals[own] = 0
                colours[own, 3], others[own, 0], others[own, 2] = .6, 0, .04
            elif life == 4:
                kinds[own] = CLOTH
                colours[own, 3], others[own, 0], others[own, 2] = .85, 0, .03
            for factor in factors:
                colours[own, :3] *= factor
        self.painted = painted
        triangles, groups = laid.triangles, laid.groups
        self.origin = np.asarray(origin, float)
        if triangles is None:
            self.scene = None
            return
        self.layout = rows, vertices.shape[1], ranges, triangles, groups
        down = origin.astype("f4")              # whole multiples of 16, exact in float32
        if not made:
            self.scene = vertices[:, :3].astype("f4") - down, normals, colours, others, kinds, triangles, groups
            return
        sent = []
        for a, b in _joined(here):
            points, facing = np.zeros((b - a, 4), "f4"), np.empty((b - a, 4), "f4")
            points[:, :3] = vertices[a:b, :3].astype("f4") - down
            facing[:, :3], facing[:, 3] = normals[a:b], kinds[a:b]
            sent.append((a, points, facing, colours[a:b], others[a:b]))
        self.scene = card, sent
        self.from_card, self.drawn = sum(n for _, n, _, _ in card), buffer

    def _lay_out(self, geometry, made, rows):
        """What of a pose stays while its parts and their corners do: the triangles of the rays in groups of one mask,
        and for every part met (its number, first row, the row after its last, kind of life, whether the card made it,
        and its own rows where this side fills them). Poses of a shutter and frames of a shot mostly share all of it."""
        index, starts, sizes = geometry.index, geometry.starts, geometry.sizes
        kind_of = np.zeros(len(starts), int)
        for key, mask in geometry.life.items():
            kind_of[mask] = int(key.split()[0])
        casts = geometry.solid
        shape = (rows, index is None, tuple(made), *(np.asarray(a).tobytes() for a in
                                                     (starts, sizes, geometry.untraced, casts, kind_of)))
        laid = self.laid
        if laid is not None and laid.shape == shape and laid.holds(index):
            return laid
        self.laid = None                # the old triangles go before the new are made
        first_of_card = np.array([a for a, _ in made])
        found, met, whole = {}, [], True
        for k, (start, size) in enumerate(zip(starts, sizes)):
            # What rays pass by (traced=False, such as the bulb of a lamp) is seen, but no path meets it.
            if size < 3 or geometry.untraced[k]:
                continue
            corners = index[start:start + size] if index is not None else np.arange(start, start + size)
            corners = np.asarray(corners, "u4")
            life = int(kind_of[k])
            mask = SEEN | (CASTS if casts[k] else 0) | (SKIN if life == 1 else 0)
            chunks = found.setdefault(mask, [])
            chunks.append((int(start), corners[:len(corners) // 3 * 3]))
            whole &= len(corners) % 3 == 0
            first, last = int(corners.min()), int(corners.max()) + 1
            j = int(np.searchsorted(first_of_card, first, "right")) - 1
            on_card = j >= 0 and first < made[j][1]
            met.append((k, first, last, life, on_card, None if on_card else np.unique(corners)))
        triangles, groups, slices, at = None, [], [], 0
        if found:
            ordered = sorted(found.items())
            triangles = np.concatenate([chunk for _, chunks in ordered for _, chunk in chunks]).reshape(-1, 3)
            for mask, chunks in ordered:
                begun = at
                for start, chunk in chunks:
                    slices.append((start, at, len(chunk)))
                    at += len(chunk)
                groups.append((begun // 3, (at - begun) // 3, mask))
        self.laid = _Laid(shape if whole else None, met, triangles, groups, slices)
        return self.laid

    def _mean_colour(self, paint, picture, painted):
        """The mean linear colour of a picture of a paint. It is taken once while the picture stays, told as the
        renderer tells its textures apart: a picture that can be written to belongs to its paint."""
        key = id(picture), id(paint) if picture.flags.writeable else None
        held = painted.get(key) or self.painted.get(key)
        if held is None:
            held = picture, paint, _linear(picture[..., :3].reshape(-1, 3)[::7] / 255).mean(0).astype("f4")
        painted[key] = held
        return held[2]

    def rows_changed(self, geometry, buffer):
        """The rows of the drawn buffer were written again on the card, such as when a span fills in a time. The
        parts are those of the last gathered pose, and all their rows are read on the card from now on."""
        if self.layout is None:
            return
        rows, wide, ranges, triangles, groups = self.layout
        self.scene = ranges, []
        self.from_card, self.drawn = sum(n for _, n, _, _ in ranges), buffer

    def upload(self):
        """Put the gathered pose on the card. With the OpenGL context current and the drawn buffer still as gathered."""
        if self.scene is None:
            return
        if self.drawn is None:
            self.tracer.scene(*self.scene)
        else:
            rows, wide, _, triangles, groups = self.layout
            self.transport = self._hand_over(self.transport, "paths_rows", self.drawn, rows * wide * 4)
            card, here = self.scene
            self.tracer.scene_rows(self.transport, rows, wide, self.origin, card, here, triangles, groups, fixed=True)
        self.scene = self.drawn = None      # the card has it, and the rows are large

    def _hand_over(self, transport, what, source, size):
        """Put `size` bytes of the OpenGL buffer `source` where Vulkan reads them, through `transport` (None before the
        first time), and give the transport that did it. The device of the renderer says how `what` gets over."""
        spy, device = self.tracer.spy, self.tracer.device
        if transport is None:
            transport, why = interop.transport(spy, device, self.renderer.ctx)
            self.renderer._device[what] = "shared memory" if why is None else f"copied: {why}"
        try:
            transport.fill(source, size)
        except interop.Unshared as exc:
            transport.close()
            transport = interop.Copied(spy, device)
            self.renderer._device[what] = f"copied: {exc}"
            transport.fill(source, size)
        return transport

    # --- one subframe

    def _targets(self):
        r = self.renderer
        if self.target is None:
            ctx, size = r.ctx, r._size
            textures = []
            for _, dtype in LAYERS:
                t = r._keep(ctx.texture(size, 4, dtype=dtype))
                t.filter = gl.NEAREST, gl.NEAREST
                t.repeat_x = t.repeat_y = False
                textures.append(t)
            self.depth = r._keep(ctx.depth_texture(size))
            self.textures = textures
            self.target = r._keep(ctx.framebuffer(textures, self.depth))
            self.sky_only = r._keep(ctx.framebuffer([textures[0]], self.depth))
            self.image = r._keep(ctx.texture(size, 4, dtype="f4"))
            self.image.filter = gl.NEAREST, gl.NEAREST
            self.panorama = r._keep(ctx.texture(PANORAMA, 4, dtype="f4"))
            self.panorama_target = r._keep(ctx.framebuffer([self.panorama]))
            name = "sky paths"
            vertex = "sky.vert" if r._sky_last else "screen.vert"
            r.vaos[name] = r._keep(ctx.vertex_array(r._program(name, vertex, "sky.frag"), []))
        return self.target

    def _sky(self, main, panels):
        """The sky around the eye without the sun's disc, and the same with the studio panels."""
        from ..renderer import _set
        r = self.renderer
        key = main[13:17].tobytes(), main[18, :2].tobytes(), panels.tobytes()
        if key == self.sky_key:
            return
        program = r.programs["sky paths"]
        r.view_buffer.write(main.tobytes())                 # the sky reads its colours from the view
        pictures = []
        for count in ([0, len(panels) // 3] if len(panels) else [0]):
            self.panorama_target.use()
            r.ctx.disable(gl.DEPTH_TEST)
            _set(program, "targetSize", PANORAMA)
            _set(program, "panorama", 1)
            _set(program, "panelCount", count)
            if count:
                _set(program, "panels", [tuple(p) for p in np.vstack((panels, np.zeros((48 - len(panels), 4))))])
            r.vaos["sky paths"].render(vertices=3)
            _set(program, "panorama", 0)
            pictures.append(np.frombuffer(self.panorama.read(), "f4").reshape(PANORAMA[1], PANORAMA[0], 4).copy())
        self.tracer.sky(pictures[0], pictures[1] if len(pictures) > 1 else None)
        self.sky_key = key

    def _gbuffer(self, geometry, main):
        from ..renderer import AT, _set
        r = self.renderer
        ctx = r.ctx
        target = self._targets()
        sky = r.vaos["sky paths"]
        r.view_buffer.write(main.tobytes())
        for name, program in r.programs.items():
            if name.endswith(" paths"):
                _set(program, "targetSize", r._size)
                _set(program, "seen", 0)
                _set(program, "shining", 0)
                _set(program, "tracedDown", self.down)
                _set(program, "tracedFloor", self.floor)
        target.use()
        target.clear(0, 0, 0, 0, depth=1)
        if not r._sky_last:
            self.sky_only.use()
            ctx.disable(gl.DEPTH_TEST)
            sky.render(vertices=3)
        target.use()
        ctx.enable(gl.DEPTH_TEST)
        ctx.depth_func = "<"
        r.dummy.use(2)
        r._render("surface paths", geometry, np.ones(len(geometry.starts), bool))
        if r._sky_last:
            self.sky_only.use()
            ctx.depth_func = "=="
            sky.render(vertices=3)
            ctx.depth_func = "<"
        ctx.disable(gl.DEPTH_TEST)
        # The G-buffer goes to Vulkan without passing through this side: the card packs its layers as floats into one
        # buffer, one after another, and that is handed over like the rows.
        layer = r.width * r.height
        if self.pixels is None:
            self.packer = r._keep(ctx.compute_shader(PACK))
            self.pixels = r._keep(ctx.buffer(reserve=len(LAYERS) * layer * 16))
        self.pixels.bind_to_storage_buffer(PACK_BINDING)
        self.textures[1].use(KINDS_UNIT)
        self.packer["figures"].value = int(self.figures)
        for k, texture in enumerate(self.textures):
            texture.use(PACK_UNIT)
            self.packer["first"].value = k * layer
            self.packer.run(-(-r.width // 8), -(-r.height // 8))
        ctx.memory_barrier()
        self.hand = self._hand_over(self.hand, "paths_gbuffer", self.pixels, len(LAYERS) * layer * 16)
        self.tracer.take(self.hand, main[AT.origin, :3].astype(float) - self.origin)

    def draw(self, scene, geometry, main, panels, i, total):
        """Follow the light for one subframe. After the last one, return the linear picture, else None."""
        from ..renderer import AT, _path_range
        r = self.renderer
        self.upload()
        width, height = r._size
        self.tracer.target(width, height)
        self._targets()
        self._sky(main, panels)
        self._gbuffer(geometry, main)
        paths = self.total
        count, first = _path_range(paths, total, i)
        eye = main[AT.eye, :3].astype(float) + main[AT.origin, :3] - self.origin
        matrix = main[:4].T.astype(float)
        sun = main[13, :3].astype(float)
        beam = main[13, 3] * main[14, :3].astype(float)
        area = main[21].astype(float)
        lamps = np.asarray(getattr(scene, "lamps", ()), float).reshape(-1, 4, 4).copy()
        if len(lamps):
            lamps = lamps[lamps[:, 2, :3].any(axis=1)]
            lamps[:, :2, :3] -= self.origin
        if area[3] > 0:
            # A round lamp takes the place of the sun.
            at = np.array(area[:3], float)
            made = np.zeros((1, 4, 4))
            made[0, 0] = *(at - self.origin), area[3]
            made[0, 1] = *(at - self.origin), 0
            made[0, 2, :3] = beam
            made[0, 3] = 0, 0, 0, -1
            lamps = np.concatenate((lamps, made))
            beam = np.zeros(3)
        self.tracer.lamps(lamps.reshape(-1, 16))
        radius = math.radians(max(getattr(scene, "softness", .27), .01))
        exposure = float(main[18, 3])
        self.last_eye, self.last_fine = eye, 2 / (np.linalg.norm(matrix[1, :3]) * height)
        self.tracer.walk(first, count, paths, eye=eye, fine=self.last_fine, shownAt=exposure / self.seen if self.seen else 0.0, skinMirror=self.skin_mirror, lipMirror=self.lip_mirror, oilMirror=self.oil_mirror, skinEdge=self.skin_edge, glows=float(self.figures),
                         sun=sun, sunCap=1 - math.cos(radius), beam=beam, most=1.2 * math.sqrt(paths) / exposure,
                         fog=float(main[15, 3]), fogColor=_linear(main[15, :3].astype(float)), through=THROUGH)
        if i + 1 < total:
            return None
        picture = self.tracer.settle(paths, fog=float(main[15, 3]), fogColor=_linear(main[15, :3].astype(float)), part=self.figures)
        self.image.write(picture.astype("f4").tobytes())
        return self.image
