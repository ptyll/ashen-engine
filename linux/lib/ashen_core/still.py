"""The parts of a pose that stay as they were stay on the card.

Every subframe brings a whole new pose, and most of a place does not move in it. The rows of a plain part follow from the
bytes of its mesh, where it stands and a few numbers more, so a print of all that tells whether the rows on the card are
the ones this pose would make. Then they are neither made nor sent again. Only the pose loaded last is kept, in the
buffers it is drawn from, so a scene takes about as much card memory as without this. The draws are the same ones."""
from hashlib import sha1
import os

import numpy as np

from studio.flatten import _rows
from studio.threads import together

MIB = 2048                                          # the most a pose may take on the card and still be kept
PLAIN = frozenset(("positions", "normals", "corners", "wrap", "map_uv", "paint"))     # all that a plain mesh has
ARRAYS = ("positions", "normals", "corners", "wrap", "map_uv")


def ceiling():
    """Bytes, from ASHEN_STILL_MIB. 0 makes every pose anew."""
    try:
        return max(0, int(os.environ.get("ASHEN_STILL_MIB", MIB))) << 20
    except ValueError:
        raise ValueError("ASHEN_STILL_MIB is a number of MiB, or 0") from None


def _print(array):
    """What an array holds, whoever made it and whenever."""
    flat = np.ascontiguousarray(array).reshape(-1)
    return array.dtype.str if array.dtype.names is None else str(array.dtype.descr), array.shape, sha1(flat.view(np.uint8)).digest()


def _plain(item):
    """Whether the rows of an item follow from nothing but what is read here. Anything more that a mesh or its place
    brings, such as a sculpture, a surface of its own, smoke or a place far off, is made with every pose."""
    from studio.model import Solid
    from . import Mesh
    mesh = item.mesh
    if type(mesh) not in (Mesh, Solid) or not vars(mesh).keys() <= PLAIN:
        return False
    records = getattr(item, "records", None)
    shifts = np.asarray(item.position) if records is None else records[:, 3:12:4]
    return not shifts.size or np.abs(shifts).max() < 128       # farther off, rows are corrected, which reads them


def _runs(spans):
    """Join spans that follow one another, each (row, rows) or (row, rows, row it comes from)."""
    out = []
    for span in spans:
        if out:
            last = out[-1]
            if last[0]+last[1] == span[0] and (len(span) == 2 or last[2]+last[1] == span[2]):
                out[-1] = (last[0], last[1]+span[1], *last[2:])
                continue
        out.append(span)
    return out


class Still:
    """The buffers of the pose loaded last and what tells the rows in them."""

    def __init__(self, ctx):
        self.ctx, self.limit = ctx, ceiling()
        self.buffers, self.table = {}, {}           # table: what tells a part -> row, rows, first rows, low, high

    def drop(self):
        self.table = {}
        while self.buffers:
            self.buffers.popitem()[1].release()


class Pose:
    """One pose on its way to the card. flatten asks it about each item, and then it writes the buffers."""

    def __init__(self, still, items, width, flags, paints, palette, multiple):
        self.still, self.items = still, items
        self.width, self.flags, self.paints, self.palette = width, flags, paints, palette
        self.extra = (11 if multiple else 3) if any(paints) else 0      # numbers a row has beside it
        self.on = None                              # whether the rows are kept, once their number is known
        self.keys = []
        self.fresh, self.kept, self.parts, self.spans = [], {}, [], []
        self.table, self.new = {}, {}

    def _tell(self):
        """What tells the rows of each item, or None where nothing short of making them does."""
        items, width, flags, palette = self.items, self.width, self.flags, self.palette
        plain = [_plain(item) for item in items]
        arrays = {}
        for item, may in zip(items, plain):
            if may:
                arrays.update((id(a), a) for name in ARRAYS if (a := getattr(item.mesh, name, None)) is not None)
        prints = dict(zip(arrays, together(_print, arrays.values())))
        keys = []
        optics, data = True, flags[0]
        for item, may, paint in zip(items, plain, self.paints):
            if not may:
                keys.append(None)
                continue
            mesh, records = item.mesh, getattr(item, "records", None)
            if records is None:
                place = tuple((a.dtype.str, a.tobytes()) for a in map(np.asarray, (item.transform, item.position)))
            else:
                place = _print(records)
            keys.append((width, flags, self.extra, getattr(item.material, "matter", 0), place,
                         _rows(item, width, optics, data).tobytes(), paint is not None,
                         getattr(item, "finish_mask", 0) if paint is not None else 0,
                         palette[id(paint)][0] if id(paint) in palette else None,
                         tuple(prints[id(a)] if (a := getattr(mesh, name, None)) is not None else None for name in ARRAYS)))
        return keys

    def __call__(self, vertices, start, end, first, stop):
        """Whether the rows from start to end, those of items[first:stop], are on the card already and need not be made."""
        if self.on is None:
            self.on = self._room(len(vertices), vertices.strides[0])
        if not self.on:
            return False
        rows = (end-start)//(stop-first)
        # Rows packed side by side may round otherwise than one by one, so that counts too.
        keys = [None if self.keys[i] is None else (self.keys[i], stop-first, i-first) for i in range(first, stop)]
        found = [None if key is None else self.still.table.get(key) for key in keys]
        in_place = "vertices" not in self.new       # the same buffer: rows can stay only where they are
        keep = all(old is not None and old[1] == rows and (not in_place or old[0] == start+k*rows) for k, old in enumerate(found))
        for k, (key, old) in enumerate(zip(keys, found)):
            at = start+k*rows
            self.spans.append((first+k, at, rows, key))
            if keep:
                self.kept[first+k] = old
            else:
                self.fresh.append((at, rows))
        return keep

    def _room(self, count, stride):
        """Tell the parts apart and have the buffers that this pose needs. Where the pose is over the ceiling or the card
        has no room, every row is made and sent as ever, and over the ceiling nothing is spent on telling either."""
        still, ctx = self.still, self.still.ctx
        sizes = {"vertices": count*stride, "extra": count*4*self.extra}
        if not count or sum(sizes.values()) > still.limit:
            return False
        self.keys = self._tell()
        # Where nothing stays, the old buffers are let go first and new ones made. Writing into a buffer which is still
        # being drawn from can make the processor wait for the card.
        if {key[0] for key in still.table}.isdisjoint(self.keys):
            still.drop()
        anew = "vertices" not in still.buffers or still.buffers["vertices"].size != sizes["vertices"]
        wanted = [(name, size) for name, size in sizes.items()
                  if size and (anew or name not in still.buffers or still.buffers[name].size != size)]
        if not wanted:
            return True
        # Reading the error forgets it, so what ran out of memory earlier has to be said here.
        if "MEMORY" in (earlier := ctx.error):
            raise RuntimeError(f"OpenGL could not draw this frame ({earlier}). Try a smaller size, or another device as LINUX.md says")
        try:
            for name, size in wanted:
                self.new[name] = ctx.buffer(reserve=size)
            full = ctx.error == "GL_OUT_OF_MEMORY"
        except Exception:
            full = True
        if full:
            self.close()
            still.drop()
            return False
        return True

    def restore(self, vertices, heads, counts):
        """Put back the first row of each part that was not made, for the renderer reads the look of a part from it.
        Gives the numbers of those parts."""
        at = np.cumsum([0, *counts])
        self.parts = [slice(a, b) for a, b in zip(at, at[1:])]
        skipped = []
        for i, (_, _, first, _, _) in self.kept.items():
            vertices[heads[self.parts[i]], :first.shape[1]] = first
            skipped.extend(range(at[i], at[i+1]))
        return skipped

    def note(self, first, low, high):
        """Fill in the bounds of the parts that were not made and remember all parts by what tells them."""
        for i, old in self.kept.items():
            low[self.parts[i]], high[self.parts[i]] = old[3], old[4]
        for i, row, rows, key in self.spans:
            if key is not None:
                part = self.parts[i]
                self.table[key] = row, rows, first[part].copy(), low[part].copy(), high[part].copy()

    def put(self, name, rows):
        """The buffer with these rows, of which only those made for this pose are sent."""
        still, ctx = self.still, self.still.ctx
        still.table = {}                            # nothing is known of a buffer while it is written
        old = still.buffers.get(name)
        target = self.new.get(name, old)
        stride = rows.strides[0]
        if self.kept and target is not old:
            for row, count, source in _runs([(row, count, self.kept[i][0]) for i, row, count, _ in self.spans if i in self.kept]):
                ctx.copy_buffer(target, old, count*stride, source*stride, row*stride)
        for row, count in _runs(self.fresh):
            target.write(rows[row:row+count], offset=row*stride)
        return target

    def done(self):
        """Every buffer is written. Take the new ones in place of the old and let go of what this pose does not use."""
        still = self.still
        for name in list(still.buffers):
            if name in self.new or name == "extra" and not self.extra:
                still.buffers.pop(name).release()
        still.buffers.update(self.new)
        self.new = {}
        still.table = self.table

    def close(self):
        """Give back what was made for a pose that never reached the card."""
        while self.new:
            self.new.popitem()[1].release()
