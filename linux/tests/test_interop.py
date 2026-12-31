"""Handing bytes OpenGL holds to Vulkan: through shared memory of the card, or through this side."""
import ctypes as ct
import unittest

import numpy as np


class Layouts(unittest.TestCase):
    """The structures of vulkan_core.h must have the sizes of the C compiler."""

    def test_the_structures_are_as_in_vulkan(self):
        from ashen_core.paths import interop
        self.assertEqual(ct.sizeof(interop.MemoryRequirements), 24)
        self.assertEqual(ct.sizeof(interop.BufferBarrier), 56)
        self.assertEqual(ct.sizeof(interop.DeviceId), 64)


class Handing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ashen_core.paths import availability, device
        usable, why = availability()
        if not usable:
            raise unittest.SkipTest(f"Light along paths cannot run here: {why}")
        from gl import create_standalone_context
        cls.spy, cls.device = device()
        cls.ctx = create_standalone_context(require=430)
        cls.addClassCleanup(cls.ctx.release)

    def give(self, transport, data):
        """What Vulkan reads after `data` has been put into a buffer of OpenGL and handed over."""
        spy = self.spy
        source = self.ctx.buffer(data.tobytes())
        self.addCleanup(source.release)
        transport.fill(source, data.nbytes)
        out = self.device.create_buffer(size=data.nbytes, usage=spy.BufferUsage.copy_destination | spy.BufferUsage.copy_source)
        encoder = self.device.create_command_encoder()
        transport.acquire(encoder)
        encoder.copy_buffer(out, 0, transport.buffer, 0, data.nbytes)
        transport.release(encoder)
        transport.submit(encoder.finish())
        self.device.wait_for_idle()
        return out.to_numpy().view("u1")[:data.nbytes].copy()

    def rounds(self, transport):
        rng = np.random.default_rng(11)
        # growing, shrinking a lot and growing again
        for size in (4096, 4096, 3 << 20, 512, 5 << 20):
            data = rng.integers(0, 256, size, "u1")
            np.testing.assert_array_equal(self.give(transport, data), data)

    def test_through_this_side(self):
        from ashen_core.paths import interop
        transport = interop.Copied(self.spy, self.device)
        self.addCleanup(transport.close)
        self.rounds(transport)

    def test_through_memory_of_the_card(self):
        from ashen_core.paths import interop
        try:
            transport = interop.Shared(self.spy, self.device, self.ctx)
        except interop.Unshared as exc:
            self.skipTest(f"The card does not share memory here: {exc}")
        self.addCleanup(transport.close)
        self.rounds(transport)
        self.assertGreater(transport.value, 0)


if __name__ == "__main__":
    unittest.main()
