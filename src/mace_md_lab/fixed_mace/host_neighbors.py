"""A per-evaluator cache of periodic image pairs and their Cartesian shifts."""
import ctypes as ct

import numpy as np

from . import _neighbors


lib = ct.CDLL(_neighbors.__file__)
pointer = ct.c_void_p
real = ct.c_double
integer = ct.c_int
for name, arguments, result in (
    ("pool_new", [], pointer),
    ("pool_delete", [pointer], None),
    ("pool_prepare", [pointer, integer, pointer, pointer, pointer, real, real], ct.c_long),
    ("pool_emit", [pointer, pointer, real, pointer, pointer, pointer, ct.c_long], ct.c_long),
    ("covered", [ct.c_size_t, pointer, pointer, real, real, real], integer),
):
    function = getattr(lib, name)
    function.argtypes = arguments
    function.restype = result


class CandidatePool:
    def __init__(self, fallback):
        self.fallback = fallback
        self.state = None
        self.cell = self.radius = None

    def close(self):
        if self.state is not None:
            lib.pool_delete(self.state)
            self.state = None

    def __call__(self, positions, cutoff, pbc, cell):
        x = np.ascontiguousarray(positions, dtype=np.float64)
        if self.state is None or cutoff != self.radius or not np.array_equal(self.cell, cell):
            self.close()
            self.cell = np.array(cell, dtype=np.float64, order="C", copy=True)
            self.inv = np.ascontiguousarray(np.linalg.inv(self.cell))
            self.radius = cutoff
            self.state = lib.pool_new()
        pairs = lib.pool_prepare(self.state, len(x), x.ctypes.data, self.cell.ctypes.data,
                                 self.inv.ctypes.data, cutoff, 0.25 * cutoff)
        if pairs < 0:
            self.close()
            return self.fallback(positions=x, cutoff=cutoff, pbc=pbc, cell=cell)
        capacity = 2 * pairs
        indices = np.empty((2, capacity), dtype=np.int64)
        shifts = np.empty((capacity, 3), dtype=np.float64)
        units = np.empty((capacity, 3), dtype=np.int64)
        edges = lib.pool_emit(self.state, x.ctypes.data, cutoff, indices.ctypes.data,
                              shifts.ctypes.data, units.ctypes.data, capacity)
        return indices[:, :edges], shifts[:edges], units[:edges], cell


def covered(positions, reference, cutoff, skin, halfheight):
    return bool(lib.covered(len(positions), positions.ctypes.data, reference.ctypes.data,
                            cutoff, skin, halfheight))
