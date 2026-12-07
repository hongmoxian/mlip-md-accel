"""Export the optimized ASE MACE graph for native LAMMPS time stepping."""
import ctypes as ct
from contextlib import ExitStack

import numpy as np
import torch
import triton
from ase54_edges import select, offsets, scatter, pad
from ase import Atoms
from mace_md_lab.portable.periodic import periodic_evaluator
from mace_md_lab.runtime import evaluate_prepared


class Descriptor(ct.Structure):
    _fields_ = [('cutoff', ct.c_double), ('ns', ct.c_int64)] + [
        (key, ct.c_void_p) for key in ('exec', 'geometry', 'meta', 'result')]


def view(pointer, dtype, size):
    return np.ctypeslib.as_array((dtype * size).from_address(pointer))


class State:
    def __init__(self, stack, atoms, model):
        self.stack = stack
        self.runner = stack.enter_context(periodic_evaluator('mace', model, atoms)).__self__
        self.result = {}
        # The ASE edge derivative hook supplies the extensive virial directly.
        def store_virial(_model, _args, out):
            self.result['virial'] = out['virials']
        handle = self.runner.calculator.models[0].register_forward_hook(store_virial)
        stack.callback(handle.remove)

    def capture(self, descriptor, n, cap, mcap, width, coords, topology):
        runner = self.runner
        device = runner.device
        ns = runner._nspecies
        groups = n * ns
        size = 4 * mcap + groups + 1
        geometry = torch.tensor(view(coords, ct.c_double, 3*n+9), dtype=torch.float64, device=device)
        meta = torch.tensor(view(topology, ct.c_int32, size), dtype=torch.int32, device=device)
        rank = torch.empty(mcap, dtype=torch.int32, device=device)
        counts = torch.empty(groups, dtype=torch.int32, device=device)
        total = torch.empty(1, dtype=torch.int32, device=device)
        batch = dict(runner._static)
        batch['positions'] = geometry[:3*n].view(n, 3)
        batch['cell'] = geometry[3*n:].reshape_as(batch['cell'])
        batch['edge_index'] = torch.empty((2,cap),dtype=torch.int64,device=device)
        batch['unit_shifts'] = torch.empty((cap,3),dtype=torch.int64,device=device)
        batch['shifts'] = torch.empty((cap,3),dtype=torch.float64,device=device)
        layout = runner.layout
        layout.groups = torch.empty(cap,dtype=torch.int64,device=device)
        layout.group_offsets = torch.empty(groups+1,dtype=torch.int64,device=device)
        layout.receiver_offsets = torch.empty(n+1,dtype=torch.int64,device=device)
        layout.order = torch.arange(cap, device=device)
        pick = torch.tensor([0,4,8,1,2,5], device=device)
        def outputs():
            select[(groups,)](geometry,meta,rank,counts,n,ns,mcap,(runner.cutoff+1.e-12)**2,width,
                               num_warps=4,enable_fp_fusion=False)
            if groups <= 16384:
                offsets[(1,)](counts,layout.group_offsets,layout.receiver_offsets,total,
                              groups,ns,cap,triton.next_power_of_2(groups))
            else:
                prefix = counts.cumsum(0, dtype=torch.int64)
                total.copy_(prefix[-1:])
                layout.group_offsets[0].zero_()
                layout.group_offsets[1:-1].copy_(prefix[:-1] * (total <= cap))
                layout.group_offsets[-1].fill_(cap)
                layout.receiver_offsets.copy_(layout.group_offsets[::ns])

            scatter[(groups,)](geometry,meta,rank,layout.group_offsets,total,batch['edge_index'],
                                layout.groups,batch['shifts'],batch['unit_shifts'],n,ns,mcap,cap,width,
                                num_warps=4,enable_fp_fusion=False)
            pad[(triton.cdiv(cap,128),)](geometry,total,batch['edge_index'],layout.groups,batch['shifts'],
                                        batch['unit_shifts'],n,ns,cap,runner.cutoff,128)
            energy, forces = evaluate_prepared(runner.calculator, batch)
            virial = self.result['virial'].flatten().index_select(0,pick)
            return torch.cat((energy.reshape(1), virial, forces.flatten(),total.double()))
        main = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(main)
        with torch.cuda.stream(stream):
            for _ in range(3):
                outputs()
        main.wait_stream(stream)
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=stream):
            result = outputs()
        graph.instantiate()
        torch.cuda.synchronize(device)
        self.active = graph, batch, geometry, meta, result, pick, rank, counts, total
        descriptor.exec = graph.raw_cuda_graph_exec()
        descriptor.geometry = geometry.data_ptr()
        descriptor.meta = meta.data_ptr()
        descriptor.result = result.data_ptr()


owners = {}


def configure(key, path, symbols, n, xyz, types_ptr, groups_ptr):
    type_id = view(types_ptr, ct.c_int, n)
    names = symbols.split()
    atoms = Atoms([names[t-1] for t in type_id],
                  positions=view(xyz,ct.c_double,3*n+9)[:3*n].reshape(n,3),
                  cell=view(xyz,ct.c_double,3*n+9)[3*n:].reshape(3,3), pbc=True)
    with ExitStack() as stack:
        state = State(stack, atoms, path)
        descriptor = Descriptor.from_address(key)
        descriptor.cutoff = state.runner.cutoff
        species, index = np.unique(atoms.numbers,return_inverse=True)
        descriptor.ns = len(species)
        view(groups_ptr, ct.c_int, n)[:] = index
        state.stack = stack.pop_all()
        owners[key] = state


def capture(key, n, cap, mcap, width, xyz, meta):
    owners[key].capture(Descriptor.from_address(key), n, cap, mcap, width, xyz, meta)


def release(key):
    state = owners.pop(key, None)
    if state is not None:
        state.stack.close()
