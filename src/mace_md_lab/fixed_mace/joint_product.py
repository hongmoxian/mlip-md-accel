"""Frozen scalar and polar-vector node product for MACE-MP-0 Medium inference."""
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch

import cupy as cp
import numpy as np
import torch
from torch.autograd.function import once_differentiable

from mace_md_lab.frozen_product import _combine


class ComponentCouplings:
    """Expose a single row of the vector's Clebsch–Gordan tensor to the scalar compiler."""

    def __init__(self, contraction, component):
        self.correlation = contraction.correlation
        self.weights = contraction.weights
        self.weights_max = contraction.weights_max
        self.contraction = contraction
        self.component = component

    def U_tensors(self, order):
        return self.contraction.U_tensors(order)[self.component]


def component_body(component, terms, offset):
    lines = [f"case {component}: {{"]
    for i, factors in enumerate(terms):
        coefficient = f"scale * weights[{offset+i} * channels]"
        monomial = " * ".join(f"x{f}" for f in factors)
        lines.append(f"  {{ const double a = {coefficient}; value += a * ({monomial});")
        for variable, count in Counter(factors).items():
            reduced = list(factors)
            reduced.remove(variable)
            product = " * ".join(f"x{f}" for f in reduced) or "1.0"
            lines.append(f"    g{variable} += {count}.0 * a * ({product});")
        lines.append("  }")
    lines.append("  break; }")
    return "\n".join(lines)


@lru_cache(maxsize=8)
def cuda_source(dimension, term_groups):
    blocks = []
    offset = 0
    for component, terms in enumerate(term_groups):
        blocks.append(component_body(component, terms, offset))
        offset += len(terms)
    features = "\n".join(f"const double x{d} = input[base+{d}];" for d in range(dimension))
    accumulators = "\n".join(f"double g{d} = 0.0;" for d in range(dimension))
    stores = "\n".join(f"jac[{d}] = g{d};" for d in range(dimension))
    return f"""
    extern "C" __global__ void sym_joint_forward(
        const double* input, const double* attrs, const double* table,
        double* output, double* jacobian, int channels, int elements) {{
        const int atom = blockIdx.x;
        const int ch = blockIdx.y * blockDim.x + threadIdx.x;
        const int component = blockIdx.z;
        if (ch >= channels) return;
        const int base = (atom*channels+ch)*{dimension};
        {features}
        {accumulators}
        double value = 0.0;
        for (int e = 0; e < elements; ++e) {{
            const double scale = attrs[atom*elements+e];
            if (scale == 0.0) continue;
            const double* weights = table + (long long)e*{offset}*channels + ch;
            // Physical one-hot types use the table directly. Mixed inputs retain linearity.
            switch (component) {{
                {''.join(blocks)}
            }}
        }}
        const int out_col = component == 0 ? ch : channels + 3*ch + component-1;
        output[atom*4*channels + out_col] = value;
        double* jac = jacobian + ((atom*4+component)*channels+ch)*{dimension};
        {stores}
    }}
    extern "C" __global__ void sym_joint_vjp(
        const double* upstream, const double* jac, double* dx, int channels, int size) {{
        const int i = blockIdx.x*blockDim.x + threadIdx.x;
        if (i >= size) return;
        const int ch = (i / {dimension}) % channels;
        const int atom = i / (channels * {dimension});
        const int stride = channels*{dimension};
        const int offset = 4*atom*stride + i % stride;
        const double* g = upstream + atom*4*channels;
        const double* v = g + channels + 3*ch;
        dx[i] = g[ch]*jac[offset] + v[0]*jac[offset+stride]
                + v[1]*jac[offset+2*stride] + v[2]*jac[offset+3*stride];
    }}"""


def launch(kernel, grid, threads, tensors, integers):
    args = tuple(np.uint64(x.data_ptr()) for x in tensors) + tuple(np.int32(i) for i in integers)
    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(tensors[0].device).cuda_stream)
    kernel(grid, (threads,), args, stream=stream)


class JointEvaluation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, attrs, module):
        x, attrs = x.contiguous(), attrs.contiguous()
        atoms, channels, dim = x.shape
        output = x.new_empty((atoms, 4*channels))
        jac = x.new_empty((atoms, 4, channels, dim))
        if atoms:
            with cp.cuda.Device(x.device.index):
                launch(module.value_jacobian, (atoms, (channels+31)//32, 4), 32,
                       (x, attrs, module.table, output, jac), (channels, attrs.shape[1]))
        ctx.save_for_backward(jac)
        ctx.vjp = module.vjp
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        (jac,) = ctx.saved_tensors
        atoms, _, channels, dim = jac.shape
        dx = jac.new_empty((atoms, channels, dim))
        if atoms:
            with cp.cuda.Device(jac.device.index):
                launch(ctx.vjp, ((dx.numel()+127)//128,), 128,
                       (grad.contiguous(), jac, dx), (channels, dx.numel()))
        return dx, None, None


class FrozenScalarVectorProduct(torch.nn.Module):
    def __init__(self, sym):
        super().__init__()
        terms_out = [(n, ir.l, ir.p) for n, ir in sym.irreps_out]
        if len(terms_out) != 2 or terms_out[0][1:] != (0, 1) or terms_out[1][1:] != (1, -1):
            raise ValueError("expected scalar and polar-vector outputs in that order")
        if len(sym.contractions) != 2 or terms_out[0][0] != terms_out[1][0]:
            raise ValueError("expected the same channel count for scalar and vector outputs")
        scalar, vector = sym.contractions
        if scalar.weights_max.dtype != torch.float64 or not scalar.weights_max.is_cuda:
            raise ValueError("this kernel targets FP64 CUDA inference")
        if any(param.requires_grad for param in sym.parameters()):
            raise ValueError("freeze the inference model before compiling its coefficients")
        if vector.U_tensors(1).shape[0] != 3 or max(scalar.correlation, vector.correlation) > 3:
            raise ValueError("expected three vector components and correlation at most three")
        rows = [_combine(scalar)] + [_combine(ComponentCouplings(vector, k)) for k in range(3)]
        self.kernel_device = scalar.weights_max.device
        self.dimension, self.channels = rows[0][0], terms_out[0][0]
        if any(d != self.dimension or t.shape[2] != self.channels for d, _, t in rows):
            raise ValueError("incompatible feature dimensions across outputs")
        terms = tuple(r[1] for r in rows)
        self.term_counts = tuple(map(len, terms))
        weight = scalar.weights_max
        self.register_buffer("table", torch.as_tensor(np.concatenate([r[2] for r in rows], axis=1),
                                                     dtype=weight.dtype, device=weight.device).contiguous())
        with cp.cuda.Device(weight.device.index):
            self.binary = cp.RawModule(code=cuda_source(self.dimension, terms), options=("--std=c++14",))
            self.value_jacobian = self.binary.get_function("sym_joint_forward")
            self.vjp = self.binary.get_function("sym_joint_vjp")

    def forward(self, x, y):
        if x.shape[1:] != (self.channels, self.dimension) or y.shape != (x.shape[0], self.table.shape[0]):
            raise ValueError("node features or element attributes have incompatible shape")
        if (self.table.device != self.kernel_device or self.table.dtype != torch.float64
                or x.device != self.table.device or y.device != x.device
                or x.dtype != self.table.dtype or y.dtype != x.dtype):
            raise ValueError("node inputs must match the compiled FP64 CUDA coefficients")
        if y.requires_grad:
            raise ValueError("element attributes must be fixed during MD")
        return JointEvaluation.apply(x, y, self)


@contextmanager
def install_first_joint_product(model):
    block = model.products[0]
    product = FrozenScalarVectorProduct(block.symmetric_contractions)
    with patch.object(block, "symmetric_contractions", product):
        yield product
