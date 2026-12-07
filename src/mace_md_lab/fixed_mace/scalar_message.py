"""Scalar second-layer convolution with one warp per directed edge in reverse."""
from unittest.mock import patch

import cupy as cp
import numpy as np
import torch
from torch.autograd.function import once_differentiable

from ..grouped_second import _reduce_by_receiver


_SOURCE = r"""
extern "C" __global__ void scalar_reverse(
    const double* x, const double* y, const double* w, const long long* src,
    const long long* dst, const double* g, double* dx, double* dy, double* dw,
    const int edges) {
    const int edge = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (edge >= edges) return;
    const int sender = src[edge], receiver = dst[edge];
    double harmonic_grad[16] = {};
    #pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        const int ch = 32 * tile + lane;
        const double feat = x[sender * 128 + ch];
        double feature_grad = 0.;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int weight = edge * 512 + l * 128 + ch;
            double angular = 0.;
            #pragma unroll
            for (int m = 0; m < 2*l+1; ++m) {
                const int h = l*l + m;
                const double adj = g[receiver*2048 + l*l*128 + ch*(2*l+1) + m];
                angular += adj * y[edge*16+h];
                harmonic_grad[h] += (adj * feat) * w[weight];
            }
            feature_grad += angular * w[weight];
            dw[weight] = angular * feat;
        }
        atomicAdd(dx + sender*128 + ch, feature_grad);
    }
    #pragma unroll
    for (int h=0; h<16; ++h) {
        double a=harmonic_grad[h];
        for (int width=16; width>0; width/=2) a+=__shfl_down_sync(0xffffffff,a,width);
        if (lane==0) dy[edge*16+h]=a;
    }
}
"""


class ScalarMessage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, w, indices, layout, kernel):
        x, y, w = x.contiguous(), y.contiguous(), w.contiguous()
        src, dst = (v.contiguous() for v in indices)
        ctx.save_for_backward(x, y, w, src, dst)
        ctx.kernel = kernel
        out = x.new_empty((len(x), 2048))
        _reduce_by_receiver[(len(x), 4, 4)](x, y, w, src, layout.order, layout.receiver_offsets,
                                            out, 128, 8, 32, num_warps=4)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, y, w, src, dst = ctx.saved_tensors
        dx, dy, dw = torch.zeros_like(x), torch.empty_like(y), torch.empty_like(w)
        tensors = (x, y, w, src, dst, grad.contiguous(), dx, dy, dw)
        if src.numel():
            with cp.cuda.Device(x.device.index):
                stream = cp.cuda.ExternalStream(torch.cuda.current_stream(x.device).cuda_stream)
                args = tuple(np.uint64(t.data_ptr()) for t in tensors) + (np.int32(src.numel()),)
                ctx.kernel(((src.numel()+3)//4,), (128,), args, stream=stream)
        return dx, dy, dw, None, None, None


def install_scalar_reverse(layer, stack):
    tp = layer.conv_tp
    kernel = cp.RawKernel(_SOURCE, "scalar_reverse")
    def forward(x, y, w, indices):
        return ScalarMessage.apply(x, y, w, indices, tp.layout, kernel)
    stack.enter_context(patch.object(tp, "forward", forward))
