"""Share a sorted first-interaction neighbor tile across angular components."""

import torch
import triton
import triton.language as tl
from ..grouped_first import _Moments


@triton.jit
def multi_moments(H, Y, ORDER, OFFSETS, OUT, groups, edges: tl.constexpr,
                  components: tl.constexpr, channels: tl.constexpr, stride: tl.constexpr):
    group = tl.program_id(0)
    begin = tl.load(OFFSETS + group).to(tl.int32)
    end = tl.load(OFFSETS + group + 1).to(tl.int32)
    ix = tl.arange(0, edges)
    harmonic = tl.program_id(1) + tl.arange(0, components) * stride
    channel = tl.program_id(2) * channels + tl.arange(0, channels)
    total = tl.full((components, channels), 0., tl.float64)
    for start in range(begin, end, edges):
        slot = start + ix
        active = slot < end
        edge = tl.load(ORDER + slot, active, 0).to(tl.int32)
        y = tl.load(Y + edge[:, None]*16 + harmonic[None, :], active[:, None], 0.)
        h = tl.load(H + edge[:, None]*64 + channel[None, :], active[:, None], 0.)
        total += tl.sum(y[:, :, None] * h[:, None, :], axis=0)
    tl.store(OUT + (harmonic[:, None]*groups+group)*64 + channel[None, :], total)


class TiledMoments(_Moments):
    @staticmethod
    def forward(ctx, h, y, group_index, offsets, order):
        h, y = h.contiguous(), y.contiguous()
        groups = offsets.numel() - 1
        moments = h.new_empty((16, groups, 64))
        with torch.cuda.device(h.device):
            multi_moments[(groups, 1, 2)](h, y, order, offsets, moments, groups,
                                          16, 16, 32, 1, num_warps=4)
        ctx.groups = groups
        ctx.save_for_backward(h, y, group_index)
        return moments
