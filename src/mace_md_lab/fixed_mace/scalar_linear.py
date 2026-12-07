"""Node linears for frozen, scalar-channel MACE with matching diagonal irreps."""
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_irreps(src, permutation, dst, atoms, channels: tl.constexpr,
                 components: tl.constexpr, inverse: tl.constexpr, size: tl.constexpr):
    i = tl.program_id(0) * size + tl.arange(0, size)
    valid = i < atoms * channels * components
    ch = i % channels
    atom = (i // channels) % atoms
    component = i // (atoms * channels)
    # e3nn orders features by degree, then channel, then magnetic component.
    src_col = tl.load(permutation + component * channels + ch, valid, 0)
    row = atom * (channels * components) + src_col
    if inverse:
        tl.store(dst + row, tl.load(src + i, valid, 0), valid)
    else:
        tl.store(dst + i, tl.load(src + row, valid, 0), valid)


def _pack(x, index, atoms, channels, components, inverse):
    shape = (atoms, channels * components) if inverse else (components, atoms, channels)
    out = x.new_empty(shape)
    if atoms:
        _pack_irreps[(triton.cdiv(out.numel(), 256),)](
            x.contiguous(), index, out, atoms, channels, components, inverse, 256)
    return out


class _ChannelLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, adjoint_weight, index):
        components, channels, _ = weight.shape
        atoms = x.shape[0]
        if x.shape != (atoms, channels * components):
            raise ValueError("wrong projected message shape")
        ctx.save_for_backward(adjoint_weight, index)
        p = _pack(x, index, atoms, channels, components, False)
        return torch.bmm(p, weight).permute(1, 2, 0).contiguous()

    @staticmethod
    def backward(ctx, gradient):
        adjoint_weight, index = ctx.saved_tensors
        atoms, channels, components = gradient.shape
        gemm_input = gradient.permute(2, 0, 1).contiguous()
        dx = torch.bmm(gemm_input, adjoint_weight)
        return _pack(dx, index, atoms, channels, components, True), None, None, None


def _diagonal_blocks(linear):
    instructions = linear.instructions
    if linear.bias_numel or len(instructions) != len(linear.irreps_in):
        raise ValueError("expected one unbiased block for each input irrep")
    if linear.irreps_out != linear.irreps_in:
        raise ValueError("expected matched input and output irreps")
    weight = linear.weight.detach().reshape(-1)
    blocks = []
    offset = 0
    for i, ins in enumerate(instructions):
        channels, ir = linear.irreps_in[i]
        if ins.i_in != i or ins.i_out != i or tuple(ins.path_shape) != (channels, channels):
            raise ValueError("expected a frozen linear block for each irrep")
        size = channels * channels
        w = weight[offset:offset + size].view(channels, channels) * float(ins.path_weight)
        blocks.append((w, ir.dim))
        offset += size
    if offset != weight.numel():
        raise ValueError("unexpected number of frozen linear weights")
    return blocks


def install_linears(model, stack):
    """Use checkpoint block matrices and one batched receiver projection per direction."""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("inference with frozen weights is required")
    interaction = model.interactions[1]
    if not getattr(interaction, "conv_fusion", False):
        raise ValueError("expected the direct MACE message evaluator")
    scalars = [p.linear for p in model.products]
    scalars.append(interaction.linear_up)
    for scalar in scalars:
        blocks = _diagonal_blocks(scalar)
        if len(blocks) != 1 or blocks[0][1] != 1:
            raise ValueError("expected one scalar block")
        w = blocks[0][0].contiguous()
        stack.enter_context(patch.object(scalar, "forward", lambda x, weight=w: x @ weight))

    blocks = _diagonal_blocks(interaction.linear)
    channels = blocks[0][0].shape[0]
    if any(w.shape != (channels, channels) for w, _ in blocks):
        raise ValueError("all degrees must have the same channel count")
    layout = []
    by_component = []
    column = 0
    for w, dim in blocks:
        for m in range(dim):
            layout.append([column + c * dim + m for c in range(channels)])
            by_component.append(w / float(interaction.avg_num_neighbors))
        column += dim * channels
    weights = torch.stack(by_component).contiguous()
    wt = weights.transpose(1, 2).contiguous()
    index = torch.tensor(layout, device=weights.device, dtype=torch.int32).contiguous()
    original = interaction.forward

    def forward(node_attrs, node_feats, edge_attrs, edge_feats, edge_index,
                cutoff=None, lammps_class=None, lammps_natoms=(0, 0), first_layer=False):
        if lammps_class is not None:
            return original(node_attrs, node_feats, edge_attrs, edge_feats, edge_index,
                            cutoff, lammps_class, lammps_natoms, first_layer)
        combined = getattr(interaction, "_combined_skip_up", None)
        if combined is None:
            skip = interaction.skip_tp(node_feats, node_attrs)
            features = interaction.linear_up(node_feats)
        else:
            skip, features = combined(node_feats, node_attrs)
        radial = interaction.conv_tp_weights(edge_feats)
        if cutoff is not None:
            radial = radial * cutoff
        message = interaction.conv_tp(features, edge_attrs, radial, edge_index)
        return _ChannelLinear.apply(message, weights, wt, index), skip

    stack.enter_context(patch.object(interaction, "forward", forward))
