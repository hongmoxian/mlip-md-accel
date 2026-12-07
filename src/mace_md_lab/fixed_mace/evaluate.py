"""Build one fixed-cell evaluator, specializing the kernels once at startup."""
from types import SimpleNamespace
from unittest.mock import patch

from ..candidate_replay import explicit_cutoff
from ..edge_virial import install_edge_virial
from ..exact_packed_radial import install_exact_packed_radials
from ..grouped_first import install_grouped_first
from ..grouped_second import install_second_interaction
from ..transforms import optimized_model
from .driver import FixedCellRunner
from .first_moments import TiledMoments


def configure_kernels(atoms, calculator, stack, *, volume):
    """Install the checkpoint-specific kernels. A moving cell supplies its volume on device."""
    model = calculator.models[0].eval().requires_grad_(False)
    second = model.interactions[1]
    sender = str(second.conv_tp.irreps_in1)
    if sender not in ("128x0e", "128x0e+128x1o"):
        raise ValueError(f"unsupported second-interaction sender layout {sender}")
    has_vector = sender == "128x0e+128x1o"
    layout, stress = SimpleNamespace(), {}
    stack.enter_context(optimized_model(model, "both", atoms.numbers))
    stack.enter_context(install_exact_packed_radials(model, tangent=True))
    stack.enter_context(explicit_cutoff(model, calculator.r_max, atoms.numbers))
    stack.enter_context(install_grouped_first(model, atoms.numbers, fold_linear=True,
                                              layout=layout, moments=TiledMoments))

    if has_vector:
        from .joint_product import install_first_joint_product
        from .vector_message import VectorSenderProduct, install_node_linears

        stack.enter_context(install_first_joint_product(model))
        stack.enter_context(patch.object(second, "conv_tp", VectorSenderProduct(second.conv_tp, layout)))
        stack.enter_context(patch.object(second, "conv_fusion", True, create=True))
        install_node_linears(model, stack)
    else:
        from .scalar_linear import install_linears
        from .scalar_message import install_scalar_reverse

        stack.enter_context(install_second_interaction(model, layout=layout))
        install_scalar_reverse(second, stack)
        install_linears(model, stack)

    stack.enter_context(install_edge_virial(model, volume, stress))
    return layout, stress


def make_evaluator(atoms, calculator, stack):
    layout, stress = configure_kernels(atoms, calculator, stack, volume=atoms.get_volume())
    return FixedCellRunner(atoms, calculator, layout, stress, stack).packed_efs
