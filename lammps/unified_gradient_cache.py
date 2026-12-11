"""Experimental switch between recomputed and retained harmonic gradients."""
from build_unified import once

def pair_source(source,max_blocks=32):
    if max_blocks not in (32,64):raise ValueError(max_blocks)
    if max_blocks==64:
        source=once(source,'jit_device_blocks_per_compute_unit > 32)',
                    'jit_device_blocks_per_compute_unit > 64)')
        message='jit_device_blocks_per_compute_unit requires an integer in [1, 32]'
        if source.count(message)!=2:raise ValueError('Unexpected R1 option parser')
        source=source.replace(message,message.replace('32','64'))
    source=once(source,'mace->harmonic_storage_policy_name() == "y-only-direct-v1" &&','mace->harmonic_storage_policy_name() == (unified_option("MLIP_HARMONIC_GRADIENTS") ? "retained" : "y-only-direct-v1") &&')
    source=once(source,'jit_device_blocks_per_compute_unit != 8 ||',f'(jit_device_blocks_per_compute_unit < 1 || jit_device_blocks_per_compute_unit > {max_blocks}) ||')
    source=once(source,'R1 at 8, ',f'R1 blocks in [1,{max_blocks}], ')
    return once(source,'mace->set_harmonic_storage_policy("y-only-direct-v1");','mace->set_harmonic_storage_policy(unified_option("MLIP_HARMONIC_GRADIENTS") ? "retained" : "y-only-direct-v1");')
