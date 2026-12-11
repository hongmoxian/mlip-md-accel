"""Build an experimental fixed-4096 Medium candidate from a verified base bundle.

This preserves the checkpoint, interpolation table size, FP32 precision, and
complete force/virial evaluation. Use the matching experimental native build.
Run CUDA compilation on an allocated compute node.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from mace_md_lab.unified_runtime import Configuration
from mace_md_lab.xl_unified import artifacts, digest, replace_once, sources
from mace_md_lab.xl_r1_grid import radial_aos4, forward_path_groups
from mace_md_lab.xl_r1_reciprocal import source as reciprocal_source
from mace_md_lab.xl_radial_vector import r0_aos4, lower_gradients as r0_lowering


def candidate_sources(base, *, blocks=32, path_groups=1, factor_forces=False, r0_blocks=3,
                      r0_lower_gradients=False):
    if blocks not in (8,16,32,64) or path_groups not in (1,2):
        raise ValueError('Supported R1 block counts: 8,16,32,64; path groups: 1,2')
    r1 = radial_aos4(reciprocal_source(base['r1-receiver'],factor_forces=factor_forces))
    if path_groups == 2:
        r1 = forward_path_groups(r1,2)
    if blocks != 8:
        r1 = replace_once(r1,'symmetrix_factorized_persistent_blocks_per_compute_unit =\n    8;',
                          f'symmetrix_factorized_persistent_blocks_per_compute_unit =\n    {blocks};')
    if r0_blocks not in (3,8,16,32):
        raise ValueError('Supported R0 block counts: 3,8,16,32')
    r0=r0_aos4(base['r0-receiver'])
    if r0_lower_gradients:
        r0=r0_lowering(r0)
    if r0_blocks != 3:
        r0=replace_once(r0,'symmetrix_operator_persistent_blocks_per_compute_unit_v1 = 3;',
                        f'symmetrix_operator_persistent_blocks_per_compute_unit_v1 = {r0_blocks};')
    return {'r0-fixed-grid':r0, 'r1-fixed-grid':r1}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--base-modules',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--r1-blocks',type=int,choices=(8,16,32,64),default=32)
    p.add_argument('--r0-blocks',type=int,choices=(3,8,16,32),default=3)
    p.add_argument('--r0-lower-gradients',action='store_true',help='derive R0 angular gradients cooperatively from the retained harmonic basis')
    p.add_argument('--forward-path-groups',type=int,choices=(1,2),default=1)
    p.add_argument('--factor-forces',action='store_true')
    p.add_argument('--off-next',action='store_true',help='add the retained OFF23 follow-up R1 recipe; use its matching native build and preset')
    p.add_argument('--jobs',type=int,default=2)
    a=p.parse_args()
    model,base,out=map(Path.resolve,(a.model,a.base_modules,a.output))
    if out.exists():raise FileExistsError(out)
    if a.jobs<1:raise ValueError('jobs must be positive')
    data=json.loads(model.read_text());metadata,paths=artifacts(base,model)
    if data['compact_radial']['num_spline_points']!=4096:
        raise ValueError('This experimental recipe requires an existing 4096-node export')
    if (metadata['arch'],metadata['dtype'])!=('sm_80','float32'):
        raise ValueError('This experimental recipe is restricted to sm80 FP32')
    generated=sources(data['execution_contracts'],80,'float32')
    baseline=('r0-receiver','r1-receiver','m0-upstream','m1-upstream')
    for name in baseline:
        if paths[name].with_suffix('.cu').read_text()!=generated[name]:
            raise ValueError('Base generated source differs: '+name)
    variants=candidate_sources(generated,blocks=a.r1_blocks,path_groups=a.forward_path_groups,
                               factor_forces=a.factor_forces,r0_blocks=a.r0_blocks,
                               r0_lower_gradients=a.r0_lower_gradients)
    if a.off_next:
        from mace_md_lab.xl_off_next import selected_r1
        if digest(model)!='f872365fb6c50951e7daf28859e70bd23bc3f2bb565d86658dc98c38a6892046':
            raise ValueError('The OFF23 follow-up recipe requires the locked OFF23 Medium 4096-node export')
        if (a.r1_blocks,a.r0_blocks,a.r0_lower_gradients,a.forward_path_groups,a.factor_forces)!=(64,3,True,1,False):
            raise ValueError('OFF23 follow-up requires --r1-blocks 64 --r0-lower-gradients and the default remaining kernel settings')
        variants['r1-fixed-grid']=selected_r1(variants['r1-fixed-grid'])
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temporary:
        stage=Path(temporary)/'modules';stage.mkdir()
        entries={}
        for name in baseline:
            old=metadata['modules'][name];dst=stage/old['path'];dst.parent.mkdir(parents=True)
            shutil.copyfile(paths[name],dst);shutil.copyfile(paths[name].with_suffix('.cu'),dst.with_suffix('.cu'))
            entries[name]=dict(path=old['path'],source_sha256=digest(dst.with_suffix('.cu')),cubin_sha256=digest(dst))
        def compile_one(item):
            name,source=item;folder=stage/name;folder.mkdir()
            cu=folder/('pack-'+name[:2]+'.cu');cu.write_text(source);cubin=cu.with_suffix('.cubin')
            command=['nvcc','-O3','-std=c++17','-arch=sm_80','-cubin',str(cu),'-o',str(cubin)]
            with (folder/'compile.log').open('w') as f:
                subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
            return name,dict(path=str(cubin.relative_to(stage)),source_sha256=digest(cu),cubin_sha256=digest(cubin),command=command)
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:entries.update(dict(pool.map(compile_one,variants.items())))
        record=dict(schema=1,compact_sha256=digest(model),arch='sm_80',dtype='float32',graph_replay=False,
                    domain='single-rank-local',experimental_fixed_grid=True,spline_nodes=4096,
                    modules=entries,base_manifest_sha256=digest(base/'unified.json'),
                    generator_sha256=digest(__file__),compiler=subprocess.check_output(['nvcc','--version'],text=True),
                    generator_sources={name:digest(find_spec('mace_md_lab.'+name).origin)
                                       for name in ('xl_unified','xl_r1_grid','xl_r1_reciprocal','xl_radial_vector','xl_harmonic_lowering')},
                    recipe=dict(r1_blocks=a.r1_blocks,r0_blocks=a.r0_blocks,r0_lower_gradients=a.r0_lower_gradients,forward_path_groups=a.forward_path_groups,factor_forces=a.factor_forces),
                    configuration=Configuration(r0='r0-fixed-grid',r1='r1-fixed-grid',rows='auto',reuse=1,cache=1,
                                                guard=1,flat=1,device_neighbors=1,r1_blocks=a.r1_blocks,r0_blocks=a.r0_blocks).__dict__)
        if a.off_next:
            from mace_md_lab.xl_off_next import OFF_NEXT_RECIPE
            record['experimental_off_next']=True
            record['recipe']['off_next']=OFF_NEXT_RECIPE
            record['generator_sources']['xl_off_next']=digest(find_spec('mace_md_lab.xl_off_next').origin)
        (stage/'unified.json').write_text(json.dumps(record,indent=2)+'\n')
        stage.rename(out)
    print(out/'unified.json')


if __name__=='__main__':main()
