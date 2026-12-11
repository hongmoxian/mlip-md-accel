"""Verify real NVE Graph steps and integration before serial whole-step timing."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from ablate_unified import Configuration, audit_error, digest, execute, summarize
from mace_md_lab.xl_unified import artifacts
from run import CASES


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2)+"\n")


def read_states(directory):
    states = {}
    keys = ('neighbor_rebuild', 'advanced', 'replayed', 'captured', 'dt_ps',
            'ftm2v', 'energy', 'pxx', 'pyy', 'pzz', 'pxy', 'pxz', 'pyz', 'lx', 'ly', 'lz')
    for path in directory.glob('md-state-*.txt'):
        with path.open() as stream:
            header = dict(zip(keys, map(float, stream.readline()[2:].split()), strict=True))
        if not np.isfinite(list(header.values())).all() or header['dt_ps'] <= 0 or header['ftm2v'] <= 0:
            raise ValueError('Invalid MD audit header')
        data = np.loadtxt(path)
        if data.ndim != 2 or data.shape[1] != 18:
            raise ValueError('Invalid MD state columns')
        data = data[np.argsort(data[:, 0])]
        if not np.array_equal(data[:, 0], np.arange(1, len(data)+1)):
            raise ValueError('MD state atom IDs are not a complete one-rank domain')
        if not np.isfinite(data).all() or np.any(data[:, 17] <= 0):
            raise ValueError('MD audit state contains invalid data or nonpositive masses')
        states[int(path.stem.split('-')[-1])] = (header, data)
    if not states:
        raise ValueError('No MD integration states were recorded')
    return dict(sorted(states.items()))


def integration_error(states):
    result = dict(position_max_A=0., velocity_max_A_ps=0., integrated_steps=0,
                  replayed_steps=0, captured_steps=0, neighbor_rebuild_steps=[],
                  ordinary_steps=[], frames=len(states))
    for step, (h, x) in states.items():
        advanced = bool(h['advanced'])
        if advanced and not (h['captured'] or h['replayed']):
            raise ValueError('Integration claimed without graph execution')
        factor = 0.5*h['dt_ps']*h['ftm2v']/x[:, 17:18]
        vfinal = x[:, 8:11] + (2 if advanced else 1)*factor*x[:, 5:8]
        xfinal = x[:, 2:5] + h['dt_ps']*x[:, 11:14] if advanced else x[:, 2:5]
        result['velocity_max_A_ps'] = max(result['velocity_max_A_ps'], float(abs(vfinal-x[:, 11:14]).max()))
        result['position_max_A'] = max(result['position_max_A'], float(abs(xfinal-x[:, 14:17]).max()))
        result['integrated_steps'] += int(advanced)
        result['replayed_steps'] += int(h['replayed'])
        result['captured_steps'] += int(h['captured'])
        if h['neighbor_rebuild']:
            result['neighbor_rebuild_steps'].append(step)
            if advanced:
                raise ValueError('Neighbor-rebuild step unexpectedly advanced through MD Graph')
        if not advanced:
            result['ordinary_steps'].append(step)
    result['passed'] = result['position_max_A'] < 1.e-10 and result['velocity_max_A_ps'] < 1.e-10
    return result


def trajectory_error(reference, candidate):
    if reference.keys() != candidate.keys():
        raise ValueError('MD trajectory steps differ')
    result = dict(position_max_A=0., half_velocity_max_A_ps=0., force_max_eV_A=0.,
                  energy_max_eV_atom=0., pressure_max_bar=0., frames=len(reference))
    for step, (h, x) in reference.items():
        k, y = candidate[step]
        if not np.array_equal(x[:, :2], y[:, :2]):
            raise ValueError('MD trajectory atom identity differs')
        lengths = np.array([h['lx'], h['ly'], h['lz']])
        displacement = x[:, 2:5]-y[:, 2:5]
        displacement -= np.rint(displacement/lengths)*lengths
        result['position_max_A'] = max(result['position_max_A'], float(abs(displacement).max()))
        result['half_velocity_max_A_ps'] = max(result['half_velocity_max_A_ps'], float(abs(x[:, 8:11]-y[:, 8:11]).max()))
        result['force_max_eV_A'] = max(result['force_max_eV_A'], float(abs(x[:, 5:8]-y[:, 5:8]).max()))
        result['energy_max_eV_atom'] = max(result['energy_max_eV_atom'], abs(h['energy']-k['energy'])/len(x))
        result['pressure_max_bar'] = max(result['pressure_max_bar'], max(abs(h[f]-k[f]) for f in ('pxx','pyy','pzz','pxy','pxz','pyz')))
    # This short-trajectory check detects integration errors. Force/energy/pressure
    # acceptance is separately enforced on exactly matching frozen coordinates.
    result['passed'] = result['position_max_A'] < 1.e-5 and result['half_velocity_max_A_ps'] < 1.e-3
    return result


def frozen_frames(states, directory):
    replays = [s for s, (h, _) in states.items() if h['replayed']]
    captures = [s for s, (h, _) in states.items() if h['captured']]
    rebuilds = [s for s, (h, _) in states.items() if h['neighbor_rebuild']]
    if min(len(replays), len(captures)) < 3 or not rebuilds:
        raise ValueError('Insufficient replay/capture/neighbor-rebuild coverage')
    chosen = {replays[round(i*(len(replays)-1)/5)] for i in range(6)}
    chosen.update((captures[0], captures[-1], rebuilds[0], rebuilds[-1]))
    directory.mkdir(parents=True, exist_ok=False)
    with (directory/'frames.dump').open('w') as dump, (directory/'output.log').open('w') as log:
        for step in sorted(chosen):
            h, x = states[step]
            dump.write(f'ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n{len(x)}\nITEM: BOX BOUNDS pp pp pp\n')
            for field in ('lx', 'ly', 'lz'):
                dump.write(f'0 {h[field]:.17g}\n')
            dump.write('ITEM: ATOMS id type x y z fx fy fz\n')
            np.savetxt(dump, x[:, :8], fmt=['%d', '%d']+['%.17g']*6)
            values = [h[f] for f in ('energy', 'pxx', 'pyy', 'pzz', 'pxy', 'pxz', 'pyz')]
            log.write(f'{step} {len(x)} '+' '.join(f'{v:.17g}' for v in values)+'\n')
    write_json(directory/'selection.json', sorted(chosen))
    return sorted(chosen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('lmp', 'reference-lmp', 'model', 'modules', 'preset', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--warmup', type=int, default=100)
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--audit-only', action='store_true')
    a = parser.parse_args()
    for name in ('lmp', 'reference_lmp', 'model', 'modules', 'preset', 'output'):
        setattr(a, name, getattr(a, name).resolve())
    a.output.mkdir(parents=True, exist_ok=False)
    native = json.loads((a.lmp.parent/'build.json').read_text())
    if not native.get('md_graph') or native['executable_sha256'] != digest(a.lmp):
        raise ValueError('Verified MD Graph executable required')
    previous = json.loads((a.reference_lmp.parent/'build.json').read_text())
    if previous['executable_sha256'] != digest(a.reference_lmp):
        raise ValueError('Reference executable hash mismatch')
    metadata, paths = artifacts(a.modules, a.model)
    preset = json.loads(a.preset.read_text())
    model = preset['models'][digest(a.model)]
    a.data, a.symbols, a.atoms, _, _ = CASES[a.case]
    if (a.case not in model['cases'] or digest(a.data) != model['data_sha256'][a.case]
            or metadata['arch'] != preset['arch'] or metadata['dtype'] != preset['precision']):
        raise ValueError('Preset scope or artifacts mismatch')
    config = Configuration(**model['configuration'])
    buffered = replace(config, reuse=1)
    a.precision, a.skin, a.windows_per_process = metadata['dtype'], model['skin'], 1
    write_json(a.output/'experiment.json', dict(job=os.environ.get('SLURM_JOB_ID'), case=a.case,
        spline_points=json.loads(a.model.read_text())['compact_radial']['num_spline_points'],
        model_sha256=digest(a.model), data_sha256=digest(a.data), executable_sha256=digest(a.lmp),
        reference_executable_sha256=digest(a.reference_lmp), preset_sha256=digest(a.preset),
        module_manifest_sha256=digest(a.modules/'unified.json'), driver_sha256=digest(__file__),
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version','--format=csv'],text=True),
        warmup=a.warmup, steps=a.steps, rounds=a.rounds,
        audit_limits=dict(integration_position_A=1.e-10, integration_velocity_A_ps=1.e-10,
            trajectory_position_A=1.e-5, trajectory_half_velocity_A_ps=1.e-3,
            frozen_force_eV_A=1.e-4, frozen_energy_eV_atom=1.e-7, frozen_pressure_bar=.03)))
    timing_warmup, timing_steps = a.warmup, a.steps
    a.warmup, a.steps, a.thermo_every, a.md_audit = 16, 64, 17, True
    states, audits = {}, {}
    for mode in ('off', 'md'):
        a.graph_replay = a.md_graph = mode == 'md'
        folder = a.output/'audit'/mode
        execute(a, paths, mode, buffered, folder)
        states[mode] = read_states(folder)
        audits[mode+'_integration'] = integration_error(states[mode])
        if not audits[mode+'_integration']['passed']:
            write_json(a.output/'audit.json', audits)
            raise ValueError('Integration equation check failed')
    audits['trajectory'] = trajectory_error(states['off'], states['md'])
    if not audits['trajectory']['passed']:
        write_json(a.output/'audit.json', audits)
        raise ValueError('Short NVE trajectories differ beyond the operational limit')
    # Output and run-boundary steps must retain the ordinary state ordering.
    boundaries = sorted({16, 80, 17, 34, 51, 68})
    if any(states['md'][s][0]['advanced'] for s in boundaries):
        raise ValueError('MD Graph advanced past an output or run boundary')
    audits['ordinary_output_and_boundary_steps'] = boundaries
    reference = a.output/'audit/frozen'
    audits['selected_frames'] = frozen_frames(states['md'], reference)
    a.md_audit = a.md_graph = a.graph_replay = False
    a.audit_every = 1
    a.lmp, graph_lmp = a.reference_lmp, a.lmp
    execute(a, paths, 'original_off', buffered, a.output/'audit/original_off',
            audit=True, reference=reference/'frames.dump')
    audits['frozen_vs_original_off'] = audit_error(reference, a.output/'audit/original_off', a.atoms)
    write_json(a.output/'audit.json', audits)
    if not audits['frozen_vs_original_off']['passed']:
        raise ValueError('MD Graph failed original non-Graph same-coordinate checks')
    print('AUDIT', a.case, json.dumps(audits), flush=True)
    if a.audit_only:
        return
    a.lmp = graph_lmp
    a.warmup, a.steps, a.thermo_every = timing_warmup, timing_steps, 1000000
    specs = [('selected', config, False, False), ('buffered', buffered, False, False),
             ('pair_graph', buffered, True, False), ('md_graph', buffered, True, True)]
    for repeat in range(a.rounds):
        order = specs[repeat % 4:]+specs[:repeat % 4]
        if repeat % 2:
            order = order[::-1]
        for index, (name, configuration, graph, md) in enumerate(order):
            a.graph_replay, a.md_graph = graph, md
            record = execute(a, paths, name, configuration,
                             a.output/'timings'/f'{repeat:02d}-{index:02d}-{name}')
            print('TIMING', a.case, repeat, name, record['ms_per_step'], flush=True)
            summarize(a.output)


if __name__ == '__main__':
    main()
