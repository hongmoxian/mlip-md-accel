"""Aggregate verified large-system NVE runs on one GPU architecture."""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median


def write(path, rows):
    with path.open('w', newline='') as out:
        w = csv.DictWriter(out, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def read_samples(folder, route, system, model, devices):
    raw = []
    for p in sorted(folder.glob(f'*-{route}/result.json')):
        r = json.loads(p.read_text())
        if r['status'] not in ('ok', 'OOM'):
            raise ValueError(f"{p}: {r.get('reason')}")
        uuid = r['gpu_uuid']
        peak, samples, other = 0, 0, set()
        with (p.parent / 'nvml.csv').open() as f:
            for fields in csv.reader(f):
                if len(fields) != 3:
                    continue
                device, pid, mem = (v.strip() for v in fields)
                if device != uuid:
                    if pid == str(r['pid']):
                        raise ValueError(f"{p}: benchmark PID appeared on multiple GPUs")
                    continue
                if pid != str(r['pid']):
                    other.add(pid)
                elif mem.isdigit():
                    samples += 1
                    peak = max(peak, int(mem))
        if other or not samples or peak != r['peak_MiB'] or samples != r['samples']:
            raise ValueError(f"{p}: GPU memory trace mismatch or other GPU workload {other}")
        gpu = devices.get(uuid)
        if gpu is None:
            raise ValueError(f"{p}: unknown GPU UUID {uuid}")
        expected_device = 'V100' if folder.name.startswith('70-') else '5090'
        if expected_device not in gpu[1]:
            raise ValueError(f"{p}: unexpected GPU {gpu[1]}")
        fail = ''
        if r['status'] == 'OOM':
            txt = (p.parent/'screen').read_text(errors='replace')
            m = re.search(r'Tried to allocate ([\d.]+ [GM]iB)', txt)
            fail = 'allocation '+m[1] if m else r['reason']
        raw.append(dict(gpu=gpu[1].strip(), system=system, model=model, route=route,
                        phase=r['phase'], window=r['window'], status=r['status'],
                        warmup_steps=16 if r['phase']=='time' else 0,
                        target_timed_steps=64 if r['phase']=='time' else 0,
                        ms_per_step=r.get('ms_per_step') or '', process_peak_MiB=peak,
                        nvml_samples=samples, job=r['job'], failure=fail,
                        dE_eV_atom=r.get('dE_eV_atom',''), dF_eV_A=r.get('dF_eV_A',''),
                        dS_eV_A3=r.get('dS_eV_A3','')))
    return raw


def collect(directory, arch):
    # A resumed window can run on another unit of the same GPU model.
    devices = {}
    for inventory in directory.glob(f"{arch}-*/gpu*.txt"):
        with inventory.open() as source:
            for row in csv.reader(source):
                if len(row) > 3 and row[2].strip().startswith("GPU-"):
                    devices[row[2].strip()] = row
    summary, windows, comparisons = [], [], []
    for system in ('water5184', 'sto5000'):
        for model in ('small', 'medium'):
            folder = directory / f'{arch}-{system}-{model}'
            group = {}
            for route in (1, 3, 4, 5):
                source = folder.with_name(folder.name + '-lammps') if route in (1, 4) else folder
                rows = read_samples(source, route, system, model, devices)
                checked = [r for r in rows if r['phase']=='check']
                if len(checked) != 1:
                    raise ValueError(f"Missing geometry check for {folder}, route {route}")
                errors = [r for r in rows if r['status']=='OOM']
                timed = sorted((r for r in rows if r['phase']=='time' and r['status']=='ok'), key=lambda r:r['window'])
                if not errors and [r['window'] for r in timed] != list(range(1,9)):
                    raise ValueError(f"Expected eight timed windows for {folder}, route {route}")
                if errors and len(errors) != 1:
                    raise ValueError(f"Multiple failed attempts for {folder}, route {route}")
                status = 'OOM' if errors else 'ok'
                ms = '' if errors else median(r['ms_per_step'] for r in timed)
                row = dict(gpu=checked[0]['gpu'],system=system,model=model,route=route,
                           status=status,completed_windows=len(timed),median_ms=ms,
                           peak_MiB='' if errors else max(r['process_peak_MiB'] for r in timed),
                           last_observed_peak_before_OOM_MiB=errors[0]['process_peak_MiB'] if errors else '',
                           failed_phase=errors[0]['phase'] if errors else '',
                           failed_window=errors[0]['window'] if errors else '')
                group[route] = row
                summary.append(row)
                windows.extend([*checked,*sorted([r for r in rows if r['phase']=='time'],key=lambda r:r['window'])])
            comparison=dict(gpu=group[1]['gpu'], system=system, model=model)
            for numerator,denominator in ((1,3),(1,4),(1,5),(3,5),(4,5)):
                a,b = group[numerator]['median_ms'], group[denominator]['median_ms']
                comparison[f'speedup_{numerator}_over_{denominator}'] = a/b if a and b else ''
            comparisons.append(comparison)
    return summary,windows,comparisons


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--arch',required=True,choices=['70','120'])
    args=p.parse_args()
    summary,windows,comparisons=collect(args.directory,args.arch)
    card={'70':'v100','120':'rtx5090'}[args.arch]
    for name,rows in [('summary',summary),('windows',windows),('speedups',comparisons)]:
        write(args.directory/f'{card}-{name}.csv',rows)
    for r in summary:
        print(r['system'],r['model'],r['route'],r['status'],r['median_ms'],r['peak_MiB'],r['last_observed_peak_before_OOM_MiB'])
