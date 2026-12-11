"""Build, prepare and run the unified Medium runtime from one project entry."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def command(arguments):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument('action', choices=('build', 'prepare', 'prepare-fixed-grid', 'run'))
    # Each implementation owns its detailed options and --help output.
    action, remaining = parser.parse_known_args(arguments)
    if action.action == 'build':
        return [sys.executable, str(ROOT/'build_unified.py'), '--md-graph', *remaining]
    if action.action == 'prepare':
        return [sys.executable, str(ROOT/'prepare.py'), '--unified-medium', *remaining]
    if action.action == 'prepare-fixed-grid':
        return [sys.executable, str(ROOT/'prepare_fixed_grid.py'), *remaining]
    if not any(x.split('=', 1)[0] == '--preset' for x in remaining):
        remaining += ['--preset', str(ROOT/'presets/unified-medium-a100-fp32.json')]
    return [sys.executable, str(ROOT/'run_unified.py'), *remaining]


def main():
    if len(sys.argv) == 1 or sys.argv[1] in ('-h', '--help'):
        print(__doc__)
        print('Usage: python lammps/unified.py {build,prepare,prepare-fixed-grid,run} [options]')
        print('  build    Compile one binary with optional pair and NVE MD Graph support.')
        print('  prepare  Generate the row-aware Medium CUDA module bundle.')
        print('  prepare-fixed-grid  Build the experimental 4096-point candidate from a base bundle.')
        print('  run      Use the selected preset; --replay off|pair|md (default: off).')
        print('Use ACTION --help for its native options; run also accepts --replay.')
        return
    env = dict(os.environ)
    source = str(ROOT.parent/'src')
    env['PYTHONPATH'] = source + (os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    raise SystemExit(subprocess.run(command(sys.argv[1:]), env=env).returncode)


if __name__ == '__main__':
    main()
