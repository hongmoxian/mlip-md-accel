"""Integration audit must reject missing kicks and mislabeled MD states."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'lammps'))
from qualify_md_graph import integration_error, trajectory_error, read_states


def state(advanced=True):
    header = dict(neighbor_rebuild=0, advanced=int(advanced), replayed=int(advanced),
                  captured=0, dt_ps=.5, ftm2v=2., energy=1.,
                  pxx=0., pyy=0., pzz=0., pxy=0., pxz=0., pyz=0., lx=10., ly=10., lz=10.)
    # F=(2,0,0), m=1, v_before=(0,1,0); a half kick adds (1,0,0).
    row = [1, 1, 0, 0, 0, 2, 0, 0, 0, 1, 0]
    row += [2, 1, 0, 1, .5, 0] if advanced else [1, 1, 0, 0, 0, 0]
    return {1: (header, np.array([row+[1]], dtype=float))}


class MDGraphAuditTest(unittest.TestCase):
    def test_regular_half_kick_and_graph_two_half_kicks(self):
        for advanced in (False, True):
            self.assertTrue(integration_error(state(advanced))['passed'])

    def test_missing_half_kick_is_rejected(self):
        states = state()
        states[1][1][0, 11] = 1
        self.assertFalse(integration_error(states)['passed'])

    def test_missing_position_advance_is_rejected(self):
        states = state()
        states[1][1][0, 14:17] = 0
        self.assertFalse(integration_error(states)['passed'])

    def test_rebuild_cannot_claim_advanced_graph(self):
        states = state()
        states[1][0]['neighbor_rebuild'] = 1
        with self.assertRaisesRegex(ValueError, 'Neighbor-rebuild'):
            integration_error(states)

    def test_invalid_logged_mass_is_rejected_before_equation_check(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            header, data = state()[1]
            data[0, 17] = 0
            with (root/'md-state-1.txt').open('w') as stream:
                stream.write('# '+' '.join(str(x) for x in header.values())+'\n')
                # Two rows avoid numpy's one-row special case in this reader.
                second = data.copy()
                second[0, 0] = 2
                np.savetxt(stream, np.concatenate((data, second)))
            with self.assertRaisesRegex(ValueError, 'nonpositive masses'):
                read_states(root)

    def test_periodic_images_pass_but_stale_trajectory_fails(self):
        original, shifted = state(), state()
        shifted[1][1][0, 2] += 10
        self.assertTrue(trajectory_error(original, shifted)['passed'])
        shifted[1][1][0, 2] += .01
        self.assertFalse(trajectory_error(original, shifted)['passed'])


if __name__ == '__main__':
    unittest.main()
