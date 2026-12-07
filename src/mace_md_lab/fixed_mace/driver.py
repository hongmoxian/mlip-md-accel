"""Fixed-cell Verlet neighbor maintenance and packed energy, force and stress output."""
import numpy as np
import torch
from ase.stress import full_3x3_to_voigt_6_stress

from ..candidate_schedule import ScheduledRunner
from ..runtime import evaluate_prepared


class FixedCellRunner(ScheduledRunner):
    def __init__(self, atoms, calculator, layout, stress, stack):
        super().__init__(atoms, calculator, 0.15, layout, True, 1.0)
        self.stress = stress
        self.host_macro = self.host_micro = None
        self.halfheight = 0.5 / np.linalg.norm(np.linalg.inv(self._cell), axis=0).max()
        self.covered = self._conservative_bound
        try:
            from .host_neighbors import CandidatePool, covered
        except ImportError:
            # Source-only installs can use the upstream periodic neighbor search.
            return
        self.covered = covered
        pool = CandidatePool(self._neighbor_search)
        stack.callback(pool.close)
        self._neighbor_search = pool

    @staticmethod
    def _conservative_bound(x, ref, cutoff, skin, halfheight):
        distance = np.linalg.norm(x-ref, axis=1).max()
        margin = 64*np.finfo(float).eps*(1 + cutoff + np.abs(x).max())
        return 2*distance + margin < skin and distance + margin < halfheight

    def _action(self, pos):
        if self.host_macro is None:
            return 2
        args = (self.cutoff, self.macro_extension, self.halfheight)
        if not self.covered(self.now, self.host_macro, *args):
            return 2
        return int(not self.covered(self.now, self.host_micro, self.cutoff,
                                    self.micro_skin, self.halfheight))

    def reset(self):
        self.host_macro = self.host_micro = self._reference = None

    def _model_outputs(self, batch):
        e, f = evaluate_prepared(self.calculator, batch)
        return torch.cat((e.reshape(1), f.reshape(-1), self.stress["tensor"].reshape(9)))

    def packed_efs(self, positions):
        if torch.is_tensor(positions):
            positions = positions.detach().cpu().numpy()
        self.now = np.ascontiguousarray(positions, dtype=np.float64)
        if self.now.shape != self.positions.shape or not np.isfinite(self.now).all():
            raise ValueError("positions must be finite and match the initial atom count")
        if self._batch is not None and self._action(None) == 0:
            self._batch["positions"].copy_(torch.from_numpy(self.now), non_blocking=True)
            self.certificate_hits += 1
        else:
            refresh, rebuild = self.edge_refreshes, self.rebuilds
            self.prepare(self.now)
            if self.edge_refreshes != refresh:
                self.host_micro = self.now.copy()
                if self.rebuilds != rebuild:
                    self.host_macro = self.host_micro
        if self._graph is None:
            current = torch.cuda.current_stream(self.device)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._model_outputs(self._batch)
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self._out = self._model_outputs(self._batch)
            self._graph = graph
            self._captures += 1
        self._graph.replay()
        self._replays += 1
        host = self._out.cpu().numpy()
        return float(host[0]), host[1:-9].reshape(-1, 3), full_3x3_to_voigt_6_stress(host[-9:].reshape(3, 3))
