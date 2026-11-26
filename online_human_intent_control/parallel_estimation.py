"""Persistent CPU partitions of the unchanged estimator, with synchronous updates."""
from __future__ import annotations

from dataclasses import fields
import multiprocessing as mp
import traceback

import numpy as np

try:
    from ..refine_offline_human_intent_estimation.registry import create
    from ..refine_offline_human_intent_estimation.data import ObservableStep
    from ..refine_offline_human_intent_estimation.methods.estimators import Estimate
except ImportError:
    from refine_offline_human_intent_estimation.registry import create
    from refine_offline_human_intent_estimation.data import ObservableStep
    from refine_offline_human_intent_estimation.methods.estimators import Estimate


def _worker(connection, method, size, dt, spec):
    try:
        estimator = create(method, size, dt, spec)
        connection.send((True, None))
        while True:
            command, value = connection.recv()
            if command == "close":
                break
            if command == "reset":
                estimator.reset(value)
                result = None
            else:
                result = estimator.update(value)
            connection.send((True, result))
    except EOFError:
        pass
    except BaseException:
        connection.send((False, traceback.format_exc()))
    finally:
        connection.close()


class ParallelEstimator:
    """An estimator per contiguous partition; spawn never inherits a live simulator."""
    def __init__(self, method, size, dt, spec, workers):
        self.partitions = np.array_split(np.arange(size), min(workers, size))
        self.connections, self.processes = [], []
        context = mp.get_context("spawn")
        try:
            for ids in self.partitions:
                parent, child = context.Pipe()
                process = context.Process(target=_worker, args=(child, method, len(ids), dt, spec), daemon=True)
                process.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
            self._receive()
        except BaseException:
            self.close()
            raise

    def _receive(self):
        results = []
        for connection, process in zip(self.connections, self.processes):
            if not connection.poll(120):
                raise RuntimeError(f"Estimator worker timeout (alive={process.is_alive()})")
            ok, result = connection.recv()
            if not ok:
                raise RuntimeError("Estimator worker failed:\n" + result)
            results.append(result)
        return results

    def reset(self, env_ids=None):
        for ids, connection in zip(self.partitions, self.connections):
            local = None if env_ids is None else np.flatnonzero(np.isin(ids, env_ids))
            connection.send(("reset", local))
        self._receive()

    def update(self, observation):
        for ids, connection in zip(self.partitions, self.connections):
            sample = ObservableStep(**{field.name: getattr(observation, field.name)[ids] for field in fields(observation)})
            connection.send(("update", sample))
        results = self._receive()
        diagnostics = {key: np.concatenate([result.diagnostics[key] for result in results])
                       for key in results[0].diagnostics}
        return Estimate(np.concatenate([r.estimate for r in results]),
                        np.concatenate([r.raw for r in results]), diagnostics)

    def close(self):
        for connection in self.connections:
            try:
                connection.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in self.processes:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
        for connection in self.connections:
            connection.close()
        self.connections, self.processes = [], []
