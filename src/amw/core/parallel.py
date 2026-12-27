"""
amw.core.parallel
=================
**Spreads independent pieces of work over the computer's cores.**

Inputs : pieces of work that do not depend on each other (chunks of policies, economic scenarios, dates to value a block at),
         and how many worker processes to use (`-1`: one a core).
Calc   : none of its own. Each worker is a separate copy of Python that keeps to one thread, so that together they fill the
         cores and no more.
Outputs: every piece's result, in the order or under the key it was given: the answer does not depend on how many workers there
         were.

On Windows a run with more than one worker must be called under `if __name__ == "__main__":`.

Upstream  : nothing.
Downstream: `ProjectionEngine.project_segments` (chunks of policies), `AssetProjectionEngine.project_scenarios`, and the best
            estimate, capital, dividend and company runs of `amw.runner`.
Back-trace: `docs/methods.md` (large runs).
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from typing import Any, Callable, Dict, Hashable, Iterator, List, Mapping, Sequence, Tuple

#: What tells the linear algebra library behind numpy how many threads to start.
_THREAD_SETTINGS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
#: What the pieces run in this worker process have kept (`Workers`).
_MEMORY: Dict[Hashable, Any] = {}


def resolve_workers(count: int) -> int:
    """How many worker processes `count` asks for: `-1` is one a core, and at least 1."""
    return max(os.cpu_count() or 1, 1) if count is not None and count < 0 else max(int(count or 1), 1)


@contextmanager
def _one_thread_each() -> Iterator[None]:
    """Worker processes started in this block keep to one thread, unless told otherwise outside."""
    added = [name for name in _THREAD_SETTINGS if name not in os.environ]
    os.environ.update({name: "1" for name in added})
    try:
        yield
    finally:
        for name in added:
            os.environ.pop(name, None)


@contextmanager
def process_pool(count: int, **options: Any) -> Iterator[ProcessPoolExecutor]:
    """`count` worker processes to hand work to (`options` as `ProcessPoolExecutor` takes them)."""
    with _one_thread_each(), ProcessPoolExecutor(max_workers=count, **options) as pool:
        yield pool


def run_all(function: Callable[[Tuple], Any], arguments: Sequence[Tuple], workers: int = 1) -> List[Any]:
    """`function` of each of `arguments`, in order, over up to `workers` processes."""
    count = min(resolve_workers(workers), len(arguments))
    if count < 2:
        return [function(one) for one in arguments]
    with process_pool(count) as pool:
        return list(pool.map(function, arguments))


def _run_piece(piece: Any) -> Any:
    """Worker task: one piece of work of `Workers.run`."""
    return piece.run(_MEMORY)


class Workers:
    """`count` worker processes (`-1`: one a core), or none for 1, for a calculation that comes back
    to them several times. Use it in a `with` block, which ends them. Each takes about 1 GB of
    memory while it projects a thousand policies.

    A piece of work is a small object with a `run(memory)` method. A calculation that is repeated
    (Step D3) hands over the same pieces in the same order each time: the piece in a given place
    always goes to the same worker, so what it leaves in `memory` is there the next time."""

    def __init__(self, count: int = 1) -> None:
        self.count = resolve_workers(count)
        self.memory: Dict[Hashable, Any] = {}
        self._processes: List[ProcessPoolExecutor] = []
        if self.count > 1:
            self._processes = [ProcessPoolExecutor(max_workers=1) for _ in range(self.count)]

    def __enter__(self) -> "Workers":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.memory.clear()
        for process in self._processes:
            process.shutdown(cancel_futures=True)

    def run(self, pieces: Mapping[Hashable, Any]) -> Dict[Hashable, Any]:
        """Every piece's result under its key."""
        if not self._processes or len(pieces) < 2:
            return {key: piece.run(self.memory) for key, piece in pieces.items()}
        with _one_thread_each():
            waiting = {key: self._processes[i % self.count].submit(_run_piece, piece) for i, (key, piece) in enumerate(pieces.items())}
        return {key: result.result() for key, result in waiting.items()}


__all__ = ["Workers", "process_pool", "resolve_workers", "run_all"]
