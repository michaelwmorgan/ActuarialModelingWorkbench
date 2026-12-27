"""
What these tests prove: work spread over processes gives what one process gives, in the same order;
a piece of work finds what it left the time before; and every reader of the repository's files starts
from the same folder.
"""

import os
from dataclasses import dataclass

import pytest

from amw.core import Workers, inputs_root, process_pool, repo_root, resolve_workers, run_all


def _square(arguments):
    return arguments[0] ** 2


def _threads(_):
    return os.environ.get("OMP_NUM_THREADS")


@dataclass(frozen=True)
class _Visit:
    """Counts how often its place has been visited in the process it runs in."""

    place: int

    def run(self, memory):
        memory[self.place] = memory.get(self.place, 0) + 1
        return self.place, memory[self.place]


def test_how_many_workers():
    assert resolve_workers(1) == resolve_workers(0) == 1 and resolve_workers(6) == 6
    assert resolve_workers(-1) == os.cpu_count()


@pytest.mark.parametrize("workers", [1, 3])
def test_results_come_back_in_order(workers):
    assert run_all(_square, [(n,) for n in range(9)], workers) == [n**2 for n in range(9)]


@pytest.mark.parametrize("workers", [1, 2])
def test_a_repeated_piece_finds_what_it_left(workers):
    pieces = {f"piece {n}": _Visit(n) for n in range(5)}
    with Workers(workers) as pool:
        first, second = pool.run(pieces), pool.run(pieces)
    assert list(first) == list(pieces)
    assert first == {f"piece {n}": (n, 1) for n in range(5)} and second == {f"piece {n}": (n, 2) for n in range(5)}


def test_each_worker_keeps_to_one_thread(monkeypatch):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    with process_pool(1) as pool:
        assert pool.submit(_threads, None).result() == "1"
    assert "OMP_NUM_THREADS" not in os.environ                                      # this process is left as it was


def test_where_the_files_are():
    assert (repo_root() / "src" / "amw").is_dir() and inputs_root() == repo_root() / "inputs"
    for folder in ("assumptions", "companies", "economic", "model_points", "tables"):
        assert (inputs_root() / folder).is_dir(), folder
