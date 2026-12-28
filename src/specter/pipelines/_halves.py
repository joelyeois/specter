"""
The two half-sets of a refinement, each spread over any number of devices.

A refinement fits groups of particles that share no parameter, so a half's
particles are dealt out in whole groups, one process per device. The processes
meet only where the halves do: each sends what it found, the shares of a half
are put together, and the parent answers with what both halves decide.
"""

from __future__ import annotations

import multiprocessing
import warnings
from collections.abc import Callable, Sequence
from types import TracebackType
from typing import Any, Literal

import numpy as np

from specter.devices import parse_device, resolve_available_device

#: The half-sets, in the order everything here is kept in.
HALVES: tuple[Literal["A"], Literal["B"]] = ("A", "B")


def half_devices(devices: Sequence[str]) -> tuple[list[str], list[str]]:
    """
    The devices halfsets A and B run on: alternate entries of the pool.

    A takes ``devices[0::2]`` and B ``devices[1::2]``, so two devices give
    one each and eight give four each; an odd pool gives A the extra one.
    One device is shared, both halves then running on it.

    Parameters
    ----------
    devices : sequence of str
        The pool, as `specter.devices.DeviceSpec.devices` spells it.

    Returns
    -------
    tuple of list of str
        A's devices and B's.
    """
    devices = list(devices)
    if len(devices) < 2:
        return devices, devices
    return devices[0::2], devices[1::2]


def deal(groups: np.ndarray, shares: int) -> list[np.ndarray]:
    """
    Split particles into shares of about equal size, keeping groups whole.

    Parameters
    ----------
    groups : numpy.ndarray
        The group of each particle, shape (N,).
    shares : int
        How many shares to make. Fewer come back when there are fewer groups.

    Returns
    -------
    list of numpy.ndarray
        The places of each share's particles in `groups`, ascending.
    """
    _, which, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    shares = min(shares, len(sizes))
    load, owner = np.zeros(shares, dtype=np.int64), np.empty(len(sizes), dtype=np.int64)
    # The largest first, each to the share that has least.
    for group in np.argsort(-sizes, kind="stable"):
        owner[group] = np.argmin(load)
        load[owner[group]] += sizes[group]
    share = owner[which.reshape(-1)]
    return [np.flatnonzero(share == i) for i in range(shares)]


def _merged(values: Sequence[Any]) -> Any:
    """One value from those of a half's processes, by what kind of value it is."""
    first = values[0]
    if len(values) == 1:
        return first
    if isinstance(first, np.ndarray):
        return np.concatenate(values)
    if isinstance(first, dict):
        return {k: _merged([v[k] for v in values]) for k in first}
    if isinstance(first, list):  # the record of each stage
        return [_merged_stage(stage) for stage in zip(*values, strict=True)]
    return max(values)


def _merged_stage(stages: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """A stage's record over a half: its slowest time, all its unfinished groups."""
    how: dict[str, Callable[[list[Any]], Any]] = {
        "stage": lambda v: v[0],
        "seconds": max,
        "rms_step": max,
        "unconverged": sum,
    }
    return {
        k: how.get(k, lambda v: float(np.mean(v)))([s[k] for s in stages])
        for k in stages[0]
    }


class HalfWorkers:
    """
    The processes of both halves, and the messages between them and the parent.

    Used as a context manager, which ends the processes on leaving.

    Parameters
    ----------
    target : callable
        Run in each process as ``target(half, label, device, places, pipe,
        *args)``: ``half`` is ``"A"`` or ``"B"``, ``label`` names the process to
        the user, and ``places`` are its particles, counted within the half. It
        sends tuples whose first entry is a name, or ``("error", traceback)``.
    device : str
        The ``device`` setting.
    groups : sequence of numpy.ndarray
        For A and B, the group of each of the half's particles.
    args : tuple
        Passed on to `target`.
    """

    def __init__(
        self,
        target: Callable[..., None],
        device: str,
        groups: Sequence[np.ndarray],
        args: tuple[Any, ...],
    ) -> None:
        context = multiprocessing.get_context("spawn")
        self._halves: list[list[tuple[Any, Any, str]]] = []
        pool = parse_device(resolve_available_device(device)).devices
        for half, devices, members in zip(
            HALVES, half_devices(pool), groups, strict=True
        ):
            shares = deal(members, len(devices))
            if len(shares) < len(devices):
                warnings.warn(
                    f"half {half} has {len(shares)} group(s) to refine, each on one "
                    f"device, so {len(devices) - len(shares)} of its "
                    f"{len(devices)} devices are not used.",
                    stacklevel=2,
                )
            workers = []
            for i, places in enumerate(shares):
                label = f"half {half}" + (f"{i + 1}" if len(shares) > 1 else "")
                here, there = context.Pipe()
                process = context.Process(
                    target=target, args=(half, label, devices[i], places, there, *args)
                )
                process.start()
                there.close()  # so that a dead worker reads as end-of-file here
                workers.append((here, process, label))
            self._halves.append(workers)

    def __enter__(self) -> HalfWorkers:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        workers = [worker for half in self._halves for worker in half]
        for pipe, _, _ in workers:
            pipe.close()  # a process still waiting for a message ends here
        for _, process, _ in workers:
            process.join(timeout=30 if process.exitcode is None else 0)
            if process.is_alive():
                process.terminate()

    def gather(self) -> list[tuple[Any, ...]]:
        """The next message of each half, its processes' answers put together."""
        found = []
        for half in self._halves:
            messages = [receive(*worker) for worker in half]
            found.append(tuple(_merged(v) for v in zip(*messages, strict=True)))
        return found

    def send(self, to_a: Any, to_b: Any) -> None:
        """Send one message to all of half A's processes, another to all of B's."""
        for half, message in zip(self._halves, (to_a, to_b), strict=True):
            for pipe, _, _ in half:
                pipe.send(message)


def receive(pipe: Any, process: Any, label: str) -> tuple[Any, ...]:
    """A process's next message; raises when it failed or died."""
    while not pipe.poll(5.0):
        if not process.is_alive() and not pipe.poll(0):
            raise RuntimeError(
                f"{label} exited with code {process.exitcode} before finishing."
            )
    try:
        message = pipe.recv()
    except EOFError as exc:
        raise RuntimeError(f"{label} exited before finishing.") from exc
    if message[0] == "error":
        raise RuntimeError(f"{label} failed:\n{message[1]}")
    return tuple(message[1:])
