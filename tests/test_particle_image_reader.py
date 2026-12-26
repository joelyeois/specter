"""`read_particle_images`: order, values, and one copy of the images in memory."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import mrcfile
import numpy as np
import pytest
import torch

from specter.io import read_particle_images


def _stack(path: Path, n: int, box: int, dtype: type, seed: int) -> np.ndarray:
    data = np.random.default_rng(seed).normal(size=(n, box, box)).astype(dtype)
    with mrcfile.new(path) as mrc:
        mrc.set_data(data)
        mrc.set_image_stack()
    return data


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_images_come_in_the_order_asked_for(tmp_path: Path, dtype: type):
    a, b = tmp_path / "a.mrcs", tmp_path / "b.mrcs"
    first, second = _stack(a, 6, 8, dtype, 0), _stack(b, 4, 8, dtype, 1)
    refs = [(str(b), 3), (str(a), 5), (str(a), 0), (str(b), 1), (str(a), 5)]
    images = read_particle_images(refs)
    expected = np.stack([second[3], first[5], first[0], second[1], first[5]])
    assert images.dtype == torch.float32
    np.testing.assert_array_equal(images.numpy(), expected.astype(np.float32))
    images.mul_(2)  # owned and writable, not a view of the file


_PEAK = """
import sys
from specter.io import read_particle_images
def peak():
    # Not ru_maxrss, which a child process inherits from its parent.
    lines = open("/proc/self/status").read().splitlines()
    return 1024 * int(next(l for l in lines if l.startswith("VmHWM")).split()[1])
read_particle_images([(sys.argv[1], 0)])
before = peak()
images = read_particle_images([(sys.argv[1], i) for i in range(int(sys.argv[2]))])
print((peak() - before) / (4 * images.numel()))
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_the_images_are_held_once(tmp_path: Path):
    """The process's own peak: an allocation in torch escapes tracemalloc."""
    path = tmp_path / "a.mrcs"
    # float16 on disk, so that the mapped file adds half the images' size at most.
    _stack(path, 300, 512, np.float16, 0)
    run = subprocess.run(
        [sys.executable, "-c", _PEAK, str(path), "300"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert float(run.stdout.split()[-1]) < 2.0


def test_images_of_different_sizes_are_refused(tmp_path: Path):
    a, b = tmp_path / "a.mrcs", tmp_path / "b.mrcs"
    _stack(a, 2, 8, np.float32, 0)
    _stack(b, 2, 16, np.float32, 1)
    with pytest.raises(ValueError, match="not the"):
        read_particle_images([(str(a), 0), (str(b), 0)])
