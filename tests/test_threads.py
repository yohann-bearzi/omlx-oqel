# SPDX-License-Identifier: Apache-2.0
"""More than one thread can run MLX graphs in a process: oMLX's pattern is a
thread per engine, each with its own streams.

Each layout, bit width and lane width has an immutable face. The encoder's
kernel is also shared by the process.
Threads that meet a cold cache together may each build one; the faces are
then equal, so a kernel keyed on a face is the same kernel, and the encoder
kernels are the same Metal. Nothing else is shared: the format has no state,
and the codebook's tables are tuples.
"""

import threading

import mlx.core as mx
import numpy as np
import pytest
from omlx.formats import EncodeContext
from omlx.formats.linear import FormatLinear
from support import face_rows, tensors

from omlx_oqel import FORMAT, encoder, face

BITS = (2, 3, 4)
THREADS = 4


def _encode(fmt, w, d, bits, group=64):
    return fmt.encode_layer(
        w,
        d,
        EncodeContext(
            path="test", is_switch=w.ndim == 3, bits=bits, group_size=group, config={}
        ),
    )


def _together(work):
    """``work(i)`` in THREADS threads released at once: their results."""
    barrier = threading.Barrier(THREADS)
    results, errors = [None] * THREADS, []

    def run(i):
        try:
            barrier.wait()
            results[i] = work(i)
        except BaseException as error:  # noqa: BLE001 - raised below, in the test
            errors.append(error)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    return results


@pytest.mark.parametrize("bits", BITS)
def test_threads_that_meet_a_cold_cache_get_equal_faces(bits):
    layers = [
        FormatLinear("oqel", bits, 64, k, tensors(0, 8, k, bits)) for k in (64, 512)
    ]
    face.dot.cache_clear()

    def lookup(i):
        layer = layers[i % 2]
        return FORMAT.dot(layer, layer.input_dims, 8)

    faces = _together(lookup)
    # Each geometry has one immutable value, even on simultaneous cold lookups.
    assert len(set(faces)) == 2
    assert [f.vpt for f in faces] == [8, 16, 8, 16]
    for i, found in enumerate(faces):
        assert found == lookup(i)


@pytest.mark.parametrize("bits", BITS)
def test_threads_encode_the_same_tensors(bits):
    rng = np.random.RandomState(bits)
    w = rng.standard_normal((16, 256)).astype(np.float32)
    d = rng.uniform(0.1, 2.0, 256).astype(np.float32)

    def encode(i):
        # Each thread builds its own arrays, on its own stream.
        kept = _encode(FORMAT, mx.array(w), mx.array(d), bits, 64)
        return {
            name: np.array(
                tensor.view(mx.uint16) if tensor.dtype == mx.bfloat16 else tensor
            )
            for name, tensor in kept.items()
        }

    encoder._kernel.cache_clear()
    mine = _together(encode)
    want = encode(None)
    for kept in mine:
        assert kept.keys() == want.keys()
        assert all(np.array_equal(kept[name], want[name]) for name in want)


@pytest.mark.parametrize("bits", BITS)
def test_threads_compute_the_same_rows(bits):
    n, k = 16, 640
    layer = FormatLinear("oqel", bits, 64, k, tensors(bits, n, k, bits))
    mx.eval(layer.parameters())
    x = np.random.RandomState(k).standard_normal(k).astype(np.float32)

    def rows(i):
        return np.array(face_rows(layer, mx.array(x)))

    face.dot.cache_clear()
    mine = _together(rows)
    want = rows(None)
    for got in mine:
        assert np.array_equal(got.view(np.uint32), want.view(np.uint32))
