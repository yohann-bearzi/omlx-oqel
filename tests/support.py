# SPDX-License-Identifier: Apache-2.0
"""Fixed test data: the same floats on every machine (NumPy's legacy
streams, exact arithmetic), and the references the tests compare with."""

import mlx.core as mx
import numpy as np
from omlx.formats import testing

from omlx_oqel import FORMAT, codebook, encoder


def weights(seed, *shape):
    """Gaussian rows of uneven scale."""
    rng = np.random.RandomState(seed)
    w = rng.standard_normal(shape).astype(np.float32)
    w *= (2.0 ** rng.randint(-3, 4, (*shape[:-1], 1))).astype(np.float32)
    return mx.array(w)


def tailed(seed, *shape):
    """Rows of uneven scale whose weights have heavier tails than a
    Gaussian's (each is the product of two), as a trained matrix's do."""
    rng = np.random.RandomState(seed)
    w = rng.standard_normal(shape) * np.abs(rng.standard_normal(shape))
    w = w.astype(np.float32)
    w *= (2.0 ** rng.randint(-3, 4, (*shape[:-1], 1))).astype(np.float32)
    return mx.array(w)


# The matrices the codec's figures are held to, by name: a matrix or a
# stack, and the importance of its inputs.
SAMPLE = ("gaussian", "tailed", "stack")


def sample(name):
    return {
        "gaussian": lambda: (weights(1, 64, 512), importance(2, 512)),
        "tailed": lambda: (tailed(3, 32, 640), importance(4, 640)),
        "stack": lambda: (weights(1, 3, 16, 256), importance(2, 3, 256)),
    }[name]()


# The codec study's fitted tables (docs/codec-study.md, section 4): weighted
# Lloyd over Qwen3.8 Flash-Next's routed experts, with the E2M5 byte, before
# the grid.
FITTED = {
    2: (
        -1.3071648129355165,
        -0.2400320489096534,
        0.6533462724938135,
        1.9431572764771863,
    ),
    3: (
        -3.549727048293461,
        -2.090301522709486,
        -1.0624931738119747,
        -0.17361485152438358,
        0.7645998973166195,
        1.847838444295333,
        3.2039231387106186,
        4.964865091790376,
    ),
    4: (
        -9.198897078856403,
        -6.999703517908425,
        -5.482029833118746,
        -4.179928830570747,
        -3.0554362795652334,
        -2.0577902373378647,
        -1.1366543886619127,
        -0.21263044794652142,
        0.753421554427066,
        1.79123938258989,
        2.9089956439537974,
        4.117508123685928,
        5.429766937895034,
        6.838970099250138,
        8.403745568883975,
        10.590923551372027,
    ),
}


def cubic(bits):
    """The prototype's levels: u + r u^3, u from -(2^(bits-1) - 1), with r
    0, 0.012 and 0.0045 at 2, 3 and 4 bits."""
    ratio = {2: 0.0, 3: 0.012, 4: 0.0045}[bits]
    zero = (1 << (bits - 1)) - 1
    return tuple(u + ratio * u**3 for u in range(-zero, zero + 2))


def top_level(bits, fmt=FORMAT):
    """The largest level in magnitude of ``fmt``'s table (the default's)."""
    return max(map(abs, fmt.spec.levels(bits)))


def largest_for(row_scale, bits, fmt=FORMAT):
    """A float32 weight that, as a row's largest, gives the row the scale
    ``row_scale`` exactly in ``fmt`` (the default): the encoder's row scale
    is that weight times HEADROOM / (top level * top magnitude), in float32."""
    top = top_level(bits, fmt) * codebook.MAGNITUDES[-1]
    factor = np.float32(encoder.HEADROOM / top)
    want = np.float32(row_scale)
    value = np.float32(want / factor)
    for _ in range(64):
        if value * factor == want:
            return float(value)
        value = np.nextafter(value, np.float32(np.inf) if value * factor < want else 0)
    raise ValueError(f"no float32 weight gives the row scale {row_scale}")


def importance(seed, *shape):
    """Positive and uneven, with a few inputs that never fired."""
    rng = np.random.RandomState(seed)
    d = rng.uniform(0.05, 4.0, shape).astype(np.float32)
    d[..., ::37] = 0.0
    return mx.array(d)


def weighted_error(w, decoded, d):
    """sum d (w - decoded)^2 / sum d w^2, in float64."""
    w = np.array(w.astype(mx.float32), dtype=np.float64)
    decoded = np.array(decoded, dtype=np.float64)
    d = np.maximum(np.array(d, dtype=np.float64), 1e-8)
    if d.ndim == 2:
        d = d[:, None, :]
    return float((d * (w - decoded) ** 2).sum() / (d * w**2).sum())


def tensors(seed, n, k, bits, stack=()):
    """A matrix's tensors (or a stack's) of any codes, any scale byte and
    row scales that are no powers of two (each carries the scale bytes'
    2^15)."""
    rng = np.random.RandomState(seed)
    lead = (*stack, n)
    weight = rng.randint(0, 1 << 32, (*lead, k * bits // 32), dtype=np.uint64)
    scales = rng.randint(0, 256, (*lead, k // codebook.GROUP)).astype(np.uint8)
    # Every byte is met, whatever the draw.
    flat = scales.reshape(-1)
    flat[: min(256, flat.size)] = rng.permutation(256)[: flat.size]
    row_scales = rng.uniform(0.5, 2.0, lead) * 2.0 ** (rng.randint(-6, 7, lead) + 15)
    return {
        "codes": mx.array(weight.astype(np.uint32)),
        "group_scales": mx.array(scales),
        "row_scales": mx.array(row_scales.astype(np.float32)).astype(mx.bfloat16),
    }


def reference(kept, bits, fmt=FORMAT):
    """The weights of ``kept``, read code by code from the bitstream with
    Python integers: the float32 level (of ``fmt``'s table) times the
    product of the group's scale and the row's."""
    weight = np.array(kept["codes"])
    scales, row_scales = np.array(kept["group_scales"]), np.array(
        kept["row_scales"].astype(mx.float32)
    )
    k = weight.shape[-1] * 32 // bits
    levels = np.array(fmt.spec.levels(bits), dtype=np.float32)
    byte = np.array(codebook.SCALES, dtype=np.float32)
    out = np.empty((*weight.shape[:-1], k), dtype=np.float32)
    for row in np.ndindex(*weight.shape[:-1]):
        stream = int.from_bytes(weight[row].astype("<u4").tobytes(), "little")
        code = [(stream >> (bits * j)) & ((1 << bits) - 1) for j in range(k)]
        group = np.repeat(byte[scales[row]], codebook.GROUP)
        out[row] = levels[code] * (group * row_scales[row])
    return out


def decoded(layer, fmt=FORMAT):
    """A format layer's weights, through the format's decode."""
    kept = {name: layer[name] for name in (fmt.codes_name, *fmt.tensors)}
    return fmt.decode(kept, layer.bits, layer.group_size)


def face_rows(layer, x, rows=None, packs=(4, 0), fmt=FORMAT):
    """The first ``rows`` rows of a layer's tensors (all of a matrix's by
    default; a stack's follow one another) against the vector ``x``, through
    the face ``fmt`` gives the layer, in oMLX's row skeleton."""
    face = fmt.dot(layer, layer.input_dims, layer.output_dims)
    operands = [layer[name] for name in (fmt.codes_name, *face.tensors)]
    return testing.dot_rows(face, operands, x, rows or layer.output_dims, packs)


def bits(a):
    """A float array's bits."""
    return a.view(mx.uint32 if a.dtype == mx.float32 else mx.uint16)


def rel_l2(y, ref):
    """||y - ref|| / max(||ref||, 1e-30) in float32."""
    y = y.astype(mx.float32).reshape(-1)
    ref = ref.astype(mx.float32).reshape(-1)
    return float(
        (mx.linalg.norm(y - ref) / mx.maximum(mx.linalg.norm(ref), 1e-30)).item()
    )


def assert_c2(got, base, ref):
    """Numerics contract C2 (specs/numerics-contract.md): finite output with
    rel_l2(got, ref) <= 1.05 * rel_l2(base, ref) + 1e-6 against the float32
    reference on the same decoded weights."""
    assert (
        got.shape == base.shape == ref.shape
    ), f"C2 shape mismatch: {got.shape} vs {base.shape} vs {ref.shape}"
    assert bool(
        mx.all(mx.isfinite(got.astype(mx.float32))).item()
    ), "C2 failed: non-finite output"
    assert bool(
        mx.all(mx.isfinite(base.astype(mx.float32))).item()
    ), "C2 failed: non-finite baseline"
    assert bool(
        mx.all(mx.isfinite(ref.astype(mx.float32))).item()
    ), "C2 failed: non-finite reference"
    rn, rb = rel_l2(got, ref), rel_l2(base, ref)
    limit = 1.05 * rb + 1e-6
    assert rn <= limit, f"C2 rel_l2 {rn:.6e} > 1.05 * {rb:.6e} + 1e-6 ({limit:.6e})"


LINEAR_DOT_PROOFS = frozenset({"format_linear"})
LINEAR_TILE_PROOFS = frozenset({"format_linear_tile_nax", "format_linear_tile_steel"})
SWITCH_DOT_PROOFS = frozenset({"format_switch_linear"})
SWITCH_TILE_PROOFS = frozenset({"format_switch_tile_nax", "format_switch_tile_steel"})


def _matches_proof(key, routes, face_prefix):
    return key[0] in routes and (
        face_prefix is None or getattr(key[1], "key", "").startswith(face_prefix)
    )


def assert_no_failed_proofs(proofs):
    """Fail if any proof in ``proofs`` failed or retired."""
    failed = [key for key, proof in proofs.items() if proof.failed]
    assert not failed, f"compiled format kernel proof failed: {failed}"


def assert_proof_ran(
    proofs, routes, *, face_prefix=None, label="format kernel", executed=False
):
    """Fail if any proof in ``proofs`` failed/retired, if no matching proof on
    ``routes`` ran, or if any matching proof on ``routes`` stayed unrun.

    When ``executed`` is true, every matching proof must also have recorded a
    compiled graph in ``proof.graphs`` (not merely a load-time ``Proof.ran``
    warm-up entry)."""
    assert_no_failed_proofs(proofs)
    matched = [
        (key, proof)
        for key, proof in proofs.items()
        if _matches_proof(key, routes, face_prefix)
    ]
    summary = [
        (
            (k[0], getattr(k[1], "key", None), bool(p.ran), bool(p.graphs), p.failed)
            if executed
            else (k[0], getattr(k[1], "key", None), bool(p.ran), p.failed)
        )
        for k, p in matched
    ]
    assert matched and all(
        proof.ran and (not executed or bool(proof.graphs)) and not proof.failed
        for _, proof in matched
    ), f"{label} did not prove every kernel on {sorted(routes)} (matched: {summary})"


def assert_no_proof_ran(
    proofs, routes, *, face_prefix=None, label="fallback", executed_only=False
):
    """Fail if any proof in ``proofs`` failed/retired, or if any matching proof
    on ``routes`` ran (e.g. a silent retirement to Dot).

    When ``executed_only`` is true, allow load-time ``Proof.ran`` warm-up
    entries while still failing if any matching proof executed a compiled
    graph (non-empty ``proof.graphs``)."""
    assert_no_failed_proofs(proofs)
    ran = [
        key
        for key, proof in proofs.items()
        if _matches_proof(key, routes, face_prefix)
        and (bool(proof.graphs) if executed_only else bool(proof.ran))
    ]
    assert not ran, f"unexpected {label} proof ran: {ran}"
