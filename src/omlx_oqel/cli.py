# SPDX-License-Identifier: Apache-2.0
"""``omlx-oqel``: quantize a checkpoint to oQ2eL, oQ3eL or oQ4eL.

It runs oMLX's oQe at the level, with the format: each matrix that oQe has
an importance for, and that oQ gives 2, 3 or 4 bits, is written as oQeL
tensors. Everything else is written as oQe writes it. An N-gram table is
not requantized, and oMLX writes it as it reads it: in BF16, the source's
FP8 values in twice the bytes.

With ``--fit`` it first runs oQe's calibration, then fits the level table
of the level's bits to the matrices oQ offers the format, weighed by that
importance (``sample``, ``fit``), and quantizes in that table: oQ reuses the
calibration, and the checkpoint's record keeps the table.
"""

import argparse
import inspect
import json
import logging
from pathlib import Path

from . import fit, sample
from .format import FORMAT, OQeLFormat

logger = logging.getLogger(__name__)

# The command's options that are oQ's, by the name oQ takes them under.
_OPTIONS = {
    "samples": "imatrix_num_samples",
    "seq_length": "imatrix_seq_length",
    "imatrix_cache": "imatrix_cache_path",
    "preserve_mtp": "preserve_mtp",
    "text_only": "text_only",
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="omlx-oqel",
        description="Quantize a checkpoint to oQ2eL, oQ3eL or oQ4eL with oMLX's oQe.",
        epilog="An N-gram (PLE) table is not requantized; oMLX reads its FP8 shards "
        "as BF16 and writes them so: the same values in twice the bytes.",
    )
    parser.add_argument("model", help="the folder of the source checkpoint")
    parser.add_argument("output", help="the folder to write, which must not exist")
    parser.add_argument(
        "--bits",
        type=int,
        choices=sorted(FORMAT.spec.bits),
        default=4,
        help="the level: 2 for oQ2eL, 3 for oQ3eL, 4 for oQ4eL (default: 4)",
    )
    parser.add_argument(
        "--samples", type=int, help="calibration samples for oQe's importance"
    )
    parser.add_argument("--seq-length", type=int, help="tokens of a calibration sample")
    parser.add_argument(
        "--imatrix-cache",
        help="the file oQe keeps its importance in (default: beside the output, "
        "where the levels of one source share it)",
    )
    parser.add_argument(
        "--preserve-mtp",
        action="store_true",
        default=None,
        help="keep the checkpoint's MTP heads",
    )
    parser.add_argument(
        "--fit",
        action="store_true",
        help="fit the table of --bits to the matrices oQ offers the format first "
        "(default: the tables fitted to Qwen3.8 Flash-Next's)",
    )
    parser.add_argument(
        "--text-only",
        action="store_true",
        default=None,
        help="leave out the vision and audio towers",
    )
    args = parser.parse_args(argv)
    # An option that was not given is left to oQ's own default.
    options = {
        name: getattr(args, option)
        for option, name in _OPTIONS.items()
        if getattr(args, option) is not None
    }
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    fmt = FORMAT
    if args.fit:
        cache = _cache(args.model, args.output, options)
        options["imatrix_cache_path"] = str(cache)
        calibration = _calibrate(args.model, args.bits, options)
        counts = {name: e.counts for name, e in calibration.entries.items()}
        offers = _offers(args.model, args.bits, options)
        pairs = sample.matrices(offers, counts, args.bits)
        fmt = OQeLFormat(fit.refit(FORMAT.spec, pairs, args.bits))
        logger.info(
            "oqel: the %s-bit table fitted to %d matrices: %s",
            args.bits,
            len(pairs),
            json.dumps(fmt.record()["tables"][f"{args.bits}-bit"]),
        )
    _quantize(args.model, args.output, args.bits, fmt, options)


def _cache(model, output, options) -> Path:
    """The file oQe keeps its importance for ``model`` in: the one the
    options name, else the one oQ names beside ``output`` (shared by the
    levels of one source with the same calibration)."""
    from omlx import oq

    cache = options.get("imatrix_cache_path")
    if cache is not None:
        return Path(cache)
    default = inspect.signature(oq.quantize_oq_streaming).parameters
    samples = options.get("imatrix_num_samples", default["imatrix_num_samples"].default)
    length = options.get("imatrix_seq_length", default["imatrix_seq_length"].default)
    name = f"{Path(model).name}-oQe-s{samples}-l{length}.npz"
    return Path(output).parent / ".oqe_imatrix" / name


def _calibrate(model, bits, options):
    """oQe's calibration of ``model`` for the run ``_quantize`` makes with
    ``options``, into its cache, without quantizing: the run then reuses it."""
    from omlx import oq

    settings = {k: v for k, v in options.items() if k != "imatrix_cache_path"}
    return oq.calibrate_oq_streaming(
        model,
        options["imatrix_cache_path"],
        bits,
        preserve_ngram_table=True,
        **settings,
    )


def _offers(model, bits, options) -> list:
    """The matrices the run ``_quantize`` makes with ``options`` offers the
    format, read by oQ after the same calibration (reused) and plan."""
    from omlx import oq

    return list(
        oq.iter_format_offers(model, bits, FORMAT, preserve_ngram_table=True, **options)
    )


def _quantize(model, output, bits, fmt, options) -> None:
    """oQe at ``bits`` in the format ``fmt``: the registered object, or one
    of its class configured with a fitted table."""
    from omlx import oq

    oq.quantize_oq_streaming(
        model,
        output,
        bits,
        enhanced=True,
        quant_format=fmt,
        preserve_ngram_table=True,
        **options,
    )
