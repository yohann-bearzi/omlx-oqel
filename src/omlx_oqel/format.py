# SPDX-License-Identifier: Apache-2.0
"""The oQeL quant format, as oMLX's format contract asks for one."""

import mlx.core as mx
from omlx.formats import EncodeContext, QuantFormat

from . import codebook, encoder, face, refine


class OQeLFormat(QuantFormat):
    """The format in one layout, ``spec``: its level tables. The object oMLX
    registers has the default layout's; ``accept`` gives a checkpoint's."""

    mode = "oqel"
    codes_name = "codes"
    tensors = ("group_scales", "row_scales")
    contract = face.CONTRACT

    def __init__(self, spec: codebook.Layout = codebook.DEFAULT):
        self._spec = spec

    @property
    def spec(self) -> codebook.Layout:
        return self._spec

    def record(self) -> dict:
        """What a checkpoint written in this layout keeps of it."""
        return self._spec.record()

    def accept(self, record) -> "OQeLFormat":
        """The format that reads a checkpoint of ``record``: a new object in
        the layout the record holds. A ValueError, in words, for a record
        this package cannot read."""
        return OQeLFormat(codebook.Layout.read(record))

    def can_refine(self, k, n, bits, group_size) -> bool:
        """A matrix this layout runs can have its codes refined."""
        return self.layout(k, n, bits, group_size) is not None

    def refine(self, w, tensors, hessian, bits, group_size):
        """The tensors with codes refined against the shrunk Gram, or None
        where this layout does not run the matrix."""
        if self.layout(int(w.shape[-1]), int(w.shape[-2]), bits, group_size) is None:
            return None
        return refine.refine(w, tensors, hessian, bits, self._spec.levels(bits))

    def layout(self, k, n, bits, group_size):
        """Codes of 2, 3 or 4 bits in whole 32-bit words per row, for an N
        of whole tiles of 8 outputs: what oMLX's launches take. Any other
        matrix, an empty one included, is left to oQ, which writes it affine:
        in the format it would be decoded whole at every call. The groups are
        the format's own 16: ``group_size`` is oQ's, and is not read."""
        if bits not in self.spec.bits or k <= 0 or n <= 0 or k % 32 or n % 8:
            return None
        return {
            "codes": ((n, k * bits // 32), mx.uint32),
            "group_scales": ((n, k // codebook.GROUP), mx.uint8),
            "row_scales": ((n,), mx.bfloat16),
        }

    def encode_layer(self, w, importance, context: EncodeContext):
        """The matrices that ``layout`` lays out, fitted with oQe's
        importance; None for the others, which oQ then writes itself."""
        bits, group_size = context.bits, context.group_size
        if (
            w.ndim < 2
            or w.size == 0
            or self.layout(w.shape[-1], w.shape[-2], bits, group_size) is None
        ):
            return None
        return encoder.encode(w, importance, bits, self.spec.levels(bits))

    def decode(self, tensors, bits, group_size):
        return codebook.decode(
            tensors["codes"],
            tensors["group_scales"],
            tensors["row_scales"],
            bits,
            self.spec,
        )

    def _has_face_layout(self, layer, k, n):
        """Both Metal readers need the declared geometry and device-backed operands."""
        layout = self.layout(k, n, layer.bits, layer.group_size)
        if layout is None:
            return False
        for name, (shape, dtype) in layout.items():
            tensor = layer[name]
            if (
                tensor.dtype != dtype
                or tensor.shape[-len(shape) :] != shape
                or tensor.size < 8
            ):
                return False
        return True

    def dot(self, layer, k, n):
        """The face of the layer's bits, for a matrix (or a stack of them)
        kept as ``layout`` states. None for another one, and for tensors of
        fewer than 8 elements, which MLX binds as constants: a matrix laid out
        has 8 rows or more, a stack of no matrices none."""
        if not self._has_face_layout(layer, k, n):
            return None
        return face.dot(layer.bits, self.spec, 16 if k % 512 == 0 else 8)

    def tile(self, layer, k, n):
        if not self._has_face_layout(layer, k, n):
            return None
        return face.tile(layer.bits, self.spec)


FORMAT = OQeLFormat()
