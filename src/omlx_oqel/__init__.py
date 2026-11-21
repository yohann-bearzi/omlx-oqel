# SPDX-License-Identifier: Apache-2.0
"""oQeL: Lloyd-codebook quant formats for oMLX (oQ2eL, oQ3eL, oQ4eL).

oMLX loads ``FORMAT`` through the ``omlx.quant_formats`` entry point of the
installed package: nothing here registers it.
"""

from .format import FORMAT, OQeLFormat

__all__ = ["FORMAT", "OQeLFormat"]
