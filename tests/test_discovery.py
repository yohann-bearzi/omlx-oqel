# SPDX-License-Identifier: Apache-2.0
"""oMLX finds the format because the package is installed."""

import subprocess
import sys
from importlib.metadata import entry_points, version

from omlx import formats

import omlx_oqel


def test_the_installed_package_declares_the_entry_point():
    (entry,) = (
        entry
        for entry in entry_points(group=formats.ENTRY_POINT_GROUP)
        if entry.name == "oqel"
    )
    assert entry.value == "omlx_oqel:FORMAT"
    assert entry.dist.name == "omlx-oqel"


def test_omlx_registers_the_format_from_the_entry_point():
    fmt = formats.get("oqel")
    assert fmt is omlx_oqel.FORMAT
    # Only a format that an entry point registered has an origin.
    assert formats.origin("oqel") == f"omlx-oqel {version('omlx-oqel')}"
    assert (fmt.mode, fmt.tensors) == ("oqel", ("group_scales", "row_scales"))
    assert formats.OLDEST_CONTRACT <= fmt.contract == 1 <= formats.CONTRACT


def test_a_process_that_never_imports_the_package_has_the_format():
    script = (
        "import sys\n"
        "from omlx import formats\n"
        "assert 'omlx_oqel' not in sys.modules\n"
        "fmt = formats.get('oqel')\n"
        "assert type(fmt).__name__ == 'OQeLFormat', fmt\n"
        "assert fmt is sys.modules['omlx_oqel'].FORMAT\n"
        "print(formats.origin('oqel'))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == f"omlx-oqel {version('omlx-oqel')}"
