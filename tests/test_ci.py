# SPDX-License-Identifier: Apache-2.0
"""The CI workflow runs the tests against the oMLX it installs."""

import re
from pathlib import Path

WORKFLOW = (Path(__file__).parents[1] / ".github/workflows/ci.yml").read_text()


def _checkout_path(workflow):
    """The path of the step that checks oMLX out."""
    step = workflow[workflow.index("repository: ${{ env.OMLX_REPOSITORY }}") :]
    return re.search(r"^ +path: (\S+)$", step, flags=re.MULTILINE).group(1)


def test_omlx_is_not_checked_out_where_pytest_would_import_it():
    # pytest runs at the repository's root, which is then first on the
    # path: a folder ./omlx there is a namespace package of that name, and
    # with some editable installs Python finds it ahead of the installed
    # package.
    path = _checkout_path(WORKFLOW)
    assert Path(path).parts[0] != "omlx"
    assert f"python -m pip install -e ./{path}\n" in WORKFLOW


def test_the_check_reads_the_omlx_step_however_it_is_written():
    other = "      - uses: actions/cache@v4\n        with:\n          path: ~/.cache\n"
    for written in ("omlx", "./omlx", "omlx/src"):
        workflow = other + WORKFLOW.replace("path: deps/omlx", f"path: {written}")
        assert Path(_checkout_path(workflow)).parts[0] == "omlx"
