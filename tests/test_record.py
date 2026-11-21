# SPDX-License-Identifier: Apache-2.0
"""What a checkpoint keeps of its layout (``record``), and the format object
that reads it (``accept``): the object a load builds the checkpoint's layers
with, its level tables declared as data for their Metal."""

import json

import pytest
from support import tensors

from omlx_oqel import FORMAT, OQeLFormat, codebook

LEVELS = {
    2: [-85, -16, 43, 127],
    3: [-91, -53, -27, -4, 20, 47, 82, 127],
    4: [-110, -84, -66, -50, -37, -25, -14, -3, 9, 21, 35, 49, 65, 82, 101, 127],
}
SCALE = "float16(((byte & 0x80) << 8) | ((byte & 0x7F) << 5))"


def test_the_record_holds_the_revision_the_groups_the_scale_and_the_tables():
    # The record's schema: tables by name, and the table each bit width
    # takes by default.
    assert FORMAT.record() == {
        "revision": 1,
        "group_size": 16,
        "scale": SCALE,
        "tables": {
            "2-bit": {"bits": 2, "levels": LEVELS[2]},
            "3-bit": {"bits": 3, "levels": LEVELS[3]},
            "4-bit": {"bits": 4, "levels": LEVELS[4]},
        },
        "default": {"2": "2-bit", "3": "3-bit", "4": "4-bit"},
    }
    assert codebook.REVISION == 1 and codebook.SCALE == SCALE
    tables = FORMAT.record()["tables"].values()
    assert all(type(u) is int for table in tables for u in table["levels"])
    for bits, levels in LEVELS.items():
        assert codebook.DEFAULT.levels(bits) == tuple(map(float, levels))
    # JSON gives it back as it is: what oQ stores, a load hands back.
    text = json.dumps(FORMAT.record(), allow_nan=False, ensure_ascii=True)
    assert json.loads(text) == FORMAT.record()


def test_a_checkpoint_s_record_gives_the_format_that_reads_it():
    fitted = codebook.Table((-50, -10, 30, 77))
    spec = codebook.Layout(tables=(fitted,))
    record = json.loads(json.dumps(OQeLFormat(spec).record()))
    reader = FORMAT.accept(record)
    assert isinstance(reader, OQeLFormat) and reader is not FORMAT
    assert reader.spec == spec and FORMAT.spec == codebook.DEFAULT
    # Its layers: the record's widths, and its levels as its face's table.
    assert reader.layout(256, 8, 2, 64) is not None
    assert reader.layout(256, 8, 4, 64) is None
    layer = type("Layer", (dict,), {"bits": 2, "group_size": 64})(tensors(0, 8, 256, 2))
    face = reader.dot(layer, 256, 8)
    assert face.key.startswith("oqel_b2t")
    (declared,) = face.tables
    assert tuple(declared.values) == (-50.0, -10.0, 30.0, 77.0)
    assert "omlx_table<half, 4> levels;" in face.source
    # The default's record gives the default's format, in a new object,
    # whatever the order of its tables.
    default = FORMAT.accept(FORMAT.record())
    assert default.spec == codebook.DEFAULT and default is not FORMAT
    record = FORMAT.record()
    record["tables"] = dict(reversed(record["tables"].items()))
    assert FORMAT.accept(record).spec == codebook.DEFAULT


def test_the_format_a_record_gives_keeps_its_layout():
    reader = FORMAT.accept(FORMAT.record())
    with pytest.raises(AttributeError):
        reader.spec = codebook.Layout(tables=(codebook.Table((-1, 0, 1, 2)),))
    assert reader.spec == codebook.DEFAULT


def _record(**tables):
    """A record of the default's revision, groups and scale, with ``tables``
    (name: levels) each the default of its width."""
    return {
        "revision": 1,
        "group_size": 16,
        "scale": SCALE,
        "tables": {
            name: {"bits": len(levels).bit_length() - 1, "levels": levels}
            for name, levels in tables.items()
        },
        "default": {
            str(len(levels).bit_length() - 1): name for name, levels in tables.items()
        },
    }


def test_a_record_of_the_default_s_shape_with_other_levels_is_read():
    record = _record(**{"2-bit": [-60, -20, 20, 67]})
    reader = FORMAT.accept(record)
    assert reader.spec == codebook.Layout(tables=(codebook.Table((-60, -20, 20, 67)),))
    assert reader.record() == record


@pytest.mark.parametrize(
    "record, said",
    [
        ({}, "keeps no record of its layout"),
        (None, "keeps no record of its layout"),
        ([FORMAT.record()], "keeps no record of its layout"),
        ({**FORMAT.record(), "revision": 2}, "written in layout revision 2"),
        ({**FORMAT.record(), "revision": True}, "written in layout revision True"),
        ({**FORMAT.record(), "revision": 1.0}, "written in layout revision 1.0"),
        (
            {k: v for k, v in FORMAT.record().items() if k != "revision"},
            "revision None",
        ),
        ({"tables": {}}, "written in layout revision None"),
        ({**FORMAT.record(), "group_size": 32}, "groups are of 32 weights"),
        ({**FORMAT.record(), "group_size": None}, "groups are of None weights"),
        ({**FORMAT.record(), "scale": "e2m5 * 2^15"}, "under the scale byte 'e2m5"),
        ({"revision": 1, "group_size": 16, "scale": SCALE}, "malformed"),
        ({**_record(), "tables": [LEVELS[2]]}, "malformed"),
        ({**_record(), "tables": {"2-bit": {"bits": 2}}}, "malformed"),
        (
            {**_record(), "tables": {"2-bit": {"levels": []}}},
            "a table is 4, 8 or 16 integers",
        ),
        ({**_record(), "tables": {"2-bit": LEVELS[2]}}, "malformed"),
        (_record(**{"2-bit": [-51, -9.0, 26, 76]}), "levels are integers, not"),
        (_record(**{"2-bit": [-51, True, 26, 76]}), "levels are integers, not"),
        (_record(**{"2-bit": "-51 -9 26 76"}), "levels are integers, not"),
        (_record(**{"2-bit": [-51, 26, -9, 76]}), "a table is 4, 8 or 16 integers"),
        (_record(**{"2-bit": [-129, -9, 26, 76]}), "a table is 4, 8 or 16 integers"),
        (_record(**{"2-bit": [-51, -9, 26, 128]}), "a table is 4, 8 or 16 integers"),
        (_record(**{"2-bit": [0, 1, 2]}), "a table is 4, 8 or 16 integers"),
        (
            _record(**{"2-bit": LEVELS[2], "two": LEVELS[2]}),
            "a layout has one table for each bit width",
        ),
        (_record(two=LEVELS[2]), "it differs from the record of the layout it holds"),
        (
            {**FORMAT.record(), "default": {"2": "2-bit", "3": "3-bit"}},
            "it differs from the record of the layout it holds",
        ),
        (
            {**FORMAT.record(), "default": {"2": "3-bit", "3": "2-bit", "4": "4-bit"}},
            "it differs from the record of the layout it holds",
        ),
        (
            {**_record(**{"2-bit": LEVELS[2]}), "default": {}},
            "it differs from the record of the layout it holds",
        ),
        (
            {**FORMAT.record(), "classes": {"k_proj": "2-bit"}},
            "it differs from the record of the layout it holds",
        ),
        (
            {
                **_record(),
                "tables": {"2-bit": {"bits": 3, "levels": LEVELS[2]}},
                "default": {"2": "2-bit"},
            },
            "it differs from the record of the layout it holds",
        ),
        (
            {
                **_record(),
                "tables": {"2-bit": {"bits": 2, "levels": LEVELS[2], "x": 1}},
                "default": {"2": "2-bit"},
            },
            "it differs from the record of the layout it holds",
        ),
    ],
)
def test_a_record_this_package_cannot_read_is_refused_in_words(record, said):
    with pytest.raises(ValueError, match="oqel: ") as refusal:
        FORMAT.accept(record)
    assert said in str(refusal.value)
