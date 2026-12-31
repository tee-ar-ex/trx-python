"""Check the output dtypes used when converting DIPY tractograms."""

from zipfile import ZipFile

import nibabel as nib
import numpy as np
import pytest
from typer.testing import CliRunner

from trx.cli import app
import trx.trx_file_memmap as tmm

pytest.importorskip("dipy")

from dipy.io.stateful_tractogram import Origin, Space, StatefulTractogram  # noqa: E402
from dipy.io.streamline import load_tractogram, save_tractogram  # noqa: E402


@pytest.fixture
def tractogram():
    reference = nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.uint8), np.eye(4))
    streamlines = [
        np.array([[1, 1, 1], [2, 2, 2]], dtype=np.float32),
        np.array([[3, 3, 3], [4, 4, 4], [5, 5, 5]], dtype=np.float32),
    ]
    return StatefulTractogram(
        streamlines, reference, Space.VOX, origin=Origin.TRACKVIS
    ), reference


def test_dipy_save_writes_unsigned_offsets(tractogram, tmp_path):
    sft, reference = tractogram
    original = sft.get_streamlines_copy()
    filename = tmp_path / "default.trx"

    save_tractogram(sft, filename)
    with ZipFile(filename) as archive:
        offset_file = next(
            name for name in archive.namelist() if name.startswith("offsets.")
        )
        assert offset_file == "offsets.uint64"
        offsets = np.frombuffer(archive.read(offset_file), dtype="<u8")
        np.testing.assert_array_equal(offsets, [0, 2, 5])

    restored = load_tractogram(
        filename, reference, to_space=Space.VOX, to_origin=Origin.TRACKVIS
    )
    for expected, actual in zip(original, restored.streamlines):
        np.testing.assert_array_equal(expected, actual)
    assert (sft.space, sft.origin) == (Space.VOX, Origin.TRACKVIS)


@pytest.mark.parametrize("dtype", [np.uint32, np.uint64])
def test_from_sft_honors_requested_dtypes(tractogram, dtype):
    sft, _ = tractogram
    dtypes = {"positions": np.float64, "offsets": dtype}
    expected = dtypes.copy()

    result = tmm.TrxFile.from_sft(sft, dtype_dict=dtypes)
    try:
        assert result.streamlines._data.dtype == np.float64
        assert result.streamlines._offsets.dtype == dtype
        np.testing.assert_array_equal(result.streamlines._offsets, [0, 2])
    finally:
        result.close()

    assert dtypes == expected
    assert (sft.space, sft.origin) == (Space.VOX, Origin.TRACKVIS)


@pytest.mark.parametrize(
    ("field", "dtype", "message"),
    [
        ("offsets", np.int64, "TRX offsets must use uint32 or uint64"),
        ("offsets", np.uint16, "TRX offsets must use uint32 or uint64"),
        ("offsets", np.float32, "TRX offsets must use uint32 or uint64"),
        ("positions", np.int32, "TRX positions must use float16, float32 or float64"),
    ],
)
def test_from_sft_rejects_unsupported_output_dtype(tractogram, field, dtype, message):
    sft, _ = tractogram
    with pytest.raises(ValueError, match=message):
        tmm.TrxFile.from_sft(sft, dtype_dict={field: dtype})
    assert (sft.space, sft.origin) == (Space.VOX, Origin.TRACKVIS)


@pytest.mark.parametrize("offset", [-1, 2**32])
def test_from_sft_rejects_overflow_before_cast(tractogram, offset):
    sft, _ = tractogram
    sft.streamlines._offsets[1] = offset
    with pytest.raises(ValueError, match="TRX offsets cannot be represented as uint32"):
        tmm.TrxFile.from_sft(sft, dtype_dict={"offsets": np.uint32})
    assert (sft.space, sft.origin) == (Space.VOX, Origin.TRACKVIS)


@pytest.mark.parametrize("offsets_dtype", ["uint32", "int64"])
def test_convert_enforces_output_dtypes(tractogram, tmp_path, offsets_dtype):
    sft, _ = tractogram
    source = tmp_path / "input.trk"
    output = tmp_path / "converted.trx"
    save_tractogram(sft, source)

    result = CliRunner().invoke(
        app,
        [
            "convert",
            str(source),
            str(output),
            "--offsets-dtype",
            offsets_dtype,
            "--positions-dtype",
            "float64",
        ],
    )

    if offsets_dtype == "int64":
        assert result.exit_code == 1
        assert isinstance(result.exception, ValueError)
        assert "TRX offsets must use uint32 or uint64" in str(result.exception)
        assert not output.exists()
    else:
        assert result.exit_code == 0
        with ZipFile(output) as archive:
            assert "positions.3.float64" in archive.namelist()
            offsets = np.frombuffer(archive.read("offsets.uint32"), dtype="<u4")
        np.testing.assert_array_equal(offsets, [0, 2, 5])
