import io
import tarfile

import pytest

from forkworld.world import _pack_files


def test_pack_files_round_trip():
    files = {
        "app.py": "print('hello')\n",
        "pkg/mod.py": "x = 1\n",
        "pkg/__init__.py": "",
    }
    blob = _pack_files(files)
    extracted = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for member in tar.getmembers():
            extracted[member.name] = tar.extractfile(member).read().decode("utf-8")
    assert extracted == files


def test_pack_files_empty():
    blob = _pack_files({})
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        assert tar.getmembers() == []


def test_pack_files_rejects_escape():
    with pytest.raises(ValueError, match="outside /workspace"):
        _pack_files({"../secret.txt": "nope"})
