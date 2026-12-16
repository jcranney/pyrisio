import pytest
from pyrisio import util


def test_write():
    shm = util.ShmWrap("bob", "f64")
    data = shm.read()
    std = data.std()
    shm.write(data * 2)
    data = shm.read()
    assert data.std() == pytest.approx(std * 2)


def test_read():
    shm = util.ShmWrap("bob", "f64")
    shm.read()
