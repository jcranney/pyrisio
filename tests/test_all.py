import pytest
from pyrisio import Shm
import numpy as np


def test_create():
    shm = Shm("bob")
    # delete it incase it already exists
    shm.delete()
    array = np.random.randn(12, 13)
    shm.update_or_create(array)


def test_write():
    shm = Shm("bob")
    data = shm.read()
    std = data.std()
    shm.update(data * 2)
    data = shm.read()
    assert data.std() == pytest.approx(std * 2)


def test_read():
    shm = Shm("bob")
    shm.read()


def test_keyword():
    shm = Shm("bob")
    kw = shm.get_keyword(0)
    kw.set_name("answer")
    kw.set_i64(42)
    kw.set_comment("to the Ultimate Question of Life, the Universe, and Everything")
    shm.set_keyword(0, kw)
    shm_new_handle = Shm("bob")
    new_handle_kw = shm_new_handle.get_keyword(0)
    assert new_handle_kw.get_name() == "answer"
    assert new_handle_kw.get_i64() == 42
    assert (
        new_handle_kw.get_comment()
        == "to the Ultimate Question of Life, the Universe, and Everything"
    )
