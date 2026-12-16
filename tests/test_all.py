import pytest
from pyrisio import Shm
import numpy as np


def test_create():
    shm = Shm("bob", "f64")
    # delete it incase it already exists
    shm.delete()
    array = np.random.randn(12, 13)
    shm.update_or_create(array)
    
def test_write():
    shm = Shm("bob", "f64")
    data = shm.read()
    std = data.std()
    shm.update(data * 2)
    data = shm.read()
    assert data.std() == pytest.approx(std * 2)


def test_read():
    shm = Shm("bob", "f64")
    shm.read()
