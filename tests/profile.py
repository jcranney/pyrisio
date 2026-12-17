import pytest
from pyrisio import Shm
import numpy as np
import time


def create() -> Shm:
    shm = Shm("bob")
    shm.delete()
    array = np.random.randint(0, 2**16 - 1, size=(1080, 1920), dtype=np.uint16)
    shm.update_or_create(array)
    return shm

if __name__ == "__main__":
    shm = create()
    t0 = time.time()
    N_ITER = 100
    for _ in range(N_ITER):
        data = shm.read()
        shm.update(data=data)
    t1 = time.time()
    print(f"time per no-op: {(t1-t0)/N_ITER} sec")