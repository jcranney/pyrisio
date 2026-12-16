from dataclasses import dataclass
from .pyrisio import ShmImIf, create
import numpy as np
from numpy.typing import NDArray
import os


@dataclass
class Shm:
    name: str
    dtype: str

    def create(self, data: NDArray):
        # datatype should be specified at creation time only
        if len(data.shape) == 0 or len(data.shape) > 3:
            raise IndexError("array must have between 1 and 3 dimensions")

        create(name=self.name, data=data.tobytes(), shape=data.shape, dtype=self.dtype)

    def read(self) -> NDArray:
        shm = ShmImIf(name=self.name, dtype=self.dtype)
        array, shape, dtype = shm.read()
        shape = [s for s in shape if s != 0]
        reshaped_array = np.frombuffer(array, dtype=dtype).reshape(shape)
        return reshaped_array

    def update(self, data: NDArray):
        shm = ShmImIf(name=self.name, dtype=self.dtype)
        shm.update(data=data.tobytes())

    def update_or_create(self, data: NDArray):
        try:
            self.update(data)
            return
        except RuntimeError:
            pass

        self.create(data)

    def delete(self):
        try:
            os.remove(f"/dev/shm/{self.name}.im.shm")
        except FileNotFoundError:
            # no problem
            pass
