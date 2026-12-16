from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
import pyrisio

@dataclass
class ShmWrap:
    name: str
    dtype: str
        
    def read(self) -> NDArray:
        shm = pyrisio.Shm(name=self.name, dtype=self.dtype)
        array, shape, dtype = shm.read()
        shape = [s for s in shape if s != 0]
        reshaped_array = np.frombuffer(array, dtype=dtype).reshape(shape)
        return reshaped_array

    def write(self, data: NDArray):
        shm = pyrisio.Shm(name=self.name, dtype=self.dtype)
        print(data)
        shm.write(data=data.tobytes())
