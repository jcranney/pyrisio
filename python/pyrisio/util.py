from dataclasses import dataclass
from typing import Optional, Sequence

from PIL import Image
from numpy._typing import DTypeLike
from .pyrisio import Keyword, ShmImIf
import numpy as np
from numpy.typing import NDArray
import os


@dataclass
class Shm:
    name: str

    @property
    def shm(self) -> ShmImIf:
        """An initialised rust-wrapper for the Shm interface.

        Note that initialisation happens on every reference to this property
        but since memory access is lazy by convention, this is arguably a free
        call."""
        return ShmImIf(name=self.name)

    def create(self, data: NDArray):
        """Create a shared memory image from provided data. Fails if image
        already exists with same name, or if data has invalid type or dimensions
        for SHM image."""
        # datatype should be specified at creation time only
        if len(data.shape) == 0 or len(data.shape) > 3:
            raise IndexError("array must have between 1 and 3 dimensions")
        self.shm.create(data=data.tobytes(), shape=data.shape, dtype=data.dtype.name)

    def read(self) -> NDArray:
        """Read data from shared memory image without waiting. To ensure that
        the image is updated, call shm.sem_wait first."""
        # note that this function doesn't use the helper "shape" and "dtype"
        # properties, since that introduces unnecessary IO/validation at the
        # rust level.
        array, shape, dtype = self.shm.read()
        shape = [s for s in shape if s != 0]
        reshaped_array = np.frombuffer(array, dtype=dtype).reshape(shape)
        return reshaped_array

    @property
    def dtype(self) -> DTypeLike:
        """Numpy formatted dtype"""
        return np.dtype(self.shm.dtype())

    @property
    def shape(self) -> Sequence[int]:
        """Numpy formatted shape"""
        shape = [s for s in self.shm.shape() if s != 0]
        return tuple(shape)

    def update(self, data: NDArray, force_data: bool = False):
        """Update shared memory image from numpy array. Fails if shared memory
        image doesn't exist yet.

        If force_dt is False (default), make sure data types and shapes are
        consistent. There may be a marginal increase in speed with force=True,
        but it's not recommended."""
        if not force_data and data.dtype != self.dtype:
            raise TypeError(
                f"Tried to update SHM image of type '{self.dtype}' with data of type '{data.dtype}'"
            )
        if not force_data and data.shape != self.shape:
            raise IndexError(
                f"Tried to update SHM image of shape '{self.shape}' with data of type '{data.shape}'"
            )

        self.shm.update(data=data.tobytes())

    def update_or_create(self, data: NDArray, force_data: bool = False):
        """Attempt to update an array, and if it fails, try to create it from
        scratch.

        If force_data is False (default), make sure data types and shapes are
        consistent. There may be a marginal increase in speed with force=True,
        but it's not recommended."""
        try:
            self.update(data, force_data=force_data)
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

    def sem_wait(self, idx: int):
        """Block this thread until the idx'th semaphore has been released."""
        self.shm.sem_wait(idx)

    def sem_post_all(self):
        """Post on all of this Shm's semaphores, and increment cnt0."""
        self.shm.sem_post_all()
        self.shm.increment_cnt()

    def sem_post_one(self, idx: int):
        """Post on the idx'th semaphore, and increment cnt0."""
        self.shm.sem_post_one(idx)
        self.shm.increment_cnt()

    def sem_flush(self, idx: int):
        """Flush the semaphore at idx, so that the next time it is waited on
        it will be a new image."""
        self.shm.sem_flush(idx)

    def get_keyword(self, idx: int) -> Keyword:
        return self.shm.get_keyword(idx)

    def set_keyword(self, idx: int, kw: Keyword):
        self.shm.set_keyword(idx, kw)

    def to_png(self) -> bytes:
        """Returns the latest frame in png format.

        Normalisation is done by:
        - truncating integer types (u8, u16, u32, u64, i8, i16, i32, i64) to u8
            so that a white pixel represents the maximum value for that integer type
            and a black pixel represents the minimum. E.g., 0u16 maps to black,
            65_535u16 maps to white, -32_768i32 maps to black, 32_767i32 maps to white.
        - normalising floating point types (f32, f64) so that black represents the
            minimum pixel value, and white represents the maximum pixel value.
        - taking the absolute value of complex types (c64, c128), and then applying
            the same normalisation method as floating point types.
        """
        array = self.read()
        match array.dtype:
            case np.float64 | np.float32:
                array -= array.min()
                array /= array.max()
                array *= 255
                out = Image.fromarray(array.astype(np.uint8))._repr_png_()
            case np.complex64 | np.complex128:
                array = np.abs(array)
                array -= array.min()
                array /= array.max()
                array *= 255
                out = Image.fromarray(array.astype(np.uint8))._repr_png_()
            case np.uint8:
                out = Image.fromarray(array)._repr_png_()
            case np.uint16:
                out = Image.fromarray(
                    np.right_shift(array, 16 - 8).astype(np.uint8),
                )._repr_png_()
            case np.uint32:
                out = Image.fromarray(
                    np.right_shift(array, 32 - 8).astype(np.uint8),
                )._repr_png_()
            case np.uint64:
                out = Image.fromarray(
                    np.right_shift(array, 64 - 8).astype(np.uint8),
                )._repr_png_()
            case np.int8:
                out = Image.fromarray(
                    np.sum(array.astype(np.uint8), 2**7),
                )._repr_png_()
            case np.int16:
                out = Image.fromarray(
                    np.sum(np.right_shift(array, 16 - 8).astype(np.uint8), 2**7)
                )._repr_png_()
            case np.int32:
                out = Image.fromarray(
                    np.sum(np.right_shift(array, 32 - 8).astype(np.uint8), 2**7)
                )._repr_png_()
            case np.int64:
                out = Image.fromarray(
                    np.sum(np.right_shift(array, 64 - 8).astype(np.uint8), 2**7)
                )._repr_png_()
            case _:
                out = Image.fromarray(array)._repr_png_()
        assert type(out) is bytes
        return out
