# pyrisio

Python wrapper for [risio](https://github.com/jcranney/risio) rust library. A
lazy-access, lactose-free alternative for interfacing with
[ISIO](https://github.com/milk-org/ImageStreamIO) shared memory objects in
python. Compatible with `ImageStruct` version 2.0.0.

Depends heavily on the linux "semaphore", so currently only runs on linux.
MacOS might be possible, but certainly not Windows.

Should run on most 32 and 64 bit linux systems, including Raspberry Pi (armv7).
Tested and distributed for:

- linux:
  - x86_64
  - x86
  - aarch64
  - armv7
  - s390x
  - ppc64le
- musllinux:
  - x86_64
  - x86
  - aarch64
  - armv7

## Installation

```
pip install pyrisio
```

## Usage

All the user-level API sits around the `Shm` object:

```python
from pyrisio import Shm
import numpy as np

# create a handle for an ISIO image located at /dev/shm/my_image.im.shm
# Note that the image doesn't need to exist until a method
# is called on the image.
shm = Shm("my_image")

# initialise the shared memory object with some random data
data = np.random.randn(1080, 1920).astype(np.complex128)
# note that the datatype is inferred (and checked) on every call by default
shm.update_or_create(data)

# read data from shm image (requires image to already exist)
data = shm.read()

# update data in shm image (requires image to already exist)
shm.update(data)

# flush semaphore 0 of this shm
shm.sem_flush(0)

# wait for another thread to post to semaphore 0
shm.sem_wait(0)

# # (on another thread...)
# # post to all semaphores
# >>> shm.sem_post_all()

# delete shm if you don't need to use it any more:
shm.delete()
```

## Web GUI

A minimal web GUI comes shipped with this package, and can be launched after
installation by running:

```bash
python -m pyrisio.webgui
```

For options, see `python -m pyrisio.webgui --help`.

Screenshots:

<img src="docs/screenshot_home.png"></img>
<img src="docs/screenshot_channel.png"></img>

## Development

Development is most easily done by creating a `uv`-managed virtual environment:

```bash
uv sync
source .venv/bin/activate
```

and then locally building the package to the sourced virtual environment:

```bash
maturin develop --release --generate-stubs
```

Note that this generates the stubs required for type hints in python, automatically generated from the rust function signatures.

Typically, I will experiment with the package using scripts in the `./test` directory, but canonically this directory should contain actual tests to be run (e.g.) with `pytest`:

```bash
pytest --cov=python tests/ --cov-report html
```
