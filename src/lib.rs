use pyo3::prelude::*;

#[pymodule]
pub mod pyrisio {
    use super::*;
    use numpy::PyArray1;
    use pyo3::exceptions::{PyRuntimeError, PyValueError};
    use risio::{RawShmImage, datatype::DataType, prelude::*};

    pub struct RustyStruct {
        foo: Option<f64>,
    }

    impl RustyStruct {
        pub fn new(init_val: f64) -> Self {
            Self {
                foo: Some(init_val),
            }
        }
        pub fn rusty_sum(&mut self, y: f64) {
            match &mut self.foo {
                Some(x) => *x += y,
                None => (),
            }
        }
    }

    #[derive(Debug, Clone)]
    /// Share Memory Image Interface
    #[pyclass(skip_from_py_object)]
    pub struct ShmImIf {
        name: String,
    }

    impl ShmImIf {
        fn open_im(&self) -> PyResult<RawShmImage<'_>> {
            let im = risio::RawShmImage::open(&self.name)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            Ok(im)
        }
    }

    #[pymethods]
    impl ShmImIf {
        #[new]
        fn new(name: &str) -> PyResult<Self> {
            Ok(Self {
                name: name.to_string(),
            })
        }

        fn dtype(&self) -> PyResult<String> {
            let dtype = self
                .open_im()?
                .dtype()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            Ok(to_numpy_dtype(dtype))
        }

        fn shape(&self) -> PyResult<[u32; 3]> {
            let im = self.open_im()?;
            Ok(im.metadata().size)
        }

        /// This method contains a copy, and I'm not sure if it's really avoidable
        /// without unsafe code.
        fn read(&self, py: Python) -> PyResult<(Py<PyArray1<u8>>, [u32; 3], String)> {
            let im = self.open_im()?;
            let dtype = im
                .dtype()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            let shape = im.metadata().size;
            Ok((
                PyArray1::from_slice(py, unsafe { im.array_bytes() }).unbind(),
                shape,
                to_numpy_dtype(dtype),
            ))
        }

        /// This method contains a copy, and I'm not sure if it's really avoidable
        /// without unsafe code.
        fn update(&self, data: &[u8]) -> PyResult<()> {
            let mut im = self.open_im()?;
            unsafe {
                im.array_bytes_mut().clone_from_slice(data);
            }
            Ok(())
        }

        fn create(&self, data: &[u8], shape: Vec<usize>, dtype: &str) -> PyResult<()> {
            let mut shmim =
                RawShmImage::create_new(&self.name, &shape, try_from_numpy_dtype(dtype)?)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            unsafe {
                shmim.array_bytes_mut().clone_from_slice(data);
            }
            Ok(())
        }

        fn sem_wait(&self, idx: usize) -> PyResult<()> {
            let mut im = self.open_im()?;
            unsafe {
                im.sem_wait(idx);
            }
            Ok(())
        }

        fn sem_post_one(&self, idx: usize) -> PyResult<()> {
            let mut im = self.open_im()?;
            unsafe {
                im.sem_post_one(idx);
            }
            Ok(())
        }

        fn sem_post_all(&self) -> PyResult<()> {
            let mut im = self.open_im()?;
            unsafe {
                im.sem_post_all();
            }
            Ok(())
        }

        fn sem_flush(&self, idx: usize) -> PyResult<()> {
            let mut im = self.open_im()?;
            unsafe {
                im.sem_flush(idx);
            }
            Ok(())
        }
    }

    fn to_numpy_dtype(dt: DataType) -> String {
        match dt {
            DataType::U8 => "uint8",
            DataType::I8 => "iint8",
            DataType::U16 => "uint16",
            DataType::I16 => "int16",
            DataType::U32 => "uint32",
            DataType::I32 => "int32",
            DataType::U64 => "uint64",
            DataType::I64 => "int64",
            DataType::F32 => "float32",
            DataType::F64 => "float64",
            DataType::C64 => "complex64",
            DataType::C128 => "complex128",
            DataType::F16 => "float16",
        }
        .to_string()
    }

    fn try_from_numpy_dtype(dt: &str) -> PyResult<DataType> {
        Ok(match dt {
            "uint8" => DataType::U8,
            "iint8" => DataType::I8,
            "uint16" => DataType::U16,
            "int16" => DataType::I16,
            "uint32" => DataType::U32,
            "int32" => DataType::I32,
            "uint64" => DataType::U64,
            "int64" => DataType::I64,
            "float32" => DataType::F32,
            "float64" => DataType::F64,
            "complex64" => DataType::C64,
            "complex128" => DataType::C128,
            "float16" => DataType::F16,
            x => return Err(PyValueError::new_err(format!("unsupported datatype: {x}"))),
        })
    }
}
