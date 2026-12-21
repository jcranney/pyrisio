use pyo3::prelude::*;

#[pymodule]
pub mod pyrisio {

    use super::*;
    use numpy::PyArray1;
    use pyo3::exceptions::{PyRuntimeError, PyValueError};
    use risio::{
        RawShmImage, datatype::DataType, imagestreamio::byte_structs::ImageKeyword, prelude::*,
    };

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

        /// Clones the keyword at idx
        fn get_keyword(&self, idx: usize) -> PyResult<Keyword> {
            let im = self.open_im()?;
            let kw = unsafe { &im.image().kw[idx] };
            Ok(kw.into())
        }

        /// Clones all the keywords
        fn get_all_keywords(&self) -> PyResult<Vec<(usize, Keyword)>> {
            let im = self.open_im()?;
            let mut kws = vec![];
            for i in 0..im.metadata().nb_kw as usize {
                let kw = unsafe { &im.image().kw[i] };
                kws.push((i, kw.into()));
            }
            Ok(kws)
        }

        /// Overwrites the keyword at idx
        fn set_keyword(&self, idx: usize, kw: Keyword) -> PyResult<()> {
            let mut im = self.open_im()?;
            println!("{:?}", kw._kw.name);
            unsafe { im.image_mut().kw[idx].clone_from(&kw._kw) };
            Ok(())
        }

        /// Read counter
        fn get_cnt0(&self) -> PyResult<u64> {
            let im = self.open_im()?;
            Ok(im.metadata().cnt0)
        }

        /// Increment counter, should be done each time
        /// the semaphore is posted, but isio is fast and loose.
        fn increment_cnt(&self) -> PyResult<()> {
            let im = self.open_im()?;
            im._image.md.cnt0 += 1;
            Ok(())
        }
    }

    #[pyclass(from_py_object)]
    #[derive(Clone)]
    /// Keyword is a wrapper around the low-level representation of shm image
    /// keywords. Use the getters and setters of Keyword to interact with the
    /// underlying data, then call shm.set_keyword with the modified keyword.
    struct Keyword {
        _kw: ImageKeyword,
    }

    impl From<&ImageKeyword> for Keyword {
        fn from(kw: &ImageKeyword) -> Keyword {
            Keyword { _kw: kw.clone() }
        }
    }

    #[pymethods]
    impl Keyword {
        #[staticmethod]
        fn new_unused(name: &str, comment: &str) -> Self {
            let mut kw = ImageKeyword::new();
            kw.set_name(name);
            kw.set_comment(comment);
            Self { _kw: kw }
        }
        #[staticmethod]
        fn new_i64(name: &str, val: i64, comment: &str) -> Self {
            Self {
                _kw: ImageKeyword::new_i64(name, val, comment),
            }
        }
        #[staticmethod]
        fn new_f64(name: &str, val: f64, comment: &str) -> Self {
            Self {
                _kw: ImageKeyword::new_f64(name, val, comment),
            }
        }
        #[staticmethod]
        fn new_str(name: &str, val: &str, comment: &str) -> Self {
            Self {
                _kw: ImageKeyword::new_str(name, val, comment),
            }
        }
        fn set_i64(&mut self, val: i64) {
            self._kw.set_i64(val);
        }
        fn set_f64(&mut self, val: f64) {
            self._kw.set_f64(val);
        }
        fn set_str(&mut self, val: &str) {
            self._kw.set_str(val);
        }
        fn get_i64(&self) -> i64 {
            self._kw.get_i64()
        }
        fn get_f64(&self) -> f64 {
            self._kw.get_f64()
        }
        fn get_str(&self) -> PyResult<String> {
            self._kw
                .get_str()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
        }
        fn get_name(&self) -> PyResult<String> {
            self._kw
                .get_name()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
        }
        fn get_type_string(&self) -> PyResult<String> {
            Ok(match self._kw.keyword_type {
                b'N' => "unused".to_string(),
                b'L' => "long".to_string(),
                b'D' => "double".to_string(),
                b'S' => "16-char string".to_string(),
                x => format!("invalid kw type: {}", x),
            })
        }
        fn get_value_string(&self) -> PyResult<String> {
            Ok(match self._kw.keyword_type {
                b'N' => "N/A".to_string(),
                b'L' => format!("{}", self.get_i64()),
                b'D' => format!("{}", self.get_f64()),
                b'S' => self.get_str()?,
                x => format!("invalid kw type: {}", x),
            })
        }
        fn get_comment(&self) -> PyResult<String> {
            self._kw
                .get_comment()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
        }
        fn set_name(&mut self, name: &str) {
            self._kw.set_name(name);
        }
        fn set_comment(&mut self, comment: &str) {
            self._kw.set_comment(comment);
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
