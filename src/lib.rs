use pyo3::prelude::*;
use risio::ShmImage;

#[pymodule]
pub mod pyrisio {

    use super::*;
    use numpy::PyArray1;
    use pyo3::exceptions::PyValueError;
    use risio::{
        Accessor,
        datatype::{ComplexDouble, ComplexFloat, DataType},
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

    #[pyclass]
    pub enum Shm {
        U8(String),
        I8(String),
        U16(String),
        I16(String),
        U32(String),
        I32(String),
        U64(String),
        I64(String),
        F32(String),
        F64(String),
        C64(String),
        C128(String),
        F16(String),
    }

    #[pymethods]
    impl Shm {
        /// Opening should not require a dtype, but it's bloody annoying to do
        /// without it. For a solution that avoids knowing the dtype, see the
        /// "noiser" program of shmimtools.
        #[new]
        fn open(name: &str, dtype: &str) -> PyResult<Self> {
            let n = name.to_string();
            Ok(match dtype.to_lowercase().as_str() {
                "u8" => Shm::U8(n),
                "i8" => Shm::I8(n),
                "u16" => Shm::U16(n),
                "i16" => Shm::I16(n),
                "u32" => Shm::U32(n),
                "i32" => Shm::I32(n),
                "u64" => Shm::U64(n),
                "i64" => Shm::I64(n),
                "f32" => Shm::F32(n),
                "f64" => Shm::F64(n),
                "c64" => Shm::C64(n),
                "c128" => Shm::C128(n),
                "f16" => Shm::F16(n),
                x => return Err(PyValueError::new_err(format!("datatype unknown: {x}"))),
            })
        }

        /// This method contains a copy, and I'm not sure if it's really avoidable
        /// without unsafe code.
        fn read(&self, py: Python) -> PyResult<(Py<PyArray1<u8>>, [u32; 3], String)> {
            let mut array: Vec<u8> = vec![];
            let (shape, dtype) = match self {
                Shm::F32(name) => {
                    let im = ShmImage::<f32>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    array.extend_from_slice(im._image.array);
                    (im.metadata().size, DataType::F32)
                }
                Shm::F64(name) => {
                    let im = ShmImage::<f64>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    array.extend_from_slice(im._image.array);
                    (im.metadata().size, DataType::F64)
                }
                Shm::U8(name) => {
                    let im = ShmImage::<u8>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    array.extend_from_slice(im._image.array);
                    (im.metadata().size, DataType::U8)
                }
                Shm::I8(name) => {
                    let im = ShmImage::<i8>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    array.extend_from_slice(im._image.array);
                    (im.metadata().size, DataType::I8)
                }
                Shm::U16(name) => {
                    let im = ShmImage::<u16>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    array.extend_from_slice(im._image.array);
                    (im.metadata().size, DataType::U16)
                }
                Shm::I16(name) => {
                    let im = ShmImage::<i16>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    array.extend_from_slice(im._image.array);
                    (im.metadata().size, DataType::I16)
                }
                Shm::U32(name) => {
                    let im = ShmImage::<u32>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    array.extend_from_slice(im._image.array);
                    (im.metadata().size, DataType::U32)
                }
                Shm::I32(name) => {
                    let im = ShmImage::<i32>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    array.extend_from_slice(im._image.array);
                    (im.metadata().size, DataType::I32)
                }
                Shm::U64(name) => {
                    let im = ShmImage::<u64>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    array.extend_from_slice(im._image.array);
                    (im.metadata().size, DataType::U64)
                }
                Shm::I64(name) => {
                    let im = ShmImage::<i64>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    array.extend_from_slice(im._image.array);
                    (im.metadata().size, DataType::I64)
                }
                Shm::C64(name) => {
                    let im = ShmImage::<ComplexFloat>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    array.extend_from_slice(im._image.array);
                    (im.metadata().size, DataType::C64)
                }
                Shm::C128(name) => {
                    let im = ShmImage::<ComplexDouble>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    array.extend_from_slice(im._image.array);
                    (im.metadata().size, DataType::C128)
                }
                Shm::F16(_) => unimplemented!(
                    "If you need this, raise an issue
                on github and I'll figure it out."
                ),
            };
            Ok((
                PyArray1::from_vec(py, array).unbind(),
                shape,
                numpy_dtype(dtype),
            ))
        }

        /// This method contains a copy, and I'm not sure if it's really avoidable
        /// without unsafe code.
        fn write(&self, data: &[u8]) -> PyResult<()> {
            match self {
                Shm::F32(name) => {
                    let im = ShmImage::<f32>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    im._image.array.clone_from_slice(data);
                }
                Shm::F64(name) => {
                    let im = ShmImage::<f64>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    im._image.array.clone_from_slice(data);
                }
                Shm::U8(name) => {
                    let im = ShmImage::<u8>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    im._image.array.clone_from_slice(data);
                }
                Shm::I8(name) => {
                    let im = ShmImage::<i8>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    im._image.array.clone_from_slice(data);
                }
                Shm::U16(name) => {
                    let im = ShmImage::<u16>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    im._image.array.clone_from_slice(data);
                }
                Shm::I16(name) => {
                    let im = ShmImage::<i16>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    im._image.array.clone_from_slice(data);
                }
                Shm::U32(name) => {
                    let im = ShmImage::<u32>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    im._image.array.clone_from_slice(data);
                }
                Shm::I32(name) => {
                    let im = ShmImage::<i32>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    im._image.array.clone_from_slice(data);
                }
                Shm::U64(name) => {
                    let im = ShmImage::<u64>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    im._image.array.clone_from_slice(data);
                }
                Shm::I64(name) => {
                    let im = ShmImage::<i64>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    im._image.array.clone_from_slice(data);
                }
                Shm::C64(name) => {
                    let im = ShmImage::<ComplexFloat>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    im._image.array.clone_from_slice(data);
                }
                Shm::C128(name) => {
                    let im = ShmImage::<ComplexDouble>::open(&name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    im._image.array.clone_from_slice(data);
                }
                Shm::F16(_) => unimplemented!(
                    "If you need this, raise an issue
                on github and I'll figure it out."
                ),
            };
            Ok(())
        }
    }

    fn numpy_dtype(dt: DataType) -> String {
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
}
