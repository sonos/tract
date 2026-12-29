#![allow(clippy::missing_safety_doc)]

use anyhow::{Context, Result};
use std::any::Any;
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, Ordering};
use tract::{State, Tensor};
use tract_api::{
    AsFact, DatumType, DimInterface, FactInterface, InferenceModelInterface, ModelInterface,
    NnefInterface, OnnxInterface, OnnxOptions, OnnxOptionsSpec, RunOptions, RunOptionsSpec,
    RunnableInterface, RuntimeInterface, StateInterface, TensorInterface,
};

/// Used as a return type of functions that can encounter errors.
/// If the function encountered an error, you can retrieve it using the `tract_get_last_error`
/// function
///
/// A panic inside tract is reported as an error too. An object the call was changing, such as a
/// model or a state, must then be destroyed, not used again. On the CPU, a run does not change its
/// runnable, which can serve the next one.
#[repr(C)]
#[allow(non_camel_case_types)]
#[derive(Debug, PartialEq, Eq)]
pub enum TRACT_RESULT {
    /// The function returned successfully
    TRACT_RESULT_OK = 0,
    /// The function returned an error
    TRACT_RESULT_KO = 1,
}

thread_local! {
    pub(crate) static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn wrap<F: FnOnce() -> anyhow::Result<()>>(func: F) -> TRACT_RESULT {
    let result = catch_unwind(AssertUnwindSafe(func))
        .unwrap_or_else(|panic| Err(anyhow::anyhow!("tract panicked: {}", panic_message(&*panic))));
    match result {
        Ok(_) => TRACT_RESULT::TRACT_RESULT_OK,
        Err(e) => {
            let msg = format!("{e:?}");
            if std::env::var("TRACT_ERROR_STDERR").is_ok() {
                eprintln!("{msg}");
            }
            LAST_ERROR.with(|p| {
                *p.borrow_mut() = Some(CString::new(msg).unwrap_or_else(|_| {
                    CString::new("tract error message contains 0, can't convert to CString")
                        .unwrap()
                }))
            });
            TRACT_RESULT::TRACT_RESULT_KO
        }
    }
}

fn panic_message(panic: &(dyn Any + Send)) -> &str {
    panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(|s| s.as_str()))
        .unwrap_or("no message")
}

/// Retrieve the last error that happened in this thread. A function encountered an error if
/// its return type is of type `TRACT_RESULT` and it returned `TRACT_RESULT_KO`.
///
/// # Return value
///  It returns a pointer to a null-terminated UTF-8 string that will contain the error description.
///  Rust side keeps ownership of the buffer. It will be valid as long as no other tract calls is
///  performed by the thread.
///  If no error occured, null is returned.
#[unsafe(no_mangle)]
pub extern "C" fn tract_get_last_error() -> *const std::ffi::c_char {
    LAST_ERROR.with(|msg| msg.borrow().as_ref().map(|s| s.as_ptr()).unwrap_or(std::ptr::null()))
}

/// Returns a pointer to a static buffer containing a null-terminated version string.
///
/// The returned pointer must not be freed.
#[unsafe(no_mangle)]
pub extern "C" fn tract_version() -> *const std::ffi::c_char {
    unsafe {
        CStr::from_bytes_with_nul_unchecked(concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes())
            .as_ptr()
    }
}

/// Frees a string allocated by libtract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_free_cstring(ptr: *mut std::ffi::c_char) {
    unsafe {
        if !ptr.is_null() {
            let _ = CString::from_raw(ptr);
        }
    }
}

macro_rules! check_not_null {
    ($($ptr:expr),*) => {
        $(
            if $ptr.is_null() {
                anyhow::bail!(concat!("Unexpected null pointer ", stringify!($ptr)));
            }
         )*
    }
}

macro_rules! release {
    ($ptr:expr) => {
        wrap(|| unsafe {
            check_not_null!($ptr, *$ptr);
            let object = Box::from_raw(*$ptr);
            *$ptr = std::ptr::null_mut();
            drop(object);
            Ok(())
        })
    };
}

// NNEF
pub struct TractNnef(tract::Nnef);

/// Creates an instance of an NNEF framework and parser that can be used to load and dump NNEF models.
///
/// The returned object should be destroyed with `tract_nnef_destroy` once the model
/// has been loaded.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_nnef_create(nnef: *mut *mut TractNnef) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(nnef);
        *nnef = Box::into_raw(Box::new(TractNnef(tract::nnef()?)));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_nnef_disable_tract_core(nnef: *mut TractNnef) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(nnef);
        (*nnef).0.disable_tract_core()
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_nnef_enable_tract_extra(nnef: *mut TractNnef) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(nnef);
        (*nnef).0.enable_tract_extra()
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_nnef_enable_tract_transformers(
    nnef: *mut TractNnef,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(nnef);
        (*nnef).0.enable_tract_transformers()
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_nnef_enable_onnx(nnef: *mut TractNnef) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(nnef);
        (*nnef).0.enable_onnx()
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_nnef_enable_pulse(nnef: *mut TractNnef) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(nnef);
        (*nnef).0.enable_pulse()
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_nnef_enable_extended_identifier_syntax(
    nnef: *mut TractNnef,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(nnef);
        (*nnef).0.enable_extended_identifier_syntax()
    })
}

/// Destroy the NNEF parser. It is safe to detroy the NNEF parser once the model had been loaded.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_nnef_destroy(nnef: *mut *mut TractNnef) -> TRACT_RESULT {
    release!(nnef)
}

/// Parse and load an NNEF model as a tract TypedModel.
///
/// `path` is a null-terminated utf-8 string pointer. It can be an archive (tar or tar.gz file) or a
/// directory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_nnef_load(
    nnef: *const TractNnef,
    path: *const c_char,
    model: *mut *mut TractModel,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(nnef, model, path);
        *model = std::ptr::null_mut();
        let path = CStr::from_ptr(path).to_str()?;
        let m = Box::new(TractModel(
            (*nnef).0.load(path).with_context(|| format!("opening file {path:?}"))?,
        ));
        *model = Box::into_raw(m);
        Ok(())
    })
}

/// Parse and load an NNEF buffer as a tract TypedModel.
///
/// `data` is a buffer pointer
/// `len` ise the buffer len
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_nnef_load_buffer(
    nnef: *const TractNnef,
    data: *const c_void,
    len: usize,
    model: *mut *mut TractModel,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(nnef, model, data);
        *model = std::ptr::null_mut();
        let slice = std::slice::from_raw_parts(data as *const u8, len);
        let m = Box::new(TractModel((*nnef).0.load_buffer(slice)?));
        *model = Box::into_raw(m);
        Ok(())
    })
}

/// Dump a TypedModel as a NNEF tar file.
///
/// `path` is a null-terminated utf-8 string pointer to the `.tar` file to be created.
///
/// This function creates a plain, non-compressed, archive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_nnef_write_model_to_tar(
    nnef: *const TractNnef,
    path: *const c_char,
    model: *const TractModel,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(nnef, model, path);
        let path = CStr::from_ptr(path).to_str()?;
        (*nnef).0.write_model_to_tar(path, &(*model).0)?;
        Ok(())
    })
}

/// Dump a TypedModel as a NNEF .tar.gz file.
///
/// `path` is a null-terminated utf-8 string pointer to the `.tar.gz` file to be created.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_nnef_write_model_to_tar_gz(
    nnef: *const TractNnef,
    path: *const c_char,
    model: *const TractModel,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(nnef, model, path);
        let path = CStr::from_ptr(path).to_str()?;
        (*nnef).0.write_model_to_tar_gz(path, &(*model).0)?;
        Ok(())
    })
}

/// Dump a TypedModel as a NNEF directory.
///
/// `path` is a null-terminated utf-8 string pointer to the directory to be created.
///
/// This function creates a plain, non-compressed, archive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_nnef_write_model_to_dir(
    nnef: *const TractNnef,
    path: *const c_char,
    model: *const TractModel,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(nnef, model, path);
        let path = CStr::from_ptr(path).to_str()?;
        (*nnef).0.write_model_to_dir(path, &(*model).0)?;
        Ok(())
    })
}

// ONNX
pub struct TractOnnx(tract::Onnx);

/// Creates an instance of an ONNX framework and parser that can be used to load models.
///
/// The returned object should be destroyed with `tract_nnef_destroy` once the model
/// has been loaded.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_onnx_create(onnx: *mut *mut TractOnnx) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(onnx);
        *onnx = Box::into_raw(Box::new(TractOnnx(tract::onnx()?)));
        Ok(())
    })
}

/// Destroy the NNEF parser. It is safe to detroy the NNEF parser once the model had been loaded.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_onnx_destroy(onnx: *mut *mut TractOnnx) -> TRACT_RESULT {
    release!(onnx)
}

/// Parse and load an ONNX model as a tract InferenceModel.
///
/// `path` is a null-terminated utf-8 string pointer. It must point to a `.onnx` model file.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_onnx_load(
    onnx: *const TractOnnx,
    path: *const c_char,
    model: *mut *mut TractInferenceModel,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(onnx, path, model);
        *model = std::ptr::null_mut();
        let path = CStr::from_ptr(path).to_str()?;
        let m = Box::new(TractInferenceModel((*onnx).0.load(path)?));
        *model = Box::into_raw(m);
        Ok(())
    })
}

/// Read the loader options: a JSON object, or null for the defaults.
unsafe fn read_options(options: *const c_char) -> Result<OnnxOptionsSpec> {
    if options.is_null() {
        return Ok(OnnxOptions::new().into());
    }
    Ok(unsafe { CStr::from_ptr(options) }.to_str()?.into())
}

/// Parse and load an ONNX model as a tract InferenceModel, with loader options.
///
/// `options` is a null-terminated utf-8 JSON object, or null for the defaults.
/// See `OnnxOptions` in the Rust API for the fields. An unknown field is an error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_onnx_load_with_options(
    onnx: *const TractOnnx,
    path: *const c_char,
    options: *const c_char,
    model: *mut *mut TractInferenceModel,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(onnx, path, model);
        *model = std::ptr::null_mut();
        let path = CStr::from_ptr(path).to_str()?;
        let options = read_options(options)?;
        let m = Box::new(TractInferenceModel((*onnx).0.load_with_options(path, options)?));
        *model = Box::into_raw(m);
        Ok(())
    })
}

/// Parse and load an ONNX buffer as a tract InferenceModel, with loader options.
///
/// See `tract_onnx_load_with_options` for `options`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_onnx_load_buffer_with_options(
    onnx: *const TractOnnx,
    data: *const c_void,
    len: usize,
    options: *const c_char,
    model: *mut *mut TractInferenceModel,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(onnx, data, model);
        *model = std::ptr::null_mut();
        let data = std::slice::from_raw_parts(data as *const u8, len);
        let options = read_options(options)?;
        let m = Box::new(TractInferenceModel((*onnx).0.load_buffer_with_options(data, options)?));
        *model = Box::into_raw(m);
        Ok(())
    })
}

/// Parse and load an ONNX buffer as a tract InferenceModel.
///
/// `data` is a buffer pointer
/// `len` ise the buffer len
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_onnx_load_buffer(
    onnx: *const TractOnnx,
    data: *const c_void,
    len: usize,
    model: *mut *mut TractInferenceModel,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(onnx, model, data);
        *model = std::ptr::null_mut();
        let slice = std::slice::from_raw_parts(data as *const u8, len);
        let m = Box::new(TractInferenceModel((*onnx).0.load_buffer(slice)?));
        *model = Box::into_raw(m);
        Ok(())
    })
}

// INFERENCE MODEL
pub struct TractInferenceModel(tract::InferenceModel);

/// Query an InferenceModel input counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_inference_model_input_count(
    model: *const TractInferenceModel,
    inputs: *mut usize,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, inputs);
        let model = &(*model).0;
        *inputs = model.input_count()?;
        Ok(())
    })
}

/// Query an InferenceModel output counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_inference_model_output_count(
    model: *const TractInferenceModel,
    outputs: *mut usize,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, outputs);
        let model = &(*model).0;
        *outputs = model.output_count()?;
        Ok(())
    })
}

/// Query the name of a model input.
///
/// The returned name must be freed by the caller using tract_free_cstring.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_inference_model_input_name(
    model: *const TractInferenceModel,
    input: usize,
    name: *mut *mut c_char,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, name);
        *name = std::ptr::null_mut();
        let m = &(*model).0;
        *name = CString::new(&*m.input_name(input)?)?.into_raw();
        Ok(())
    })
}

/// Query the name of a model output.
///
/// The returned name must be freed by the caller using tract_free_cstring.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_inference_model_output_name(
    model: *const TractInferenceModel,
    output: usize,
    name: *mut *mut i8,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, name);
        *name = std::ptr::null_mut();
        let m = &(*model).0;
        *name = CString::new(&*m.output_name(output)?)?.into_raw() as _;
        Ok(())
    })
}

/// Query a model input fact.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_inference_model_input_fact(
    model: *const TractInferenceModel,
    input_id: usize,
    fact: *mut *mut TractInferenceFact,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, fact);
        *fact = std::ptr::null_mut();
        let f = (*model).0.input_fact(input_id)?;
        *fact = Box::into_raw(Box::new(TractInferenceFact(f)));
        Ok(())
    })
}

/// Set an input fact of an InferenceModel.
///
/// The `fact` argument is only borrowed by this function, it still must be destroyed.
/// `fact` can be set to NULL to erase the current output fact of the model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_inference_model_set_input_fact(
    model: *mut TractInferenceModel,
    input_id: usize,
    fact: *const TractInferenceFact,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model);
        let f = fact.as_ref().map(|f| &f.0).cloned().unwrap_or_default();
        (*model).0.set_input_fact(input_id, f)?;
        Ok(())
    })
}

/// Query an output fact for an InferenceModel.
///
/// The return model must be freed using `tract_inference_fact_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_inference_model_output_fact(
    model: *const TractInferenceModel,
    output_id: usize,
    fact: *mut *mut TractInferenceFact,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, fact);
        *fact = std::ptr::null_mut();
        let f = (*model).0.output_fact(output_id)?;
        *fact = Box::into_raw(Box::new(TractInferenceFact(f)));
        Ok(())
    })
}

/// Set an output fact of an InferenceModel.
///
/// The `fact` argument is only borrowed by this function, it still must be destroyed.
/// `fact` can be set to NULL to erase the current output fact of the model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_inference_model_set_output_fact(
    model: *mut TractInferenceModel,
    output_id: usize,
    fact: *const TractInferenceFact,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model);
        let f = fact.as_ref().map(|f| &f.0).cloned().unwrap_or_default();
        (*model).0.set_output_fact(output_id, f)?;
        Ok(())
    })
}

/// Analyse an InferencedModel in-place.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_inference_model_analyse(
    model: *mut TractInferenceModel,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model);
        (*model).0.analyse()?;
        Ok(())
    })
}

/// Transform a fully analysed InferenceModel to a TypedModel.
///
/// This function takes ownership of the InferenceModel `model` whether it succeeds
/// or not. `tract_inference_model_destroy` must not be used on `model`.
///
/// On the other hand, caller will be owning the newly created typed model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_inference_model_into_model(
    model: *mut *mut TractInferenceModel,
    typed: *mut *mut TractModel,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, *model, typed);
        *typed = std::ptr::null_mut();
        let m = Box::from_raw(*model);
        *model = std::ptr::null_mut();
        let result = m.0.into_model()?;
        *typed = Box::into_raw(Box::new(TractModel(result))) as _;
        Ok(())
    })
}

/// Destroy an InferenceModel.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_inference_model_destroy(
    model: *mut *mut TractInferenceModel,
) -> TRACT_RESULT {
    release!(model)
}
// TYPED MODEL

pub struct TractModel(tract::Model);

/// Query an InferenceModel input counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_model_input_count(
    model: *const TractModel,
    inputs: *mut usize,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, inputs);
        let model = &(*model).0;
        *inputs = model.input_count()?;
        Ok(())
    })
}

/// Query an InferenceModel output counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_model_output_count(
    model: *const TractModel,
    outputs: *mut usize,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, outputs);
        let model = &(*model).0;
        *outputs = model.output_count()?;
        Ok(())
    })
}

/// Query the name of a model input.
///
/// The returned name must be freed by the caller using tract_free_cstring.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_model_input_name(
    model: *const TractModel,
    input: usize,
    name: *mut *mut c_char,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, name);
        *name = std::ptr::null_mut();
        let m = &(*model).0;
        *name = CString::new(m.input_name(input)?)?.into_raw();
        Ok(())
    })
}

/// Query the input fact of a model.
///
/// Thre returned fact must be freed with tract_fact_destroy.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_model_input_fact(
    model: *const TractModel,
    input_id: usize,
    fact: *mut *mut TractFact,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, fact);
        *fact = std::ptr::null_mut();
        let f = (*model).0.input_fact(input_id)?;
        *fact = Box::into_raw(Box::new(TractFact(f)));
        Ok(())
    })
}

/// Query the name of a model output.
///
/// The returned name must be freed by the caller using tract_free_cstring.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_model_output_name(
    model: *const TractModel,
    output: usize,
    name: *mut *mut c_char,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, name);
        *name = std::ptr::null_mut();
        let m = &(*model).0;
        *name = CString::new(m.output_name(output)?)?.into_raw();
        Ok(())
    })
}

/// Query the output fact of a model.
///
/// Thre returned fact must be freed with tract_fact_destroy.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_model_output_fact(
    model: *const TractModel,
    input_id: usize,
    fact: *mut *mut TractFact,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, fact);
        *fact = std::ptr::null_mut();
        let f = (*model).0.output_fact(input_id)?;
        *fact = Box::into_raw(Box::new(TractFact(f)));
        Ok(())
    })
}

/// Apply a transform to the model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_model_transform(
    model: *mut TractModel,
    transform: *const i8,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, transform);
        let t = CStr::from_ptr(transform as _)
            .to_str()
            .context("failed to parse transform name (not utf8)")?;
        (*model).0.transform(t)
    })
}

/// Perform a profile of the model using the provided inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_runnable_profile_json(
    model: *mut TractRunnable,
    inputs: *mut *mut TractTensor,
    json: *mut *mut i8,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, json);

        let input: Option<Vec<Tensor>> = if !inputs.is_null() {
            let input_len = (*model).0.input_count()?;
            Some(
                std::slice::from_raw_parts(inputs, input_len)
                    .iter()
                    .map(|tv| (**tv).0.clone())
                    .collect(),
            )
        } else {
            None
        };

        let profile = (*model).0.profile_json(input)?;
        *json = CString::new(profile)?.into_raw() as _;
        Ok(())
    })
}

/// Convert a TypedModel into a TypedRunnableModel.
///
/// This function transfers ownership of the `model` argument to the newly-created `runnable` model.
///
/// Runnable are reference counted. When done, it should be released with `tract_runnable_release`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_model_into_runnable(
    model: *mut *mut TractModel,
    runnable: *mut *mut TractRunnable,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, runnable);
        let m = Box::from_raw(*model).0;
        *model = std::ptr::null_mut();
        *runnable = Box::into_raw(Box::new(TractRunnable(m.into_runnable()?))) as _;
        Ok(())
    })
}

/// Query the number of properties in a model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_model_property_count(
    model: *const TractModel,
    count: *mut usize,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, count);
        *count = (*model).0.property_keys()?.len();
        Ok(())
    })
}

/// Query the properties names of a model.
///
/// The "names" array should be big enough to fit `tract_model_property_count` string pointers.
///
/// Each name will have to be freed using `tract_free_cstring`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_model_property_names(
    model: *const TractModel,
    names: *mut *mut i8,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, names);
        for (ix, name) in (*model).0.property_keys()?.iter().enumerate() {
            *names.add(ix) = CString::new(&**name)?.into_raw() as _;
        }
        Ok(())
    })
}

/// Query a property tensor in a model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_model_property(
    model: *const TractModel,
    name: *const i8,
    tensor: *mut *mut TractTensor,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, name, tensor);
        let name = CStr::from_ptr(name as _)
            .to_str()
            .context("failed to parse property name (not utf8)")?
            .to_owned();
        let v = (*model).0.property(name).context("Property not found")?;
        *tensor = Box::into_raw(Box::new(TractTensor(v)));
        Ok(())
    })
}

/// Parse a fact specification string into an Fact.
///
/// The returned fact must be free with `tract_fact_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_model_parse_fact(
    model: *mut TractModel,
    spec: *const c_char,
    fact: *mut *mut TractFact,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, spec, fact);
        let spec = CStr::from_ptr(spec).to_str()?;
        let f: tract::Fact = spec.as_fact(&(*model).0)?.as_ref().clone();
        *fact = Box::into_raw(Box::new(TractFact(f)));
        Ok(())
    })
}

/// Destroy a TypedModel.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_model_destroy(model: *mut *mut TractModel) -> TRACT_RESULT {
    release!(model)
}

/// Set knob `name` to `value` for the whole process, below the environment
/// variable of the same name and a deployment config. See `set_global_knob` in
/// the Rust API.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_set_global_knob(
    name: *const c_char,
    value: *const c_char,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(name, value);
        let name = CStr::from_ptr(name).to_str()?;
        let value = CStr::from_ptr(value).to_str()?;
        tract::set_global_knob(name, value)
    })
}

/// Receives a message tract logs: its level (1 error, 2 warning, 3 info, 4 debug, 5 trace), the
/// module it comes from, its text, and the `user_data` given to `tract_set_log_callback`.
///
/// The strings are null-terminated UTF-8, valid during the call only. Any thread may make the call,
/// several at the same time, in the middle of a call to tract. The callback must return normally,
/// and not call tract.
#[allow(non_camel_case_types)]
pub type TRACT_LOG_CALLBACK = Option<
    unsafe extern "C" fn(
        level: u32,
        target: *const c_char,
        message: *const c_char,
        user_data: *mut c_void,
    ),
>;

struct CallbackLogger {
    callback: unsafe extern "C" fn(u32, *const c_char, *const c_char, *mut c_void),
    user_data: AtomicPtr<c_void>,
}

impl log::Log for CallbackLogger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::max_level()
    }

    fn log(&self, record: &log::Record) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let text = |text: String| CString::new(text.replace('\0', " ")).unwrap_or_default();
        let (target, message) = (text(record.target().into()), text(record.args().to_string()));
        let user_data = self.user_data.load(Ordering::Relaxed);
        unsafe {
            (self.callback)(record.level() as u32, target.as_ptr(), message.as_ptr(), user_data)
        }
    }

    fn flush(&self) {}
}

/// Hands the messages tract logs, up to `max_level`, to `callback`: 0 for none, 1 for errors only,
/// 2 for warnings too, then 3 info, 4 debug and 5 trace. Without it they are lost.
///
/// It can be called once in a process, best before anything else. `user_data` is passed to the
/// callback as is. It may be null, and must otherwise be valid, from any thread, until the process
/// ends.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_set_log_callback(
    max_level: u32,
    callback: TRACT_LOG_CALLBACK,
    user_data: *mut c_void,
) -> TRACT_RESULT {
    static LOGGER: OnceLock<CallbackLogger> = OnceLock::new();
    wrap(|| {
        let callback = callback.context("Unexpected null pointer callback")?;
        let max_level = log::LevelFilter::iter()
            .nth(max_level as usize)
            .with_context(|| format!("Log levels go from 0 to 5, got {max_level}"))?;
        let logger = CallbackLogger { callback, user_data: AtomicPtr::new(user_data) };
        anyhow::ensure!(LOGGER.set(logger).is_ok(), "A log callback is already set");
        let logger = LOGGER.get().context("The log callback was just set")?;
        log::set_logger(logger).map_err(|e| anyhow::anyhow!("Setting the log callback: {e}"))?;
        log::set_max_level(max_level);
        Ok(())
    })
}

// RUNTIME MODEL
pub struct TractRuntime(tract::Runtime);

/// Creates an instance of a tract Runtime that can be used to run model on a specific
/// hardware / software stack (like a GPU).
///
/// The returned object should be released with `tract_runtime_release`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_runtime_for_name(
    name: *const c_char,
    nnef: *mut *mut TractRuntime,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(nnef);
        let name = CStr::from_ptr(name).to_str()?;
        *nnef = Box::into_raw(Box::new(TractRuntime(tract::runtime_for_name(name)?)));
        Ok(())
    })
}

/// Query the name of a Runtime.
///
/// The returned name must be freed by the caller using tract_free_cstring.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_runtime_name(
    runtime: *const TractRuntime,
    name: *mut *mut c_char,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(runtime, name);
        *name = std::ptr::null_mut();
        let n = (*runtime).0.name()?;
        *name = CString::new(n)?.into_raw();
        Ok(())
    })
}

/// Convert a Model into a Runnable for this Runtime.
///
/// This function transfers ownership of the `model` argument to the newly-created `runnable` model.
///
/// Runnable are reference counted. When done, it should be released with `tract_runnable_release`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_runtime_prepare(
    runtime: *const TractRuntime,
    model: *mut *mut TractModel,
    runnable: *mut *mut TractRunnable,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(runtime, model, runnable);
        let m = Box::from_raw(*model).0;
        *model = std::ptr::null_mut();
        *runnable = Box::into_raw(Box::new(TractRunnable((*runtime).0.prepare(m)?))) as _;
        Ok(())
    })
}

/// Convert a Model into a Runnable for this Runtime, with run options.
///
/// `options` is a null-terminated utf-8 JSON object, or null for the defaults.
/// See `RunOptions` in the Rust API for the fields. An unknown field is an error.
///
/// Ownership of `model` goes as in `tract_runtime_prepare`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_runtime_prepare_with_options(
    runtime: *const TractRuntime,
    model: *mut *mut TractModel,
    options: *const c_char,
    runnable: *mut *mut TractRunnable,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(runtime, model, runnable);
        let options: RunOptionsSpec = if options.is_null() {
            RunOptions::new().into()
        } else {
            CStr::from_ptr(options).to_str()?.into()
        };
        let m = Box::from_raw(*model).0;
        *model = std::ptr::null_mut();
        *runnable =
            Box::into_raw(Box::new(TractRunnable((*runtime).0.prepare_with_options(m, options)?)))
                as _;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_runtime_release(runtime: *mut *mut TractRuntime) -> TRACT_RESULT {
    release!(runtime)
}

// RUNNABLE MODEL
pub struct TractRunnable(tract::Runnable);

/// Spawn a state from a runnable model.
///
/// This function does not take ownership of the `runnable` object, it can be used again to spawn
/// other state instances. The runnable object is internally reference counted, it will be
/// kept alive as long as any associated `State` exists (or as long as the `runnable` is not
/// explicitly release with `tract_runnable_release`).
///
/// `state` is a newly-created object. It should ultimately be detroyed with `tract_state_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_runnable_spawn_state(
    runnable: *mut TractRunnable,
    state: *mut *mut TractState,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(runnable, state);
        *state = std::ptr::null_mut();
        let s = (*runnable).0.spawn_state()?;
        *state = Box::into_raw(Box::new(TractState(s)));
        Ok(())
    })
}

/// Convenience function to run a stateless model.
///
/// `inputs` is a pointer to an pre-existing array of input TractTensor. Its length *must* be equal
/// to the number of inputs of the models. The function does not take ownership of the input
/// tensors.
/// `outputs` is a pointer to a pre-existing array of TractTensor pointers that will be overwritten
/// with pointers to output tensors. These tensors are under the responsiblity of the caller, it
/// will have to release them with `tract_tensor_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_runnable_run(
    runnable: *mut TractRunnable,
    inputs: *mut *mut TractTensor,
    outputs: *mut *mut TractTensor,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(runnable);
        let mut s = (*runnable).0.spawn_state()?;
        state_run(&mut s, inputs, outputs)
    })
}

/// Query a Runnable input counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_runnable_input_count(
    model: *const TractRunnable,
    inputs: *mut usize,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, inputs);
        let model = &(*model).0;
        *inputs = model.input_count()?;
        Ok(())
    })
}

/// Query an Runnable output counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_runnable_output_count(
    model: *const TractRunnable,
    outputs: *mut usize,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, outputs);
        let model = &(*model).0;
        *outputs = model.output_count()?;
        Ok(())
    })
}

/// Query the input fact of a runnable model.
///
/// Thre returned fact must be freed with tract_fact_destroy.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_runnable_input_fact(
    runnable: *const TractRunnable,
    input_id: usize,
    fact: *mut *mut TractFact,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(runnable, fact);
        *fact = std::ptr::null_mut();
        let f = (*runnable).0.input_fact(input_id)?;
        *fact = Box::into_raw(Box::new(TractFact(f)));
        Ok(())
    })
}

/// Query the output fact of a runnable model.
///
/// Thre returned fact must be freed with tract_fact_destroy.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_runnable_output_fact(
    runnable: *const TractRunnable,
    output_id: usize,
    fact: *mut *mut TractFact,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(runnable, fact);
        *fact = std::ptr::null_mut();
        let f = (*runnable).0.output_fact(output_id)?;
        *fact = Box::into_raw(Box::new(TractFact(f)));
        Ok(())
    })
}

/// Query the number of properties in a runnable model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_runnable_property_count(
    model: *const TractRunnable,
    count: *mut usize,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, count);
        *count = (*model).0.property_keys()?.len();
        Ok(())
    })
}

/// Query the properties names of a runnable model.
///
/// The "names" array should be big enough to fit `tract_model_property_count` string pointers.
///
/// Each name will have to be freed using `tract_free_cstring`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_runnable_property_names(
    model: *const TractRunnable,
    names: *mut *mut i8,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, names);
        for (ix, name) in (*model).0.property_keys()?.iter().enumerate() {
            *names.add(ix) = CString::new(&**name)?.into_raw() as _;
        }
        Ok(())
    })
}

/// Query a property tensor in a runnable model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_runnable_property(
    model: *const TractRunnable,
    name: *const i8,
    tensor: *mut *mut TractTensor,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, name, tensor);
        let name = CStr::from_ptr(name as _)
            .to_str()
            .context("failed to parse property name (not utf8)")?
            .to_owned();
        let v = (*model).0.property(name).context("Property not found")?;
        *tensor = Box::into_raw(Box::new(TractTensor(v)));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_runnable_release(runnable: *mut *mut TractRunnable) -> TRACT_RESULT {
    release!(runnable)
}

// TENSOR
pub struct TractTensor(tract::Tensor);

/// Create a TractTensor from caller data and metadata.
///
/// This call copies the data into tract space. All the pointers only need to be alive for the
/// duration of the call.
///
/// rank is the number of dimensions of the tensor (i.e. the length of the shape vector).
///
/// The returned tensor must be destroyed by `tract_tensor_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_tensor_from_bytes(
    datum_type: DatumType,
    rank: usize,
    shape: *const usize,
    data: *mut c_void,
    tensor: *mut *mut TractTensor,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(tensor);
        *tensor = std::ptr::null_mut();
        let shape = if rank == 0 {
            &[]
        } else {
            check_not_null!(shape);
            std::slice::from_raw_parts(shape, rank)
        };
        let len = shape
            .iter()
            .try_fold(datum_type.size_of(), |acc, &d| acc.checked_mul(d))
            .context("Tensor byte size overflows usize")?;
        let data = if len == 0 {
            &[]
        } else {
            check_not_null!(data);
            std::slice::from_raw_parts(data as *const u8, len)
        };
        let it = Tensor::from_bytes(datum_type, shape, data)?;
        *tensor = Box::into_raw(Box::new(TractTensor(it)));
        Ok(())
    })
}

/// Write a tensor as a debug string
///
/// The returned string must be freed by the caller using tract_free_cstring.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_tensor_dump(
    tensor: *const TractTensor,
    spec: *mut *mut c_char,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(tensor, spec);
        *spec = CString::new(format!("{:?}", (*tensor).0))?.into_raw();
        Ok(())
    })
}

/// Convert a tensor to a new datum type.
///
/// This function will perform a cheap shallow clone if the destination type is
/// the same as the current type, otherwise it returns a newly allocated Tensor instead.
///
/// In both cases, the returned tensor must be destroyed by `tract_tensor_destroy`.
/// The input tensor is not consumed, it still need to be destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_tensor_convert_to(
    input: *const TractTensor,
    datum_type: DatumType,
    output: *mut *mut TractTensor,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(input, output);
        *output = std::ptr::null_mut();
        let new = (*input).0.convert_to(datum_type)?;
        *output = Box::into_raw(Box::new(TractTensor(new)));
        Ok(())
    })
}

/// Destroy a tensor.
/// Clone a Tensor, creating an independent copy.
///
/// The returned tensor must be destroyed by `tract_tensor_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_tensor_clone(
    tensor: *const TractTensor,
    clone: *mut *mut TractTensor,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(tensor, clone);
        *clone = Box::into_raw(Box::new(TractTensor((*tensor).0.clone())));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_tensor_destroy(tensor: *mut *mut TractTensor) -> TRACT_RESULT {
    release!(tensor)
}

/// Inspect part of a tensor. Except `tensor`, all argument pointers can be null if only some specific bits
/// are required.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_tensor_as_bytes(
    tensor: *mut TractTensor,
    datum_type: *mut DatumType,
    rank: *mut usize,
    shape: *mut *const usize,
    data: *mut *const c_void,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(tensor);
        let tensor = &(*tensor).0;
        let bits = tensor.as_bytes()?;
        if !datum_type.is_null() {
            *datum_type = bits.0;
        }
        if !rank.is_null() {
            *rank = bits.1.len();
        }
        if !shape.is_null() {
            *shape = bits.1.as_ptr();
        }
        if !data.is_null() {
            *data = bits.2.as_ptr() as _;
        }
        Ok(())
    })
}

// NPY / NPZ
#[cfg(feature = "unstable-npyz")]
unsafe fn npyz_str<'a>(ptr: *const c_char, what: &str) -> Result<&'a str> {
    unsafe { CStr::from_ptr(ptr).to_str().with_context(|| format!("{what} is not utf8")) }
}

#[cfg(feature = "unstable-npyz")]
unsafe fn npyz_give_buffer(buffer: Vec<u8>, data: *mut *mut u8, len: *mut usize) {
    let buffer = buffer.into_boxed_slice();
    unsafe {
        *len = buffer.len();
        *data = Box::into_raw(buffer) as *mut u8;
    }
}

#[cfg(feature = "unstable-npyz")]
unsafe fn npyz_give_names(
    names: Vec<String>,
    count: *mut usize,
    dest: *mut *mut c_char,
) -> Result<()> {
    unsafe {
        if dest.is_null() {
            *count = names.len();
            return Ok(());
        }
        let capacity = *count;
        *count = names.len();
        anyhow::ensure!(
            names.len() <= capacity,
            "npz holds {} arrays, names array only has room for {capacity}",
            names.len(),
        );
        let names = names.into_iter().map(CString::new).collect::<Result<Vec<_>, _>>()?;
        for (ix, name) in names.into_iter().enumerate() {
            *dest.add(ix) = name.into_raw();
        }
        Ok(())
    }
}

#[cfg(feature = "unstable-npyz")]
unsafe fn npyz_named_tensors<'a>(
    count: usize,
    names: *const *const c_char,
    tensors: *const *const TractTensor,
) -> Result<Vec<(&'a str, &'a Tensor)>> {
    unsafe {
        if count == 0 {
            return Ok(vec![]);
        }
        check_not_null!(names, tensors);
        let names = std::slice::from_raw_parts(names, count);
        let tensors = std::slice::from_raw_parts(tensors, count);
        names
            .iter()
            .zip(tensors)
            .map(|(&name, &tensor)| {
                check_not_null!(name, tensor);
                Ok((npyz_str(name, "npz array name")?, &(*tensor).0))
            })
            .collect()
    }
}

/// Free a byte buffer allocated by libtract, with the length it was returned with.
///
/// Unstable: only available with the `unstable-npyz` feature.
#[cfg(feature = "unstable-npyz")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_free_buffer(data: *mut u8, len: usize) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(data);
        let _ = Box::from_raw(std::ptr::slice_from_raw_parts_mut(data, len));
        Ok(())
    })
}

/// Read a tensor from a numpy `.npy` file.
///
/// The returned tensor must be destroyed by `tract_tensor_destroy`.
///
/// Unstable: only available with the `unstable-npyz` feature.
#[cfg(feature = "unstable-npyz")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_tensor_load_npy(
    path: *const c_char,
    tensor: *mut *mut TractTensor,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(path, tensor);
        *tensor = std::ptr::null_mut();
        let it = Tensor::load_npy(npyz_str(path, "path")?)?;
        *tensor = Box::into_raw(Box::new(TractTensor(it)));
        Ok(())
    })
}

/// Read a tensor from the content of a numpy `.npy` file.
///
/// The returned tensor must be destroyed by `tract_tensor_destroy`.
///
/// Unstable: only available with the `unstable-npyz` feature.
#[cfg(feature = "unstable-npyz")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_tensor_load_npy_buffer(
    data: *const u8,
    len: usize,
    tensor: *mut *mut TractTensor,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(data, tensor);
        *tensor = std::ptr::null_mut();
        let it = Tensor::load_npy_buffer(std::slice::from_raw_parts(data, len))?;
        *tensor = Box::into_raw(Box::new(TractTensor(it)));
        Ok(())
    })
}

/// Write a tensor as a numpy `.npy` file.
///
/// Unstable: only available with the `unstable-npyz` feature.
#[cfg(feature = "unstable-npyz")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_tensor_save_npy(
    tensor: *const TractTensor,
    path: *const c_char,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(tensor, path);
        (*tensor).0.save_npy(npyz_str(path, "path")?)
    })
}

/// Serialize a tensor in numpy `.npy` format.
///
/// The returned buffer must be freed by `tract_free_buffer`, with the returned length.
///
/// Unstable: only available with the `unstable-npyz` feature.
#[cfg(feature = "unstable-npyz")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_tensor_to_npy_buffer(
    tensor: *const TractTensor,
    data: *mut *mut u8,
    len: *mut usize,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(tensor, data, len);
        npyz_give_buffer((*tensor).0.to_npy_buffer()?, data, len);
        Ok(())
    })
}

/// Query the names of the arrays in a `.npz` file, in archive order, without their `.npy`
/// suffix.
///
/// With a null `names`, only stores the number of arrays in `count`. Otherwise `count` must
/// hold the capacity of `names`, and receives the number of arrays: if it exceeds the
/// capacity (the file changed since the count was taken), nothing is written and an error is
/// returned. Each name must be freed by `tract_free_cstring`.
///
/// Unstable: only available with the `unstable-npyz` feature.
#[cfg(feature = "unstable-npyz")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_npz_names(
    path: *const c_char,
    count: *mut usize,
    names: *mut *mut c_char,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(path, count);
        npyz_give_names(tract::npz::names(npyz_str(path, "path")?)?, count, names)
    })
}

/// Same as `tract_npz_names`, from the content of a `.npz` file.
///
/// Unstable: only available with the `unstable-npyz` feature.
#[cfg(feature = "unstable-npyz")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_npz_names_buffer(
    data: *const u8,
    len: usize,
    count: *mut usize,
    names: *mut *mut c_char,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(data, count);
        npyz_give_names(
            tract::npz::names_buffer(std::slice::from_raw_parts(data, len))?,
            count,
            names,
        )
    })
}

/// Read one array of a `.npz` file. Only this entry is decompressed.
///
/// The returned tensor must be destroyed by `tract_tensor_destroy`.
///
/// Unstable: only available with the `unstable-npyz` feature.
#[cfg(feature = "unstable-npyz")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_npz_get(
    path: *const c_char,
    name: *const c_char,
    tensor: *mut *mut TractTensor,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(path, name, tensor);
        *tensor = std::ptr::null_mut();
        let it = tract::npz::get(npyz_str(path, "path")?, npyz_str(name, "name")?)?;
        *tensor = Box::into_raw(Box::new(TractTensor(it)));
        Ok(())
    })
}

/// Same as `tract_npz_get`, from the content of a `.npz` file.
///
/// Unstable: only available with the `unstable-npyz` feature.
#[cfg(feature = "unstable-npyz")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_npz_get_buffer(
    data: *const u8,
    len: usize,
    name: *const c_char,
    tensor: *mut *mut TractTensor,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(data, name, tensor);
        *tensor = std::ptr::null_mut();
        let data = std::slice::from_raw_parts(data, len);
        let it = tract::npz::get_buffer(data, npyz_str(name, "name")?)?;
        *tensor = Box::into_raw(Box::new(TractTensor(it)));
        Ok(())
    })
}

/// Write `count` named tensors as a `.npz` file, deflated if `compress` is set.
///
/// Unstable: only available with the `unstable-npyz` feature.
#[cfg(feature = "unstable-npyz")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_npz_save(
    path: *const c_char,
    count: usize,
    names: *const *const c_char,
    tensors: *const *const TractTensor,
    compress: bool,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(path);
        let tensors = npyz_named_tensors(count, names, tensors)?;
        tract::npz::save(npyz_str(path, "path")?, tensors, compress)
    })
}

/// Serialize `count` named tensors in `.npz` format, deflated if `compress` is set.
///
/// The returned buffer must be freed by `tract_free_buffer`, with the returned length.
///
/// Unstable: only available with the `unstable-npyz` feature.
#[cfg(feature = "unstable-npyz")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_npz_to_buffer(
    count: usize,
    names: *const *const c_char,
    tensors: *const *const TractTensor,
    compress: bool,
    data: *mut *mut u8,
    len: *mut usize,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(data, len);
        let tensors = npyz_named_tensors(count, names, tensors)?;
        npyz_give_buffer(tract::npz::to_buffer(tensors, compress)?, data, len);
        Ok(())
    })
}

// STATE
pub struct TractState(tract::State);

/// Run a turn on a model state
///
/// `inputs` is a pointer to an pre-existing array of input TractTensor. Its length *must* be equal
/// to the number of inputs of the models. The function does not take ownership of the input
/// tensors.
/// `outputs` is a pointer to a pre-existing array of TractTensor pointers that will be overwritten
/// with pointers to output tensors. These tensors are under the responsiblity of the caller, it
/// will have to release them with `tract_tensor_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_state_run(
    state: *mut TractState,
    inputs: *mut *mut TractTensor,
    outputs: *mut *mut TractTensor,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(state, inputs, outputs);
        state_run(&mut (*state).0, inputs, outputs)
    })
}

/// Query a State input counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_state_input_count(
    state: *const TractState,
    inputs: *mut usize,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(state, inputs);
        let state = &(*state).0;
        *inputs = state.input_count()?;
        Ok(())
    })
}

/// Query an State output counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_state_output_count(
    state: *const TractState,
    outputs: *mut usize,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(state, outputs);
        let state = &(*state).0;
        *outputs = state.output_count()?;
        Ok(())
    })
}

/// Clone a State, creating an independent copy.
///
/// `clone` will be overwritten with a pointer to the new state. The new state must eventually be
/// destroyed with `tract_state_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_state_clone(
    state: *const TractState,
    clone: *mut *mut TractState,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(state, clone);
        *clone = Box::into_raw(Box::new(TractState((*state).0.clone())));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_state_destroy(state: *mut *mut TractState) -> TRACT_RESULT {
    release!(state)
}

// FACT
pub struct TractFact(tract::Fact);

/// Gets the rank (aka number of axes/dimensions) of a fact.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_fact_rank(fact: *const TractFact, rank: *mut usize) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(fact, rank);
        *rank = (*fact).0.rank()?;
        Ok(())
    })
}

/// Extract the datum type of the fact.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_fact_datum_type(
    fact: *const TractFact,
    datum_type: *mut DatumType,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(fact, datum_type);
        *datum_type = (*fact).0.datum_type()?;
        Ok(())
    })
}

/// Extract the dimension from one dimension of the fact.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_fact_dim(
    fact: *const TractFact,
    axis: usize,
    dim: *mut *mut TractDim,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(fact, dim);
        let d = (*fact).0.dim(axis)?;
        *dim = Box::into_raw(Box::new(TractDim(d)));
        Ok(())
    })
}

/// Write a fact as its specification string.
///
/// The returned string must be freed by the caller using tract_free_cstring.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_fact_dump(
    fact: *const TractFact,
    spec: *mut *mut c_char,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(fact, spec);
        *spec = CString::new(format!("{}", (*fact).0))?.into_raw();
        Ok(())
    })
}

/// Clone a Fact, creating an independent copy.
///
/// The returned fact must be destroyed by `tract_fact_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_fact_clone(
    fact: *const TractFact,
    clone: *mut *mut TractFact,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(fact, clone);
        *clone = Box::into_raw(Box::new(TractFact((*fact).0.clone())));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_fact_destroy(fact: *mut *mut TractFact) -> TRACT_RESULT {
    release!(fact)
}

// INFERENCE FACT
pub struct TractInferenceFact(tract::InferenceFact);

/// Parse a fact specification string into an InferenceFact.
///
/// The returned fact must be free with `tract_inference_fact_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_inference_fact_parse(
    model: *mut TractInferenceModel,
    spec: *const c_char,
    fact: *mut *mut TractInferenceFact,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(model, spec, fact);
        let spec = CStr::from_ptr(spec).to_str()?;
        let f: tract::InferenceFact = spec.as_fact(&(*model).0)?.as_ref().clone();
        *fact = Box::into_raw(Box::new(TractInferenceFact(f)));
        Ok(())
    })
}

/// Creates an empty inference fact.
///
/// The returned fact must be freed by the caller using tract_inference_fact_destroy
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_inference_fact_empty(
    fact: *mut *mut TractInferenceFact,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(fact);
        *fact = Box::into_raw(Box::new(TractInferenceFact(Default::default())));
        Ok(())
    })
}

/// Write an inference fact as its specification string.
///
/// The returned string must be freed by the caller using tract_free_cstring.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_inference_fact_dump(
    fact: *const TractInferenceFact,
    spec: *mut *mut c_char,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(fact, spec);
        *spec = CString::new(format!("{}", (*fact).0))?.into_raw();
        Ok(())
    })
}

/// Clone an InferenceFact, creating an independent copy.
///
/// The returned fact must be destroyed by `tract_inference_fact_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_inference_fact_clone(
    fact: *const TractInferenceFact,
    clone: *mut *mut TractInferenceFact,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(fact, clone);
        *clone = Box::into_raw(Box::new(TractInferenceFact((*fact).0.clone())));
        Ok(())
    })
}

/// Destroy a fact.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_inference_fact_destroy(
    fact: *mut *mut TractInferenceFact,
) -> TRACT_RESULT {
    release!(fact)
}

/// Dim
pub struct TractDim(tract::Dim);

/// Substitute symbols by the provided values in the Dim, generating a new one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_dim_eval(
    dim: *const TractDim,
    nb_symbols: usize,
    symbols: *const *const i8,
    values: *const i64,
    result: *mut *mut TractDim,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(dim, symbols, values, result);
        let mut table = vec![];
        for i in 0..nb_symbols {
            let name = CStr::from_ptr(*symbols.add(i) as _)
                .to_str()
                .with_context(|| {
                    format!("failed to parse symbol name for {i}th symbol (not utf8)")
                })?
                .to_owned();
            table.push((name, *values.add(i)));
        }
        let r = (*dim).0.eval(table)?;
        *result = Box::into_raw(Box::new(TractDim(r)));
        Ok(())
    })
}

/// Try converting a Dim into an actual integer
///
/// Will fail if the Dim contains symbols.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_dim_to_int64(fact: *const TractDim, i: *mut i64) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(fact, i);
        *i = (*fact).0.to_int64()?;
        Ok(())
    })
}

/// Write a dim as its specification string.
///
/// The returned string must be freed by the caller using tract_free_cstring.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_dim_dump(
    dim: *const TractDim,
    spec: *mut *mut c_char,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(dim, spec);
        *spec = CString::new((*dim).0.to_string())?.into_raw();
        Ok(())
    })
}

/// Clone a Dim, creating an independent copy.
///
/// The returned dim must be destroyed by `tract_dim_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_dim_clone(
    dim: *const TractDim,
    clone: *mut *mut TractDim,
) -> TRACT_RESULT {
    wrap(|| unsafe {
        check_not_null!(dim, clone);
        *clone = Box::into_raw(Box::new(TractDim((*dim).0.clone())));
        Ok(())
    })
}

/// Destroy a dim.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tract_dim_destroy(dim: *mut *mut TractDim) -> TRACT_RESULT {
    release!(dim)
}

// MISC

// HELPERS

unsafe fn state_run(
    state: &mut State,
    inputs: *mut *mut TractTensor,
    outputs: *mut *mut TractTensor,
) -> Result<()> {
    unsafe {
        let values: Vec<_> = std::slice::from_raw_parts(inputs, state.input_count()?)
            .iter()
            .map(|tv| (**tv).0.clone())
            .collect();
        let values = state.run(values)?;
        for (i, value) in values.into_iter().enumerate() {
            *(outputs.add(i)) = Box::into_raw(Box::new(TractTensor(value)))
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn last_error() -> String {
        unsafe { CStr::from_ptr(tract_get_last_error()) }.to_string_lossy().into_owned()
    }

    /// A panic inside a C API call comes back as an error with its message, and the next call on
    /// the thread works.
    #[test]
    fn wrap_reports_a_panic_as_an_error() {
        assert_eq!(wrap(|| panic!("tract test panic")), TRACT_RESULT::TRACT_RESULT_KO);
        assert!(last_error().contains("tract panicked: tract test panic"), "{}", last_error());
        assert_eq!(wrap(|| Ok(())), TRACT_RESULT::TRACT_RESULT_OK);
        assert_eq!(wrap(|| anyhow::bail!("plain error")), TRACT_RESULT::TRACT_RESULT_KO);
        assert!(last_error().contains("plain error"), "{}", last_error());
    }

    unsafe extern "C" fn keep_message(
        level: u32,
        target: *const c_char,
        message: *const c_char,
        user_data: *mut c_void,
    ) {
        let messages = unsafe { &*(user_data as *const std::sync::Mutex<Vec<String>>) };
        let [target, message] =
            [target, message].map(|text| unsafe { CStr::from_ptr(text) }.to_string_lossy());
        messages.lock().unwrap().push(format!("{level} {target}: {message}"));
    }

    #[test]
    fn log_messages_reach_the_callback() {
        static MESSAGES: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
        let messages = &raw const MESSAGES as *mut c_void;
        let set = |level, callback| unsafe { tract_set_log_callback(level, callback, messages) };
        assert_eq!(set(2, None), TRACT_RESULT::TRACT_RESULT_KO);
        assert_eq!(set(6, Some(keep_message)), TRACT_RESULT::TRACT_RESULT_KO);
        assert!(last_error().contains("from 0 to 5"));
        assert_eq!(set(2, Some(keep_message)), TRACT_RESULT::TRACT_RESULT_OK);
        assert_eq!(set(2, Some(keep_message)), TRACT_RESULT::TRACT_RESULT_KO);
        log::warn!(target: "ffi-test", "one\0two");
        log::info!(target: "ffi-test", "too detailed");
        std::thread::spawn(|| log::error!(target: "ffi-test", "from a thread")).join().unwrap();
        let mut kept = MESSAGES.lock().unwrap().clone();
        kept.retain(|message| message.contains("ffi-test"));
        assert_eq!(kept, ["2 ffi-test: one two", "1 ffi-test: from a thread"]);
    }
}
