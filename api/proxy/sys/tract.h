#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
    typedef enum DatumType {
      TRACT_DATUM_TYPE_BOOL = 1,
      TRACT_DATUM_TYPE_U8 = 17,
      TRACT_DATUM_TYPE_U16 = 18,
      TRACT_DATUM_TYPE_U32 = 20,
      TRACT_DATUM_TYPE_U64 = 24,
      TRACT_DATUM_TYPE_I8 = 33,
      TRACT_DATUM_TYPE_I16 = 34,
      TRACT_DATUM_TYPE_I32 = 36,
      TRACT_DATUM_TYPE_I64 = 40,
      TRACT_DATUM_TYPE_F16 = 50,
      TRACT_DATUM_TYPE_F32 = 52,
      TRACT_DATUM_TYPE_F64 = 56,
      TRACT_DATUM_TYPE_BF16 = 98,
      TRACT_DATUM_TYPE_COMPLEX_I16 = 66,
      TRACT_DATUM_TYPE_COMPLEX_I32 = 68,
      TRACT_DATUM_TYPE_COMPLEX_I64 = 72,
      TRACT_DATUM_TYPE_COMPLEX_F16 = 82,
      TRACT_DATUM_TYPE_COMPLEX_F32 = 84,
      TRACT_DATUM_TYPE_COMPLEX_F64 = 88,
    } DatumType;


/**
 * Used as a return type of functions that can encounter errors.
 * If the function encountered an error, you can retrieve it using the `tract_get_last_error`
 * function
 *
 * A panic inside tract is reported as an error too. An object the call was changing, such as a
 * model or a state, must then be destroyed, not used again. On the CPU, a run does not change its
 * runnable, which can serve the next one.
 */
typedef enum TRACT_RESULT {
  /**
   * The function returned successfully
   */
  TRACT_RESULT_OK = 0,
  /**
   * The function returned an error
   */
  TRACT_RESULT_KO = 1,
} TRACT_RESULT;

/**
 * Dim
 */
typedef struct TractDim TractDim;

typedef struct TractFact TractFact;

typedef struct TractInferenceFact TractInferenceFact;

typedef struct TractInferenceModel TractInferenceModel;

typedef struct TractModel TractModel;

typedef struct TractNnef TractNnef;

typedef struct TractOnnx TractOnnx;

typedef struct TractRunnable TractRunnable;

typedef struct TractRuntime TractRuntime;

typedef struct TractState TractState;

typedef struct TractTensor TractTensor;

/**
 * Receives a message tract logs: its level (1 error, 2 warning, 3 info, 4 debug, 5 trace), the
 * module it comes from, its text, and the `user_data` given to `tract_set_log_callback`.
 *
 * The strings are null-terminated UTF-8, valid during the call only. Any thread may make the call,
 * several at the same time, in the middle of a call to tract. The callback must return normally,
 * and not call tract.
 */
typedef void (*TRACT_LOG_CALLBACK)(uint32_t level,
                                   const char *target,
                                   const char *message,
                                   void *user_data);

/**
 * Retrieve the last error that happened in this thread. A function encountered an error if
 * its return type is of type `TRACT_RESULT` and it returned `TRACT_RESULT_KO`.
 *
 * # Return value
 *  It returns a pointer to a null-terminated UTF-8 string that will contain the error description.
 *  Rust side keeps ownership of the buffer. It will be valid as long as no other tract calls is
 *  performed by the thread.
 *  If no error occured, null is returned.
 */
const char *tract_get_last_error(void);

/**
 * Returns a pointer to a static buffer containing a null-terminated version string.
 *
 * The returned pointer must not be freed.
 */
const char *tract_version(void);

/**
 * Frees a string allocated by libtract.
 */
void tract_free_cstring(char *ptr);

/**
 * Creates an instance of an NNEF framework and parser that can be used to load and dump NNEF models.
 *
 * The returned object should be destroyed with `tract_nnef_destroy` once the model
 * has been loaded.
 */
enum TRACT_RESULT tract_nnef_create(struct TractNnef **nnef);

enum TRACT_RESULT tract_nnef_disable_tract_core(struct TractNnef *nnef);

enum TRACT_RESULT tract_nnef_enable_tract_extra(struct TractNnef *nnef);

enum TRACT_RESULT tract_nnef_enable_tract_transformers(struct TractNnef *nnef);

enum TRACT_RESULT tract_nnef_enable_onnx(struct TractNnef *nnef);

enum TRACT_RESULT tract_nnef_enable_pulse(struct TractNnef *nnef);

enum TRACT_RESULT tract_nnef_enable_extended_identifier_syntax(struct TractNnef *nnef);

/**
 * Destroy the NNEF parser. It is safe to detroy the NNEF parser once the model had been loaded.
 */
enum TRACT_RESULT tract_nnef_destroy(struct TractNnef **nnef);

/**
 * Parse and load an NNEF model as a tract TypedModel.
 *
 * `path` is a null-terminated utf-8 string pointer. It can be an archive (tar or tar.gz file) or a
 * directory.
 */
enum TRACT_RESULT tract_nnef_load(const struct TractNnef *nnef,
                                  const char *path,
                                  struct TractModel **model);

/**
 * Parse and load an NNEF buffer as a tract TypedModel.
 *
 * `data` is a buffer pointer
 * `len` ise the buffer len
 */
enum TRACT_RESULT tract_nnef_load_buffer(const struct TractNnef *nnef,
                                         const void *data,
                                         uintptr_t len,
                                         struct TractModel **model);

/**
 * Dump a TypedModel as a NNEF tar file.
 *
 * `path` is a null-terminated utf-8 string pointer to the `.tar` file to be created.
 *
 * This function creates a plain, non-compressed, archive.
 */
enum TRACT_RESULT tract_nnef_write_model_to_tar(const struct TractNnef *nnef,
                                                const char *path,
                                                const struct TractModel *model);

/**
 * Dump a TypedModel as a NNEF .tar.gz file.
 *
 * `path` is a null-terminated utf-8 string pointer to the `.tar.gz` file to be created.
 */
enum TRACT_RESULT tract_nnef_write_model_to_tar_gz(const struct TractNnef *nnef,
                                                   const char *path,
                                                   const struct TractModel *model);

/**
 * Dump a TypedModel as a NNEF directory.
 *
 * `path` is a null-terminated utf-8 string pointer to the directory to be created.
 *
 * This function creates a plain, non-compressed, archive.
 */
enum TRACT_RESULT tract_nnef_write_model_to_dir(const struct TractNnef *nnef,
                                                const char *path,
                                                const struct TractModel *model);

/**
 * Creates an instance of an ONNX framework and parser that can be used to load models.
 *
 * The returned object should be destroyed with `tract_nnef_destroy` once the model
 * has been loaded.
 */
enum TRACT_RESULT tract_onnx_create(struct TractOnnx **onnx);

/**
 * Destroy the NNEF parser. It is safe to detroy the NNEF parser once the model had been loaded.
 */
enum TRACT_RESULT tract_onnx_destroy(struct TractOnnx **onnx);

/**
 * Parse and load an ONNX model as a tract InferenceModel.
 *
 * `path` is a null-terminated utf-8 string pointer. It must point to a `.onnx` model file.
 */
enum TRACT_RESULT tract_onnx_load(const struct TractOnnx *onnx,
                                  const char *path,
                                  struct TractInferenceModel **model);

/**
 * Parse and load an ONNX model as a tract InferenceModel, with loader options.
 *
 * `options` is a null-terminated utf-8 JSON object, or null for the defaults.
 * See `OnnxOptions` in the Rust API for the fields. An unknown field is an error.
 */
enum TRACT_RESULT tract_onnx_load_with_options(const struct TractOnnx *onnx,
                                               const char *path,
                                               const char *options,
                                               struct TractInferenceModel **model);

/**
 * Parse and load an ONNX buffer as a tract InferenceModel, with loader options.
 *
 * See `tract_onnx_load_with_options` for `options`.
 */
enum TRACT_RESULT tract_onnx_load_buffer_with_options(const struct TractOnnx *onnx,
                                                      const void *data,
                                                      uintptr_t len,
                                                      const char *options,
                                                      struct TractInferenceModel **model);

/**
 * Parse and load an ONNX buffer as a tract InferenceModel.
 *
 * `data` is a buffer pointer
 * `len` ise the buffer len
 */
enum TRACT_RESULT tract_onnx_load_buffer(const struct TractOnnx *onnx,
                                         const void *data,
                                         uintptr_t len,
                                         struct TractInferenceModel **model);

/**
 * Query an InferenceModel input counts.
 */
enum TRACT_RESULT tract_inference_model_input_count(const struct TractInferenceModel *model,
                                                    uintptr_t *inputs);

/**
 * Query an InferenceModel output counts.
 */
enum TRACT_RESULT tract_inference_model_output_count(const struct TractInferenceModel *model,
                                                     uintptr_t *outputs);

/**
 * Query the name of a model input.
 *
 * The returned name must be freed by the caller using tract_free_cstring.
 */
enum TRACT_RESULT tract_inference_model_input_name(const struct TractInferenceModel *model,
                                                   uintptr_t input,
                                                   char **name);

/**
 * Query the name of a model output.
 *
 * The returned name must be freed by the caller using tract_free_cstring.
 */
enum TRACT_RESULT tract_inference_model_output_name(const struct TractInferenceModel *model,
                                                    uintptr_t output,
                                                    int8_t **name);

/**
 * Query a model input fact.
 */
enum TRACT_RESULT tract_inference_model_input_fact(const struct TractInferenceModel *model,
                                                   uintptr_t input_id,
                                                   struct TractInferenceFact **fact);

/**
 * Set an input fact of an InferenceModel.
 *
 * The `fact` argument is only borrowed by this function, it still must be destroyed.
 * `fact` can be set to NULL to erase the current output fact of the model.
 */
enum TRACT_RESULT tract_inference_model_set_input_fact(struct TractInferenceModel *model,
                                                       uintptr_t input_id,
                                                       const struct TractInferenceFact *fact);

/**
 * Query an output fact for an InferenceModel.
 *
 * The return model must be freed using `tract_inference_fact_destroy`.
 */
enum TRACT_RESULT tract_inference_model_output_fact(const struct TractInferenceModel *model,
                                                    uintptr_t output_id,
                                                    struct TractInferenceFact **fact);

/**
 * Set an output fact of an InferenceModel.
 *
 * The `fact` argument is only borrowed by this function, it still must be destroyed.
 * `fact` can be set to NULL to erase the current output fact of the model.
 */
enum TRACT_RESULT tract_inference_model_set_output_fact(struct TractInferenceModel *model,
                                                        uintptr_t output_id,
                                                        const struct TractInferenceFact *fact);

/**
 * Analyse an InferencedModel in-place.
 */
enum TRACT_RESULT tract_inference_model_analyse(struct TractInferenceModel *model);

/**
 * Transform a fully analysed InferenceModel to a TypedModel.
 *
 * This function takes ownership of the InferenceModel `model` whether it succeeds
 * or not. `tract_inference_model_destroy` must not be used on `model`.
 *
 * On the other hand, caller will be owning the newly created typed model.
 */
enum TRACT_RESULT tract_inference_model_into_model(struct TractInferenceModel **model,
                                                   struct TractModel **typed);

/**
 * Destroy an InferenceModel.
 */
enum TRACT_RESULT tract_inference_model_destroy(struct TractInferenceModel **model);

/**
 * Query an InferenceModel input counts.
 */
enum TRACT_RESULT tract_model_input_count(const struct TractModel *model, uintptr_t *inputs);

/**
 * Query an InferenceModel output counts.
 */
enum TRACT_RESULT tract_model_output_count(const struct TractModel *model, uintptr_t *outputs);

/**
 * Query the name of a model input.
 *
 * The returned name must be freed by the caller using tract_free_cstring.
 */
enum TRACT_RESULT tract_model_input_name(const struct TractModel *model,
                                         uintptr_t input,
                                         char **name);

/**
 * Query the input fact of a model.
 *
 * Thre returned fact must be freed with tract_fact_destroy.
 */
enum TRACT_RESULT tract_model_input_fact(const struct TractModel *model,
                                         uintptr_t input_id,
                                         struct TractFact **fact);

/**
 * Query the name of a model output.
 *
 * The returned name must be freed by the caller using tract_free_cstring.
 */
enum TRACT_RESULT tract_model_output_name(const struct TractModel *model,
                                          uintptr_t output,
                                          char **name);

/**
 * Query the output fact of a model.
 *
 * Thre returned fact must be freed with tract_fact_destroy.
 */
enum TRACT_RESULT tract_model_output_fact(const struct TractModel *model,
                                          uintptr_t input_id,
                                          struct TractFact **fact);

/**
 * Apply a transform to the model.
 */
enum TRACT_RESULT tract_model_transform(struct TractModel *model, const int8_t *transform);

/**
 * Perform a profile of the model using the provided inputs.
 */
enum TRACT_RESULT tract_runnable_profile_json(struct TractRunnable *model,
                                              struct TractTensor **inputs,
                                              int8_t **json);

/**
 * Convert a TypedModel into a TypedRunnableModel.
 *
 * This function transfers ownership of the `model` argument to the newly-created `runnable` model.
 *
 * Runnable are reference counted. When done, it should be released with `tract_runnable_release`.
 */
enum TRACT_RESULT tract_model_into_runnable(struct TractModel **model,
                                            struct TractRunnable **runnable);

/**
 * Query the number of properties in a model.
 */
enum TRACT_RESULT tract_model_property_count(const struct TractModel *model, uintptr_t *count);

/**
 * Query the properties names of a model.
 *
 * The "names" array should be big enough to fit `tract_model_property_count` string pointers.
 *
 * Each name will have to be freed using `tract_free_cstring`.
 */
enum TRACT_RESULT tract_model_property_names(const struct TractModel *model, int8_t **names);

/**
 * Query a property tensor in a model.
 */
enum TRACT_RESULT tract_model_property(const struct TractModel *model,
                                       const int8_t *name,
                                       struct TractTensor **tensor);

/**
 * Parse a fact specification string into an Fact.
 *
 * The returned fact must be free with `tract_fact_destroy`.
 */
enum TRACT_RESULT tract_model_parse_fact(struct TractModel *model,
                                         const char *spec,
                                         struct TractFact **fact);

/**
 * Destroy a TypedModel.
 */
enum TRACT_RESULT tract_model_destroy(struct TractModel **model);

/**
 * Set knob `name` to `value` for the whole process, below the environment
 * variable of the same name and a deployment config. See `set_global_knob` in
 * the Rust API.
 */
enum TRACT_RESULT tract_set_global_knob(const char *name, const char *value);

/**
 * Hands the messages tract logs, up to `max_level`, to `callback`: 0 for none, 1 for errors only,
 * 2 for warnings too, then 3 info, 4 debug and 5 trace. Without it they are lost.
 *
 * It can be called once in a process, best before anything else. `user_data` is passed to the
 * callback as is. It may be null, and must otherwise be valid, from any thread, until the process
 * ends.
 */
enum TRACT_RESULT tract_set_log_callback(uint32_t max_level,
                                         TRACT_LOG_CALLBACK callback,
                                         void *user_data);

/**
 * Creates an instance of a tract Runtime that can be used to run model on a specific
 * hardware / software stack (like a GPU).
 *
 * The returned object should be released with `tract_runtime_release`.
 */
enum TRACT_RESULT tract_runtime_for_name(const char *name, struct TractRuntime **nnef);

/**
 * Query the name of a Runtime.
 *
 * The returned name must be freed by the caller using tract_free_cstring.
 */
enum TRACT_RESULT tract_runtime_name(const struct TractRuntime *runtime, char **name);

/**
 * Convert a Model into a Runnable for this Runtime.
 *
 * This function transfers ownership of the `model` argument to the newly-created `runnable` model.
 *
 * Runnable are reference counted. When done, it should be released with `tract_runnable_release`.
 */
enum TRACT_RESULT tract_runtime_prepare(const struct TractRuntime *runtime,
                                        struct TractModel **model,
                                        struct TractRunnable **runnable);

/**
 * Convert a Model into a Runnable for this Runtime, with run options.
 *
 * `options` is a null-terminated utf-8 JSON object, or null for the defaults.
 * See `RunOptions` in the Rust API for the fields. An unknown field is an error.
 *
 * Ownership of `model` goes as in `tract_runtime_prepare`.
 */
enum TRACT_RESULT tract_runtime_prepare_with_options(const struct TractRuntime *runtime,
                                                     struct TractModel **model,
                                                     const char *options,
                                                     struct TractRunnable **runnable);

enum TRACT_RESULT tract_runtime_release(struct TractRuntime **runtime);

/**
 * Spawn a state from a runnable model.
 *
 * This function does not take ownership of the `runnable` object, it can be used again to spawn
 * other state instances. The runnable object is internally reference counted, it will be
 * kept alive as long as any associated `State` exists (or as long as the `runnable` is not
 * explicitly release with `tract_runnable_release`).
 *
 * `state` is a newly-created object. It should ultimately be detroyed with `tract_state_destroy`.
 */
enum TRACT_RESULT tract_runnable_spawn_state(struct TractRunnable *runnable,
                                             struct TractState **state);

/**
 * Convenience function to run a stateless model.
 *
 * `inputs` is a pointer to an pre-existing array of input TractTensor. Its length *must* be equal
 * to the number of inputs of the models. The function does not take ownership of the input
 * tensors.
 * `outputs` is a pointer to a pre-existing array of TractTensor pointers that will be overwritten
 * with pointers to output tensors. These tensors are under the responsiblity of the caller, it
 * will have to release them with `tract_tensor_destroy`.
 */
enum TRACT_RESULT tract_runnable_run(struct TractRunnable *runnable,
                                     struct TractTensor **inputs,
                                     struct TractTensor **outputs);

/**
 * Query a Runnable input counts.
 */
enum TRACT_RESULT tract_runnable_input_count(const struct TractRunnable *model, uintptr_t *inputs);

/**
 * Query an Runnable output counts.
 */
enum TRACT_RESULT tract_runnable_output_count(const struct TractRunnable *model,
                                              uintptr_t *outputs);

/**
 * Query the input fact of a runnable model.
 *
 * Thre returned fact must be freed with tract_fact_destroy.
 */
enum TRACT_RESULT tract_runnable_input_fact(const struct TractRunnable *runnable,
                                            uintptr_t input_id,
                                            struct TractFact **fact);

/**
 * Query the output fact of a runnable model.
 *
 * Thre returned fact must be freed with tract_fact_destroy.
 */
enum TRACT_RESULT tract_runnable_output_fact(const struct TractRunnable *runnable,
                                             uintptr_t output_id,
                                             struct TractFact **fact);

/**
 * Query the number of properties in a runnable model.
 */
enum TRACT_RESULT tract_runnable_property_count(const struct TractRunnable *model,
                                                uintptr_t *count);

/**
 * Query the properties names of a runnable model.
 *
 * The "names" array should be big enough to fit `tract_model_property_count` string pointers.
 *
 * Each name will have to be freed using `tract_free_cstring`.
 */
enum TRACT_RESULT tract_runnable_property_names(const struct TractRunnable *model, int8_t **names);

/**
 * Query a property tensor in a runnable model.
 */
enum TRACT_RESULT tract_runnable_property(const struct TractRunnable *model,
                                          const int8_t *name,
                                          struct TractTensor **tensor);

enum TRACT_RESULT tract_runnable_release(struct TractRunnable **runnable);

/**
 * Create a TractTensor from caller data and metadata.
 *
 * This call copies the data into tract space. All the pointers only need to be alive for the
 * duration of the call.
 *
 * rank is the number of dimensions of the tensor (i.e. the length of the shape vector).
 *
 * The returned tensor must be destroyed by `tract_tensor_destroy`.
 */
enum TRACT_RESULT tract_tensor_from_bytes(DatumType datum_type,
                                          uintptr_t rank,
                                          const uintptr_t *shape,
                                          void *data,
                                          struct TractTensor **tensor);

/**
 * Write a tensor as a debug string
 *
 * The returned string must be freed by the caller using tract_free_cstring.
 */
enum TRACT_RESULT tract_tensor_dump(const struct TractTensor *tensor, char **spec);

/**
 * Convert a tensor to a new datum type.
 *
 * This function will perform a cheap shallow clone if the destination type is
 * the same as the current type, otherwise it returns a newly allocated Tensor instead.
 *
 * In both cases, the returned tensor must be destroyed by `tract_tensor_destroy`.
 * The input tensor is not consumed, it still need to be destroyed.
 */
enum TRACT_RESULT tract_tensor_convert_to(const struct TractTensor *input,
                                          DatumType datum_type,
                                          struct TractTensor **output);

/**
 * Destroy a tensor.
 * Clone a Tensor, creating an independent copy.
 *
 * The returned tensor must be destroyed by `tract_tensor_destroy`.
 */
enum TRACT_RESULT tract_tensor_clone(const struct TractTensor *tensor, struct TractTensor **clone);

enum TRACT_RESULT tract_tensor_destroy(struct TractTensor **tensor);

/**
 * Inspect part of a tensor. Except `tensor`, all argument pointers can be null if only some specific bits
 * are required.
 */
enum TRACT_RESULT tract_tensor_as_bytes(struct TractTensor *tensor,
                                        DatumType *datum_type,
                                        uintptr_t *rank,
                                        const uintptr_t **shape,
                                        const void **data);

#if defined(TRACT_UNSTABLE_NPYZ)
/**
 * Free a byte buffer allocated by libtract, with the length it was returned with.
 *
 * Unstable: only available with the `unstable-npyz` feature.
 */
enum TRACT_RESULT tract_free_buffer(uint8_t *data, uintptr_t len);
#endif

#if defined(TRACT_UNSTABLE_NPYZ)
/**
 * Read a tensor from a numpy `.npy` file.
 *
 * The returned tensor must be destroyed by `tract_tensor_destroy`.
 *
 * Unstable: only available with the `unstable-npyz` feature.
 */
enum TRACT_RESULT tract_tensor_load_npy(const char *path, struct TractTensor **tensor);
#endif

#if defined(TRACT_UNSTABLE_NPYZ)
/**
 * Read a tensor from the content of a numpy `.npy` file.
 *
 * The returned tensor must be destroyed by `tract_tensor_destroy`.
 *
 * Unstable: only available with the `unstable-npyz` feature.
 */
enum TRACT_RESULT tract_tensor_load_npy_buffer(const uint8_t *data,
                                               uintptr_t len,
                                               struct TractTensor **tensor);
#endif

#if defined(TRACT_UNSTABLE_NPYZ)
/**
 * Write a tensor as a numpy `.npy` file.
 *
 * Unstable: only available with the `unstable-npyz` feature.
 */
enum TRACT_RESULT tract_tensor_save_npy(const struct TractTensor *tensor, const char *path);
#endif

#if defined(TRACT_UNSTABLE_NPYZ)
/**
 * Serialize a tensor in numpy `.npy` format.
 *
 * The returned buffer must be freed by `tract_free_buffer`, with the returned length.
 *
 * Unstable: only available with the `unstable-npyz` feature.
 */
enum TRACT_RESULT tract_tensor_to_npy_buffer(const struct TractTensor *tensor,
                                             uint8_t **data,
                                             uintptr_t *len);
#endif

#if defined(TRACT_UNSTABLE_NPYZ)
/**
 * Query the names of the arrays in a `.npz` file, in archive order, without their `.npy`
 * suffix.
 *
 * With a null `names`, only stores the number of arrays in `count`. Otherwise `count` must
 * hold the capacity of `names`, and receives the number of arrays: if it exceeds the
 * capacity (the file changed since the count was taken), nothing is written and an error is
 * returned. Each name must be freed by `tract_free_cstring`.
 *
 * Unstable: only available with the `unstable-npyz` feature.
 */
enum TRACT_RESULT tract_npz_names(const char *path, uintptr_t *count, char **names);
#endif

#if defined(TRACT_UNSTABLE_NPYZ)
/**
 * Same as `tract_npz_names`, from the content of a `.npz` file.
 *
 * Unstable: only available with the `unstable-npyz` feature.
 */
enum TRACT_RESULT tract_npz_names_buffer(const uint8_t *data,
                                         uintptr_t len,
                                         uintptr_t *count,
                                         char **names);
#endif

#if defined(TRACT_UNSTABLE_NPYZ)
/**
 * Read one array of a `.npz` file. Only this entry is decompressed.
 *
 * The returned tensor must be destroyed by `tract_tensor_destroy`.
 *
 * Unstable: only available with the `unstable-npyz` feature.
 */
enum TRACT_RESULT tract_npz_get(const char *path, const char *name, struct TractTensor **tensor);
#endif

#if defined(TRACT_UNSTABLE_NPYZ)
/**
 * Same as `tract_npz_get`, from the content of a `.npz` file.
 *
 * Unstable: only available with the `unstable-npyz` feature.
 */
enum TRACT_RESULT tract_npz_get_buffer(const uint8_t *data,
                                       uintptr_t len,
                                       const char *name,
                                       struct TractTensor **tensor);
#endif

#if defined(TRACT_UNSTABLE_NPYZ)
/**
 * Write `count` named tensors as a `.npz` file, deflated if `compress` is set.
 *
 * Unstable: only available with the `unstable-npyz` feature.
 */
enum TRACT_RESULT tract_npz_save(const char *path,
                                 uintptr_t count,
                                 const char *const *names,
                                 const struct TractTensor *const *tensors,
                                 bool compress);
#endif

#if defined(TRACT_UNSTABLE_NPYZ)
/**
 * Serialize `count` named tensors in `.npz` format, deflated if `compress` is set.
 *
 * The returned buffer must be freed by `tract_free_buffer`, with the returned length.
 *
 * Unstable: only available with the `unstable-npyz` feature.
 */
enum TRACT_RESULT tract_npz_to_buffer(uintptr_t count,
                                      const char *const *names,
                                      const struct TractTensor *const *tensors,
                                      bool compress,
                                      uint8_t **data,
                                      uintptr_t *len);
#endif

/**
 * Run a turn on a model state
 *
 * `inputs` is a pointer to an pre-existing array of input TractTensor. Its length *must* be equal
 * to the number of inputs of the models. The function does not take ownership of the input
 * tensors.
 * `outputs` is a pointer to a pre-existing array of TractTensor pointers that will be overwritten
 * with pointers to output tensors. These tensors are under the responsiblity of the caller, it
 * will have to release them with `tract_tensor_destroy`.
 */
enum TRACT_RESULT tract_state_run(struct TractState *state,
                                  struct TractTensor **inputs,
                                  struct TractTensor **outputs);

/**
 * Query a State input counts.
 */
enum TRACT_RESULT tract_state_input_count(const struct TractState *state, uintptr_t *inputs);

/**
 * Query an State output counts.
 */
enum TRACT_RESULT tract_state_output_count(const struct TractState *state, uintptr_t *outputs);

/**
 * Clone a State, creating an independent copy.
 *
 * `clone` will be overwritten with a pointer to the new state. The new state must eventually be
 * destroyed with `tract_state_destroy`.
 */
enum TRACT_RESULT tract_state_clone(const struct TractState *state, struct TractState **clone);

enum TRACT_RESULT tract_state_destroy(struct TractState **state);

/**
 * Gets the rank (aka number of axes/dimensions) of a fact.
 */
enum TRACT_RESULT tract_fact_rank(const struct TractFact *fact, uintptr_t *rank);

/**
 * Extract the datum type of the fact.
 */
enum TRACT_RESULT tract_fact_datum_type(const struct TractFact *fact, DatumType *datum_type);

/**
 * Extract the dimension from one dimension of the fact.
 */
enum TRACT_RESULT tract_fact_dim(const struct TractFact *fact,
                                 uintptr_t axis,
                                 struct TractDim **dim);

/**
 * Write a fact as its specification string.
 *
 * The returned string must be freed by the caller using tract_free_cstring.
 */
enum TRACT_RESULT tract_fact_dump(const struct TractFact *fact, char **spec);

/**
 * Clone a Fact, creating an independent copy.
 *
 * The returned fact must be destroyed by `tract_fact_destroy`.
 */
enum TRACT_RESULT tract_fact_clone(const struct TractFact *fact, struct TractFact **clone);

enum TRACT_RESULT tract_fact_destroy(struct TractFact **fact);

/**
 * Parse a fact specification string into an InferenceFact.
 *
 * The returned fact must be free with `tract_inference_fact_destroy`.
 */
enum TRACT_RESULT tract_inference_fact_parse(struct TractInferenceModel *model,
                                             const char *spec,
                                             struct TractInferenceFact **fact);

/**
 * Creates an empty inference fact.
 *
 * The returned fact must be freed by the caller using tract_inference_fact_destroy
 */
enum TRACT_RESULT tract_inference_fact_empty(struct TractInferenceFact **fact);

/**
 * Write an inference fact as its specification string.
 *
 * The returned string must be freed by the caller using tract_free_cstring.
 */
enum TRACT_RESULT tract_inference_fact_dump(const struct TractInferenceFact *fact, char **spec);

/**
 * Clone an InferenceFact, creating an independent copy.
 *
 * The returned fact must be destroyed by `tract_inference_fact_destroy`.
 */
enum TRACT_RESULT tract_inference_fact_clone(const struct TractInferenceFact *fact,
                                             struct TractInferenceFact **clone);

/**
 * Destroy a fact.
 */
enum TRACT_RESULT tract_inference_fact_destroy(struct TractInferenceFact **fact);

/**
 * Substitute symbols by the provided values in the Dim, generating a new one.
 */
enum TRACT_RESULT tract_dim_eval(const struct TractDim *dim,
                                 uintptr_t nb_symbols,
                                 const int8_t *const *symbols,
                                 const int64_t *values,
                                 struct TractDim **result);

/**
 * Try converting a Dim into an actual integer
 *
 * Will fail if the Dim contains symbols.
 */
enum TRACT_RESULT tract_dim_to_int64(const struct TractDim *fact, int64_t *i);

/**
 * Write a dim as its specification string.
 *
 * The returned string must be freed by the caller using tract_free_cstring.
 */
enum TRACT_RESULT tract_dim_dump(const struct TractDim *dim, char **spec);

/**
 * Clone a Dim, creating an independent copy.
 *
 * The returned dim must be destroyed by `tract_dim_destroy`.
 */
enum TRACT_RESULT tract_dim_clone(const struct TractDim *dim, struct TractDim **clone);

/**
 * Destroy a dim.
 */
enum TRACT_RESULT tract_dim_destroy(struct TractDim **dim);
