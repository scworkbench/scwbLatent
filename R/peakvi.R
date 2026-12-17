.latent_peakvi_batch <- function(readers, context, staged, stage, key, input) {
  snapshot <- readers$cell_metadata()
  fields <- snapshot$fields
  if (!identical(snapshot$schema, "scworkbench.ordered_cell_metadata.snapshot.v1") ||
      !identical(snapshot$matrix_input, input) ||
      !identical(snapshot$matrix_id, context$input_ids[[input]]) ||
      !identical(as.character(unlist(snapshot$cell_id, use.names = FALSE)), staged$cells) ||
      length(fields) != as.integer(!is.null(key)))
    .latent_fail("PeakVI batch snapshot differs from the effective matrix axis")
  if (is.null(key)) return(staged)
  field <- fields[[1L]]
  if (!identical(field$parameter, "batch_key") || !identical(field$name, key) ||
      !identical(field$value_type, "categorical") ||
      length(field$values) != length(staged$cells) ||
      !all(vapply(field$values, function(x) is.character(x) && length(x) == 1L &&
        !is.na(x) && nzchar(trimws(x)), logical(1))))
    .latent_fail("PeakVI requires one nonempty categorical batch label per cell")
  path <- file.path(stage, "cell_metadata.json")
  .latent_scvi_write_metadata(snapshot, path)
  staged$digests[["cell_metadata.json"]] <- digest::digest(file = path, algo = "sha256")
  staged
}

.latent_peakvi_validate_device <- function(response, request) {
  expected <- if (isTRUE(request$use_gpu)) "cuda:0" else "cpu"
  text <- function(x, empty = FALSE) is.character(x) && length(x) == 1L &&
    !is.na(x) && (empty || nzchar(x))
  count <- function(x, maximum = Inf) is.numeric(x) && length(x) == 1L &&
    !is.na(x) && is.finite(x) && x >= 1 && x <= maximum && x == floor(x)
  if (!identical(response$status, "ok") ||
      !identical(response$schema, request$schema) ||
      !identical(response$operation, request$operation) ||
      !identical(response$trained, identical(request$operation, "fit")) ||
      !identical(response$effective_params$use_gpu, isTRUE(request$use_gpu)) ||
      !identical(response$requested_device, expected) ||
      !identical(response$observed_latent_device, expected) ||
      !identical(response$model_device, expected) ||
      !count(response$latent_batches_observed) ||
      !text(response$torch_version) ||
      !text(response$cuda_visible_devices, TRUE) ||
      !(is.null(response$torch_cuda_version) || text(response$torch_cuda_version, TRUE)) ||
      !text(response$gpu_name, TRUE) || !text(response$gpu_compute_capability, TRUE) ||
      (isTRUE(request$use_gpu) &&
        (!text(response$torch_cuda_version) || !text(response$gpu_name) ||
         !text(response$gpu_compute_capability) ||
         !grepl("^[0-9]+[.][0-9]+$", response$gpu_compute_capability))))
    .latent_fail("PeakVI response did not prove the requested latent device")
  if (!identical(response$effective_params$batch_key, request$batch_key) ||
      (!is.null(request$batch_key) && !count(response$batch_count)))
    .latent_fail("PeakVI batch conditioning was not confirmed")
  keys <- if (identical(request$operation, "fit")) c("n_latent", "n_layers",
    "n_hidden", "dropout", "max_epochs", "lr", "early_stopping", "seed") else "n_latent"
  for (key in keys) if (!isTRUE(all.equal(response$effective_params[[key]],
      request[[key]], check.attributes = FALSE)))
    .latent_fail(paste("PeakVI response changed effective parameter", key))
  if (identical(request$operation, "fit")) {
    if (!identical(response$observed_training_device, expected) ||
        !identical(response$trainer_root_device, expected) ||
        !identical(response$training_device_type,
          if (isTRUE(request$use_gpu)) "cuda" else "cpu") ||
        !(if (isTRUE(request$use_gpu)) identical(response$training_device_index, 0L) else
          is.null(response$training_device_index)) ||
        !count(response$completed_epochs, request$max_epochs) ||
        !count(response$training_batches_observed) ||
        response$training_batches_observed < response$completed_epochs)
      .latent_fail("PeakVI response did not prove the requested training device")
  } else if (!identical(response$model_load_device, expected))
    .latent_fail("PeakVI response loaded the model on a different device")
  invisible(TRUE)
}

.latent_space_primitive <- function(values, space_id = NULL) {
  value <- list(kind = "space", values = values,
    dimensions = as.integer(dim(values)), cell_id = rownames(values),
    storage_profile = "space_file_backed_hdf5_v1")
  if (!is.null(space_id)) value$space_id <- as.character(space_id)[1]
  structure(value, class = "wb_primitive")
}

.latent_fit_request <- function(params, staged) list(
  schema = "scwblatent.peakvi_private.v1", operation = "fit",
  chunks = staged$chunks, features = "features.txt",
  n_latent = as.integer(params$n_latent),
  n_layers = as.integer(params$n_layers),
  n_hidden = as.integer(params$n_hidden),
  dropout = as.numeric(params$dropout),
  max_epochs = as.integer(params$max_epochs),
  lr = as.numeric(params$lr),
  early_stopping = isTRUE(params$early_stopping),
  use_gpu = isTRUE(params$use_gpu),
  seed = as.integer(params$seed))

.latent_peakvi_fit <- function(readers, writers, params, context) {
  stage <- tempfile("scwblatent-private-")
  dir.create(stage, recursive = TRUE)
  on.exit(unlink(stage, recursive = TRUE, force = TRUE), add = TRUE)
  staged <- .latent_stage_matrix(readers$chunks,
    context$inputs$matrix, params$chunk_size, stage)
  staged <- .latent_peakvi_batch(readers, context, staged, stage, params$batch_key, "matrix")
  request <- .latent_fit_request(params, staged)
  request$batch_key <- params$batch_key
  computed <- .latent_private_compute(request, stage, staged)
  .latent_peakvi_validate_device(computed$response, request)
  if (!isTRUE(computed$response$trained) ||
      !identical(as.character(computed$response$operation)[1], "fit") ||
      !identical(as.character(computed$response$model_output_dir)[1],
        "model_output"))
    .latent_fail("fit response did not attest training and contained model output")
  space <- writers$write_space("space", .latent_space_primitive(
    computed$values))
  writers$write_terminal_primitive("fit_summary",
    scworkbench::wb_prim_obs_table(data.frame(
      source_matrix_id = as.character(context$input_ids$matrix)[1],
      n_cells = as.integer(length(staged$cells)),
      n_features = as.integer(length(staged$features)),
      n_latent = as.integer(ncol(computed$values)),
      max_chunk_cells = as.integer(params$chunk_size),
      max_chunk_elements = as.numeric(staged$max_chunk_elements),
      max_chunk_bytes = as.numeric(staged$max_chunk_bytes),
      total_matrix_elements = as.numeric(staged$total_elements),
      batch_key = params$batch_key %||% NA_character_,
      batch_count = as.integer(computed$response$batch_count),
      latent_sha256 = computed$latent_sha256,
      use_gpu = isTRUE(params$use_gpu),
      requested_device = computed$response$requested_device,
      model_device = computed$response$model_device,
      trainer_root_device = computed$response$trainer_root_device,
      training_device_type = computed$response$training_device_type,
      training_device_index = computed$response$training_device_index %||% NA_integer_,
      observed_latent_device = computed$response$observed_latent_device,
      latent_batches_observed = as.integer(computed$response$latent_batches_observed),
      torch_version = computed$response$torch_version,
      torch_cuda_version = computed$response$torch_cuda_version %||% "",
      cuda_visible_devices = computed$response$cuda_visible_devices,
      gpu_name = computed$response$gpu_name %||% "",
      gpu_compute_capability = computed$response$gpu_compute_capability %||% "",
      observed_training_device = computed$response$observed_training_device,
      completed_epochs = as.integer(computed$response$completed_epochs),
      training_batches_observed = as.integer(computed$response$training_batches_observed),
      scvi_version = as.character(computed$response$scvi_version),
      stringsAsFactors = FALSE), table_type = "peakvi_fit_summary"))
  root <- file.path(stage, "model_output")
  if (!dir.exists(root) || nzchar(Sys.readlink(root)))
    .latent_fail("fit model tree is absent or linked")
  relative <- sort(list.files(root, recursive = TRUE, all.files = TRUE,
    no.. = TRUE), method = "radix")
  if (!length(relative) || !"model.pt" %in% relative)
    .latent_fail("fit model tree lacks its primary model.pt")
  tree <- writers$open_model_tree("model")
  for (entry in relative) {
    source <- file.path(root, entry)
    if (!file.exists(source) || dir.exists(source) ||
        nzchar(Sys.readlink(source)) ||
        any(strsplit(entry, "/", fixed = TRUE)[[1]] %in% c("", ".", "..")))
      .latent_fail("private model tree contains an unsafe entry")
    destination <- tree$path(entry)
    if (!isTRUE(file.copy(source, destination, overwrite = FALSE)))
      .latent_fail("could not copy private model entry to issued writer")
    if (!identical(digest::digest(file = source, algo = "sha256"),
        digest::digest(file = destination, algo = "sha256")))
      .latent_fail("model tree changed while closing core writer")
  }
  model <- scworkbench::wb_prim_model_ref(space$allocated_id,
    space$allocated_id, engine = "peakvi")
  model$model_type <- "peakvi"
  tree$finish(model)
  invisible(list(status = "ok"))
}

.latent_peakvi_project <- function(readers, writers, params, context) {
  if (!identical(as.character(params$pickle_execution_trust %||% "")[1],
      "operator_verified_source_v1"))
    .latent_fail("project requires explicit operator verification of the model source before pickle-capable loading")
  model <- readers$fitted_model()
  if (is.null(model$fitted_cells) ||
      is.null(model$fitted_features) ||
      !identical(as.character(model$model_source_linkage$schema)[1],
        "scworkbench.operation_pack.matrix_model_source_linkage.v1"))
    .latent_fail("project requires a matrix-trained authenticated G1 model")
  capability <- context$inputs$query_matrix
  query_cells <- as.character(capability$cells)
  if (length(intersect(query_cells, as.character(model$fitted_cells))))
    .latent_fail("project query overlaps the fitted reference axis")
  if (!identical(as.character(capability$features),
      as.character(model$fitted_features)))
    .latent_fail("project query feature axis differs from the fitted model")
  stage <- tempfile("scwblatent-private-")
  dir.create(stage, recursive = TRUE)
  on.exit(unlink(stage, recursive = TRUE, force = TRUE), add = TRUE)
  staged <- .latent_stage_matrix(readers$query_chunks, capability,
    params$chunk_size, stage)
  staged <- .latent_peakvi_batch(readers, context, staged, stage, params$batch_key, "query_matrix")
  .latent_stage_model_read(model, stage)
  request <- list(schema = "scwblatent.peakvi_private.v1",
    operation = "project", chunks = staged$chunks, features = "features.txt",
    n_latent = as.integer(model$latent_dimension_count),
    batch_key = params$batch_key, model_input_dir = "model_input", use_gpu = isTRUE(params$use_gpu))
  computed <- .latent_private_compute(request, stage, staged)
  .latent_peakvi_validate_device(computed$response, request)
  if (isTRUE(computed$response$trained) ||
      !identical(as.character(computed$response$operation)[1], "project") ||
      !identical(as.integer(ncol(computed$values)),
        as.integer(model$latent_dimension_count)))
    .latent_fail("projection response attempted a refit or changed latent dimensions")
  writers$write_space("space", .latent_space_primitive(computed$values,
    as.character(params$space_id_out)[1]))
  writers$write_terminal_primitive("projection_summary",
    scworkbench::wb_prim_obs_table(data.frame(
      source_matrix_id = as.character(context$input_ids$query_matrix)[1],
      fitted_matrix_id = as.character(
        model$model_source_linkage$source_matrix_id)[1],
      n_query_cells = as.integer(length(query_cells)),
      n_latent = as.integer(ncol(computed$values)),
      transformation = "transfer_without_refit",
      use_gpu = isTRUE(params$use_gpu),
      requested_device = computed$response$requested_device,
      model_device = computed$response$model_device,
      observed_latent_device = computed$response$observed_latent_device,
      latent_batches_observed = as.integer(computed$response$latent_batches_observed),
      torch_version = computed$response$torch_version,
      torch_cuda_version = computed$response$torch_cuda_version %||% "",
      cuda_visible_devices = computed$response$cuda_visible_devices,
      gpu_name = computed$response$gpu_name %||% "",
      gpu_compute_capability = computed$response$gpu_compute_capability %||% "",
      model_load_device = computed$response$model_load_device,
      scvi_version = as.character(computed$response$scvi_version),
      model_load_method = as.character(
        computed$response$model_load_method)[1],
      batch_key = params$batch_key %||% NA_character_,
      batch_count = as.integer(computed$response$batch_count),
      latent_sha256 = computed$latent_sha256,
      stringsAsFactors = FALSE), table_type = "peakvi_project_summary"))
  invisible(list(status = "ok"))
}
