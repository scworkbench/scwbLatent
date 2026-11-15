# scVI's method code lives in this pack. Core provides only authenticated
# matrix chunks, ordered cell metadata, and atomic output writers.

# A private JSON emission view only: keep the authenticated reader snapshot
# intact, including its ordered nullable values and identity observations.
.latent_scvi_metadata_emission <- function(metadata) {
  view <- metadata
  for (i in seq_along(metadata$fields)) {
    field <- metadata$fields[[i]]
    if (!identical(field$value_type, "continuous")) next
    values <- vapply(field$values, function(value) {
      if (is.null(value)) return(NA_real_)
      if (!typeof(value) %in% c("integer", "double") ||
          is.object(value) || length(value) != 1L || !is.finite(value))
        .latent_fail("continuous metadata snapshot is not nullable finite numeric")
      as.numeric(value)
    }, numeric(1), USE.NAMES = FALSE)
    view$fields[[i]]$values <- I(values)
  }
  view
}

.latent_scvi_write_metadata <- function(metadata, path) {
  jsonlite::write_json(.latent_scvi_metadata_emission(metadata), path,
    auto_unbox = TRUE, na = "null", null = "null", digits = 17,
    always_decimal = TRUE)
}

.latent_scvi_train <- function(readers, writers, params, context) {
  if (isTRUE(params$early_stopping) &&
      (identical(params$training_partition, "all") ||
        !is.null(params$max_optimizer_steps)))
    .latent_fail("all-training and optimizer-step budgets require early_stopping=FALSE")
  stage <- tempfile("scwblatent-scvi-private-")
  dir.create(stage, recursive = TRUE)
  on.exit(unlink(stage, recursive = TRUE, force = TRUE), add = TRUE)
  staged <- .latent_stage_matrix(readers$chunks,
    context$inputs$matrix, params$chunk_size, stage)
  metadata <- readers$cell_metadata()
  cells <- as.character(unlist(metadata$cell_id, use.names = FALSE))
  if (!identical(metadata$schema,
      "scworkbench.ordered_cell_metadata.snapshot.v1") ||
      !identical(cells, staged$cells) ||
      !identical(as.character(metadata$matrix_id),
        as.character(context$input_ids$matrix)))
    .latent_fail("ordered cell metadata differs from the matrix grant")
  names <- vapply(metadata$fields %||% list(), function(field)
    as.character(field$name)[1], character(1))
  if (anyDuplicated(names) || length(metadata$fields %||% list()) > 16L)
    .latent_fail("ordered cell metadata fields are duplicated or oversized")
  for (field in metadata$fields %||% list()) {
    if (length(field$values %||% list()) != length(cells) ||
        !identical(as.character(field$value_type)[1],
          if (identical(as.character(field$parameter)[1],
              "continuous_covariates")) "continuous" else "categorical"))
      .latent_fail("ordered cell metadata type or cardinality changed")
  }
  metadata_path <- file.path(stage, "cell_metadata.json")
  .latent_scvi_write_metadata(metadata, metadata_path)
  staged$digests[["cell_metadata.json"]] <- digest::digest(
    file = metadata_path, algo = "sha256")
  request <- list(schema = "scwblatent.scvi_private.v2",
    operation = "fit", chunks = staged$chunks,
    features = "features.txt", metadata = "cell_metadata.json",
    n_latent = as.integer(params$n_latent),
    n_layers = as.integer(params$n_layers),
    n_hidden = as.integer(params$n_hidden),
    dropout = as.numeric(params$dropout),
    max_epochs = as.integer(params$max_epochs),
    lr = as.numeric(params$lr),
    early_stopping = isTRUE(params$early_stopping),
    use_gpu = isTRUE(params$use_gpu),
    seed = as.integer(params$seed),
    batch_key = params$batch_key,
    training_partition = params$training_partition,
    batch_size = if (is.null(params$batch_size)) NULL else as.integer(params$batch_size),
    max_optimizer_steps = if (is.null(params$max_optimizer_steps)) NULL else as.integer(params$max_optimizer_steps),
    kl_warmup_steps = if (is.null(params$kl_warmup_steps)) NULL else as.integer(params$kl_warmup_steps),
    categorical_covariates = unname(as.list(as.character(
      params$categorical_covariates %||% character()))),
    continuous_covariates = unname(as.list(as.character(
      params$continuous_covariates %||% character()))))
  computed <- .latent_private_compute(request, stage, staged,
    script_name = "scvi_private.py")
  response <- computed$response
  if (!isTRUE(response$trained) ||
      !identical(as.character(response$operation)[1], "fit") ||
      !identical(as.character(response$model_output_dir)[1],
        "model_output") ||
      !identical(as.integer(response$matrix_nnz) >= 0L, TRUE) ||
      !identical(as.integer(response$effective_params$seed),
        as.integer(params$seed)) ||
      !identical(as.integer(response$effective_params$n_latent),
        as.integer(params$n_latent)) ||
      !identical(as.integer(response$effective_params$n_hidden),
        as.integer(params$n_hidden)) ||
      !identical(as.integer(response$effective_params$n_layers),
        as.integer(params$n_layers)) ||
      !identical(as.integer(response$effective_params$max_epochs),
        as.integer(params$max_epochs)) ||
      !isTRUE(all.equal(as.numeric(response$effective_params$dropout),
        as.numeric(params$dropout))) ||
      !isTRUE(all.equal(as.numeric(response$effective_params$lr),
        as.numeric(params$lr))) ||
      !identical(isTRUE(response$effective_params$early_stopping),
        isTRUE(params$early_stopping)) ||
      !identical(response$effective_params$use_gpu, isTRUE(params$use_gpu)) ||
      !identical(as.character(response$effective_params$batch_key %||% ""),
        as.character(params$batch_key %||% "")) ||
      !identical(as.character(response$effective_params$
        categorical_covariates %||% character()),
        as.character(params$categorical_covariates %||% character())) ||
      !identical(as.character(response$effective_params$
        continuous_covariates %||% character()),
        as.character(params$continuous_covariates %||% character())))
    .latent_fail("scVI response changed the effective training parameters")
  requested_device <- if (isTRUE(params$use_gpu)) "cuda" else "cpu"
  observed_device <- if (isTRUE(params$use_gpu)) "cuda:0" else "cpu"
  valid_text <- function(value) is.character(value) &&
    length(value) == 1L && !is.na(value) && nzchar(value)
  valid_count <- function(value, maximum, minimum = 1) is.numeric(value) &&
    length(value) == 1L && !is.na(value) && is.finite(value) &&
    value >= minimum && value <= maximum && value == floor(value)
  if (!identical(response$training_device_type, requested_device) ||
      !identical(response$observed_training_device, observed_device) ||
      !identical(response$trainer_root_device, observed_device) ||
      !(if (isTRUE(params$use_gpu))
        is.numeric(response$training_device_index) &&
          length(response$training_device_index) == 1L &&
          !is.na(response$training_device_index) &&
          response$training_device_index == 0 else
        is.null(response$training_device_index)) ||
      !valid_count(response$completed_epochs,
        as.integer(params$max_epochs),
        minimum = if (is.null(params$max_optimizer_steps)) 1 else 0) ||
      !valid_count(response$training_batches_observed, Inf) ||
      as.numeric(response$training_batches_observed) <
        as.numeric(response$completed_epochs) ||
      !valid_text(response$torch_version) ||
      !is.character(response$cuda_visible_devices) ||
      length(response$cuda_visible_devices) != 1L ||
      is.na(response$cuda_visible_devices) ||
      (isTRUE(params$use_gpu) &&
        (!valid_text(response$torch_cuda_version) ||
          !valid_text(response$gpu_name) ||
          !valid_text(response$gpu_compute_capability) ||
          !grepl("^[0-9]+[.][0-9]+$",
            response$gpu_compute_capability))))
    .latent_fail("scVI response did not prove the requested training device")
  membership <- as.data.frame(response$training_membership, stringsAsFactors = FALSE)
  trace <- as.data.frame(response$optimization_trace, stringsAsFactors = FALSE)
  if (!identical(as.character(membership$cell_id), staged$cells) ||
      !identical(as.integer(membership$admitted_index), seq_along(staged$cells) - 1L) ||
      any(!membership$partition %in% c("train", "validation", "test")) ||
      any(!is.finite(membership$gradient_batches)) || any(membership$gradient_batches < 0) ||
      any(membership$gradient_batches[membership$partition != "train"] != 0) ||
      !valid_count(response$actual_optimizer_steps, Inf) ||
      !nrow(trace) || any(trace$global_step_after != trace$global_step_before + 1L) ||
      any(!is.finite(trace$kl_weight)) || any(trace$kl_weight < 0 | trace$kl_weight > 1) ||
      any(trace$gradient_tensors < 1) ||
      max(trace$global_step_after) != response$actual_optimizer_steps ||
      (!is.null(params$max_optimizer_steps) &&
        response$actual_optimizer_steps != params$max_optimizer_steps) ||
      (identical(params$training_partition, "all") &&
        any(membership$partition != "train" | membership$gradient_batches < 1)))
    .latent_fail("scVI response lacks coherent optimizer and gradient-membership evidence")
  controls <- response$training_controls
  for (key in c("training_partition", "batch_size", "max_optimizer_steps", "kl_warmup_steps"))
    if (!isTRUE(all.equal(controls[[key]], request[[key]], check.attributes = FALSE)))
      .latent_fail("scVI response changed an effective training control")
  writers$write_terminal_primitive("training_membership",
    scworkbench::wb_prim_obs_table(membership, table_type = "scvi_training_membership",
      entity_kind = "cell"))
  writers$write_terminal_primitive("optimization_trace",
    scworkbench::wb_prim_obs_table(trace, table_type = "scvi_optimization_trace",
      entity_kind = "optimizer_update"))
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
      latent_sha256 = computed$latent_sha256,
      metadata_sha256 = staged$digests[["cell_metadata.json"]],
      batch_key = as.character(params$batch_key %||% "")[1],
      categorical_covariates_json = as.character(jsonlite::toJSON(
        as.character(unlist(request$categorical_covariates,
          use.names = FALSE)), auto_unbox = FALSE)),
      continuous_covariates_json = as.character(jsonlite::toJSON(
        as.character(unlist(request$continuous_covariates,
          use.names = FALSE)), auto_unbox = FALSE)),
      max_epochs = as.integer(params$max_epochs),
      n_hidden = as.integer(params$n_hidden),
      n_layers = as.integer(params$n_layers),
      dropout = as.numeric(params$dropout),
      learning_rate = as.numeric(params$lr),
      early_stopping = isTRUE(params$early_stopping),
      seed = as.integer(params$seed),
      use_gpu = isTRUE(params$use_gpu),
      observed_training_device = as.character(
        response$observed_training_device)[1],
      completed_epochs = as.integer(response$completed_epochs),
      training_batches_observed = as.integer(response$training_batches_observed),
      actual_optimizer_steps = as.integer(response$actual_optimizer_steps),
      fully_traversed_epochs = as.integer(response$fully_traversed_epochs),
      partial_epochs = as.integer(response$partial_epochs),
      observed_epoch_batches_json = as.character(jsonlite::toJSON(response$observed_epoch_batches,
        auto_unbox = TRUE)),
      training_partition = as.character(params$training_partition),
      requested_batch_size = if (is.null(params$batch_size)) NA_integer_ else as.integer(params$batch_size),
      effective_batch_size = as.integer(response$effective_batch_size),
      requested_max_optimizer_steps = if (is.null(params$max_optimizer_steps)) NA_integer_ else as.integer(params$max_optimizer_steps),
      requested_kl_warmup_steps = if (is.null(params$kl_warmup_steps)) NA_integer_ else as.integer(params$kl_warmup_steps),
      assigned_training_cells = as.integer(response$assigned_training_cells),
      assigned_validation_cells = as.integer(response$assigned_validation_cells),
      assigned_test_cells = as.integer(response$assigned_test_cells),
      gradient_covered_cells = as.integer(response$gradient_covered_cells),
      optimization_trace_rows = nrow(trace), trace_policy = response$trace_policy,
      epoch_limit_policy = "max_epochs_remains_a_safety_ceiling",
      kl_schedule_policy = if (is.null(params$kl_warmup_steps)) "historical_epoch_default" else "optimizer_steps",
      gradient_membership_policy = "observed_batch_rows_with_backward_and_completed_optimizer_update",
      torch_version = as.character(response$torch_version)[1],
      torch_cuda_version = as.character(
        response$torch_cuda_version %||% "")[1],
      cuda_visible_devices = as.character(
        response$cuda_visible_devices %||% "")[1],
      gpu_name = as.character(response$gpu_name %||% "")[1],
      gpu_compute_capability = as.character(
        response$gpu_compute_capability %||% "")[1],
      scvi_version = as.character(response$scvi_version),
      stringsAsFactors = FALSE), table_type = "scvi_fit_summary"))
  root <- file.path(stage, "model_output")
  if (!dir.exists(root) || nzchar(Sys.readlink(root)))
    .latent_fail("scVI model tree is absent or linked")
  relative <- sort(list.files(root, recursive = TRUE, all.files = TRUE,
    no.. = TRUE), method = "radix")
  if (!length(relative) || !"model.pt" %in% relative)
    .latent_fail("scVI model tree lacks model.pt")
  tree <- writers$open_model_tree("model")
  for (entry in relative) {
    source <- file.path(root, entry)
    if (!file.exists(source) || dir.exists(source) ||
        nzchar(Sys.readlink(source)) ||
        any(strsplit(entry, "/", fixed = TRUE)[[1]] %in%
          c("", ".", "..")))
      .latent_fail("scVI model tree contains an unsafe entry")
    destination <- tree$path(entry)
    if (!isTRUE(file.copy(source, destination, overwrite = FALSE)) ||
        !identical(digest::digest(file = source, algo = "sha256"),
          digest::digest(file = destination, algo = "sha256")))
      .latent_fail("scVI model tree changed during contained publication")
  }
  model <- scworkbench::wb_prim_model_ref(space$allocated_id,
    space$allocated_id, engine = "scvi")
  model$model_type <- "scvi_train"
  tree$finish(model)
  invisible(list(status = "ok"))
}
