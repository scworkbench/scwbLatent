.latent_scvi_query_validate_device <- function(response, request) {
  expected <- if (isTRUE(request$use_gpu)) "cuda:0" else "cpu"
  count <- function(x, zero = FALSE) is.numeric(x) && length(x) == 1L &&
    !is.na(x) && is.finite(x) && x >= (if (zero) 0 else 1) && x == floor(x)
  text <- function(x, empty = FALSE) is.character(x) && length(x) == 1L &&
    !is.na(x) && (empty || nzchar(x))
  if (!identical(response$status, "ok") ||
      !identical(response$use_gpu, isTRUE(request$use_gpu)) ||
      !identical(response$requested_device, expected) ||
      !identical(response$model_load_device, expected) ||
      !identical(response$model_device, expected) ||
      !identical(response$inference_device, expected) ||
      !identical(response$observed_encoder_device, expected) ||
      !count(response$encoder_batches_observed) ||
      !count(response$decoder_batches_observed, TRUE) ||
      !text(response$torch_version) || !text(response$cuda_visible_devices, TRUE) ||
      !(is.null(response$torch_cuda_version) || text(response$torch_cuda_version, TRUE)) ||
      !text(response$gpu_name, TRUE) || !text(response$gpu_compute_capability, TRUE) ||
      (isTRUE(request$decode) && (!identical(response$observed_decoder_device, expected) ||
        !count(response$decoder_batches_observed))) ||
      (!isTRUE(request$decode) && (!is.null(response$observed_decoder_device) ||
        response$decoder_batches_observed != 0L)) ||
      (isTRUE(request$use_gpu) && (!text(response$torch_cuda_version) ||
        !text(response$gpu_name) || !text(response$gpu_compute_capability) ||
        !grepl("^[0-9]+[.][0-9]+$", response$gpu_compute_capability))))
    .latent_fail("scVI query response did not prove the requested inference devices")
  invisible(TRUE)
}

# Same matrix-trained model authority as PeakVI; no bundle handle enters here.
.latent_scvi_project <- function(readers, writers, params, context) {
  .latent_scvi_query(readers, writers, params, context, decode = FALSE)
}

.latent_scvi_project_decode <- function(readers, writers, params, context) {
  .latent_scvi_query(readers, writers, params, context, decode = TRUE)
}

.latent_scvi_query <- function(readers, writers, params, context, decode) {
  if (!identical(params$pickle_execution_trust,
      "operator_verified_source_v1"))
    .latent_fail("scVI query requires operator verification before pickle-capable loading")
  model <- readers$fitted_model()
  if (is.null(model$fitted_cells) || is.null(model$fitted_features) ||
      !identical(model$model_source_linkage$schema,
        "scworkbench.operation_pack.matrix_model_source_linkage.v1"))
    .latent_fail("scVI query requires an authenticated matrix-trained model")
  capability <- context$inputs$query_matrix
  if (length(intersect(as.character(capability$cells),
      as.character(model$fitted_cells))))
    .latent_fail("scVI query overlaps the fitted reference axis")
  features <- as.character(capability$features)
  cells <- as.character(capability$cells)
  if (!identical(features, as.character(model$fitted_features)))
    .latent_fail("scVI query feature axis differs from the fitted model")
  stage <- tempfile("scwblatent-scvi-query-")
  dir.create(stage, recursive = TRUE)
  on.exit(unlink(stage, recursive = TRUE, force = TRUE), add = TRUE)
  staged <- .latent_stage_matrix(readers$query_chunks, capability,
    params$chunk_size, stage)
  .latent_stage_model_read(model, stage)
  request <- list(schema = "scwblatent.scvi_query_private.v1",
    operation = "project", chunks = staged$chunks, features = "features.txt",
    model_input_dir = "model_input", n_latent = as.integer(model$latent_dimension_count),
    query_batch_size = as.integer(params$query_batch_size),
    sampling_seed = as.integer(params$sampling_seed),
    posterior_samples = as.integer(if (decode) params$posterior_samples else 1L),
    decode = isTRUE(decode), use_gpu = isTRUE(params$use_gpu))
  computed <- .latent_private_compute(request, stage, staged,
    script_name = "scvi_query_private.py")
  response <- computed$response
  .latent_scvi_query_validate_device(response, request)
  if (!identical(response$schema, request$schema) ||
      !identical(response$operation, "project") ||
      !identical(response$trained, FALSE) ||
      !identical(response$model_load_method, "SCVI.load") ||
      !isTRUE(response$model_state_unchanged) ||
      !isTRUE(response$model_files_unchanged) ||
      !identical(response$decode, decode) ||
      !identical(as.integer(response$query_batch_size), request$query_batch_size) ||
      !identical(as.integer(response$sampling_seed), request$sampling_seed) ||
      !identical(as.integer(response$n_features), as.integer(length(features))) ||
      !identical(as.integer(response$posterior_samples),
        if (decode) request$posterior_samples else 0L) ||
      !identical(as.numeric(response$library_size), 1) ||
      !identical(response$feature_denominator, "complete_fitted_feature_axis") ||
      !identical(response$posterior_policy,
        "mean_of_sequential_single_sample_normalized_draws"))
    .latent_fail("scVI query response changed its declared inference policy")
  writers$write_space("space", .latent_space_primitive(computed$values,
    params$space_id_out))
  if (decode) {
    path <- file.path(stage, "normalized_expression.tsv")
    if (!file.exists(path) || nzchar(Sys.readlink(path)) ||
        !identical(digest::digest(file = path, algo = "sha256"),
          response$expression_sha256))
      .latent_fail("scVI normalized expression bytes differ from response")
    values <- as.matrix(utils::read.delim(path, header = FALSE,
      check.names = FALSE))
    storage.mode(values) <- "double"
    if (!identical(as.integer(dim(values)),
        as.integer(c(length(features), length(cells)))) ||
        any(!is.finite(values)) || any(values < 0) ||
        any(abs(colSums(values) - 1) > 2e-5))
      .latent_fail("scVI normalized expression has invalid axes or scale")
    dimnames(values) <- list(features, cells)
    # Query grants were consumed by staging. Publish the owned decoder array
    # in logical ordered cell blocks without rereading any source chunk.
    handle <- writers$open_matrix("normalized_expression")
    for (part in scworkbench::wb_partition_axis(cells, params$chunk_size)) {
      handle$write_block(values[, part, drop = FALSE], features, part)
    }
    handle$finish(semantic_metadata = list(
      matrix_layer_semantics_v1 = scworkbench::wb_matrix_layer_semantics(
        "relative_expression"),
      source = "scvi_project_decode", units = "relative_expression",
      library_size = 1, feature_denominator = "complete_fitted_feature_axis",
      posterior_samples = request$posterior_samples,
      sampling_seed = request$sampling_seed,
      posterior_policy = response$posterior_policy,
      description = "Posterior-mean normalized scVI expression over the fitted feature axis; no log transform"))
  }
  writers$write_terminal_primitive("projection_summary",
    scworkbench::wb_prim_obs_table(data.frame(
      source_matrix_id = as.character(context$input_ids$query_matrix)[1],
      fitted_matrix_id = model$model_source_linkage$source_matrix_id,
      n_query_cells = length(cells), n_features = length(features),
      n_latent = ncol(computed$values), transformation = "transfer_without_refit",
      model_load_method = response$model_load_method,
      model_state_unchanged = TRUE, model_files_unchanged = TRUE,
      decoded = decode,
      normalized_matrix_id = if (decode) params$output_matrix_id else "",
      query_batch_size = request$query_batch_size,
      max_input_chunk_cells = as.integer(params$chunk_size),
      posterior_samples = if (decode) request$posterior_samples else 0L,
      sampling_seed = request$sampling_seed,
      posterior_policy = if (decode) response$posterior_policy else "not_decoded",
      latent_policy = "posterior_mean",
      library_size = 1, feature_denominator = response$feature_denominator,
      log_transform = "none", gene_likelihood = response$gene_likelihood,
      latent_distribution = response$latent_distribution,
      use_observed_lib_size = response$use_observed_lib_size,
      transform_batch = "none", inference_device = response$inference_device,
      use_gpu = request$use_gpu, requested_device = response$requested_device,
      model_load_device = response$model_load_device, model_device = response$model_device,
      observed_encoder_device = response$observed_encoder_device,
      encoder_batches_observed = response$encoder_batches_observed,
      observed_decoder_device = response$observed_decoder_device %||% "",
      decoder_batches_observed = response$decoder_batches_observed,
      torch_cuda_version = response$torch_cuda_version %||% "",
      cuda_visible_devices = response$cuda_visible_devices,
      gpu_name = response$gpu_name, gpu_compute_capability = response$gpu_compute_capability,
      scvi_version = response$scvi_version, torch_version = response$torch_version,
      anndata_version = response$anndata_version,
      latent_sha256 = computed$latent_sha256,
      expression_sha256 = response$expression_sha256 %||% "",
      stringsAsFactors = FALSE), table_type = "scvi_project_summary"))
  invisible(list(status = "ok"))
}
