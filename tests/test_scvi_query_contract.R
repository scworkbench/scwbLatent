# Real synthetic CPU fit -> frozen query -> promotion -> relocated recipient.
test_scvi_query_contract <- function(output_root = tempfile('scvi-query-')) {
  library(scworkbench)
  if (!'scwblatent::scvi_project_decode' %in% wb_list_ops())
    wb_operation_pack_load('scwbLatent')
  dir.create(output_root, recursive = TRUE, showWarnings = FALSE)
  root <- file.path(output_root, 'bundle')
  b <- wb_init_bundle(root)
  on.exit(try(wb_close_bundle(b), silent = TRUE), add = TRUE)
  ref <- paste0('ref_', c(3, 1, 2, 4:24))
  query <- paste0('query_', c(3, 1, 2, 4:8))
  features <- paste0('gene_', c(3, 1, 2, 4:32))
  wb_define_cells(b, c(ref, query))
  fixture <- function(ids) {
    x <- matrix(as.integer((seq_len(32L * length(ids)) * 7L) %% 11L),
      32L, dimnames = list(features, ids))
    Matrix::Matrix(x, sparse = TRUE)
  }
  wb_attach_matrix(b, 'reference', fixture(ref), layer = 'counts',
    feature_type = 'gene', cell_ids = ref)
  wb_attach_matrix(b, 'query', fixture(query), layer = 'counts',
    feature_type = 'gene', cell_ids = query)
  bad <- fixture(query)[rev(features), , drop = FALSE]
  wb_attach_matrix(b, 'bad_order', bad, layer = 'counts',
    feature_type = 'gene', cell_ids = query)
  fit <- wb_session_run_op(wb_session_new(), b, 'scwblatent::scvi_train',
    inputs = list(matrix = 'reference', n_latent = 2L, n_layers = 1L,
      n_hidden = 16L, max_epochs = 1L, early_stopping = FALSE,
      chunk_size = 5L, min_cells = 1L, seed = 17L))
  promoted <- wb_session_promote_current(b, fit$session,
    outputs = c('model', 'fit_summary'))
  stopifnot(all(promoted$promoted$status == 'ok'))
  model_id <- promoted$promoted$artifact_id[promoted$promoted$output == 'model'][[1]]
  fit_space <- fit$run$outputs$space$space_id
  reference_before <- wb_space(b, fit_space)
  fit$session <- wb_session_discard(fit$session)
  fingerprint <- function() list(spaces = wb_spaces(b)$space_id,
    artifacts = wb_art_list(b)$artifact_id,
    files = tools::md5sum(list.files(root, pattern = 'model.pt', recursive = TRUE, full.names = TRUE)))
  before <- fingerprint()
  project <- function(decode = TRUE, matrix = 'query', trust = 'operator_verified_source_v1',
      space = 'query_scvi') {
    params <- list(query_matrix = matrix,
      model = wb_ref_artifact(model_id, 'model'),
      space_id_out = space, pickle_execution_trust = trust,
      chunk_size = 3L, query_batch_size = 4L, sampling_seed = 29L, min_cells = 1L)
    if (decode) params$posterior_samples <- 20L
    wb_session_run_op(wb_session_new(), b,
      if (decode) 'scwblatent::scvi_project_decode' else 'scwblatent::scvi_project',
      inputs = params)
  }
  for (args in list(list(trust = 'unverified'), list(matrix = 'reference'),
                   list(matrix = 'bad_order'))) {
    rejected <- tryCatch(do.call(project, args), error = identity)
    stopifnot(inherits(rejected, 'error'), identical(fingerprint(), before))
    cat('REJECTED ', conditionMessage(rejected), '\n', sep = '')
  }
  # A failed backend invocation must not publish any result.
  options(scworkbench.operation_pack_v2_test_hook = function(event, ...)
    if (identical(event, 'before_publication')) stop('query publication fault'))
  rejected <- tryCatch(project(), error = identity)
  options(scworkbench.operation_pack_v2_test_hook = NULL)
  stopifnot(inherits(rejected, 'error'), identical(fingerprint(), before))
  decoded <- project()
  rho <- decoded$run$outputs$normalized_expression
  stopifnot(identical(rho$feature_id, features), identical(rho$cell_id, query),
    all(is.finite(rho$values)), all(rho$values >= 0),
    max(abs(colSums(rho$values) - 1)) < 2e-5)
  # Input source and prior fitted coordinates remain unchanged.
  stopifnot(identical(fingerprint(), before),
    identical(wb_space(b, fit_space), reference_before))
  p <- wb_session_promote_current(b, decoded$session, outputs = 'projection_summary')
  stopifnot(all(p$promoted$status == 'ok'))
  summary_id <- p$promoted$artifact_id[p$promoted$output == 'projection_summary'][[1]]
  matrix_id <- decoded$run$outputs$normalized_expression$matrix_id
  stopifnot(length(matrix_id) == 1L, nzchar(matrix_id))
  # Promoted matrix must be usable through public getters, not only a run value.
  observed <- wb_matrix(b, matrix_id, features = features, cells = query)
  stopifnot(isTRUE(all.equal(as.matrix(observed), rho$values, check.attributes = FALSE)))
  summary <- wb_art_load(b, summary_id, expected_kind = 'obs_table')$table
  stopifnot(summary$posterior_samples == 20L, summary$sampling_seed == 29L,
    summary$model_state_unchanged, summary$model_files_unchanged,
    summary$library_size == 1, summary$log_transform == 'none')
  decoded$session <- wb_session_discard(decoded$session)
  latent_only <- project(FALSE, space = 'query_scvi_latent_only')
  stopifnot(identical(sort(names(latent_only$run$outputs)), c('projection_summary', 'space')))
  # Posterior mean coordinates agree whether decoding was requested or not.
  a <- wb_space(latent_only$session$staging_bundle, 'query_scvi_latent_only')
  d <- wb_space(b, 'query_scvi')
  stopifnot(isTRUE(all.equal(a, d, check.attributes = FALSE)))
  p2 <- wb_session_promote_current(b, latent_only$session, outputs = 'projection_summary')
  stopifnot(all(p2$promoted$status == 'ok'))
  latent_only$session <- wb_session_discard(latent_only$session)
  stopifnot(identical(wb_space(b, fit_space), reference_before),
    identical(fingerprint()$files, before$files))
  ready <- wb_finalize_recipient_bundle(b)
  stopifnot(isTRUE(ready$ready))
  wb_close_bundle(b)
  relocated <- file.path(output_root, 'relocated_bundle')
  fs::dir_copy(root, relocated)
  saveRDS(list(matrix_id = matrix_id, summary_id = summary_id,
    features = features, cells = query, values = rho$values,
    reference_space = fit_space, reference_values = reference_before),
    file.path(output_root, 'expected.rds'))
  recipient <- wb_bundle_validation_report(relocated, 'recipient')
  stopifnot(isTRUE(recipient$ok))
  cat('REAL_SCVI_QUERY_CONTRACT_PASS matrix=', matrix_id, '\n', sep = '')
  TRUE
}

# Independently executable accepted subset while matrix publication is blocked.
test_scvi_projection_only_contract <- function(output_root) {
  library(scworkbench)
  if (!'scwblatent::scvi_project' %in% wb_list_ops())
    wb_operation_pack_load('scwbLatent')
  dir.create(output_root, recursive = TRUE, showWarnings = FALSE)
  b <- wb_init_bundle(file.path(output_root, 'bundle'))
  on.exit(try(wb_close_bundle(b), silent = TRUE), add = TRUE)
  reference <- paste0('reference_', c(3, 1, 2, 4:24))
  query <- paste0('query_', c(3, 1, 2, 4:8))
  features <- paste0('gene_', c(3, 1, 2, 4:32))
  wb_define_cells(b, c(reference, query))
  for (name in c('reference', 'query')) {
    cells <- if (name == 'reference') reference else query
    x <- matrix(as.integer(seq_len(32L * length(cells)) * 7L %% 11L),
      32L, dimnames = list(features, cells))
    wb_attach_matrix(b, name, Matrix::Matrix(x,sparse=TRUE), layer='counts',
      feature_type='gene', cell_ids=cells)
  }
  fit <- wb_session_run_op(wb_session_new(), b,'scwblatent::scvi_train',
    inputs=list(matrix='reference',n_latent=2L,n_layers=1L,n_hidden=16L,
      max_epochs=1L,early_stopping=FALSE,seed=17L,chunk_size=5L,min_cells=1L))
  p <- wb_session_promote_current(b,fit$session,outputs=c('model','fit_summary'))
  stopifnot(all(p$promoted$status=='ok'))
  model_id <- p$promoted$artifact_id[p$promoted$output=='model'][[1]]
  fit_space <- fit$run$outputs$space$space_id
  before <- wb_space(b,fit_space)
  invisible(wb_session_discard(fit$session))
  run <- wb_session_run_op(wb_session_new(),b,'scwblatent::scvi_project',
    inputs=list(query_matrix='query',model=wb_ref_artifact(model_id,'model'),
      space_id_out='frozen_query',pickle_execution_trust='operator_verified_source_v1',
      query_batch_size=4L,sampling_seed=29L,chunk_size=3L,min_cells=1L))
  expected <- wb_space(run$session$staging_bundle,'frozen_query')
  stopifnot(identical(wb_space(b,fit_space),before))
  p <- wb_session_promote_current(b,run$session,outputs='projection_summary')
  stopifnot(all(p$promoted$status=='ok'))
  summary_id <- p$promoted$artifact_id[p$promoted$output=='projection_summary'][[1]]
  s <- wb_art_load(b,summary_id,expected_kind='obs_table')$table
  stopifnot(!s$decoded,s$model_state_unchanged,s$model_files_unchanged,
    s$posterior_samples==0,s$inference_device=='cpu')
  invisible(wb_session_discard(run$session))
  stopifnot(isTRUE(wb_finalize_recipient_bundle(b)$ready))
  wb_close_bundle(b)
  relocated <- file.path(output_root,'relocated')
  fs::dir_copy(file.path(output_root,'bundle'),relocated)
  b <- wb_open_bundle(relocated,read_only=TRUE)
  stopifnot(identical(wb_space(b,'frozen_query'),expected),
    identical(wb_space(b,fit_space),before),
    isTRUE(wb_bundle_validation_report(relocated,'recipient')$ok))
  wb_close_bundle(b)
  cat('REAL_SCVI_PROJECTION_ONLY_CONTRACT_PASS\n')
  TRUE
}
