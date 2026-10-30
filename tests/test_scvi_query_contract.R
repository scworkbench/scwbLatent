# Affected real CPU lifecycle; the existing PCA pack is an IO consumer only.
# No biological result or model-quality conclusion is inferred from this fixture.
test_scvi_query_contract <- function(output_root) {
  library(scworkbench)
  wb_operation_pack_load('scwbLatent')
  wb_operation_pack_load('scwbRepresentation')
  dir.create(output_root, recursive = TRUE, showWarnings = FALSE)
  root <- file.path(output_root, 'bundle')
  b <- wb_init_bundle(root)
  on.exit(try(wb_close_bundle(b), silent = TRUE), add = TRUE)
  reference <- paste0('ref_', c(3, 1, 2, 4:24))
  query <- paste0('query_', c(3, 1, 2, 4:8))
  features <- paste0('gene_', c(3, 1, 2, 4:32))
  selected <- query[c(6, 2, 7, 1, 4)]
  expected_cells <- query[query %in% selected]
  wb_define_cells(b, c(reference, query))
  fixture <- function(ids) {
    matrix(as.integer((seq_len(32L * length(ids)) * 7L) %% 11L),
      32L, dimnames = list(features, ids))
  }
  wb_attach_matrix(b, 'reference', Matrix::Matrix(fixture(reference), sparse=TRUE),
    layer='counts', feature_type='gene', cell_ids=reference)
  wb_attach_matrix(b, 'query', Matrix::Matrix(fixture(query), sparse=TRUE),
    layer='counts', feature_type='gene', cell_ids=query)
  wb_attach_matrix(b, 'bad_order', Matrix::Matrix(fixture(query)[rev(features),], sparse=TRUE),
    layer='counts', feature_type='gene', cell_ids=query)
  wb_set_create(b, 'selected_query', selected)
  fit <- wb_session_run_op(wb_session_new(), b, 'scwblatent::scvi_train',
    inputs=list(matrix='reference', n_latent=2L, n_layers=1L, n_hidden=16L,
      max_epochs=1L, early_stopping=FALSE, seed=17L, chunk_size=5L, min_cells=1L))
  promoted <- wb_session_promote_current(b, fit$session, outputs=c('model','fit_summary'))
  stopifnot(all(promoted$promoted$status=='ok'))
  model_id <- promoted$promoted$artifact_id[promoted$promoted$output=='model'][[1]]
  fitted_space <- fit$run$outputs$space$space_id
  reference_before <- wb_space(b, fitted_space)
  model <- wb_art_load(b,model_id,expected_kind='model_ref')
  model_paths <- list.files(model$model_path, recursive=TRUE, full.names=TRUE)
  model_before <- tools::md5sum(model_paths)
  reference_counts_before <- as.matrix(wb_slice(b,'reference'))
  invisible(wb_session_discard(fit$session))
  inventory <- function() list(matrices=wb_matrices(b)$matrix_id,
    spaces=wb_spaces(b)$space_id, artifacts=wb_art_list(b)$artifact_id)
  baseline <- inventory()
  args <- list(query_matrix='query', model=wb_ref_artifact(model_id,'model'),
    space_id_out='query_scvi', output_matrix_id='query_rho',
    pickle_execution_trust='operator_verified_source_v1', cell_set='set:selected_query',
    chunk_size=3L, query_batch_size=4L, sampling_seed=29L, posterior_samples=20L,
    min_cells=1L)
  for (change in list(list(pickle_execution_trust='unverified'),
      list(query_matrix='reference',cell_set='all'), list(query_matrix='bad_order'))) {
    failed_args <- modifyList(args,change)
    e <- tryCatch(wb_session_run_op(wb_session_new(),b,'scwblatent::scvi_project_decode',
      inputs=failed_args),error=identity)
    stopifnot(inherits(e,'error'),identical(inventory(),baseline))
    cat('EXPECTED_REJECTION ',conditionMessage(e),'\n',sep='')
  }
  decoded <- wb_session_run_op(wb_session_new(),b,'scwblatent::scvi_project_decode',inputs=args)
  s <- decoded$session
  rho <- as.matrix(wb_slice(s$staging_bundle,'query_rho'))
  stopifnot(identical(rownames(rho),features),identical(colnames(rho),expected_cells),
    ncol(rho)==5L,all(is.finite(rho)),all(rho>=0),max(abs(colSums(rho)-1))<2e-5,
    identical(wb_matrix_info(s$staging_bundle,'query_rho')$layer,'relative_expression'),
    identical(decoded$run$params$matrix_layer,wb_matrix_layer_semantics('relative_expression')))
  # Source feature annotation/type is inherited, rather than invented by decoder.
  source_features <- wb_features(b,'query')
  decoded_features <- wb_features(s$staging_bundle,'query_rho')
  annotation_columns <- setdiff(names(source_features),'matrix_id')
  stopifnot(identical(source_features[,annotation_columns,drop=FALSE],
    decoded_features[,annotation_columns,drop=FALSE]))
  pca_args <- list(n_components=2L,center=TRUE,scale=FALSE,backend='prcomp',
    seed=17L,chunk_size=9L,min_cells=1L)
  downstream <- wb_session_run_op(s,b,'scwbrepresentation::pca_fit',
    inputs=c(list(matrix=wb_ref_run(decoded$run$run_id,'normalized_expression'),
      space_id_out='rho_pca_staged'),pca_args))
  pca_staged <- wb_space(downstream$session$staging_bundle,'rho_pca_staged')
  stopifnot(decoded$run$run_id %in% downstream$run$inputs$parents)
  promoted <- wb_session_promote_current(b,downstream$session,
    outputs=list(wb_ref_run(downstream$run$run_id,'fit_summary'),
      wb_ref_run(decoded$run$run_id,'projection_summary')))
  stopifnot(all(promoted$promoted$status=='ok'),
    identical(as.matrix(wb_slice(b,'query_rho')),rho),
    identical(wb_matrix_info(b,'query_rho')$layer,'relative_expression'))
  decode_details <- wb_prov_run_details(b,decoded$run$run_id)
  bindings <- decode_details$entity_bindings
  stopifnot(any(bindings$direction=='output' & bindings$entity_kind=='matrix' &
      bindings$entity_id=='query_rho'),
    any(bindings$direction=='input' & bindings$entity_kind=='matrix' &
      bindings$entity_id=='query'),
    identical(decode_details$run$params$matrix_layer,wb_matrix_layer_semantics('relative_expression')))
  projection_summary_id <- promoted$promoted$artifact_id[
    promoted$promoted$output=='projection_summary'][[1]]
  summary <- wb_art_load(b,projection_summary_id,expected_kind='obs_table')$table
  stopifnot(summary$n_query_cells==5L,summary$normalized_matrix_id=='query_rho',
    summary$source_matrix_id=='query',summary$fitted_matrix_id=='reference',
    summary$model_state_unchanged,summary$model_files_unchanged,
    summary$posterior_samples==20L,summary$sampling_seed==29L,
    summary$query_batch_size==4L,summary$library_size==1,summary$log_transform=='none')
  saveRDS(decode_details,file.path(output_root,'decode_provenance.rds'))
  saveRDS(wb_prov_bundle_dag(b),file.path(output_root,'dag.rds'))
  invisible(wb_session_discard(downstream$session))
  # Reuse promoted matrix in a fresh session; no reattachment, renormalization or decode.
  reused <- wb_session_run_op(wb_session_new(),b,'scwbrepresentation::pca_fit',
    inputs=c(list(matrix='query_rho',space_id_out='rho_pca_fresh'),pca_args))
  stopifnot(isTRUE(all.equal(wb_space(reused$session$staging_bundle,'rho_pca_fresh'),
    pca_staged,check.attributes=FALSE,tolerance=1e-14)))
  pp <- wb_session_promote_current(b,reused$session,outputs='fit_summary')
  stopifnot(all(pp$promoted$status=='ok'))
  invisible(wb_session_discard(reused$session))
  stopifnot(identical(wb_space(b,fitted_space),reference_before),
    identical(as.matrix(wb_slice(b,'reference')),reference_counts_before),
    identical(tools::md5sum(model_paths),model_before),
    identical(as.matrix(wb_slice(b,'query_rho')),rho))
  # Export only owned tiny synthetic inputs through public getters for independent API oracle.
  oracle <- file.path(output_root,'oracle')
  dir.create(oracle)
  fs::dir_copy(model$model_path,file.path(oracle,'model_input'))
  Matrix::writeMM(Matrix::Matrix(as.matrix(wb_slice(b,'query',cells=expected_cells)),
    sparse=TRUE),file.path(oracle,'query.mtx'))
  writeLines(features,file.path(oracle,'features.txt'))
  writeLines(expected_cells,file.path(oracle,'cells.txt'))
  write.table(rho,file.path(oracle,'published_rho.tsv'),sep='\t',quote=FALSE,
    row.names=FALSE,col.names=FALSE)
  saveRDS(list(features=features,cells=expected_cells,rho=rho,
    fitted_space=fitted_space,reference_space=reference_before,
    decoded_run=decoded$run$run_id,summary_id=projection_summary_id,
    layer='relative_expression',source_features=source_features),
    file.path(output_root,'expected.rds'))
  stopifnot(isTRUE(wb_finalize_recipient_bundle(b)$ready))
  wb_close_bundle(b)
  fs::dir_copy(root,file.path(output_root,'relocated'))
  cat('COMPLETE_SCVI_DECODE_PUBLICATION_LIFECYCLE_PASS\n')
  TRUE
}

# Separate latent-only coverage retained from the original candidate.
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
