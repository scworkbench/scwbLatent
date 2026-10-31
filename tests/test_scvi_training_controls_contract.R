# Tiny real CPU controls checks. Does not execute query/decode or study data.
test_scvi_training_controls_contract <- function(output_root) {
  library(scworkbench)
  wb_operation_pack_load('scwbLatent')
  dir.create(output_root,recursive=TRUE,showWarnings=FALSE)
  b <- wb_init_bundle(file.path(output_root,'bundle'))
  on.exit(try(wb_close_bundle(b),silent=TRUE),add=TRUE)
  cells <- paste0('cell_',c(10,2,1,3:9,11:16))
  features <- paste0('gene_',c(3,1,2,4:32))
  x <- matrix(as.integer(seq_len(32L*16L)*7L%%11L),32L,
    dimnames=list(features,cells))
  wb_define_cells(b,cells)
  wb_attach_matrix(b,'counts',Matrix::Matrix(x,sparse=TRUE),layer='counts',feature_type='gene')
  selected <- cells[-c(4,8,12,16)]
  wb_set_create(b,'selected',rev(selected))
  baseline <- list(spaces=wb_spaces(b)$space_id,artifacts=wb_art_list(b)$artifact_id)
  common <- list(matrix='counts',cell_set='set:selected',min_cells=1L,
    n_latent=2L,n_layers=1L,n_hidden=16L,dropout=0.1,lr=0.001,
    seed=17L,use_gpu=FALSE,chunk_size=5L,early_stopping=FALSE)
  for (invalid in list(list(training_partition='all',early_stopping=TRUE),
      list(max_optimizer_steps=7L,early_stopping=TRUE),
      list(batch_size=1L),list(kl_warmup_steps=-1L),
      list(training_partition='all',batch_size=4L,max_optimizer_steps=7L,max_epochs=1L))) {
    e <- tryCatch(wb_session_run_op(wb_session_new(),b,'scwblatent::scvi_train',
      inputs=modifyList(common,invalid)),error=identity)
    stopifnot(inherits(e,'error'),identical(wb_spaces(b)$space_id,baseline$spaces),
      identical(wb_art_list(b)$artifact_id,baseline$artifacts))
    cat('EXPECTED_REJECTION ',conditionMessage(e),'\n',sep='')
  }
  started <- proc.time()[['elapsed']]
  strict <- wb_session_run_op(wb_session_new(),b,'scwblatent::scvi_train',
    inputs=c(common,list(training_partition='all',batch_size=4L,
      max_optimizer_steps=7L,kl_warmup_steps=3L,max_epochs=10L)))
  strict_elapsed <- proc.time()[['elapsed']]-started
  sm <- strict$run$outputs$fit_summary$table
  member <- strict$run$outputs$training_membership$table
  trace <- strict$run$outputs$optimization_trace$table
  saveRDS(list(summary=sm,membership=member,trace=trace),file.path(output_root,'strict_observed.rds'))
  write.csv(trace,file.path(output_root,'strict_observed_trace.csv'),row.names=FALSE)
  stopifnot(identical(member$cell_id,selected),all(member$partition=='train'),
    all(member$gradient_batches>=2L),sum(member$gradient_batches)==28L,
    !any(cells[!cells%in%selected]%in%member$cell_id),
    identical(as.integer(trace$global_step_before),0:6),
    identical(as.integer(trace$global_step_after),1:7),
    max(abs(trace$kl_weight-c(0,1/3,2/3,1,1,1,1)))<1e-7,
    all(trace$gradient_tensors>0),sm$actual_optimizer_steps==7L,
    sm$fully_traversed_epochs==2L,sm$partial_epochs==1L,
    sm$assigned_training_cells==12L,sm$assigned_validation_cells==0L,
    sm$gradient_covered_cells==12L,sm$effective_batch_size==4L)
  p <- wb_session_promote_current(b,strict$session,
    outputs=c('model','fit_summary','training_membership','optimization_trace'))
  stopifnot(all(p$promoted$status=='ok'))
  records <- list()
  records$strict <- list(model=p$promoted$artifact_id[p$promoted$output=='model'][[1]],
    membership=p$promoted$artifact_id[p$promoted$output=='training_membership'][[1]],
    trace=p$promoted$artifact_id[p$promoted$output=='optimization_trace'][[1]],
    summary=p$promoted$artifact_id[p$promoted$output=='fit_summary'][[1]],
    space=strict$run$outputs$space$space_id)
  membership <- wb_art_load(b,records$strict$membership,expected_kind='obs_table')$table
  stopifnot(identical(membership,member))
  strict_coords <- wb_space(b,records$strict$space)
  invisible(wb_session_discard(strict$session))
  started <- proc.time()[['elapsed']]
  legacy <- wb_session_run_op(wb_session_new(),b,'scwblatent::scvi_train',
    inputs=c(common,list(max_epochs=1L)))
  legacy_elapsed <- proc.time()[['elapsed']]-started
  lm <- legacy$run$outputs$training_membership$table
  ls <- legacy$run$outputs$fit_summary$table
  stopifnot(identical(lm$cell_id,selected),ls$training_partition=='legacy',
    is.na(ls$requested_batch_size),is.na(ls$requested_max_optimizer_steps),
    is.na(ls$requested_kl_warmup_steps),ls$effective_batch_size==128L,
    ls$assigned_validation_cells>0,all(lm$gradient_batches[lm$partition!='train']==0))
  p <- wb_session_promote_current(b,legacy$session,
    outputs=c('model','fit_summary','training_membership','optimization_trace'))
  stopifnot(all(p$promoted$status=='ok'))
  records$legacy <- list(model=p$promoted$artifact_id[p$promoted$output=='model'][[1]],
    membership=p$promoted$artifact_id[p$promoted$output=='training_membership'][[1]],
    trace=p$promoted$artifact_id[p$promoted$output=='optimization_trace'][[1]],
    summary=p$promoted$artifact_id[p$promoted$output=='fit_summary'][[1]],
    space=legacy$run$outputs$space$space_id)
  invisible(wb_session_discard(legacy$session))
  oracle <- file.path(output_root,'oracle');dir.create(oracle)
  Matrix::writeMM(Matrix::Matrix(x[,selected],sparse=TRUE),file.path(oracle,'counts.mtx'))
  writeLines(selected,file.path(oracle,'cells.txt'));writeLines(features,file.path(oracle,'features.txt'))
  for (arm in names(records)) {
    model <- wb_art_load(b,records[[arm]]$model,expected_kind='model_ref')
    fs::dir_copy(model$model_path,file.path(oracle,paste0(arm,'_model')))
    coords <- wb_space(b,records[[arm]]$space)
    if (is.data.frame(coords)) coords <- as.matrix(coords[,setdiff(names(coords),'cell_id'),drop=FALSE])
    write.table(coords,file.path(oracle,paste0(arm,'_latent.tsv')),
      sep='\t',row.names=FALSE,col.names=FALSE,quote=FALSE)
    write.csv(wb_art_load(b,records[[arm]]$membership,expected_kind='obs_table')$table,
      file.path(oracle,paste0(arm,'_membership.csv')),row.names=FALSE)
    write.csv(wb_art_load(b,records[[arm]]$trace,expected_kind='obs_table')$table,
      file.path(oracle,paste0(arm,'_trace.csv')),row.names=FALSE)
  }
  saveRDS(list(records=records,selected=selected,excluded=setdiff(cells,selected),
    strict_membership=member,strict_trace=trace,strict_summary=sm,
    strict_elapsed=strict_elapsed,legacy_elapsed=legacy_elapsed),
    file.path(output_root,'expected.rds'))
  stopifnot(isTRUE(wb_finalize_recipient_bundle(b)$ready))
  wb_close_bundle(b)
  fs::dir_copy(file.path(output_root,'bundle'),file.path(output_root,'relocated'))
  cat('STRICT_CONTROLS_AND_LEGACY_REAL_FIT_LIFECYCLE_PASS\n')
  TRUE
}
