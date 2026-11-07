# Requires the core tests/fixtures/completed-producer fixture installed by runner.
# Its eight-byte opaque model is never deserialized or fitted.
test_latent_completed_union_no_fit_contract <- function() {
  library(scworkbench)
  if(!requireNamespace('scwbCompletedProducerFixture',quietly=TRUE))
    return(structure(TRUE,skip='Install core tests/fixtures/completed-producer for this no-fit contract.'))
  wb_operation_pack_load('scwbCompletedProducerFixture');wb_operation_pack_load('scwbLatent')
  b <- wb_init_bundle(tempfile('completed-union-'));latest <- NULL
  on.exit({if(!is.null(latest))try(wb_session_discard(latest),silent=TRUE)
    try(wb_close_bundle(b),silent=TRUE);unlink(b$dir,recursive=TRUE)},add=TRUE)
  wb_define_cells(b,c('a','b','c','d'))
  wb_attach_matrix(b,'counts',matrix(as.integer(1:8),2L,
    dimnames=list(c('g1','g2'),c('a','b','c','d'))),feature_type='gene')
  x <- wb_session_run_op(wb_session_new(),b,'completedfixture::emit',inputs=list(
    matrix='counts',cell_ids=c('a','b'),min_cells=1L));latest <- x$session
  second <- wb_session_run_op(latest,b,'completedfixture::emit',inputs=list(
    matrix='counts',cell_ids=c('a','b'),min_cells=1L));latest <- second$session
  stopifnot(x$run$outputs$space$space_id != second$run$outputs$space$space_id)
  y <- wb_session_run_op(latest,b,'completedfixture::project',inputs=list(
    query_matrix='counts',model=wb_ref_run(x$run$run_id,'model'),cell_ids=c('c','d'),min_cells=1L));latest <- y$session
  inputs <- function(fit=x,summary=wb_ref_run(y$run$run_id,'projection_summary'))list(
    reference_space=wb_ref_run(fit$run$run_id,'space'),query_space=wb_ref_run(y$run$run_id,'space'),
    model=wb_ref_run(fit$run$run_id,'model'),projection_summary=summary,space_id_out='union',min_cells=1L)
  reject <- function(args,pattern) {
    error <- tryCatch(wb_session_run_op(latest,b,'scwblatent::model_bound_latent_union',inputs=args),error=identity)
    stopifnot(inherits(error,'error'),grepl(pattern,conditionMessage(error),ignore.case=TRUE))
  }
  reject(inputs(second),'model|producer|lineage|occurrence')
  reject(inputs(summary=y$run$outputs$projection_summary),'producer|lineage|artifact|provenance')
  union <- wb_session_run_op(latest,b,'scwblatent::model_bound_latent_union',inputs=inputs());latest <- union$session
  coords <- wb_space(wb_session_view(latest),'union')
  stopifnot(identical(coords$cell_id,c('a','b','c','d')),
    identical(as.double(as.matrix(coords[,-1L,drop=FALSE])),as.double(t(matrix(1:8,2L)))))
  summary <- union$run$outputs$union_summary
  stopifnot(!'model_artifact_id'%in%names(summary$table),!'model_artifact_id'%in%names(summary$meta),
    identical(summary$table$model_space_id,x$run$outputs$space$space_id),
    identical(summary$table$query_space_id,y$run$outputs$space$space_id),
    identical(summary$table$output_space_id,'union'),
    identical(summary$table$coordinate_operation,'row_bind_without_transformation'),
    DBI::dbGetQuery(b$con,'SELECT count(*) n FROM prov_commits')$n[[1L]]==0L,
    DBI::dbGetQuery(wb_session_view(latest)$con,'SELECT count(*) n FROM prov_commits')$n[[1L]]==0L)
  cat('COMPLETED_UNION_ZERO_PROMOTIONS_SAME_MODEL_GUARDS_AND_COORDINATES_PASS\n');TRUE
}
