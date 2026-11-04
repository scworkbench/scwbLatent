# Reuse an authenticated retained tiny model: never train in this device fixture.
test_scvi_query_device_contract <- function(output_root, retained_bundle,
                                           use_gpu = FALSE, check_unavailable = FALSE) {
 library(scworkbench)
 wb_operation_pack_load('scwbLatent');wb_operation_pack_load('scwbRepresentation')
 dir.create(output_root,recursive=TRUE,showWarnings=FALSE)
 root<-file.path(output_root,'bundle');fs::dir_copy(retained_bundle,root)
 b<-wb_open_bundle(root);on.exit(try(wb_close_bundle(b),silent=TRUE),add=TRUE)
 model_id<-wb_art_list(b,type='model_ref')$artifact_id
 stopifnot(length(model_id)==1L)
 model<-wb_art_load(b,model_id,expected_kind='model_ref')
 reference_id<-model$model_space_id;reference<-wb_space(b,reference_id)
 reference_counts<-as.matrix(wb_slice(b,'reference'))
 model_files<-function(){paths<-sort(list.files(model$model_path,recursive=TRUE,full.names=TRUE));setNames(vapply(paths,function(path)digest::digest(file=path,algo='sha256',serialize=FALSE),character(1)),substring(paths,nchar(model$model_path)+2L))}
 before_model<-model_files()
 query_cells<-colnames(wb_slice(b,'query'))
 selected<-query_cells[c(6L,2L,7L,1L,4L)]
 cells<-query_cells[query_cells%in%selected]
 features<-wb_feature_ids(b,'query')
 stopifnot(length(cells)==5L,length(features)==32L)
 expected_device<-if(use_gpu)'cuda:0'else'cpu'
 args<-list(query_matrix='query',model=wb_ref_artifact(model_id,'model'),
  pickle_execution_trust='operator_verified_source_v1',cell_set='set:selected_query',
  query_batch_size=4L,sampling_seed=29L,chunk_size=3L,min_cells=1L,use_gpu=use_gpu)
 state<-function()wb_operation_pack_sdk_state(b)
 reject<-function(op,inputs,label){before<-state();e<-tryCatch(wb_session_run_op(wb_session_new(),b,op,inputs=inputs),error=identity)
  stopifnot(inherits(e,'error'),identical(state(),before),identical(model_files(),before_model));cat('EXPECTED_REJECTION',label,conditionMessage(e),'\n');invisible(e)}
 base_project<-c(args,list(space_id_out='device_project'))
 base_decode<-c(args,list(space_id_out='device_decode',output_matrix_id='device_rho',posterior_samples=20L))
 if(check_unavailable)for(op in c('scvi_project','scvi_project_decode')){
  input<-if(op=='scvi_project')base_project else base_decode
  e<-reject(paste0('scwblatent::',op),modifyList(input,list(use_gpu=TRUE)),'unavailable-GPU')
  stopifnot(grepl('GPU requested',conditionMessage(e),fixed=TRUE))
 }
 for(change in list(list(pickle_execution_trust='unverified'),list(query_matrix='reference',cell_set='all'),list(query_matrix='bad_order')))
  reject('scwblatent::scvi_project_decode',modifyList(base_decode,change),'trust-axis')
 project<-wb_session_run_op(wb_session_new(),b,'scwblatent::scvi_project',inputs=base_project)
 project_values<-wb_space(wb_session_view(project$session),'device_project')
 ps<-project$run$outputs$projection_summary$table
 stopifnot(ps$use_gpu==use_gpu,ps$requested_device==expected_device,
  ps$model_load_device==expected_device,ps$model_device==expected_device,
  ps$observed_encoder_device==expected_device,ps$encoder_batches_observed>=1L,
  ps$observed_decoder_device=='',ps$decoder_batches_observed==0L,!ps$decoded,
  ps$transformation=='transfer_without_refit',ps$model_files_unchanged,ps$model_state_unchanged)
 promoted<-wb_session_promote_current(b,project$session,outputs='projection_summary');stopifnot(all(promoted$promoted$status=='ok'))
 project_summary<-promoted$promoted$artifact_id[promoted$promoted$output=='projection_summary'][[1L]]
 invisible(wb_session_discard(project$session))
 if(check_unavailable){
  before<-state();old<-getOption('scworkbench.operation_pack_v2_test_hook')
  options(scworkbench.operation_pack_v2_test_hook=function(event,...)if(identical(event,'before_publication'))stop('query decode injected publication fault'))
  fault<-tryCatch(wb_session_run_op(wb_session_new(),b,'scwblatent::scvi_project_decode',inputs=base_decode),error=identity)
  options(scworkbench.operation_pack_v2_test_hook=old)
  stopifnot(inherits(fault,'error'),grepl('query decode injected publication fault',conditionMessage(fault),fixed=TRUE),identical(before,state()),identical(model_files(),before_model))
  cat('ATOMIC_DECODE_PUBLICATION_FAULT_PASS\n')
 }
 decoded<-wb_session_run_op(wb_session_new(),b,'scwblatent::scvi_project_decode',inputs=base_decode)
 decoded_view<-wb_session_view(decoded$session)
 latent<-wb_space(decoded_view,'device_decode');rho<-as.matrix(wb_slice(decoded_view,'device_rho'))
 ds<-decoded$run$outputs$projection_summary$table
 stopifnot(identical(rownames(rho),features),identical(colnames(rho),cells),
  identical(as.matrix(project_values[,-1,drop=FALSE]),as.matrix(latent[,-1,drop=FALSE])),
  all(is.finite(rho)),all(rho>=0),max(abs(colSums(rho)-1))<2e-5,
  wb_matrix_info(decoded_view,'device_rho')$layer=='relative_expression',
  ds$use_gpu==use_gpu,ds$requested_device==expected_device,ds$model_load_device==expected_device,
  ds$observed_encoder_device==expected_device,ds$observed_decoder_device==expected_device,
  ds$encoder_batches_observed>=1L,ds$decoder_batches_observed>=1L,
  ds$posterior_samples==20L,ds$sampling_seed==29L,ds$query_batch_size==4L,
  ds$library_size==1,ds$feature_denominator=='complete_fitted_feature_axis',ds$log_transform=='none',
  ds$transformation=='transfer_without_refit',ds$model_state_unchanged,ds$model_files_unchanged)
 source_features<-wb_features(b,'query');decoded_features<-wb_features(decoded_view,'device_rho');columns<-setdiff(names(source_features),'matrix_id')
 stopifnot(identical(source_features[,columns,drop=FALSE],decoded_features[,columns,drop=FALSE]))
 # Existing original contract's tiny PCA serves only as a staged matrix IO consumer.
 pca<-wb_session_run_op(decoded$session,b,'scwbrepresentation::pca_fit',inputs=list(
  matrix=wb_ref_run(decoded$run$run_id,'normalized_expression'),space_id_out='device_rho_pca',
  n_components=2L,center=TRUE,scale=FALSE,backend='prcomp',seed=17L,chunk_size=9L,min_cells=1L))
 stopifnot(decoded$run$run_id%in%pca$run$inputs$parents)
 promoted<-wb_session_promote_current(b,pca$session,outputs=list(wb_ref_run(pca$run$run_id,'fit_summary'),wb_ref_run(decoded$run$run_id,'projection_summary')))
 stopifnot(all(promoted$promoted$status=='ok'),identical(as.matrix(wb_slice(b,'device_rho')),rho))
 summary_id<-promoted$promoted$artifact_id[promoted$promoted$output=='projection_summary'][[1L]]
 invisible(wb_session_discard(pca$session))
 # Same-device deterministic repeat; no CPU/GPU stream equivalence assumption.
 repeated<-wb_session_run_op(wb_session_new(),b,'scwblatent::scvi_project_decode',inputs=modifyList(base_decode,list(space_id_out='repeat_decode',output_matrix_id='repeat_rho')))
 stopifnot(identical(as.matrix(wb_slice(wb_session_view(repeated$session),'repeat_rho')),rho))
 invisible(wb_session_discard(repeated$session))
 stopifnot(identical(model_files(),before_model),identical(wb_space(b,reference_id),reference),identical(as.matrix(wb_slice(b,'reference')),reference_counts))
 oracle<-file.path(output_root,'oracle');dir.create(oracle);fs::dir_copy(model$model_path,file.path(oracle,'model_input'))
 Matrix::writeMM(Matrix::Matrix(as.matrix(wb_slice(b,'query',cells=cells)),sparse=TRUE),file.path(oracle,'query.mtx'))
 writeLines(cells,file.path(oracle,'cells.txt'));writeLines(features,file.path(oracle,'features.txt'))
 write.table(as.matrix(project_values[,-1,drop=FALSE]),file.path(oracle,'project_latent.tsv'),sep='\t',quote=FALSE,row.names=FALSE,col.names=FALSE)
 write.table(as.matrix(latent[,-1,drop=FALSE]),file.path(oracle,'decode_latent.tsv'),sep='\t',quote=FALSE,row.names=FALSE,col.names=FALSE)
 write.table(rho,file.path(oracle,'published_rho.tsv'),sep='\t',quote=FALSE,row.names=FALSE,col.names=FALSE)
 saveRDS(list(model_id=model_id,model_tree=model$model_tree_manifest,model_SHA=before_model,reference_id=reference_id,reference=reference,reference_counts=reference_counts,cells=cells,features=features,project=project_values,latent=latent,rho=rho,project_summary=ps,decode_summary=ds,project_summary_id=project_summary,decode_summary_id=summary_id,use_gpu=use_gpu,no_scvi_fit=TRUE),file.path(output_root,'expected.rds'))
 jsonlite::write_json(list(project=ps,decode=ds,no_scvi_fit=TRUE,use_gpu=use_gpu,same_device_repeat_exact=TRUE,model_reference_unchanged=TRUE),file.path(output_root,'device_observations.json'),pretty=TRUE,auto_unbox=TRUE)
 stopifnot(isTRUE(wb_finalize_recipient_bundle(b)$ready));wb_close_bundle(b)
 fs::dir_copy(root,file.path(output_root,'relocated'))
 cat('SCVI_FROZEN_BOTH_OPERATIONS_DEVICE_CONTRACT_PASS device=',expected_device,' no_scvi_fit=TRUE\n')
 TRUE
}
