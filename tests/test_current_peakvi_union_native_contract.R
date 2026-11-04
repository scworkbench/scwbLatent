# One existing tiny fit/project/union case; CPU default and explicit GPU opt-in.
# The current native campaign may resume union from the already retained fit/project.
test_current_peakvi_union_native_contract <- function(output_root, use_gpu = FALSE, check_unavailable = FALSE) {
  library(scworkbench)
wb_operation_pack_load('scwbLatent')
root<-output_root;dir.create(root,recursive=TRUE,showWarnings=FALSE)
b<-wb_init_bundle(file.path(root,'bundle'))
on.exit(try(wb_close_bundle(b),silent=TRUE),add=TRUE)
ref<-paste0('ref_',1:24);query<-paste0('query_',1:8);features<-paste0('peak_',1:32)
wb_define_cells(b,c(ref,query))
x<-matrix(seq_len(32*24)%%5+1,32,dimnames=list(features,ref))
y<-matrix(seq_len(32*8)%%7+1,32,dimnames=list(features,query))
wb_attach_matrix(b,'ATAC_reference',Matrix::Matrix(x,sparse=TRUE),feature_type='peak',cell_ids=ref)
wb_attach_matrix(b,'ATAC_query',Matrix::Matrix(y,sparse=TRUE),feature_type='peak',cell_ids=query)
wb_attach_matrix(b,'bad_order',Matrix::Matrix(y[rev(features),],sparse=TRUE),feature_type='peak',cell_ids=query)
fit_inputs<-list(matrix='ATAC_reference',n_latent=2L,n_layers=1L,n_hidden=16L,max_epochs=1L,chunk_size=5L,cell_set='all',min_cells=1L,use_gpu=use_gpu)
if(check_unavailable){
 before<-wb_operation_pack_sdk_state(b)
 rejected<-tryCatch(wb_session_run_op(wb_session_new(),b,'scwblatent::peakvi_fit',inputs=modifyList(fit_inputs,list(use_gpu=TRUE))),error=identity)
 stopifnot(inherits(rejected,'error'),grepl('GPU requested',conditionMessage(rejected),fixed=TRUE),identical(before,wb_operation_pack_sdk_state(b)))
 cat('UNAVAILABLE_GPU_FIT_REJECTED_ZERO_LOGICAL_RESIDUE\n')
}
fit<-wb_session_run_op(wb_session_new(),b,'scwblatent::peakvi_fit',inputs=fit_inputs)
expected_device<-if(use_gpu)'cuda:0'else'cpu'
fit_summary<-fit$run$outputs$fit_summary$table
stopifnot(identical(fit_summary$use_gpu,use_gpu),identical(fit_summary$requested_device,expected_device),identical(fit_summary$observed_training_device,expected_device),identical(fit_summary$observed_latent_device,expected_device),fit_summary$completed_epochs==1L,fit_summary$training_batches_observed>=1L)
p<-wb_session_promote_current(b,fit$session,outputs=c('model','fit_summary'));stopifnot(all(p$promoted$status=='ok'),nrow(p$promoted)==3L)
model_id<-p$promoted$artifact_id[p$promoted$output=='model'][[1]]
model<-wb_art_load(b,model_id,expected_kind='model_ref');ref_id<-model$model_space_id
reference<-wb_space(b,ref_id);model_before<-tools::md5sum(list.files(model$model_path,recursive=TRUE,full.names=TRUE))
stopifnot(model$model_linkage$source_matrix_id=='ATAC_reference',model$model_linkage$latent_dimension_count==2L)
invisible(wb_session_discard(fit$session))
inventory<-function()list(spaces=wb_spaces(b)$space_id,artifacts=wb_art_list(b)$artifact_id,matrices=wb_matrices(b)$matrix_id)
reject<-function(f,label){base<-inventory();e<-tryCatch(f(),error=identity);stopifnot(inherits(e,'error'),identical(base,inventory()));cat('EXPECTED_REJECTION',label,conditionMessage(e),'\n')}
args<-list(model=wb_ref_artifact(model_id,'model'),query_matrix='ATAC_query',space_id_out='union_query',chunk_size=4L,cell_set='all',min_cells=1L,pickle_execution_trust='operator_verified_source_v1',use_gpu=use_gpu)
for(change in list(list(pickle_execution_trust='unverified'),list(query_matrix='ATAC_reference'),list(query_matrix='bad_order')))reject(function()wb_session_run_op(wb_session_new(),b,'scwblatent::peakvi_project',inputs=modifyList(args,change)),'query-boundary')
if(check_unavailable){
 before<-wb_operation_pack_sdk_state(b)
 rejected<-tryCatch(wb_session_run_op(wb_session_new(),b,'scwblatent::peakvi_project',inputs=modifyList(args,list(use_gpu=TRUE))),error=identity)
 stopifnot(inherits(rejected,'error'),grepl('GPU requested',conditionMessage(rejected),fixed=TRUE),identical(before,wb_operation_pack_sdk_state(b)),identical(tools::md5sum(list.files(model$model_path,recursive=TRUE,full.names=TRUE)),model_before))
 cat('UNAVAILABLE_GPU_PROJECT_REJECTED_ZERO_LOGICAL_RESIDUE\n')
}
base<-inventory()
options(scworkbench.operation_pack_v2_test_hook=function(event,...)if(identical(event,'before_publication'))stop('peakvi injected publication fault'))
fault<-tryCatch(wb_session_run_op(wb_session_new(),b,'scwblatent::peakvi_project',inputs=args),error=identity)
options(scworkbench.operation_pack_v2_test_hook=NULL)
stopifnot(inherits(fault,'error'),grepl('peakvi injected publication fault',conditionMessage(fault),fixed=TRUE),identical(base,inventory()))
cat('EXPECTED_ATOMIC_PUBLICATION_FAULT peakvi\n')
project<-wb_session_run_op(wb_session_new(),b,'scwblatent::peakvi_project',inputs=args)
project_values<-wb_space(wb_session_view(project$session),'union_query')
projection_summary<-project$run$outputs$projection_summary$table
stopifnot(identical(projection_summary$use_gpu,use_gpu),identical(projection_summary$requested_device,expected_device),identical(projection_summary$observed_latent_device,expected_device),identical(projection_summary$model_load_device,expected_device),projection_summary$transformation=='transfer_without_refit')
union_args<-list(reference_space=ref_id,query_space='union_query',model=wb_ref_artifact(model_id,'model'),projection_summary=wb_ref_run(project$run$run_id,'projection_summary'),cell_set='all',min_cells=1L,space_id_out='staged_union',chunk_size=4L)
reject(function()wb_session_run_op(project$session,b,'scwblatent::model_bound_latent_union',inputs=union_args),'retained-lineage-required')
p<-wb_session_promote_current(b,project$session,outputs='projection_summary');stopifnot(all(p$promoted$status=='ok'),nrow(p$promoted)==2L)
summary_id<-p$promoted$artifact_id[p$promoted$output=='projection_summary'][[1]]
invisible(wb_session_discard(project$session))
union_args$projection_summary<-wb_ref_artifact(summary_id,'projection_summary');union_args$space_id_out<-'union_joint'
reject(function()wb_session_run_op(wb_session_new(),b,'scwblatent::peakvi_project',inputs=args),'query-target-collision')
reject(function()wb_session_run_op(wb_session_new(),b,'scwblatent::model_bound_latent_union',inputs=modifyList(union_args,list(projection_summary=project$run$outputs$projection_summary,space_id_out='copied_value_union'))),'copied-summary-is-not-producer-lineage')

reject(function()wb_session_run_op(wb_session_new(),b,'scwblatent::model_bound_latent_union',inputs=modifyList(union_args,list(query_space=ref_id,space_id_out='overlap_union'))),'union-model-lineage')
base<-inventory()
options(scworkbench.operation_pack_v2_test_hook=function(event,...)if(identical(event,'before_publication'))stop('union injected publication fault'))
fault<-tryCatch(wb_session_run_op(wb_session_new(),b,'scwblatent::model_bound_latent_union',inputs=modifyList(union_args,list(space_id_out='fault_union'))),error=identity)
options(scworkbench.operation_pack_v2_test_hook=NULL)
cat('ACTUAL_UNION_FAULT_RESULT ',if(inherits(fault,'error'))conditionMessage(fault)else'NO_ERROR','\n',sep='')
stopifnot(inherits(fault,'error'),grepl('union injected publication fault',conditionMessage(fault),fixed=TRUE),identical(base,inventory()))
cat('EXPECTED_ATOMIC_PUBLICATION_FAULT union\n')
union<-wb_session_run_op(wb_session_new(),b,'scwblatent::model_bound_latent_union',inputs=union_args)
u<-wb_space(wb_session_view(union$session),'union_joint')
expected<-rbind(as.matrix(reference[,-1,drop=FALSE]),as.matrix(project_values[,-1,drop=FALSE]));expected<-expected[match(wb_cells(b),rownames(expected)),,drop=FALSE]
stopifnot(identical(rownames(u),wb_cells(b)),identical(unname(as.matrix(u[,-1,drop=FALSE])),unname(expected)),union$run$outputs$union_summary$table$coordinate_operation=='row_bind_without_transformation')
p<-wb_session_promote_current(b,union$session,outputs='union_summary');stopifnot(all(p$promoted$status=='ok'),nrow(p$promoted)==2L)
invisible(wb_session_discard(union$session))
stopifnot(identical(wb_space(b,ref_id),reference),identical(wb_space(b,'union_query'),project_values),identical(tools::md5sum(list.files(model$model_path,recursive=TRUE,full.names=TRUE)),model_before))
oracle<-file.path(root,'oracle');dir.create(oracle);fs::dir_copy(model$model_path,file.path(oracle,'model_input'))
for(n in c('reference','query')){ids<-if(n=='reference')ref else query;v<-if(n=='reference')x else y;Matrix::writeMM(Matrix::Matrix(v,sparse=TRUE),file.path(oracle,paste0(n,'.mtx')));writeLines(ids,file.path(oracle,paste0(n,'_cells.txt')));coords<-if(n=='reference')reference else project_values;write.table(as.matrix(coords[,-1,drop=FALSE]),file.path(oracle,paste0(n,'_latent.tsv')),sep='\t',quote=FALSE,row.names=FALSE,col.names=FALSE)}
writeLines(features,file.path(oracle,'features.txt'))
saveRDS(list(model_id=model_id,reference_id=ref_id,project_summary=summary_id,reference=reference,query=project_values,union=u,fit_params=fit$run$params,fit_summary=fit_summary,projection_summary=projection_summary,use_gpu=use_gpu,unavailable_gpu_rejection_and_CPU_retry=check_unavailable),file.path(root,'expected.rds'))
stopifnot(isTRUE(wb_finalize_recipient_bundle(b)$ready));wb_close_bundle(b);fs::dir_copy(file.path(root,'bundle'),file.path(root,'relocated'))
cat(if(use_gpu)'REAL_GPU_PEAKVI_FIT_PROJECT_AND_RETAINED_UNION_PASS\n'else'REAL_CPU_PEAKVI_FIT_PROJECT_AND_RETAINED_UNION_PASS\n')

TRUE
}
