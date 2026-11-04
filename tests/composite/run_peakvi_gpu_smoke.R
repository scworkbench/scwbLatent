# Public PeakVI lifecycle proof. Default requires a real allocated CUDA GPU.
# SCWB_PEAKVI_USE_GPU=false is an explicitly labelled CPU development run.
library(scworkbench)
args <- commandArgs(TRUE)
coords <- function(b, id) as.matrix(wb_space(b, id)[, -1L, drop=FALSE])
inspect_recipient <- function(state_file) {
  f <- readRDS(state_file); b <- wb_open_bundle(f$root, read_only=TRUE)
  on.exit(wb_close_bundle(b), add=TRUE)
  validation <- wb_bundle_validation_report(f$root,level="recipient")
  stopifnot(isTRUE(validation$ok),nrow(validation$diagnostics)==0L,nrow(validation$skipped_checks)==0L)
  stopifnot(identical(coords(b,f$reference_space),f$reference_values),
    identical(coords(b,f$query_space),f$query_values),
    identical(coords(b,f$union_space),f$union_values),
    identical(wb_art_load(b,f$model_id)$model_tree_manifest,f$model_tree),
    isTRUE(wb_bundle_validation_report(f$root,level="recipient")$ok))
  cat("FRESH_PROCESS_RECIPIENT_PASS\n")
}
if (length(args) == 2L && args[1] == "--inspect") {
  inspect_recipient(args[2])
} else {
  run <- function() {
    gpu <- Sys.getenv("SCWB_PEAKVI_USE_GPU", "true")
    stopifnot(gpu %in% c("true","false")); gpu <- identical(gpu,"true")
    pack_source <- Sys.getenv("SCWB_LATENT_PACK_SOURCE")
    pack_commit <- Sys.getenv("SCWB_LATENT_PACK_COMMIT")
    core_source <- Sys.getenv("SCWB_LATENT_CORE_SOURCE")
    revision <- function(path) trimws(system2("git",c("-C",shQuote(path),"rev-parse","HEAD"),stdout=TRUE))
    stopifnot(grepl("^[0-9a-f]{40}$",pack_commit),
      identical(revision(pack_source),pack_commit),
      identical(revision(core_source),"e5622ddb4983e61ca0c9470dd1ea352a67f77cd3"))
    python <- Sys.getenv("SCWB_LATENT_PYTHON")
    probe <- system2(python,c("-B","-c",shQuote(paste0(
      'import torch,scvi,json; ',
      if(gpu) 'assert torch.cuda.is_available() and torch.cuda.device_count()==1,"one allocated visible CUDA device required"; ' else '',
      'print(json.dumps(dict(torch=torch.__version__,cuda=torch.version.cuda,available=torch.cuda.is_available(),visible_count=torch.cuda.device_count(),scvi=scvi.__version__)))'))),stdout=TRUE,stderr=TRUE)
    stopifnot(is.null(attr(probe,"status")) || attr(probe,"status")==0L)
    cat("RUNTIME",paste(probe,collapse=" "),"\n")
    library(scwbLatent)
    stopifnot(as.character(packageVersion("scwbLatent"))=="0.1.4")
    manifest <- system.file("scworkbench","operation-pack.json",package="scwbLatent")
    source_manifest <- file.path(pack_source,"inst/scworkbench/operation-pack.json")
    stopifnot(identical(digest::digest(file=manifest,algo="sha256",serialize=FALSE),
      digest::digest(file=source_manifest,algo="sha256",serialize=FALSE)))
    wb_operation_pack_load("scwbLatent",lib.loc=dirname(find.package("scwbLatent")))
    identity <- wb_operation_pack_inspect("scwblatent")$identity
    stopifnot(identical(identity$schema_version,"scworkbench.operation_pack.current"),length(identity$operation_definition_sha256)==6L,identical(identity$manifest_source_identity$sha256,digest::digest(file=source_manifest,algo="sha256",serialize=FALSE)))
    root <- Sys.getenv("SCWB_PEAKVI_SMOKE_OUTPUT")
    if (!nzchar(root) || dir.exists(root)) stop("SCWB_PEAKVI_SMOKE_OUTPUT must name a new bundle directory")
    b <- wb_init_bundle(root);on.exit(try(wb_close_bundle(b),silent=TRUE),add=TRUE)
    reference <- paste0("ref_",c(2L,10L,1L,setdiff(1:24,c(2L,10L,1L))))
    query <- paste0("query_",c(3L,1L,setdiff(1:8,c(3L,1L))))
    features <- paste0("peak_",c(3L,1L,setdiff(1:32,c(3L,1L))))
    cells <- c(query[1:3],reference,query[4:8]);wb_define_cells(b,cells)
    values <- matrix(as.double((seq_len(32*24)%%5)+1),32,dimnames=list(features,reference))
    queries <- matrix(as.double((seq_len(32*8)%%7)+1),32,dimnames=list(features,query))
    wb_attach_matrix(b,"ATAC_reference",Matrix::Matrix(values,sparse=TRUE),feature_type="peak",cell_ids=reference)
    wb_attach_matrix(b,"ATAC_query",Matrix::Matrix(queries,sparse=TRUE),feature_type="peak",cell_ids=query)
    stopifnot(identical(wb_feature_ids(b,"ATAC_reference"),features),
      identical(wb_feature_ids(b,"ATAC_query"),features))
    inventory <- function() list(artifacts=wb_art_list(b)$artifact_id,spaces=wb_spaces(b)$space_id,heads=wb_prov_list_heads(b))
    fit_inputs <- list(matrix="ATAC_reference",n_latent=2L,n_layers=1L,n_hidden=16L,
      max_epochs=1L,early_stopping=FALSE,seed=7L,chunk_size=5L,cell_set="all",min_cells=1L,use_gpu=gpu)
    # CPU-only development also proves public GPU failures do not publish and
    # valid CPU retries succeed. These are not CUDA execution tests.
    unavailable <- !gpu && !isTRUE(jsonlite::fromJSON(tail(probe,1))$available)
    if(unavailable) {
      before<-inventory();bad<-fit_inputs;bad$use_gpu<-TRUE
      error<-try(wb_session_run_op(wb_session_new(),b,"scwblatent::peakvi_fit",inputs=bad),silent=TRUE)
      stopifnot(inherits(error,"try-error"),grepl("GPU requested",error,fixed=TRUE),identical(inventory(),before))
    }
    timing_fit<-system.time(fit<-wb_session_run_op(wb_session_new(),b,"scwblatent::peakvi_fit",inputs=fit_inputs))[["elapsed"]]
    promoted<-wb_session_promote_current(b,fit$session,outputs=c("model","fit_summary"))
    stopifnot(all(promoted$promoted$status=="ok"));invisible(wb_session_discard(fit$session))
    model_id<-promoted$promoted$artifact_id[promoted$promoted$output=="model"][[1]]
    fit_id<-promoted$promoted$artifact_id[promoted$promoted$output=="fit_summary"][[1]]
    model<-wb_art_load(b,model_id);reference_space<-model$model_space_id
    original<-coords(b,reference_space);tree<-model$model_tree_manifest
    expected_device<-if(gpu)"cuda:0"else"cpu"
    fit_summary<-wb_art_load(b,fit_id)$table
    stopifnot(identical(rownames(original),reference),identical(dim(original),c(24L,2L)),
      all(is.finite(original)),isTRUE(fit_summary$use_gpu[[1]])==gpu,
      identical(fit_summary$observed_training_device[[1]],expected_device),
      identical(fit_summary$observed_latent_device[[1]],expected_device),
      fit_summary$completed_epochs[[1]]==1L,fit_summary$training_batches_observed[[1]]>=1L)
    stopifnot(wb_finalize_recipient_bundle(b)$ready);wb_close_bundle(b)
    b<-wb_open_bundle(root) # New handle; projection also runs in a new Python process.
    model<-wb_art_load(b,model_id)
    project_inputs<-list(model=wb_ref_artifact(model_id,"model"),query_matrix="ATAC_query",
      space_id_out="peakvi_query",chunk_size=4L,cell_set="all",min_cells=1L,use_gpu=gpu,
      pickle_execution_trust="operator_verified_source_v1")
    if(unavailable) {
      before<-inventory();bad<-project_inputs;bad$use_gpu<-TRUE
      error<-try(wb_session_run_op(wb_session_new(),b,"scwblatent::peakvi_project",inputs=bad),silent=TRUE)
      stopifnot(inherits(error,"try-error"),grepl("GPU requested",error,fixed=TRUE),identical(inventory(),before))
    }
    timing_project<-system.time(project<-wb_session_run_op(wb_session_new(),b,"scwblatent::peakvi_project",inputs=project_inputs))[["elapsed"]]
    published<-wb_session_promote_current(b,project$session,outputs="projection_summary")
    stopifnot(all(published$promoted$status=="ok"));invisible(wb_session_discard(project$session))
    project_id<-published$promoted$artifact_id[published$promoted$output=="projection_summary"][[1]]
    summary<-wb_art_load(b,project_id)$table;projected<-coords(b,"peakvi_query")
    stopifnot(identical(summary$observed_latent_device[[1]],expected_device),
      identical(summary$model_load_device[[1]],expected_device),isTRUE(summary$use_gpu[[1]])==gpu,
      identical(summary$transformation[[1]],"transfer_without_refit"),
      identical(rownames(projected),query),identical(dim(projected),c(8L,2L)),all(is.finite(projected)),
      identical(coords(b,reference_space),original),
      identical(wb_art_load(b,model_id)$model_tree_manifest,tree))
    # Preserve independently checked fit/project evidence even if the separate
    # downstream union gate fails. This is not a complete lifecycle pass.
    jsonlite::write_json(list(status=if(gpu)"REAL_GPU_FIT_PROJECT_PASS_UNION_PENDING" else
      "CPU_FIT_PROJECT_PASS_GPU_PENDING_UNION_PENDING",pack_commit=pack_commit,
      core_commit=revision(core_source),identity=identity,fit_summary=fit_summary,
      projection_summary=summary,model_reference_unchanged=TRUE,
      fit_seconds=timing_fit,project_seconds=timing_project),
      paste0(root,".fit_project.json"),pretty=TRUE,auto_unbox=TRUE,null="null")
    union<-wb_session_run_op(wb_session_new(),b,"scwblatent::model_bound_latent_union",inputs=list(
      reference_space=reference_space,query_space="peakvi_query",model=wb_ref_artifact(model_id,"model"),
      projection_summary=wb_ref_artifact(project_id,"projection_summary"),
      space_id_out="peakvi_joint",cell_set="all",min_cells=1L,chunk_size=4L))
    u<-wb_session_promote_current(b,union$session,outputs="union_summary")
    stopifnot(all(u$promoted$status=="ok"));invisible(wb_session_discard(union$session))
    expected<-rbind(original,projected);expected<-expected[match(cells,rownames(expected)),,drop=FALSE]
    joint<-coords(b,"peakvi_joint");stopifnot(identical(rownames(joint),cells),
      isTRUE(all.equal(unname(joint),unname(expected),tolerance=0)))
    f<-list(root=root,model_id=model_id,model_tree=tree,reference_space=reference_space,
      reference_values=original,query_space="peakvi_query",query_values=projected,
      union_space="peakvi_joint",union_values=joint)
    state<-paste0(root,".state.rds");saveRDS(f,state)
    stopifnot(wb_finalize_recipient_bundle(b)$ready);wb_close_bundle(b)
    script<-normalizePath(file.path(pack_source,"tests/composite/run_peakvi_gpu_smoke.R"))
    result<-system2(file.path(R.home("bin"),"Rscript"),c(shQuote(script),"--inspect",shQuote(state)))
    stopifnot(result==0L)
    jsonlite::write_json(list(status=if(gpu)"REAL_GPU_FIT_PROJECT_PASS"else"CPU_LIFECYCLE_PASS_GPU_PENDING",
      pack_commit=pack_commit,core_commit=revision(core_source),identity=identity,
      fit_summary=fit_summary,projection_summary=summary,
      model_reference_unchanged=TRUE,fresh_process_recipient=TRUE,
      unavailable_gpu_rollback_checked=unavailable,fit_seconds=timing_fit,project_seconds=timing_project),
      paste0(root,".result.json"),pretty=TRUE,auto_unbox=TRUE,null="null")
    cat(if(gpu)"REAL_GPU_FIT_PROJECT_PASS\n"else"CPU_LIFECYCLE_PASS / GPU QUALIFICATION PENDING\n")
  }
  run()
}
