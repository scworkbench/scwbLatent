test_peakvi_device_request_and_response_contract <- function() {
  request <- getFromNamespace(".latent_fit_request", "scwbLatent")
  validate <- getFromNamespace(".latent_peakvi_validate_device", "scwbLatent")
  params<-list(n_latent=2L,n_layers=1L,n_hidden=16L,dropout=.1,
    max_epochs=1L,lr=.001,early_stopping=FALSE,seed=7L)
  fit<-request(params,list(chunks=list()))
  stopifnot(identical(fit$use_gpu,FALSE))
  params$use_gpu<-TRUE
  stopifnot(identical(request(params,list(chunks=list()))$use_gpu,TRUE))
  for (op in c("fit","project")) for (gpu in c(FALSE,TRUE)) {
    req<-if(op=="fit")fit else list(schema=fit$schema,operation=op,n_latent=2L)
    req$use_gpu<-gpu
    expected<-if(gpu)"cuda:0" else "cpu"
    keys<-if(op=="fit")c("n_latent","n_layers","n_hidden","dropout","max_epochs","lr","early_stopping","seed","use_gpu")else c("n_latent","use_gpu")
    response<-list(status="ok",schema=req$schema,operation=op,trained=op=="fit",
      effective_params=req[keys],requested_device=expected,model_device=expected,
      observed_latent_device=expected,latent_batches_observed=1L,
      torch_version="unit",torch_cuda_version=if(gpu)"12.4"else NULL,
      cuda_visible_devices="",gpu_name=if(gpu)"unit GPU" else "",
      gpu_compute_capability=if(gpu)"8.6"else "")
    if(op=="fit") response<-c(response,list(observed_training_device=expected,
      trainer_root_device=expected,training_device_type=if(gpu)"cuda"else "cpu",
      training_device_index=if(gpu)0L else NULL,completed_epochs=1L,training_batches_observed=1L))
    else response$model_load_device<-expected
    stopifnot(isTRUE(validate(response,req)))
    mutations<-list(list(observed_latent_device="wrong"),list(latent_batches_observed=0L),
      list(latent_batches_observed=c(1L,2L)),list(torch_version=c("a","b")),
      list(model_device="wrong"),list(trained=!(op=="fit")),list(schema="wrong"))
    if(op=="fit")mutations<-c(mutations,list(list(observed_training_device="wrong"),list(completed_epochs=Inf),list(completed_epochs=2L)))
    else mutations<-c(mutations,list(list(model_load_device="wrong")))
    for(change in mutations){bad<-response;bad[names(change)]<-change
      stopifnot(inherits(try(validate(bad,req),silent=TRUE),"try-error"))}
    bad<-response;bad$effective_params$use_gpu<-!gpu
    stopifnot(inherits(try(validate(bad,req),silent=TRUE),"try-error"))
  }
  manifest<-jsonlite::read_json(system.file("scworkbench","operation-pack.json",package="scwbLatent"))
  for(name in c("peakvi_fit","peakvi_project")) {
    op<-Filter(function(x)x$name==name,manifest$operations)[[1L]]
    spec<-op$params_schema$properties$use_gpu
    stopifnot(identical(spec$type,"boolean"),identical(spec$default,FALSE),is.null(spec$enum))
  }
  TRUE
}
