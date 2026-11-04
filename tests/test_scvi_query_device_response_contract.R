test_scvi_query_device_response_contract <- function() {
 validate<-getFromNamespace('.latent_scvi_query_validate_device','scwbLatent')
 for(gpu in c(FALSE,TRUE))for(decode in c(FALSE,TRUE)){
  expected<-if(gpu)'cuda:0'else'cpu'
  request<-list(use_gpu=gpu,decode=decode)
  response<-list(status='ok',use_gpu=gpu,requested_device=expected,
   model_load_device=expected,model_device=expected,inference_device=expected,
   observed_encoder_device=expected,encoder_batches_observed=1L,
   observed_decoder_device=if(decode)expected else NULL,
   decoder_batches_observed=if(decode)1L else 0L,
   torch_version='unit',torch_cuda_version=if(gpu)'12.4'else NULL,
   cuda_visible_devices='',gpu_name=if(gpu)'unit GPU'else'',
   gpu_compute_capability=if(gpu)'8.6'else'')
  stopifnot(isTRUE(validate(response,request)))
  changes<-list(list(use_gpu=!gpu),list(requested_device='wrong'),
   list(model_load_device='wrong'),list(model_device='wrong'),
   list(inference_device='wrong'),list(observed_encoder_device='wrong'),
   list(encoder_batches_observed=0L),list(encoder_batches_observed=c(1L,2L)),
   list(encoder_batches_observed=Inf),list(decoder_batches_observed=NA_integer_),
   list(observed_decoder_device='wrong'),list(torch_version=c('a','b')))
  if(decode)changes<-c(changes,list(list(decoder_batches_observed=0L)))
  else changes<-c(changes,list(list(decoder_batches_observed=1L)))
  for(change in changes){bad<-response;bad[names(change)]<-change
   stopifnot(inherits(try(validate(bad,request),silent=TRUE),'try-error'))}
 }
 manifest<-jsonlite::read_json(system.file('scworkbench','operation-pack.json',package='scwbLatent'))
 stopifnot(length(manifest$operations)==6L)
 for(name in c('scvi_project','scvi_project_decode')){
  op<-Filter(function(x)x$name==name,manifest$operations)[[1L]]
  spec<-op$params_schema$properties$use_gpu
  stopifnot(spec$type=='boolean',identical(spec$default,FALSE),is.null(spec$enum))
 }
 TRUE
}
