# Run inside the target image against the installed pack.
test_peakvi_batches <- function() {
  library(scworkbench)
  wb_operation_pack_load("scwbLatent")
  root <- tempfile()
  b <- wb_init_bundle(root)
  on.exit(wb_close_bundle(b))
  reference <- paste0("ref", 1:32)
  query <- paste0("query", 1:12)
  ids <- c(reference, query)
  labels <- c(rep(c("second", "first"), 16), rep("second", 11), "new")
  metadata <- data.frame(cell_id = ids, sample = labels, alternate = labels,
    incomplete = replace(labels, 3, NA_character_))
  wb_define_cells(b, ids, metadata = metadata[rev(seq_along(ids)), ])
  set.seed(13)
  attach <- function(id, cells) {
    values <- matrix(rpois(40 * length(cells), 1.5), 40,
      dimnames = list(paste0("peak", 1:40), cells))
    wb_attach_matrix(b, id, Matrix::Matrix(values, sparse = TRUE),
      feature_type = "peak", cell_ids = cells)
  }
  attach("train", reference)
  attach("test", query)
  run <- function(name, ...) wb_session_run_op(wb_session_new(), b,
    paste0("scwblatent::", name), inputs = list(..., chunk_size = 5L, min_cells = 1L))
  reject <- function(expr, text) {
    before <- wb_operation_pack_sdk_state(b)
    e <- tryCatch(force(expr), error = identity)
    if (!inherits(e, "error")) stop("unexpected success")
    if (!grepl(text, conditionMessage(e), fixed = TRUE)) stop(conditionMessage(e))
    stopifnot(identical(before, wb_operation_pack_sdk_state(b)))
    message("Rejected ", text)
  }
  fit <- function(key) run("peakvi_fit", matrix = "train", batch_key = key,
    n_latent = 2L, n_hidden = 16L, max_epochs = 1L, use_gpu = FALSE)
  reject(fit("incomplete"), "nonempty categorical batch label")
  r <- fit("sample")
  summary <- r$run$outputs$fit_summary$table
  stopifnot(summary$batch_key == "sample", summary$batch_count == 2L)
  p <- wb_session_promote_current(b, r$session, outputs = "model")$promoted
  stopifnot(all(p$status == "ok"))
  id <- p$artifact_id[p$output == "model"][[1]]
  wb_session_discard(r$session)
  wb_close_bundle(b)
  b <- wb_open_bundle(root)
  model <- wb_ref_artifact(id, "model")
  project <- function(key, cells) run("peakvi_project", model = model,
    query_matrix = "test", batch_key = key, cell_ids = cells, space_id_out = "projected",
    pickle_execution_trust = "operator_verified_source_v1")
  reject(project(NULL, query), "batch_key must match")
  reject(project("alternate", query), "batch_key must match")
  reject(project("sample", query), "unseen PeakVI query batch")
  # The unseen label is outside this cell selection. The remaining batch
  # must keep its original code even though the other training label is absent.
  z <- project("sample", query[1:11])
  report <- z$run$outputs$projection_summary$table
  stopifnot(report$batch_count == 2L, report$batch_key == "sample",
    report$n_query_cells == 11L, report$model_load_method == "load",
    report$transformation == "transfer_without_refit")
  wb_session_discard(z$session)
  TRUE
}
