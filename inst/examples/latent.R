# A one-epoch CPU demonstration. The synthetic fit is only a software check.
library(scworkbench)
wb_operation_pack_load("scwbLatent")
b <- wb_init_bundle(tempfile())
reference <- paste0("r", 1:32)
query <- paste0("q", 1:12)
# Fit with two batches and project a query drawn from just one known batch.
cells <- c(reference, query)
metadata <- data.frame(cell_id = cells, donor = c(rep(c("B", "A"), 16), rep("B", 12)))
wb_define_cells(b, cells, metadata = metadata[rev(seq_along(cells)), ])
set.seed(28)
for (kind in c("peak", "gene")) {
  for (cells in list(reference, query)) {
    id <- paste(kind, if (identical(cells, reference)) "train" else "new", sep = "_")
    x <- matrix(rpois(40 * length(cells), 2), 40,
                dimnames = list(paste0(kind, 1:40), cells))
    wb_attach_matrix(b, id, Matrix::Matrix(x, sparse = TRUE),
                     feature_type = kind, cell_ids = cells)
  }
}
run <- function(name, ...) {
  z <- wb_session_run_op(wb_session_new(), b, paste0("scwblatent::", name),
                         inputs = list(..., min_cells = 1L))
  stopifnot(length(z$run$outputs) > 0L)
  message("OK ", name)
  z
}
keep <- function(z, key) {
  p <- wb_session_promote_current(b, z$session, outputs = key)$promoted
  stopifnot(all(p$status == "ok"))
  wb_session_discard(z$session)
  p$artifact_id[p$output == key][[1]]
}
# Only authorize deserialization of the models just trained in this example.
trust <- "operator_verified_source_v1"
fit <- run("peakvi_fit", matrix = "peak_train", batch_key = "donor", n_latent = 2L,
           n_hidden = 16L, max_epochs = 1L, use_gpu = FALSE)
stopifnot(fit$run$outputs$fit_summary$table$batch_count == 2L)
id <- keep(fit, "model")
model <- wb_ref_artifact(id, "model")
ref <- wb_art_load(b, id, expected_kind = "model_ref")$model_space_id
projection <- run("peakvi_project", model = model, query_matrix = "peak_new",
                  space_id_out = "query", batch_key = "donor", pickle_execution_trust = trust)
summary_id <- keep(projection, "projection_summary")
joint <- run("model_bound_latent_union", reference_space = ref,
             query_space = "query", model = model, space_id_out = "joint",
             projection_summary = wb_ref_artifact(summary_id, "projection_summary"))
invisible(wb_session_discard(joint$session))
fit <- run("scvi_train", matrix = "gene_train", n_latent = 2L,
           n_hidden = 16L, max_epochs = 1L, use_gpu = FALSE)
model <- wb_ref_artifact(keep(fit, "model"), "model")
projected <- run("scvi_project", model = model, query_matrix = "gene_new",
                 space_id_out = "rna_latent", pickle_execution_trust = trust)
invisible(wb_session_discard(projected$session))
decoded <- run("scvi_project_decode", model = model, query_matrix = "gene_new",
               space_id_out = "rna_decoded", output_matrix_id = "normalized",
               posterior_samples = 2L, pickle_execution_trust = trust)
print(names(decoded$run$outputs))
invisible(wb_session_discard(decoded$session))
wb_close_bundle(b)
