test_scvi_metadata_binary64_decoder_contract <- function() {
  root <- tempfile("scvi-metadata-binary64-"); dir.create(root)
  on.exit(unlink(root, recursive = TRUE), add = TRUE)
  values <- c(pi, 1 + .Machine$double.eps, 1 - .Machine$double.eps / 2,
    .Machine$double.xmax, .Machine$double.xmin, 5e-324, -5e-324, 0,
    readBin(as.raw(c(rep(0L, 7L), 128L)), "double", n = 1L, endian = "little"),
    1e100, 1e-100)
  cells <- paste0("c", seq_along(values))
  identity <- list(scheme = "fixture", sha256 = paste(rep("a", 64), collapse = ""))
  snapshot <- list(schema = "scworkbench.ordered_cell_metadata.snapshot.v1",
    matrix_input = "matrix", matrix_id = "RNA", input_descriptor_identity = identity,
    input_content_identity = identity, cell_count = as.integer(length(cells)),
    cell_id = as.list(cells), cell_order_identity = identity,
    fields = list(list(parameter = "continuous_covariates", name = "quality",
      field_id = "quality_id", value_type = "continuous", storage_type = "REAL",
      values = as.list(values))))
  before <- serialize(snapshot, NULL)
  getFromNamespace(".latent_scvi_write_metadata", "scwbLatent")(snapshot,
    file.path(root, "metadata.json"))
  stopifnot(identical(serialize(snapshot, NULL), before))
  write <- getFromNamespace(".latent_scvi_write_metadata", "scwbLatent")
  mixed <- snapshot
  mixed$fields[[1L]]$values[seq.int(1L, length(values), by = 2L)] <-
    rep(list(NULL), length(seq.int(1L, length(values), by = 2L)))
  write(mixed, file.path(root, "mixed_metadata.json"))
  missing <- snapshot; missing$fields[[1L]]$values <- rep(list(NULL), length(values))
  write(missing, file.path(root, "allnull_metadata.json"))
  empty <- snapshot; empty$fields <- list()
  write(empty, file.path(root, "empty_metadata.json"))
  categorical <- snapshot
  categorical$fields <- list(list(parameter = "categorical_covariates", name = "label",
    field_id = "label_id", value_type = "categorical", storage_type = "TEXT",
    values = as.list(rep(c("NA", "NaN", "Inf", "β", "quote\"", "line\nx"),
      length.out = length(values)))))
  write(categorical, file.path(root, "categorical_metadata.json"))
  writeBin(values, file.path(root, "expected.f64"), size = 8L, endian = "little")
  python <- Sys.getenv("SCWB_LATENT_PYTHON", "python3")
  output <- system2(python, c(shQuote(file.path("tests", "fixtures",
    "metadata_precision", "check.py")), shQuote(root),
    shQuote(system.file("python", package = "scwbLatent"))),
    stdout = TRUE, stderr = TRUE)
  stopifnot(is.null(attr(output, "status")),
    any(grepl("METADATA_BINARY64_AND_NULL_POLICY_PASS", output, fixed = TRUE)))
  TRUE
}
