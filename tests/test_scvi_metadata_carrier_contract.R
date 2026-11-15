.scvi_carrier_json <- function(snapshot, emission = FALSE) {
  if (emission) as.character(jsonlite::toJSON(snapshot, auto_unbox = TRUE,
    na = "null", null = "null", digits = NA)) else
    as.character(jsonlite::toJSON(snapshot, auto_unbox = TRUE,
      null = "null", digits = NA))
}

test_scvi_metadata_atomic_carrier_bytes_contract <- function() {
  emit <- getFromNamespace(".latent_scvi_metadata_emission", "scwbLatent")
  field <- function(values, type = "continuous") list(parameter =
    if (type == "continuous") "continuous_covariates" else "categorical_covariates",
    name = "quality", field_id = "quality_id", value_type = type,
    storage_type = if (type == "continuous") "REAL" else "TEXT", values = values)
  for (values in list(list(), list(NULL), list(NULL, 1, NULL, -0, NULL),
      list(NULL, NULL, NULL), as.list(c(pi, 1 + .Machine$double.eps,
        .Machine$double.xmax, .Machine$double.xmin, 5e-324)), as.list(1:3))) {
    x <- list(cell_id = as.list(paste0("c", seq_along(values))), fields =
      list(field(values), field(as.list(rep(c("NA", "NaN", "Inf", "quote\"", "β", "line\nx"), length.out = length(values))), "categorical")))
    original <- serialize(x, NULL)
    y <- emit(x)
    stopifnot(identical(serialize(x, NULL), original),
      identical(.scvi_carrier_json(x), .scvi_carrier_json(y, TRUE)),
      identical(y$fields[[2L]], x$fields[[2L]]))
  }
  stopifnot(identical(emit(list(fields = list())), list(fields = list())))
  for (bad in list(Inf, -Inf, NaN, NA_real_, TRUE, "1", 1 + 1i)) {
    stopifnot(inherits(try(emit(list(fields = list(field(list(bad))))),
      silent = TRUE), "try-error"))
  }
  TRUE
}

# The actual core constructor reads selected SQLite metadata. Its source
# identity inputs are fixture descriptors; its cell-order identity is real.
# No training, model mock, GPU, or authenticated snapshot mutation is involved.
test_scvi_selected_metadata_snapshot_carrier_contract <- function() {
  b <- scworkbench::wb_init_bundle(tempfile("scvi-carrier-"))
  on.exit(scworkbench::wb_close_bundle(b), add = TRUE)
  cells <- c("c10", "c2", "c1", "c3")
  md <- data.frame(cell_id = cells, batch = c("b", "a", "c", "a"),
    quality = c(.1, NA_real_, pi, -0), stringsAsFactors = FALSE)
  scworkbench::wb_define_cells(b, cells, metadata = md)
  selected <- cells[c(3L, 1L, 2L)]
  make <- getFromNamespace(".wb_operation_pack_v3_cell_metadata_snapshot", "scworkbench")
  decl <- list(matrix_input = "matrix", field_parameters = list(
    list(parameter = "batch_key", role = "categorical", cardinality = "zero_or_one"),
    list(parameter = "continuous_covariates", role = "continuous", cardinality = "zero_or_more")))
  identity <- list(scheme = "fixture", sha256 = paste(rep("a", 64), collapse = ""))
  snapshot <- make(b, decl, list(matrix = list(matrix_id = "RNA", cell_id = selected)),
    list(matrix = list(descriptor_identity = identity, content_identity = identity)),
    list(batch_key = "batch", continuous_covariates = "quality"), selected)
  before <- serialize(snapshot, NULL)
  view <- getFromNamespace(".latent_scvi_metadata_emission", "scwbLatent")(snapshot)
  stopifnot(identical(serialize(snapshot, NULL), before),
    identical(unlist(snapshot$cell_id), selected),
    identical(snapshot$cell_order_identity, view$cell_order_identity),
    identical(snapshot$input_descriptor_identity, view$input_descriptor_identity),
    identical(snapshot$input_content_identity, view$input_content_identity),
    identical(.scvi_carrier_json(snapshot), .scvi_carrier_json(view, TRUE)),
    is.null(snapshot$fields[[2]]$values[[3]]),
    is.na(view$fields[[2]]$values[[3]]))
  TRUE
}

test_scvi_registered_metadata_emission_before_training_contract <- function() {
  ns <- asNamespace("scwbLatent")
  .GlobalEnv$.scvi_seen_snapshot <- NULL
  .GlobalEnv$.scvi_seen_emission <- NULL
  on.exit(rm(list = c(".scvi_seen_snapshot", ".scvi_seen_emission"),
    envir = .GlobalEnv), add = TRUE)
  trace(".latent_scvi_metadata_emission", where = ns, print = FALSE,
    tracer = quote(.GlobalEnv$.scvi_seen_snapshot <- metadata))
  on.exit(untrace(".latent_scvi_metadata_emission", where = ns), add = TRUE)
  trace(".latent_private_compute", where = ns, print = FALSE,
    tracer = quote({
      .GlobalEnv$.scvi_seen_emission <- readLines(file.path(stage,
        "cell_metadata.json"), warn = FALSE)
      stop("SCVI_ENCODING_TEST_STOP_BEFORE_TRAINING", call. = FALSE)
    }))
  on.exit(untrace(".latent_private_compute", where = ns), add = TRUE)
  x <- .latent_scvi_fixture()
  on.exit(.latent_scvi_fixture_close(x), add = TRUE)
  selected <- x$cells[c(3L, 1L, 2L, 7L)]
  err <- tryCatch(scworkbench::wb_session_run_op(scworkbench::wb_session_new(),
    x$bundle, "scwblatent::scvi_train", inputs = list(matrix = "RNA_counts",
      cell_ids = selected, batch_key = "batch", categorical_covariates = "condition",
      continuous_covariates = "quality", n_latent = 2L, n_layers = 1L,
      n_hidden = 16L, max_epochs = 1L, early_stopping = FALSE,
      use_gpu = FALSE, chunk_size = 4L, min_cells = 1L)), error = identity)
  stopifnot(inherits(err, "error"), grepl("SCVI_ENCODING_TEST_STOP_BEFORE_TRAINING",
    conditionMessage(err), fixed = TRUE))
  snapshot <- .GlobalEnv$.scvi_seen_snapshot
  emitted <- paste(.GlobalEnv$.scvi_seen_emission, collapse = "\n")
  stopifnot(identical(unlist(snapshot$cell_id, use.names = FALSE), selected),
    identical(emitted, as.character(jsonlite::toJSON(
      getFromNamespace(".latent_scvi_metadata_emission", "scwbLatent")(snapshot),
      auto_unbox = TRUE, na = "null", null = "null", digits = 17,
      always_decimal = TRUE))))
  parsed <- jsonlite::fromJSON(emitted, simplifyVector = FALSE)
  identity <- getFromNamespace(".wb_operation_pack_v2_identity_plain", "scworkbench")
  stopifnot(identical(parsed$cell_order_identity, snapshot$cell_order_identity),
    identical(identity("snapshot_equivalence", snapshot),
      identity("snapshot_equivalence", parsed)))
  target <- getOption("scwblatent.metadata.evidence", "")
  if (nzchar(target)) {
    writeLines(emitted, file.path(target, "scvi_registered_metadata.json"))
    saveRDS(snapshot, file.path(target, "scvi_registered_snapshot.rds"))
    quality <- Filter(function(f) identical(f$name, "quality"), snapshot$fields)[[1L]]
    writeBin(vapply(quality$values, as.numeric, numeric(1)),
      file.path(target, "scvi_registered_quality.f64"), size = 8L, endian = "little")
  }
  TRUE
}
