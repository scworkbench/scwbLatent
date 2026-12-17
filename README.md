# scwbLatent

This independent R operation pack owns all six current methods:
`scwblatent::scvi_train`, `scwblatent::peakvi_fit`,
`scwblatent::peakvi_project`, `scwblatent::model_bound_latent_union`,
`scwblatent::scvi_project`, and `scwblatent::scvi_project_decode`.
Its declaration uses `scworkbench.operation_pack.current`. Core owns typed
readers and writers, source linkage, native publication, provenance, promotion,
and recipient validation. The scientific R-to-Python calculations and complete
parameter schemas remain those of the G1 candidate; this migration does not
reinterpret historical runs.

Set `SCWB_LATENT_PYTHON` to a Python environment with `scvi-tools`, `anndata`,
`scipy`, and `torch`, then activate with `wb_operation_pack_load("scwbLatent")`.
CPU and selected CUDA fit/project paths have separate, finite qualification
evidence. GPU execution requires an allocated, visible, usable device; neither
CPU success nor a CUDA-capable image establishes actual GPU execution.

The current-contract PeakVI device correction restores the shipped fit/project
choice without reverting this six-operation pack to the earlier ABI. Both
operations default to CPU; explicit `use_gpu = TRUE` selects one visible CUDA
device and fails if it is unavailable or unusable. Projection never trains.
Fit/project summaries record the requested and observed model, training/load,
and latent-encoder devices. Frozen scVI query/decode GPU support is described
below. See `docs/peakvi_gpu_qualification.md` for the exact small
qualification procedure and its limits.

`peakvi_fit` consumes one authenticated matrix through ordered, exactly-once
typed slices. It emits a fitted file-backed latent space, contained PeakVI
model, and fit summary in one promotion group. `peakvi_project` consumes a
G1-authenticated model and disjoint query-matrix slices, loads the retained
model without refitting, and emits a new immutable query space plus summary.
Loading scvi's `model.pt` is pickle-capable; callers must explicitly provide
`pickle_execution_trust = "operator_verified_source_v1"` after independently
verifying the model's source. Core byte hashes authenticate the retained tree
but do not make pickle deserialization safe, and this declaration is not a
signature or sandbox.
The caller chooses the query `space_id_out`; collisions reject and overwrite
is prohibited. The core issues output identities, validates source/model
linkage and complete invocation/output facts, and owns publication and rollback.

`model_bound_latent_union` reads complete, separately authenticated fitted
and projected space axes. Its producer-lineage read requires a retained
projection summary and query space from the same accepted projection run,
with that run consuming the retained model paired to the fitted space.
The pack combines the two coordinate matrices in the core-sealed G7 output
order and writes a linked space and summary; it performs no fitting or
projection. Staged producer lineage is rejected. The qualified union accepts
PeakVI and scVI model identities, while the current real producer fixture
covers PeakVI. Its old-core comparison policy requires exactly equal ordered
cell IDs, coordinate values, and summary fields, and does not compare legacy
metadata hashes.

The pack stages at most `n_features * chunk_size` R matrix elements per
typed read. It writes Matrix Market chunks to a private temporary directory;
the Python process sees only stage-relative files and no bundle path or
publication handle. The fit summary records measured maximum R chunk size,
cell/feature counts, and the returned latent-file checksum. The private
Python computation materializes its AnnData working matrix, so this pilot is
not a large-data qualification.

The private matrix loader imposes no fixed total cell, feature, chunk-count or
nonzero-count ceiling. Chunk size remains bounded by the declared 4096-cell
maximum; the full sparse AnnData working matrix must fit available memory.
Removing dataset caps does not make scVI training out-of-core. Ordered scVI
metadata currently supports at most 16 selected covariate fields, and contained
models retain their declared 32-file/1-GiB publication limits.
Private Python execution disables bytecode-cache writes, so fitting does not
modify the installed pack or invalidate its installation identity.

### PeakVI batch conditioning

For `peakvi_fit`, pass `batch_key = "sample"` if the bundle contains a categorical
metadata column named sample. Identify the technical batch from the experimental
design. Conditioning on a field confounded with biological state can remove
signal of interest. Omitting the field preserves the unbatched workflow.

The pack aligns labels to the selected matrix cells, rejects blank or missing
labels and registers the factor with PeakVI. The worker checks that the fitted
category mapping reconstructs each original label in cell order. The model
retains the field name and fitted levels. Both summary tables report batch_key
and batch_count, which counts fitted categories even for a query subset.

For `peakvi_project`, supply the original field name and use only levels seen
during fitting. A subset of fitted batches is valid. New categories require
a separate modeling decision and the frozen projection rejects them. Models
trained without batches, including older models, require an omitted or NULL
field. Load only trusted model artifacts. The [example](inst/examples/latent.R)
trains with two categories and projects cells from one.

### scVI training


`scvi_train` receives core-resolved, typed, exactly ordered batch,
categorical and continuous metadata in an authenticated snapshot. Its matrix
grant declares the nonnegative-integer policy and the private scVI helper
cannot access bundle storage. Its fit publishes a latent space, contained
model and summary in one atomic closure. `use_gpu` defaults to `false` and
selects explicit CPU execution; `true` selects one visible CUDA device and
rejects if unavailable, unusable or not observed during training. The summary
records the request, observed training device, completed epochs, training-batch
evidence, and Torch/CUDA/GPU runtime identity. A GPU request alone is not proof
of GPU training. Scientific comparison to the old core uses a prospective
numerical policy (ordered cells and latent dimensions equal, finite
coordinates, and pairwise-distance Spearman correlation at least 0.9),
not byte- or hash-identity claims. Its frozen old-core fixture is in
`tests/fixtures/scvi_old_core_reference.json`; the pack comparator exercises
registered dispatch. The relocated PeakVI legacy tests under
`tests/migration_evidence/` document the retired route; they are not a second
production owner or part of the live pack test suite.

For a GPU fit, set `SCWB_LATENT_PYTHON` to a scvi-tools environment whose
PyTorch build reports CUDA availability inside the allocated job. The helper
uses `cuda:0` as the first scheduler-visible logical device, not physical GPU
zero. It checks allocation before loading private matrix chunks and never
changes a GPU request to CPU. A CUDA-capable driver with CPU-only PyTorch is
insufficient. The fit summary keeps `use_gpu` as the requested setting and
records `observed_training_device`, `completed_epochs`,
`training_batches_observed`, `torch_version`, `torch_cuda_version`,
`cuda_visible_devices`, `gpu_name`, and `gpu_compute_capability`. Empty GPU
fields on a CPU fit are intentional; `observed_training_device` is captured
from a real training batch and checked against the trainer's root device.

After installing the pinned core and this pack into the job's R library, run
the small registered-operation GPU check from the pack source root:

```sh
SCWB_LATENT_PYTHON=/path/to/cuda-scvi-env/bin/python \
  Rscript tests/composite/run_scvi_gpu_smoke.R
```

The script requires exactly one scheduler-visible GPU and runs unbatched and
`sample_id`-batched synthetic count fits through the public operation. It
promotes model and summary outputs, finalizes, reopens, and validates the
recipient. It does not run the Honeybee experiment.

## Frozen scVI query

`scwblatent::scvi_project` uses the existing authenticated matrix-trained model
read to encode disjoint query cells without refitting. Its companion
`scwblatent::scvi_project_decode` performs the same query and additionally emits
posterior-mean normalized expression as a feature-major matrix. Both declarations
share one runner and private helper. Declared materialization outputs are required,
so decoding is selected by operation rather than an optional output flag.

Both require a retained `scvi_train` model, `query_matrix`, `space_id_out`, and
`pickle_execution_trust="operator_verified_source_v1"`. CPU remains the default; explicit `use_gpu=TRUE` selects one CUDA device
for frozen loading, encoding and decoding, with no unavailable/unusable-GPU CPU
fallback. Only models trained without batch/label/covariate fields are supported. Features must match the fitted order exactly, query/fitted cells must
be disjoint, and query cells must have positive library sums. There is no query
adaptation or category expansion and no `load_query_data` fallback.

`query_batch_size` bounds model batches (1–512, default 128); `chunk_size` bounds
authenticated input staging (default 256). `sampling_seed` fixes the sampling
stream. Decoding defaults to `posterior_samples=20`: sequential single-sample
`get_normalized_expression` calls at `library_size=1`, accumulated in float64.
The normalized values sum to one over all fitted input genes. No gene subset or
batch transformation is used and no log transform is applied. A downstream
transform must compute `log1p(10000 * mean_rho)`, not mean logged draws. The exact
sampling order is part of this policy: a single vectorized n_samples=20 call or
a different query-batch size need not return identical Monte Carlo values.

Input chunks are reassembled as one sparse AnnData. Latent output, complete mean
expression and one decoded draw are materialized; the method is not out of
core. It avoids retaining a posterior-samples × cells × genes tensor. Actual requested/model-load/encoder/decoder device observations are validated
before publication and retained in the projection summary. Tiny device-matched
qualification does not establish CPU/GPU bitwise parity or large-dataset behavior.

Decoded expression uses the core logical continuous-matrix writer with explicit
`relative_expression` layer semantics. Supply `output_matrix_id` to the decode
operation. Ordered cell blocks preserve the complete fitted feature axis and
selected query order. Publication does not reread consumed count grants,
renormalize, log-transform, or coerce decoder values to integers.
The pack requires core >=0.1.1 and the decode operation declares the required
`wb_matrix_layer_semantics` constructor probe. Older core versions are rejected
by the enforced version floor. Qualification evidence and remaining limits are
retained separately from this method documentation.

## Opt-in scVI training controls

`scwblatent::scvi_train` keeps the historical backend defaults when the following
optional controls are omitted:

- `training_partition="legacy"` leaves scvi-tools' default split unchanged.
  `"all"` assigns every admitted cell to training, with no validation/test pool.
- `batch_size` explicitly selects minibatch size; omission leaves the backend
  default (128 in the qualified runtime).
- `max_optimizer_steps` is an exact optimizer-update budget, using Lightning's
  `max_steps` with one optimizer update per batch. `max_epochs` remains a safety
  ceiling; budgets that cannot fit the admitted split/loader schedule reject.
- `kl_warmup_steps` selects actual optimizer-global-step KL warmup and disables
  epoch warmup. Weight at pre-update step s is min(1,s/warmup); zero means full
  KL weight immediately. Omission preserves the historical epoch-based schedule.

The three optional integer controls have no schema default; omitted values remain
unset. This avoids the older catalog's numeric coercion of a JSON null default.
All-training and exact step budgets require `early_stopping=FALSE`. All-training
rejects a singleton final minibatch and, with a step budget, requires at least
one complete epoch so every assigned training cell actually enters backward.
The study's proposed settings are all-training, batch128,400 updates,warmup100;
those settings are not qualified for scientific model quality by tiny tests.

New `training_membership` and `optimization_trace` obs_table terminals join the
existing model/space/summary promotion group. Membership distinguishes admitted
order, actual train/validation/test assignment order, observed backward-batch
counts and first/last completed optimizer update. A local dataset proxy tags the
exact rows delivered by the original scvi loader/sampler. Tags are removed before
forward; no row field is added to the model registry or its covariates. A loss
observer preserves the original callable signature (required by TrainingPlan's
KL introspection), captures the actual KL argument, and checks backward-produced
gradients plus optimizer-global-step progression. All wrappers are restored on
success/failure before the model is saved.

`actual_optimizer_steps` is distinct from batches and epochs. The existing
`completed_epochs` retains Lightning's historical completion counter, which can
include a budget-truncated epoch. `fully_traversed_epochs`, `partial_epochs` and
observed per-epoch batch counts expose that difference explicitly.

Membership accounting is O(admitted cells). Trace retention is complete for an
explicit budget <=1024; otherwise it retains the first8,last8 and relevant step-
KL boundaries. Each retained row includes actual admitted-row indices in batch
order. Thus historical defaults do not accumulate a full per-cell/per-step
history; explicit small budgets may materialize O(steps × batch size) index
metadata. The input remains one sparse AnnData, not out-of-core training.
CPU synthetic evidence does not qualify GPU execution or convergence.

## Current publication boundary

All declared model and materialization siblings form complete atomic promotion
closures, including scVI training membership and optimizer trace. The union
retains its requirement for a retained projection producer; equal coordinate
values do not establish producer lineage, and staged lineage remains rejected.
Summary fields containing pre-encoded JSON are character scalar columns with
unchanged text. Invocation metadata retains the decoded matrix's actual layer
semantics without adding a scientific input parameter.

Current outputs are native bundle primitives and contained model trees.
No legacy request/receipt files or input payload copies are retained as output
witnesses. Historical ABI-specific tests and old-core comparisons remain evidence
of their original routes; current qualification does not claim that those full
historical suites passed against this declaration.
# Completed model-bound union contract (0.1.6)

Requires scworkbench 0.1.6. The existing staged-or-retained union declaration
accepts actual completed native model/projection occurrences before promotion.
The model/fitted-space sibling, exact projection model input, query/summary
producer, source content and complete disjoint cell/axis checks remain strict.
The union still binds rows without transforming coordinates or fitting a model.

The union_summary output deliberately omits model_artifact_id from its table
and metadata. Genuine model and projection occurrences remain in core native
invocation/DAG/provenance records; no fake ids or occurrence annotations are
written into the scientific result. Logical model/reference/query/output space
linkage and every scientific field remain. Existing exact replay comparison is
unchanged. Older mixed-contract payloads/receipts are preserved, not rewritten.

## Executable operation examples

* [latent.R](inst/examples/latent.R) — Train and project PeakVI and scVI on CPU, combine latent coordinates and decode gene expression. Requires the pack Python environment with scvi-tools. The PeakVI example uses an explicit batch field.

Each script creates a temporary bundle. The small datasets and computation
budgets demonstrate the interfaces. Choose settings appropriate to the
scientific question before analyzing real data.

After installing the pack and its dependencies, run an example from the
repository root in a fresh process.

```sh
Rscript --vanilla inst/examples/latent.R
```

The [operation index](inst/scworkbench/examples.tsv) links every operation
to its installed example. With this pack active, use
`wb$guide("scwblatent::scvi_train")` in scwbClient to see the call template,
argument guidance and installed script path.
