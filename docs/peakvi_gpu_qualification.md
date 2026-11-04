# Current-contract PeakVI device qualification

The native six-operation baseline is `e7c2c07f7d18163bc8e538d1d4078a6fc0e236b7`.
It omitted the PeakVI device behavior shipped in `5a6baaf32fbbe5a663933ed91ef1d1681c891a19`.
This correction ports that behavior into the current declaration/readers/writers;
it does not select the old pack or change G1/scVI query/decode policies.
Core for this correction is `e5622ddb4983e61ca0c9470dd1ea352a67f77cd3`.

Use the unchanged dependency image, exact private source installs, and one actual
visible CUDA device. Check PyTorch's compiled CUDA version, availability, a real
allocation and synchronization, and free memory before the tiny scientific test.
Host `nvidia-smi`, stub device tests, and CPU success do not establish GPU execution.
No dependency replacement is part of this correction.

`tests/composite/run_peakvi_gpu_smoke.R` uses 24 reference cells, eight disjoint
query cells and 32 features, hidden width16/one layer/two latent dimensions/one
epoch. Set `SCWB_LATENT_PACK_SOURCE`, `SCWB_LATENT_PACK_COMMIT`,
`SCWB_LATENT_CORE_SOURCE`, `SCWB_LATENT_PYTHON`, and a new
`SCWB_PEAKVI_SMOKE_OUTPUT` directory. The exact current pack must be installed;
the script verifies source/installed manifest identity and six current methods.
Run under the site's existing scheduler/container wrapper with `--nv` and exactly
one allocated visible GPU. The smoke defaults to GPU. An explicit
`SCWB_PEAKVI_USE_GPU=false` run is labelled CPU and cannot qualify CUDA.

```sh
apptainer exec --nv --cleanenv /path/to/unchanged-base-or-new-qualified-image.sif   env SCWB_LATENT_PACK_SOURCE=/bound/exact/scwbLatent       SCWB_LATENT_PACK_COMMIT=EXACT_REVIEWED_COMMIT       SCWB_LATENT_CORE_SOURCE=/bound/exact/scworkbench       SCWB_LATENT_PYTHON=/opt/pyenv/bin/python       SCWB_PEAKVI_SMOKE_OUTPUT=/new/owned/peakvi-gpu-smoke   Rscript --vanilla /bound/exact/scwbLatent/tests/composite/run_peakvi_gpu_smoke.R
```

GPU success requires observed training batches, a one-device trainer/root device,
actual latent encoder tensors on `cuda:0`, and a projection model loaded/inferred
on that same requested device without retraining. Retained model/reference bytes
and feature/cell axes must remain unchanged. Native union is row binding without
coordinate transformation, and a fresh recipient process must read the exact
published coordinates/model. Requested CUDA never falls back to CPU.
This finite synthetic smoke is not a GPU-scale, biological or performance claim,
and it does not qualify a future image merely because the old image or a host
inventory exists. Save the exact source/runtime/device evidence for each image.
