<p align="center">
  <img src="assets/ChemForceGen-horizontal.png" width="660" alt="ChemForceGen — a force vector emerging from an atom in a crystal lattice">
</p>

# ChemForceGen

ChemForceGen is a diffusion model for generating periodic atomic structures at a requested **chemical system and root-mean-square (RMS) atomic force**. It extends [Microsoft’s MatterGen](https://github.com/microsoft/mattergen) to sample non-equilibrium configurations for interatomic potential training, active learning and exploration of potential energy surfaces.

[Installation](#installation) · [Generation](#generating-structures) · [Training](#training-and-data) · [Validation](#scientific-validation) · [Scaling](#distributed-training) · [Citation](#citation)

## What the model controls

The [GemNet-T denoiser](mattergen/conf/model_module/diffusion_module/model/mattergen.yaml) uses two property embeddings. You can supply either condition or both together.

| Input | Example | Meaning |
| --- | --- | --- |
| `chemical_system` | `Li-O` | Requested elements. The atom counts and stoichiometry can vary. |
| `force_rms` | `0.5` | One positive scalar in eV/Å for the entire structure. Individual force directions are unconstrained. |

For a structure with $N$ atoms, the [training data loader](mattergen/common/data/adiosDataset.py) computes

$$
F_{\mathrm{RMS}} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}\lVert\mathbf{F}_i\rVert^2}.
$$

To check the requested force, evaluate the generated geometry **before relaxation**. Relaxation changes the forces and can erase the non-equilibrium state you requested.

## Installation

Use a fresh checkout. This fork keeps the `mattergen` Python namespace and command names for compatibility. Install from this repository to get the ChemForceGen extensions.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/allaffa/mattergen.git
cd mattergen
./bootstrap_py313_from_source.sh --venv .venv
source .venv/bin/activate
python -m pip install 'adios2>=2.10'
```

The [bootstrap script](bootstrap_py313_from_source.sh) requires Python 3.13 and a C++ build toolchain to compile PyTorch Geometric extensions. Use a new environment path or pass `--keep-existing` to preserve an existing one. On supercomputers, start with the [platform-specific instructions](#distributed-training).

## Pretrained checkpoints

The [corrected-v1 directory](experiments/E1_chemical_fidelity/checkpoints/chemforcegen_corrected_v1/) contains the configuration, training history and checksum. **The ChemForceGen weights are separate.** If you have the matching weights, place them at `checkpoints/last.ckpt` inside that directory. The [upstream checkpoints](checkpoints/) are MatterGen models.

The [lattice issue](experiments/LATTICE_ISSUE.md) affected the orientation of cell vectors in the original OMat24 loader. [Corrected v1](experiments/E1_chemical_fidelity/checkpoints/chemforcegen_corrected_v1/README.txt) continued training from the earlier checkpoint using the corrected loader. Record the checkpoint version and checksum when comparing results.

## Generating structures

From the repository root, verify the weights and request four Li–O configurations at 0.5 eV/Å.

```bash
model=experiments/E1_chemical_fidelity/checkpoints/chemforcegen_corrected_v1
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c "$model/SHA256SUMS"
else
  shasum -a 256 -c "$model/SHA256SUMS"
fi &&
mattergen-generate results/li-o \
  --model_path="$model" --batch_size=4 --num_batches=1 \
  --properties_to_condition_on="{'chemical_system':'Li-O','force_rms':0.5}" \
  --diffusion_guidance_factor=2.0
```

This [CLI example](mattergen/scripts/generate.py) uses an element mask. To measure how well the model learns chemistry without that constraint, use the `C2b_chemforcegen_nomask` campaign in the [corrected-v1 E1 plan](experiments/E1_chemical_fidelity/configs/corrected_v1/plan_config_E1V1.json) with its [sample CSV](experiments/E1_chemical_fidelity/configs/corrected_v1/sample_plan_E1V1.csv). Check the elements and recompute the RMS force with an independent potential or density functional theory before accepting a sample.

## Training and data

Training uses OMat24 configurations and forces stored in ADIOS2 format. Provision the prepared dataset separately under `datasets/OMat24-v2.bp` and install the ADIOS2 Python bindings appropriate for your environment. The [data configuration](mattergen/conf/data_module/OMat24-v2.yaml) specifies the input path, splits and transformations. The [staging script](installation_scripts/copy_omat24_dataset.sh) assumes access to a site-specific source.

With the data and accelerator environment ready, start training from the repository root.

```bash
mattergen-train data_module=OMat24-v2 trainer_backend=native_ddp '~trainer.logger'
```

For a reproducible run, save the resolved [Hydra configuration](mattergen/conf/default.yaml), dataset version, seed and checkpoint alongside your results.

## Scientific validation

| Experiment | Question |
| --- | --- |
| [E1 · Chemical fidelity](experiments/E1_chemical_fidelity/configs/corrected_v1/plan_config_E1V1.json) | Does the generated set of elements match the request? |
| [E2 · Near equilibrium](experiments/E2_near_equilibrium/reports/E2_report.md) | How small are the forces on the generated structures? |
| [E3 · Force response](experiments/E3_force_validation/reports/E3_report.md) | How do independently evaluated forces change with the target? |
| [E4 · Joint conditioning](experiments/E4_joint_physical_conditioning/reports/E4_report.md) | How often does a sample satisfy both conditions? |
| [E5 · Diversity](experiments/E5_generative_quality/reports/E5_report.md) | How many valid structures remain distinct at each matching tolerance? |

Read the checkpoint and masking information for each campaign before comparing tables. The 0.01 eV/Å target tests extrapolation beyond the training distribution. In [E4](experiments/E4_joint_physical_conditioning/README.md), force-only generation leaves chemistry unrestricted, so the comparison with joint conditioning also reflects changes in composition.

## Distributed training

The native PyTorch DistributedDataParallel trainer reads ADIOS2 data. Review allocation, paths, resource counts and restart settings in each job script before submitting.

| System | Environment | Example job |
| --- | --- | --- |
| Aurora | [Intel XPU setup](installation_scripts/setup_mattergen_env_aurora.sh) | [PBS training](job-aurora-mattergen-train.pbs) |
| Frontier | [ROCm installation guide](Install_Guide.md) | [Slurm training](job-frontier-mattergen-train-rocm711.sh) |
| Perlmutter | [CUDA setup](installation_scripts/setup_mattergen_env_perlmutter.sh) | [Slurm benchmark](numerical_results/shared/jobs/perlmutter_benchmark.sbatch) |

The [scaling and resilience experiments](numerical_results/README.md) document Aurora measurements, weak and strong scaling protocols, and restart tests. The same guide identifies which Frontier and Perlmutter benchmark jobs remain unexecuted.

## Citation

**ChemForceGen.** Cite [ChemForceGen, research software](https://github.com/allaffa/mattergen) with the commit you used (`git rev-parse HEAD`). Include the checkpoint checksum for generation results.

**MatterGen.** Please also cite C. Zeni et al., [A generative model for inorganic materials design](https://doi.org/10.1038/s41586-025-08628-5), *Nature* (2025). [BibTeX](docs/upstream_mattergen.md#citation)

## Acknowledgments and provenance

We thank the MatterGen authors for the original diffusion framework and the OMat24 contributors for the training data. The [MatterGen reference guide](docs/upstream_mattergen.md) preserves the earlier documentation, including upstream models, datasets and evaluation tools. The [original model card](MODEL_CARD.md) covers MatterGen.

## License and trademarks

The original MatterGen software is copyright Microsoft Corporation and distributed under the [MIT License](LICENSE). Retain the copyright and permission notices when redistributing copies or substantial portions. See [NOTICE](NOTICE) for third-party notices and the [data release](data-release/README.md) for dataset-specific terms.

ChemForceGen is independently developed. Microsoft does not sponsor or endorse it. References to Microsoft and MatterGen identify the source project. See [Microsoft’s trademark guidelines](https://www.microsoft.com/en-us/legal/intellectualproperty/trademarks). Other trademarks belong to their respective owners.
