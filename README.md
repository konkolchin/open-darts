## This fork

The CUDA device code also builds as HIP for AMD GPUs on ROCm. The NVIDIA CUDA GPU build is the same script without `WITH_ROCALUTION`.

```bash
export ROCM_PATH=/opt/rocm
export CMAKE_PREFIX_PATH=/opt/rocm${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}
./helper_scripts/build_install_darts_gpu.sh --rocm
```

`CMAKE_PREFIX_PATH=/opt/rocm` is required on a clean ROCm install that does not put `/opt/rocm/bin` on `PATH`. The NVIDIA CUDA GPU build is the same script without `--rocm`.

`models/2ph_do/compare_rocalution_rates.py` runs the dead-oil model for 300 days on the CPU engine and on the AMD GPU. It passes when every well rate stays within 1% of the CPU series.

This fork of [openDARTS](https://gitlab.com/open-darts/open-darts) runs on NVIDIA GPUs and on AMD GPUs. The CUDA device code is ported to [HIP](https://rocm.docs.amd.com/projects/HIP/en/latest/). On AMD hardware the GPU engine is built with ROCm, rocALUTION, and [AMGCL](https://github.com/konkolchin/amgcl). AMGCL is the git submodule [`thirdparty/amgcl`](thirdparty/amgcl), from [github.com/konkolchin/amgcl](https://github.com/konkolchin/amgcl).

[openDARTS](https://darts.citg.tudelft.nl/) is a scalable parallel modeling framework and aims to accelerate the simulation performance while capturing multi-physics processes in geo-engineering fields such as hydrocarbon, geothermal, CO2 sequestration and hydrogen storage.

## AMD and NVIDIA

An NVIDIA GPU build is `OPENDARTS_CONFIG=GPU`. An AMD GPU build uses the same configuration with `WITH_ROCALUTION=ON`, which selects the HIP engine and links rocALUTION from the ROCm installation (`ROCM_PATH`, default `/opt/rocm`).

The AMD build uses these ROCm libraries:

- HIP runtime (`amdhip64`)
- [hipBLAS](https://rocm.docs.amd.com/projects/hipBLAS/en/latest/)
- [hipSPARSE](https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/)
- [rocBLAS](https://rocm.docs.amd.com/projects/rocBLAS/en/latest/)
- [rocSOLVER](https://rocm.docs.amd.com/projects/rocSOLVER/en/latest/)
- [rocALUTION](https://rocm.docs.amd.com/projects/rocALUTION/en/latest/)
- [rocThrust](https://rocm.docs.amd.com/projects/rocThrust/en/latest/)

rocALUTION is the iterative CPR solver. rocSOLVER is the sparse direct solver selected by `CuDSSSolverSpec`. hipBLAS and hipSPARSE are the HIP counterparts of cuBLAS and cuSPARSE. The AMGCL preconditioner uses the HIP backend, with hipSPARSE for sparse matrix-vector products and rocThrust for the device vectors.

## Models added for testing

Two compositional models were added for testing:

- [`models/3ph_comp_w`](models/3ph_comp_w): isothermal flow, three phases, four components (CO2, C1, H2S, and water).
- [`models/3ph_comp8`](models/3ph_comp8): the same setup with eight components (CO2, C1-C5, H2S, and water). The operator interpolator is eight-dimensional. `OPENDARTS_MAX_DIMS` defaults to 8, which this model needs.

A GPU run calls `init(platform="gpu")`.

Upstream is [open-darts/open-darts](https://gitlab.com/open-darts/open-darts), Apache-2.0.

For questions, write to konkolchin@luxoft.com.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.8046982.svg)](https://doi.org/10.5281/zenodo.8046982) [![Latest Release](https://gitlab.com/open-darts/open-darts/-/badges/release.svg)](https://gitlab.com/open-darts/open-darts/-/releases) [![pipeline status](https://gitlab.com/open-darts/open-darts/badges/development/pipeline.svg)](https://gitlab.com/open-darts/open-darts/-/commits/development) [![pypi](https://img.shields.io/pypi/v/open-darts.svg?colorB=blue)](https://pypi.python.org/project/open-darts/)
[![RSD](https://img.shields.io/badge/rsd-openDARTS-00a3e3.svg)](https://research-software-directory.org/software/opendarts)

# openDARTS
## Installation

openDARTS with direct linear solvers can be installed from PyPI:

```bash
pip install open-darts
```

That package is the published build. The AMD engine in this fork is built from source. Clone the repository with its submodules, including AMGCL:

```bash
git clone --recurse-submodules https://github.com/konkolchin/open-darts.git
```

For an existing checkout:

```bash
git submodule update --init thirdparty/amgcl
```

An AMD GPU configure line is:

```bash
cmake -S . -B build -D OPENDARTS_CONFIG=GPU -D WITH_ROCALUTION=ON -D CMAKE_PREFIX_PATH=/opt/rocm
```

Models that rely on PHREEQC/Reaktoro chemistry backends need the optional third-party stack. Activate the Conda environment you use for development, install Reaktoro via `conda install -c conda-forge reaktoro` (see the [official guide](https://reaktoro.org/installation/installation-using-conda.html)), and invoke `./helper_scripts/build_darts_cmake.sh -p` (or the `.bat` variant on Windows) to build the accompanying iPHREEQC libraries.

The recent version of openDARTS is available for Python 3.10 to 3.13 for x86_64 architecture both for Linux and Windows.

To build openDARTS please check the [instructions in our wiki](https://gitlab.com/open-darts/open-darts/-/wikis/Build-instructions).

## Tutorials

Check the [tutorial section in the documentation](https://open-darts.gitlab.io/open-darts/getting_started/tutorial.html) and Jupyter Notebooks with basic [Geothermal](https://gitlab.com/open-darts/darts-models/-/tree/main/teaching/EAGE?ref_type=heads) and [GCS](https://gitlab.com/open-darts/darts-models/-/tree/main/teaching/CCS_workshop?ref_type=heads) models.

Also to get started take a look at the different examples in [models](models), including the two compositional models above.

More advanced examples of complex simulations with openDARTS can be found in [open-darts-models](https://gitlab.com/open-darts/open-darts-models).

## Documentation

For more information about how to get started visit the [documentation](https://open-darts.gitlab.io/open-darts/).

## License

Please refer to [LICENSE.md](LICENSE.md) for information about the licensing of openDARTS.

## Information

The [wiki](https://gitlab.com/open-darts/open-darts/-/wikis/home) contains information for developing cycle, in particular [Build instructions](https://gitlab.com/open-darts/open-darts/-/wikis/Build-instructions).

## How to cite

If you use open-DARTS in your research, we ask you to cite the following publication

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.8046982.svg)](https://doi.org/10.5281/zenodo.8046982)

## Contribution

Check [how to contribute](https://gitlab.com/open-darts/open-darts/-/wikis/Contributing)
