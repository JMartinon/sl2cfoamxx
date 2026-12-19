<!-- SPDX-FileCopyrightText: 2026 Jeremy Martinon -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

<p align="center">
  <img src="docs/misc/sl2cfoam++Logo.png" alt="sl2cfoam++ logo" width="550">
</p>

# sl2cfoam++

[![Regression](https://img.shields.io/github/actions/workflow/status/JMartinon/sl2cfoamxx/regression.yml?branch=main&event=push&label=Regression)](https://github.com/JMartinon/sl2cfoamxx/actions/workflows/regression.yml)
[![GPU regression](https://img.shields.io/github/checks-status/JMartinon/sl2cfoamxx/main?label=GPU%20regression)](https://github.com/JMartinon/sl2cfoamxx/actions/workflows/gpu-regression.yml)
[![Documentation](https://img.shields.io/badge/docs-theory_and_algorithms-blue)](https://jmartinon.github.io/sl2cfoamxx/)
[![License: GPL v3 or later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](LICENSE)

**sl2cfoam++ computes Lorentzian EPRL spin-foam vertex amplitudes for a
4-simplex, on CPUs and NVIDIA GPUs.**
Developed as a C++ successor to [sl2cfoam-next](https://github.com/qg-cpt-marseille/sl2cfoam-next), it achieves **speedups of several orders of magnitude**.
The library evaluates the Engle–Pereira–Rovelli–Livine model in an SU(2) intertwiner basis or with Livine–Speziale coherent boundary states.
Compute individual amplitudes or full vertex tensors from C++, Python, Julia, or Mathematica.

[Installation](#installation) · [API guides](#choose-your-api) ·
[Reproduce the paper](.paper/README.md) · [Configuration](docs/configuration.md) · [Scientific conventions](docs/scientific-conventions.md)

## Features

- Fixed-intertwiner amplitudes on CPU; coherent amplitudes and full tensors
  on CPU or GPU, with OpenMP host parallelism.
- Native multi-GPU contractions, plus independent batches using one process
  per GPU.
- One C++ numerical implementation shared by all four language APIs.
- Rank-five tensors with symmetry-aware storage, memory mapping, and portable
  files shared across languages.
- Native NumPy/einsum, Julia array, and Mathematica tensor operations.
- Coherent-state coefficients, caller-supplied complex boundary vectors,
  built-in Lorentzian and Euclidean boundary angles, closure checks, and
  CPU/GPU progress reporting.
- Closed booster seeds, energy-weighted real recurrences and a shared Gauss
  rule for each spectral sector.
- Seed-free Wigner sequences with no external Wigner library or symbol tables.
- Sliced contractions that reuse intermediate tensors and skip forbidden
  angular-momentum channels.

Public spins and intertwiners are **doubled integers**: `1` represents physical
spin `1/2`. See the [scientific conventions](docs/scientific-conventions.md)
for ordering, tensor indices, and numerical options.

## Performance

Archived workstation measurements against `sl2cfoam-next` from [Table 5](.paper/README.md).<sup>[1](#benchmark-workstation)</sup>

All boundary spins are homogeneous with physical spin $j$=10 and $\gamma$=1.2. For the single-amplitude benchmark, all five intertwiners are $i$=20.

| Computation | $\Delta\ell$ | `sl2cfoam-next` CPU | `sl2cfoam++` CPU | `sl2cfoam++` GPU | Speedup CPU / GPU |
|---|---:|---:|---:|---:|---:|
| **Single amplitude** | 27 | 12 h 20 min | **506 ms** | — | **~88,000× / —** |
| **Full vertex tensor** | 12 | 17 h 52 min | **109.7 s** | **64.4 s** | **~600× / ~1000×** |
| **Coherent amplitude** | 12 | 17 h 52 min | **445 ms** | **323 ms** | **~140,000× / ~200,000×** |

<a name="benchmark-workstation"></a>
<sub>**1. Benchmark workstation:** AMD Ryzen 9 9950X3D2 Dual Edition · 64 GB DDR5 RAM · NVIDIA V100 32 GB GPU</sub>

These are workload-specific measurements. The coherent comparison includes
full-tensor construction and projection in the reference time. The direct
algorithm contracts the boundary vectors early. See the [contraction guide](https://jmartinon.github.io/sl2cfoamxx/contractions/)
for the change in arithmetic complexity.

## Reproduce the figures and tables

With [the paper dependencies](.paper/README.md) installed, run
`python3 .paper/reproduce.py` from the repository root. The analysis builds
`build/paper/paper.pdf` from archived measurements and the paper's TikZ
diagrams. It runs without a GPU or a compiled library.

## Requirements

| Component | Requirement |
| --- | --- |
| Platform | Linux or macOS |
| Build tools | CMake 3.22+; GNU C++ with C++20 and OpenMP support (GCC 13+ tested) |
| CPU linear algebra | Accelerate on macOS; LP64 CBLAS such as OpenBLAS, BLIS/AOCL, or MKL on Linux |
| GPU backend (optional) | All required when enabled: compatible CUDA toolkit, cuBLAS, and cuTENSOR |
| Python API (optional) | Python 3.10+ and development headers; NumPy for array operations |
| Julia API (optional) | Julia 1.10+ |
| Mathematica API (optional) | Licensed Wolfram installation with LibraryLink SDK |

Python builds download pinned nanobind into `third-party/` automatically.
Julia and Mathematica wrappers need no additional binding framework.

## Installation

From the repository root, choose an install prefix:
##### CPU
```sh
cmake -S . -B build -DCMAKE_INSTALL_PREFIX=/path/to/sl2cfoamxx-install
cmake --build build --parallel
cmake --install build
```

This builds the CPU library in **Release** mode by default. On macOS, install
GNU C++ with `brew install gcc`; CMake finds it automatically. On Linux, the
default C++ compiler must be GNU, or select one with `-DCMAKE_CXX_COMPILER=...`.
CPU tuning for the build machine is enabled by default. Use
`-DENABLE_NATIVE_ARCH=OFF` when building binaries for other CPU models.
**Tests and optional language wrappers are OFF by
default.** To enable a wrapper, add its switch from the table below.

##### GPU
```sh
cmake -S . -B build-cuda \
  -DENABLE_CUDA=ON \
  -DCUDA_ARCHITECTURES=XX \
  -DCUTENSOR_ROOT=/path/to/cutensor \
  -DCMAKE_INSTALL_PREFIX=/path/to/sl2cfoamxx-install
cmake --build build-cuda --parallel
cmake --install build-cuda
```
With `CUDA_ARCHITECTURES=XX` being the GPU architecture (*e.g.*  80 for A100, 70 for V100), further details in [build guide](docs/building.md#nvidia-gpus).

The [build guide](docs/building.md) covers GPU/BLAS setup, all CMake option
defaults, troubleshooting, and opt-in integration tests.

## Choose your API

Each guide explains installation, a first calculation, tensors, and persistence.
The examples are runnable starting points for your own programs.

| API | Build switch | Guide | Example |
| --- | --- | --- | --- |
| C++ | Always built | [C++ API](docs/cpp-api.md) | [Basic calculation](examples/simple_example.cpp) · [Coherent boundary](examples/coherent_boundary_example.cpp) |
| Python | `SL2CFOAMXX_BUILD_PYTHON=ON` | [Python API](docs/python.md) | [All basics and optional einsum](examples/python_example.py) |
| Julia | `SL2CFOAMXX_BUILD_JULIA=ON` | [Julia API](docs/julia.md) | [All basics and array contractions](examples/julia_example.jl) |
| Mathematica | `SL2CFOAMXX_BUILD_MATHEMATICA=ON` | [Mathematica API](docs/mathematica.md) | [Complete notebook](examples/mathematica_example.nb) |

The technical library name is `sl2cfoamxx` in C++ includes, Python imports,
and CMake targets. Julia and Mathematica packages use `SL2CfoamXX`, following
a capitalized naming convention; they wrap the same library. Julia recommends
[CamelCase module names](https://docs.julialang.org/en/v1/manual/style-guide/#Use-naming-conventions-consistent-with-Julia-Base/).

## Further reading

- [Theory and algorithms](https://jmartinon.github.io/sl2cfoamxx/): booster recurrences, coherent
  states, tensor-network contractions, and the internal execution model.

- Runnable examples: [C++](examples/simple_example.cpp),
  [coherent C++](examples/coherent_boundary_example.cpp),
  [Python](examples/python_example.py), [Julia](examples/julia_example.jl),
  and [Mathematica](examples/mathematica_example.nb).
- [Configuration and defaults](docs/configuration.md): backends, threads,
  memory budgets, tensor storage, pruning, and progress.
- [Scientific conventions](docs/scientific-conventions.md): doubled labels,
  angle ordering, and tensor indexing across languages.
- [Regression testing](docs/testing.md): automated checks and how to run them.

## Citation

Use [CITATION.cff](CITATION.cff) for the software citation.

This work has been supported by the National Science Foundation under Grant No.2409018.


## License

**sl2cfoam++** is free software distributed under the terms of the **GNU General Public License v3.0 or later (GPL-3.0-or-later)**.

You may use, modify, and redistribute this software under the terms of the GPL. See [`LICENSE`](LICENSE) for the full license text.

The [tridiagonal eigensolver](src/boosters/B4Tridiagonal.hpp) used for
quadrature is adapted from LAPACK's `DSTERF`. Its [BSD 3-Clause notice](third-party/lapack_eigen/LICENSE.txt)
is included in the source tree and installed with the library.
