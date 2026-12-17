# lsie-two-level

Code and data for the paper

> Tsarov, R., & Severyn, M. Cost-model-based choice of a two-level parallel scheme for solution databases of layers with holes. *Electronics and Information Technologies* (submitted, 2026).

Repository: https://github.com/Tsarov-Roman/COST-MODEL-BASED-CHOICE-OF-A-TWO-LEVEL-PARALLEL-SCHEME-

The repository contains the package **lsie** (version 0.8.0), a solver of singular integral equations for an elastic layer weakened by a through hole, the scripts used to time the solver phases, the raw timing data and the scripts that build the cost and scheduling models and Figs. 1–3 of the paper.

## Contents

| Path | What is there |
|---|---|
| `lsie/` | the solver package; `elastic.py` holds the modal blocks, `plane.py` the plane problem, `parallel.py` the node rule and block distribution, `store.py` the HDF5 store of solutions |
| `tests/test_core.py` | 44 checks against problems with known solutions |
| `benchmarks/` | timing scripts that produced the files in `data/` |
| `data/` | raw measurements (JSON) and run logs |
| `analysis/model3.py` | fit of the phase laws, bootstrap interval of the crossover size, LPT and two-level scheduling model (Tables 2–3) |
| `analysis/make_figures.py` | Figs. 1–3 |
| `figures/` | the figures as PNG (600 dpi) and SVG |
| `examples/` | short examples of using the package |

Comments and docstrings inside the package are in Ukrainian.

## Requirements

Python 3.11 or newer, NumPy, SciPy and Matplotlib; h5py is needed only for `lsie/store.py`.

    pip install -r requirements.txt

## Reproducing the results

Run the tests first:

    python tests/test_core.py

The analysis works on the stored measurements and does not repeat the timing:

    cd data
    python ../analysis/model3.py        # writes model3.json
    python ../analysis/make_figures.py  # writes ../figures/fig1–fig3

To repeat the measurements, run the scripts from an empty working directory. The first argument is the path to the repository root, so that `lsie` can be imported:

| Script | Measurement in the paper | Output |
|---|---|---|
| `phase_rep.py ROOT 5` | assembly and factorization times of the 24 blocks, five repetitions | `phases_rep.json` |
| `small_plane.py ROOT` | 50 repetitions for blocks 1–4 and the plane problem with LU and QR | `small_plane.json` |
| `par_rep.py ROOT` | whole blocks on two cores, LPT distribution (needs `phases_rep.json`) | `par_rep.json` |
| `inner_bench.py ROOT` | rows of the main operator of blocks 16 and 24 on two processes | `inner.json` |
| `inner_break.py ROOT` | breakdown of the sequential time of blocks 16 and 24 | `inner_break.json` |

`phase_bench.py`, `plane_bench.py` and `par_bench.py` are the earlier single-run versions; their outputs `phases.json`, `plane.json` and `par.json` are kept for completeness.

Timings depend on the machine. The values in the paper were obtained on a virtual machine with two cores of an Intel Xeon 2.1 GHz processor and 8 GB of memory, Python 3.13.17, NumPy 2.5.3, SciPy 1.18.1 and OpenBLAS 0.3.34 restricted to one thread (`OPENBLAS_NUM_THREADS=1`), see `data/environment.txt`. On another machine the absolute times will differ; the assembly share and the shape of the speedup curves are what should be compared.

## Problem settings used in the paper

Sliding-clamp face conditions, circular hole of radius 1, half-thickness 1, Poisson's ratio 1/3, 24 terms of the expansion. The number of contour nodes of term k is given by `lsie.parallel.nodes_for_mode`, with at least 32 nodes; this yields 32 to 886 nodes per block.

## License

MIT, see `LICENSE`.

## How to cite

See `CITATION.cff`. Until the paper is published, please cite this repository.

## Contact

Roman Tsarov, State University of Intelligent Technologies and Telecommunications, Odesa, Ukraine, r.y_tsarov@suitt.edu.ua
