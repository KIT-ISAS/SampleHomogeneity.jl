# SampleHomogeneity.jl

## Environment Setup

From this folder, activate and instantiate the project environment:

```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()
Pkg.precompile()
```

## Quick Verification

Run a short check to ensure the module and dependencies load:

```julia
using Pkg
Pkg.activate(".")
include("SampleHomogeneity.jl")
using .SampleHomogeneity
println("SampleHomogeneity loaded successfully")
```

## Run Tests

Run all tests through the test entrypoint file:

```julia
using Pkg
Pkg.activate(".")
include("test/runtests.jl")
```

You can also run the grid measure script directly:

```bash
julia --project=. test/grid_measures.jl
```

If this repository is later converted into a full Julia package (with name and uuid in Project.toml), you can switch to Pkg.test().

## Dissertation Reference

The methods implemented here are described in the dissertation:

- Daniel Frisch, Transformable Deterministic Sampling, KIT, 2025.
- URL: https://publikationen.bibliothek.kit.edu/1000179985

Relevant sections for dispersion:

- Dispersion (uniform): Section 5.1.2 (Dispersion)
- Dispersion (non-uniform): Section 6.3 (Dispersion for Non-Uniform Densities)
- Evaluation examples: Section 8.1 (Dispersion, Uniform Periodic) and Section 8.2 (Dispersion, Non-Uniform)

## Notes

- `Project.toml` defines the direct dependencies.
- `Manifest.toml` pins exact package versions for reproducibility.
