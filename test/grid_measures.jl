using Test
using Printf: @printf
using Distributions: Normal, pdf, quantile

include("../SampleHomogeneity.jl")
using .SampleHomogeneity

function regular_grid_2d(n::Int)
    @assert n >= 2 "Grid size n must be at least 2"
    coords = collect(range(0.0, 1.0; length=n))
    pts = [
        [x, y]
        for x in coords, y in coords
    ]
    return hcat(pts...)
end

function to_standard_normal(X::Matrix{Float64})
    stdnorm = Normal()
    eps_u = 1e-6
    Xu = clamp.(X, eps_u, 1 - eps_u)
    return quantile.(Ref(stdnorm), Xu)
end

X = regular_grid_2d(5)
Xn = to_standard_normal(X)

disp = SampleHomogeneity.dispersion(X)
stdnorm = Normal()
dens_std_normal_2d(x) = pdf(stdnorm, x[1]) * pdf(stdnorm, x[2])
disp_nonuniform = SampleHomogeneity.dispersion(Xn, dens_std_normal_2d)
wce_kacwin = SampleHomogeneity.wce(X, SampleHomogeneity.Aperiodic_Kacwin())
wce_hinrichs = SampleHomogeneity.wce(X, SampleHomogeneity.Periodic_Hinrichs())
discr = SampleHomogeneity.discrepancy(X)

@printf("2D regular grid: %d x %d points (L=%d)\n", 5, 5, size(X, 2))
@printf("dispersion               = %.6g\n", disp)
@printf("dispersion (non-uniform) = %.6g\n", disp_nonuniform)
@printf("wce (Aperiodic_Kacwin)  = %.6g\n", wce_kacwin)
@printf("wce (Periodic_Hinrichs) = %.6g\n", wce_hinrichs)
@printf("discrepancy              = %.6g\n", discr)

@test isfinite(disp) && disp >= 0
@test isfinite(disp_nonuniform) && disp_nonuniform >= 0
@test isfinite(wce_kacwin) && wce_kacwin >= 0
@test isfinite(wce_hinrichs) && wce_hinrichs >= 0
@test isfinite(discr) && discr >= 0

println("All grid measure checks passed.")
