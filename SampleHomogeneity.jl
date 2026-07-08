module SampleHomogeneity

# Imports
using IterTools: product
using Statistics: mean
import LinearAlgebra: SingularException, dot, norm, rank
using Integrals: IntegralProblem, solve
using .Iterators: filter, repeated
import Integrals
import IntegralsCubature
import ThreadPools
using Distributions: Distribution, pdf
import SpecialFunctions
using Printf: @printf, @sprintf

# Delaunay Packages
import DelaunayTriangulation # Delaunay, only for 2D (?)
import MiniQhull # Delaunay for nD; just returns connectivity
import AlphaShapes # Circumsphere computation in ND 
#import Delaunay # Delaunay, Python wrapper 
import TetGen # Delaunay, only for 3D
import GeometryBasics # needed by TetGen

# Exports 
export dispersion, wce

"Worst-Case Error"
abstract type WCE end
struct Aperiodic_L2Discr         <: WCE end
struct Aperiodic_Kacwin          <: WCE end
struct Periodic_Hinrichs         <: WCE end



"Periodic Dispersion of Point Set in [0,1]^dimension"
function dispersion(X::Matrix{Float64}; return_csphere::Bool=false) 
    # Reference: Daniel Frisch, Transformable Deterministic Sampling (KIT, 2025)
    # https://publikationen.bibliothek.kit.edu/1000179985
    # Sections: 5.1.2 (Dispersion), 8.1 (Dispersion, Uniform Periodic)
    # Periodic Dispersion Measure for uniform densities 
    # on domain [0,1]^dim, periodically continued / Torus connectivity 
    # Examples:
    #  X = [.4 .5]  # 1D
    #  X = [.4 .5; .3 .4]  # 2D
    #  dispersion(X)
    #
    @assert all(isfinite.(X))
    @assert all(0 .≤ X .≤ 1) 
    X = remove_duplicates(X)
    s = size(X,1) # dimension
    if isempty(X)
        ccircles = [(NaN,fill(NaN,s))]
    else
        # Periodic Repetition of samples 
        perms = collect(product(repeat([[-1,0,1]], outer=([1,s]))...)) # permutations with repetition  
        perms = [[perm...] for perm in perms[:]] # tuples to vectors 
        Xp = hcat( [X .+ perm for perm in perms]... ) # collect repetitions / tiling, yielding larger sample set
        # Triangulation 
        cspheres = circumspheres(Xp) # iterator with elements: (r, [x,y,z])
        # Restrict to those on [0,1]^dim
        ccircles = filter(x -> all(0-1e-6 .<= last(x) .<= 1+1e-6), cspheres)
        if isempty(ccircles) # || first(mx)>10
            ccircles = [(NaN,fill(NaN,s))]
        end
    end
    # Return csphere with largest radius 
    mx = argmax(first, ccircles)
    if return_csphere
        return (first(mx), mx)
    else  
        return first(mx)
    end
end

function dispersion(X::Matrix{Float64}, dens::Distribution; kwargs...) 
    dispersion(X, x->pdf(dens,x); kwargs...)
end

"Dispersion of Non-Uniform Point Set in ℝ^dimension.
Uses multiple threads (if available) for numerical integration."
function dispersion(X::Matrix{Float64}, densfun::Function; return_csphere::Bool=false, kwargs...) 
    # Reference: Daniel Frisch, Transformable Deterministic Sampling (KIT, 2025)
    # https://publikationen.bibliothek.kit.edu/1000179985
    # Sections: 6.3 (Dispersion for Non-Uniform Densities), 8.2 (Dispersion, Non-Uniform)
    # Dispersion Measure for non-uniform densities 
    # on domain ℝ^dim 
    # TODO not all spheres outside the convex hull are considered
    # 
    # Examples:
    #  X = [.4 .5]  # 1D
    #  X = rand(2,5)  # 2D
    #  densfun(x) = exp(-1/2*dot(x,x))
    #  dispersion(X,densfun)
    #
    @assert all(isfinite.(X))
    X = remove_duplicates(X)
    s = size(X,1) # dimension
    if is_collinear(X)
        heaviest_csphere = (NaN, (NaN, fill(NaN,s)))
    else
        # Triangulation 
        cspheres = circumspheres(X) # iterator with elements: (r, [x,y,z])
        # Probability mass in ccsphere 
        mapfun = ThreadPools.qmap # multi-threading; start Julia with multiple threads
        # mapfun = map # no multi-threading
        weights = mapfun(csphere -> sphereweight(csphere,densfun;kwargs...), cspheres) # TODO deal with empty array
        weighted_cspheres = zip(weights, cspheres) # iterator with elements: (weight, (r, [x,y,z]))
        # Return prob mass of heaviest csphere
        weighted_cspheres = collect(weighted_cspheres) # Iterator to Array
        sort!(weighted_cspheres; by=first, rev=true)
        heaviest_csphere = first(weighted_cspheres)
    end
    if return_csphere
        return heaviest_csphere
    else
        return first(heaviest_csphere)
    end
end

"Probabiltiy mass in sphere, sqrt to transform to 'distance'"
function sphereweight(csphere, densfun; simplified::Bool=false) :: Float64
    (cradius,ccenter) = csphere
    s = length(ccenter)
    if simplified
        avg_density = densfun(ccenter)
    else
        # reltol, abstol = 1e-3, 1e-3
        reltol, abstol = 1e-6, 1e-6
        if s==1
            # Integrate density on scalar segment 
            u1 = first(ccenter) - cradius
            u2 = first(ccenter) + cradius
            intfun = (x,p) -> densfun(x)
            intfun(u1,0) # test run 
            problem = IntegralProblem(intfun, u1, u2, 0)
            method = Integrals.QuadGKJL()
            sol = solve(problem, method; reltol, abstol) 
            pmass = sol.u
            #display(csphere)
            #@printf("u1=%f, u2=%f, lb=%f, ub=%f, sol=%f \n", u1, u2, problem.lb, problem.ub, sol.u)
        elseif s==2
            # Integrate density inside circles 
            # polar: [r, φ]
            # cart : [x, y]
            pol2cart = (x) -> [ x[1]*cos(x[2]), x[1]*sin(x[2]) ] # coordinate transform 
            densfunP = (x) -> densfun(pol2cart(x) + ccenter) # density at csphere 
            dA = (x) -> x[1] # surface area element 
            intfun = (u,p) -> densfunP(u) * dA(u) # integrand 
            u1 = [ 0.    , 0.] # bounds
            u2 = [cradius, 2π] 
            intfun(u1, 0) # test run 
            problem = IntegralProblem(intfun, u1, u2; nout=2)
            # integral options 
            method = Integrals.HCubatureJL()
            # method = IntegralsCubature.CubatureJLh()
            # integrate
            sol = solve(problem, method; reltol, abstol)
            pmass = sol.u 
        elseif s==3
            # Integrate density inside spheres
            # polar: [r, ϑ, φ]
            spher2cart = (x) -> 
            begin 
                (r,ϑ,φ) = (x[1],x[2],x[3])
                [ r*sin(ϑ)*cos(φ), r*sin(ϑ)*sin(φ), r*cos(ϑ) ] 
            end # coordinate transform 
            densfunP = (x) -> densfun(spher2cart(x) + ccenter) # density at csphere 
            dV = (x) -> x[1]^2*sin(x[2]) # volume element 
            intfun = (u,p) -> densfunP(u) * dV(u) # integrand 
            u1 = [ 0.    , 0., 0.]
            u2 = [cradius, π , 2π]
            intfun(u1,0) # test run
            problem = IntegralProblem(intfun, u1, u2; nout=3)
            method = Integrals.HCubatureJL()
            # method = IntegralsCubature.CubatureJLh()
            sol = solve(problem, method; reltol, abstol)
            pmass = sol.u 
        else
            error("Metrics.sphereweight : Dimension not implemented")
        end
        @assert pmass ≥ -abstol @sprintf "pmass = %g, cradius = %g, ccenter = %s" pmass cradius string(ccenter)
        pmass = max(0,pmass)
        volume =  π^(s/2) / SpecialFunctions.gamma(s/2+1,0) * cradius^s
        avg_density = pmass / volume    
        # @printf("integral=%f vs fun=%f,  fac=%f \n", avg_density, densfun(ccenter), avg_density/densfun(ccenter))
    end
    avg_density ^ (1/s) * cradius
end

"dispersion to probability mass, for SFPM"
function dispr2pmass(dispr,s)
    π^(s/2) / SpecialFunctions.gamma(s/2+1,0) * dispr^s
end


"Find Circumspheres of point set X : [dimension x #Points] "
function circumspheres(X::Matrix{Float64})
    @assert all(isfinite.(X))
    # X = stack(unique(eachcol(X))) # Remove duplicate points 
    s = size(X,1)
    # Delaunay Triangulation... 
    if false # s==2
        # ...using DelaunayTriangulation
        tri = DelaunayTriangulation.triangulate(X)
        Conn = reduce(hcat,collect.(tri.triangles))
    elseif s==3
        # ...using TetGen: faster & no "gaps" 
        # https://juliageometry.github.io/TetGen.jl/stable/
        tetgendata = TetGen.RawTetGenIO{Float64}(pointlist = X)
        tetgendata = TetGen.tetrahedralize(tetgendata, "Q")
        Conn = tetgendata.tetrahedronlist
    else # s ∈ {1,4,5,6...}
        # ...using MiniQhull
        #display(X)
        Conn = MiniQhull.delaunay(X) # Faces / Connectivity 
    end
    # Circumradii and Circumcenters 
    cradii = Vector{Float64}()
    ccenters = Vector{Vector{Float64}}()
    for iT = axes(Conn,2)
        #@printf("iT = %u\n",iT)
        ind = Conn[:,iT]
        simplex = X[:,ind]
        try
            ccenter,cradius = AlphaShapes.SimplexCircumSphere( simplex )
            push!(cradii, cradius)
            push!(ccenters, ccenter)
        catch e
            if in(typeof(e),[DomainError,SingularException])
                # TODO investigate why these error occur: 
                #  - DomainError(-2.261208636001226e12, "sqrt will only return a complex result if called with a complex argument. Try sqrt(Complex(x)).")
                #  - SingularException(4)
            else
                throw(e)
            end
        end
    end
    cspheres = zip(cradii, ccenters)
    extent = maximum(vec(X)) - minimum(vec(X))
    cspheres = filter(cs -> first(cs)<extent*10, cspheres)
    return cspheres
end

function remove_duplicates(X::Matrix{Float64})
    if isempty(X)
        return X
    else
        Xv = [eachcol(X)...]
        Xv = unique(Xv)
        reduce(hcat, Xv)
    end
end

function is_collinear(X::Matrix{Float64})
    (atol,rtol) = (1e-2, 1e-4)
    rank(X; rtol) < size(X, 1)
end


"TODO ad hoc brute force implementation"
function discrepancy(X::VecOrMat{Float64}) :: Float64
    "2D Discrepancy"
    function local_discrepancy(; a::Vector{Float64}=[0.,0.], b::Vector{Float64}, X::VecOrMat{Float64})
        if any(b.-a .< 0)
            return 0
        end
        L = size(X,2)
        num_inside   = count(all(a .< X .< b, dims=1))
        num_boundary = count(all(a .≤ X .≤ b, dims=1))
        # TODO periodic case
        area = prod(abs.(b .- a))
        d1 = abs( num_inside/L - area )
        d2 = abs( num_boundary/L - area )
        #display(max(d1, d2))
        return max(d1, d2)
    end
    
    X2 = hcat(X, [1,1], [0,0])
    Discr = 0
    A = []
    B = []
    L = size(X,2)
    for i = 1:L+1 
        for j = 1:L+1 
            for k = 1:L+1 
                for l = 1:L+1
                    a = vcat( X2[1,i], X2[2,j] )
                    b = vcat( X2[1,k], X2[2,l] )
                    # TODO only need to check if i and j coordinate are both on boundary 
                    d = local_discrepancy(; a, b, X)
                    if d > Discr
                        Discr = d 
                        A = a
                        B = b
                    end
                end
            end
        end
    end
    return Discr
end

"Worst Case Error
- X : [D x L] samples"
function wce(X::VecOrMat{Float64}, method::Aperiodic_Kacwin) :: Float64
    s = size(X,1)
    L = size(X,2)
    K1(x,y) = min(x,y) - x*y
    r1 = (1/12)^s
    r2 = 1/L * sum(prod(dims=1,(X-X.^2)/2) )
    r3 = 0
    for i=1:L
        y = X[:,i]
        r3 += sum(prod(dims=1, K1.(X,y)))
    end
    r3 /= L^2
    r = r1 - 2*r2 + r3
    #r = r / r1 # normalization
    return sqrt(r)
end

"Worst Case Error
- X : [D x L] samples"
function wce(X::VecOrMat{Float64}, method::Periodic_Hinrichs) :: Float64
    s = size(X,1)
    γ = 1
    kfun(t) = (t^2 - t + 1//6) / 2
    K1(x,y,γ) = 1 + γ*kfun(abs(x-y))
    K(X,Y,γ) = prod( K1.(X, Y, γ), dims=1 )
    L = size(X,2)
    r = 0
    for i = 1:L
        temp = K(X[:,i], X, γ)
        r = r + sum(temp)
    end
    r = r / L^2
    r = r - 1
    return sqrt(r)
end

function remove_corners(X::Matrix{Float64}) :: Matrix{Float64}
    ind = vec( any(mod.(X,1) .> 0, dims=1) )
    X[:,ind]
end

function smoothen(x,y; len=10, fac=1.1)
    # Sort
    ind = sortperm(x)
    x = x[ind]
    y = y[ind]
    # Smoothen
    X = eltype(x)[]
    Y = eltype(y)[]
    xU = unique(x)
    for k in eachindex(xU)
        xval = xU[k]
        ind = (xval/fac .≤ x .≤ xval*fac) .|| (xval-len .≤ x .≤ xval+len)
        yvals = y[ind]
        yvals = yvals[isfinite.(yvals)] # remove NaNs
        yval = mean(yvals)
        push!(X,xval)
        push!(Y,yval)
    end
    return (X,Y)
end

end #module
