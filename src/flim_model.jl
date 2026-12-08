# The 6-D FLIM model: data (x, y, z, element, macrotime, microtime), the microtime always along
# dimension 6 (`T_DIM`); fit parameters carry the exponential components along dimension 7 (`K_DIM`).
# A parameter is global or per voxel only through its shape (size 1 or the data size in dims 1-5),
# which broadcasting resolves, so the same model serves single-voxel, ROI and global fits.
#
#   μ(t) = offset + Σ_k a_k (IRF ⊛ D_k)(t) [+ scatter ⋅ IRF(t)]
#
# D_k is the normalized (Σ_t D_k = 1 over one laser period) exponential decay with lifetime τ_k
# starting at t0, including the tail of the previous pulse (wrap-around). The IRF is given in the
# time coordinates of the data (its peak marks the laser pulse); the cyclic convolution runs over
# one period (`L` bins, ≥ the `T` measured bins), and the model is cropped to the measured bins.
# With this normalization `a_k` is the number of photons of component k per period (in the voxel),
# `offset` the background per bin. All times are in bins.

export T_DIM, K_DIM, FLIMSetup, flim_setup, flim_forward, flim_decay
export FLIMParam, flim_params, flim_start, flim_fit_model, flim_maps, flim_evaluate
export pack_voxels, unpack_voxels

const T_DIM = 6   # microtime
const K_DIM = 7   # exponential components (parameters only)

# an array like `ref` (same array type, e.g. CuArray) holding the values of `x`
_like(ref, x::AbstractArray) = ref isa Array ? Array(x) : copyto!(similar(ref, eltype(x), size(x)), x)
_like(ref, x::Number) = x

_to6(x::AbstractArray) = ndims(x) == 6 ? x : ndims(x) == 1 ? reshape(x, 1, 1, 1, 1, 1, length(x)) :
    ndims(x) < 6 ? reshape(x, size(x)..., ntuple(_ -> 1, 6 - ndims(x))...) :
    throw(ArgumentError("expected at most 6 dimensions, got $(ndims(x))"))

"""
    FLIMSetup

Everything of a FLIM model that is not fitted: the bin times, the IRF (normalized, and its
Fourier transform along the microtime), the number of measured bins `T`, the model length `L`
(one laser period, ≥ `T`), the period in bins and the width of the soft decay onset (bins).
Created by [`flim_setup`](@ref).
"""
struct FLIMSetup{A,F,I}
    times::A      # (1,1,1,1,1,L): 0, 1, …, L-1
    irf_ft::F     # rfft of the IRF over L bins along T_DIM (time first, see _conv_irf), or nothing
    irf_t::I      # the normalized IRF in the fitted bins (scatter term), or nothing
    L::Int
    T::Int        # number of measured bins
    period::Float32
    width::Float32
    range::UnitRange{Int}   # the fitted bins (the model's output), within 1:T
end

"""
    flim_setup(data; irf=nothing, period=nothing, onset_width=1, fit_range=nothing)

The fixed part of the model for FLIM data `data` (6-D, microtime along dimension 6, or any array
whose last dimension is the microtime, see [`T_DIM`](@ref)):
- `irf`: the instrument response, a vector over the microtime bins of the data, or an array with
  the microtime along dimension 6 (e.g. one IRF per detector element along dimension 4). It is
  normalized to unit sum (a copy). `nothing`: no convolution (the decay starts at `t0`).
- `period`: the laser period in bins (default: the number of measured bins). A period longer than
  the measured range is modelled over the whole period and cropped to the measured bins; a period
  somewhat shorter (≥ T/2) shows the onset of the next pulse within the measured bins.
- `onset_width`: no longer used (the decay is integrated over each bin, see [`flim_decay`](@ref)).
- `fit_range`: the bins (within `1:T`) the model returns and the fit compares with the data, e.g.
  to leave out bins disturbed by the electronics. The model itself always covers the whole period
  (times, `t0` and the IRF keep the bin numbers of the full measurement); pass the data cropped to
  the same bins (`data[:, :, :, :, :, fit_range]`). Default: all bins.
The arrays live where `data` lives (CPU or GPU). `T` is taken from `data`, or from the IRF if
`data` is already cropped to `fit_range` (then pass the IRF over all measured bins).
"""
function flim_setup(data; irf=nothing, period=nothing, onset_width=1, fit_range=nothing)
    T = isnothing(fit_range) ? size(data, T_DIM) : isnothing(irf) ? max(last(fit_range), size(data, T_DIM)) :
        size(_to6(irf), T_DIM)
    rng = isnothing(fit_range) ? (1:T) : UnitRange{Int}(fit_range)
    (first(rng) >= 1 && last(rng) <= T) || throw(ArgumentError("fit_range $rng outside 1:$T"))
    P = Float32(isnothing(period) ? T : period)
    # a period somewhat shorter than the measured range (the time window slightly longer than the
    # pulse spacing, e.g. 12.51 ns of bins at 80 MHz) is fine: the decay is periodic in the period
    # and the next pulse's onset appears in the window; only the IRF convolution wraps at L = T bins
    # instead of the period, and `a_k` counts the photons in the T bins (slightly more than one period)
    P >= T / 2 || @warn "period ($P bins) shorter than half the measured range ($T bins): the model covers at most two pulses"
    L = max(T, ceil(Int, P))
    times = _like(data, reshape(Float32.(0:L-1), 1, 1, 1, 1, 1, L))
    irf_ft = nothing; irf_t = nothing
    if !isnothing(irf)
        h = Float32.(_to6(Array(irf)))
        size(h, T_DIM) == T || throw(ArgumentError("the IRF has $(size(h, T_DIM)) time bins, the data $T"))
        h = max.(h, 0f0)
        s = sum(h; dims=T_DIM)
        all(>(0), s) || throw(ArgumentError("the IRF must have a positive sum"))
        h = h ./ s
        hL = zeros(Float32, size(h)[1:5]..., L)
        hL[:, :, :, :, :, 1:T] .= h
        # time first for the FFT (see _conv_irf)
        irf_ft = _like(data, rfft(permutedims(reshape(hL, size(hL)..., 1), _TFIRST), 1))
        irf_t = _like(data, h[:, :, :, :, :, rng])
    end
    return FLIMSetup(times, irf_ft, irf_t, L, T, P, Float32(onset_width), rng)
end

const _TFIRST = (6, 1, 2, 3, 4, 5, 7)   # the time dimension first (some GPU FFTs need the transform
const _TBACK = (2, 3, 4, 5, 6, 1, 7)    # dimensions at the start of the array)

"""
    flim_decay(t, τ, t0, period, width)

The (unnormalized) decay of a pulse train with lifetime `τ`, the current pulse at `t0`,
integrated over the bin `[t - 1/2, t + 1/2]` (bins): `exp(-(s-t0)/τ)` after the onset, the tail
`exp(-(s-t0+period)/τ)` of the previous pulse before it (both divided by `τ`).

The pulse train is periodic: the time since the last pulse is `(t - t0) mod period`, so any `t0`
works (before, an onset before the first bin dropped out of the model: the remaining pure
exponential is shift-invariant after normalization, and `t0` had no effect any more). The
integral over the bin makes the model continuous in `t0` with a sharp onset (a decay sampled at
the bin centres needs a smoothed onset, and then has local minima in `t0` near whole bins).
`width` is no longer used (kept for the API).
"""
@inline function flim_decay(t, τ, t0, period, width)
    tc = t - t0
    # (t - t0) mod period by branches (differentiable, |t - t0| < 2 period in practice)
    u = tc < 0 ? (tc < -period ? tc + 2period : tc + period) : (tc >= period ? tc - period : tc)
    a = u - oftype(u, 0.5)             # the bin [a, b] relative to the last pulse
    b = u + oftype(u, 0.5)
    if a < 0                           # the bin contains the onset of the current pulse
        return (exp(-(a + period) / τ) - exp(-period / τ)) + (one(a) - exp(-b / τ))
    elseif b > period                  # … the onset of the next pulse
        return (exp(-a / τ) - exp(-period / τ)) + (one(a) - exp(-(b - period) / τ))
    else
        return exp(-a / τ) - exp(-b / τ)
    end
end

# cyclic convolution with the IRF along the time dimension (6) of a 7-D array
function _conv_irf(D, irf_ft, L)
    Dt = permutedims(D, _TFIRST)
    C = irfft(rfft(Dt, 1) .* irf_ft, L, 1)
    return permutedims(C, _TBACK)
end

# a parameter without components (7-D, size 1 along dim 7) as a 6-D array like the data
_d6(x) = ndims(x) == K_DIM ? dropdims(x; dims=K_DIM) : x

# Σ_k a_k B_k (dimension 7): a matrix product if the basis is the same for all voxels
function _mix(a, B)
    K = size(B, K_DIM)
    if all(d -> size(B, d) == 1, 1:5) && size(a, T_DIM) == 1
        T = size(B, T_DIM)
        A = reshape(a, :, K)                     # (voxels, K)
        μ = A * transpose(reshape(B, T, K))      # (voxels, T)
        return reshape(μ, size(a)[1:5]..., T)
    end
    return dropdims(sum(a .* B; dims=K_DIM); dims=K_DIM)
end

"""
    flim_forward(setup::FLIMSetup; scatter=false)

The FLIM forward model for `InverseModeling.create_forward` / `optimize_model`: a function of the
parameter accessor `g` returning the expected counts `μ` (6-D, the bins `setup.range`), with the
parameters (shapes: dims 1-5 as the data or 1, dim 6 = 1, dim 7 = components)
- `:amps` photons per period of each component (… , 1, K),
- `:τs` lifetimes in bins (…, 1, K),
- `:t0` onset of the decay relative to the IRF (bins; with no IRF the onset itself),
- `:offset` background counts per bin,
- `:scatter` (if `scatter=true`) photons of an IRF-shaped (scattered light) component.
"""
function flim_forward(s::FLIMSetup; scatter=false)
    function fwd(g)
        τ = g(:τs); t0 = g(:t0)
        D = flim_decay.(s.times, τ, t0, s.period, s.width)
        D = D ./ sum(D; dims=T_DIM)
        if !isnothing(s.irf_ft)
            D = _conv_irf(D, s.irf_ft, s.L)
        end
        if s.range != 1:s.L
            D = D[:, :, :, :, :, s.range, :]
        end
        μ = _mix(g(:amps), D) .+ _d6(g(:offset))
        if scatter
            isnothing(s.irf_t) && throw(ArgumentError("a scatter component needs an IRF"))
            μ = μ .+ _d6(g(:scatter)) .* s.irf_t
        end
        return μ
    end
    return fwd
end

"""
    flim_evaluate(setup, params; scatter=haskey(params, :scatter))

The model `μ` for plain parameter values (a named tuple, e.g. a fit result).
"""
flim_evaluate(s::FLIMSetup, p; scatter=haskey(p, :scatter)) = flim_forward(s; scatter=scatter)(k -> p[k])

"""
    FLIMParam(scope=:global, free=true, value=nothing; lower=nothing, upper=nothing)

How a model parameter is fitted:
- `scope`: `:global` (one value, shared by all voxels), `:element` (one per detector element,
  dimension 4), or `:voxel` (one per voxel).
- `free`: fitted (`true`) or kept fixed at `value`.
- `value`: the start (or fixed) value: a number, a vector over the components (amplitudes and
  lifetimes) or an array of the scope's shape; `nothing` uses the estimate of [`flim_start`](@ref).
- `lower`, `upper`: bounds (bound-constrained optimizer `VMLMB` only).
"""
struct FLIMParam
    scope::Symbol
    free::Bool
    value::Any
    lower::Any
    upper::Any
end
FLIMParam(scope=:global, free=true, value=nothing; lower=nothing, upper=nothing) =
    FLIMParam(scope, free, value, lower, upper)

# the shape of a parameter with this scope (data size `sz`, 6-D), `K` components or 1
function _param_shape(scope, sz, K)
    scope === :global && return (1, 1, 1, 1, 1, 1, K)
    scope === :element && return (1, 1, 1, sz[4], 1, 1, K)
    scope === :voxel && return (sz[1:5]..., 1, K)
    throw(ArgumentError("scope must be :global, :element or :voxel, got :$scope"))
end

# a start value broadcast to `shape` (numbers, vectors over K, or arrays of a broadcastable shape)
function _shaped(v, shape)
    if v isa Number
        return fill(Float32(v), shape)
    elseif v isa AbstractVector && length(v) == shape[K_DIM] && shape[K_DIM] > 1
        return Float32.(reshape(collect(v), ntuple(_ -> 1, 6)..., shape[K_DIM])) .* ones(Float32, shape)
    else
        a = Float32.(Array(v))
        a = ndims(a) < 7 ? reshape(a, size(a)..., ntuple(_ -> 1, 7 - ndims(a))...) : a
        # a voxel value reduced to a coarser scope: the mean over the reduced dimensions
        red = Tuple(d for d in 1:7 if size(a, d) > 1 && shape[d] == 1)
        a = isempty(red) ? a : mean(a; dims=red)
        return a .* ones(Float32, shape)
    end
end

"""
    flim_params(data, K, spec, start; optimizer=:vmlmb, like=data)

The parameters (an InverseModeling named tuple with `Fixed`/`Bounded`/`Positive`/`Normalize`
modifiers) for a fit of `data` (6-D) with `K` exponential components. `spec` maps each parameter
name (`:amps`, `:τs`, `:t0`, `:offset`, optionally `:scatter`) to a [`FLIMParam`](@ref) (missing:
the defaults below); `start` holds the start values (a named tuple, e.g. from
[`flim_start`](@ref) or a previous fit; a `FLIMParam.value` takes precedence). With
`optimizer=:vmlmb` free parameters are `Bounded` (amplitudes, scatter ≥ 0, the offset ≥ 1e-3 of
the mean counts per bin, lifetimes within `[0.05, 100 T]` bins, `t0` within ±T/20 of its start, or
the given bounds); with `:lbfgs` amplitudes, offset and scatter are `Positive`, lifetimes and `t0`
kept within the same bounds by a sigmoid (`BoundedSoftMax`).
Amplitudes and offset are normalized to order one for the optimizer.
Defaults: amplitudes per voxel, lifetimes global, `t0` global, offset global, all free.
"""
function flim_params(data, K, spec, start; optimizer=:vmlmb, like=data)
    sz = size(data)
    defaults = Dict(:amps => FLIMParam(:voxel), :τs => FLIMParam(:global), :t0 => FLIMParam(:global),
                    :offset => FLIMParam(:global))
    names = haskey(spec, :scatter) || haskey(start, :scatter) ? (:amps, :τs, :t0, :offset, :scatter) :
                                                                  (:amps, :τs, :t0, :offset)
    bounded = optimizer === :vmlmb
    vals = Pair{Symbol,Any}[]
    for name in names
        p = get(spec, name, get(defaults, name, FLIMParam(:global)))
        k = name in (:amps, :τs) ? K : 1
        v = isnothing(p.value) ? start[name] : p.value
        x = _like(like, _shaped(v, _param_shape(p.scope, sz, k)))
        if !p.free
            push!(vals, name => Fixed(x)); continue
        end
        if name === :t0
            # default bounds ±T/20 around the start (the onset relative to the IRF, estimated by
            # flim_start, or the peak estimate without IRF): unbounded, it can drift far along the
            # flat t0/offset valley into a false minimum (the model only holds for
            # |t - t0| < period), e.g. with a constant background
            T10 = size(data, T_DIM) / 20
            lo = something(p.lower, Float32(minimum(Array(x)) - T10))
            hi = something(p.upper, Float32(maximum(Array(x)) + T10))
            push!(vals, name => bounded ? Bounded(x, lo, hi) : _sigmoid_bounded(x, lo, hi))
        elseif name === :τs
            lo = something(p.lower, 0.05); hi = something(p.upper, 100 * size(data, T_DIM))
            push!(vals, name => bounded ? Bounded(x, lo, hi) : _sigmoid_bounded(x, lo, hi))
        else   # amplitudes, offset, scatter: non-negative, scaled to order one
            sc = Float32(max(mean(abs, Array(x)), 1f-6))
            # the background is kept slightly positive (a Poisson model must not reach zero where
            # bins have counts): 1e-3 of the mean counts per bin, unless a lower bound is given
            lo = name === :offset ? something(p.lower, Float32(max(1e-3 * mean(Array(data)), 1e-6))) :
                 something(p.lower, 0)
            push!(vals, name => bounded ? Bounded(Normalize(x, sc), lo / sc, something(p.upper, Inf) / sc) :
                                          Normalize(Positive(x), sc))
        end
    end
    return NamedTuple(vals)
end

# a parameter kept within (lo, hi) by a sigmoid (InverseModeling's BoundedSoftMax), for the
# unconstrained optimizers; the start values are moved strictly inside the interval
function _sigmoid_bounded(x, lo, hi)
    lo, hi = Float32(lo), Float32(hi)
    δ = 1f-3 * (hi - lo)
    return BoundedSoftMax(clamp.(x, lo + δ, hi - δ), lo, hi)
end

# The decay onset relative to the IRF: the whole-bin shift (within ±T/4) for which the
# IRF-convolved single-exponential model (lifetime τ) plus a constant fits the summed decay best
# (least squares). A start value for t0 (the fit is prone to a false minimum with the onset far
# before the IRF, traded against the background and the short lifetime). `fit_range`: the bins of
# the (cropped) decay within the IRF's bins. 0 if the IRF does not cover the bins of the decay.
function _estimate_t0(decay, irf, τ; fit_range=nothing)
    T = length(decay)
    h = ndims(irf) == 1 ? Float64.(Array(irf)) :
        vec(sum(Float64, Array(irf); dims=Tuple(d for d in 1:ndims(irf) if d != T_DIM)))
    rng = something(fit_range, 1:length(h))
    (length(rng) == T && first(rng) >= 1 && last(rng) <= length(h) && sum(h) > 0) || return 0f0
    s = flim_setup(zeros(Float32, ntuple(_ -> 1, 5)..., T); irf=Float32.(h), fit_range=rng)
    one7(v) = fill(Float32(v), ntuple(_ -> 1, 7))
    y = Float64.(decay)
    best = (Inf, 0f0)
    for sh in -(length(h) ÷ 4):(length(h) ÷ 4)
        m = Float64.(vec(flim_evaluate(s, (amps=one7(1), τs=one7(τ), t0=one7(sh), offset=one7(0)))))
        A = hcat(m, ones(T))
        c = A \ y
        c[1] > 0 || continue
        r = sum(abs2, A * c .- y)
        r < best[1] && (best = (r, Float32(sh)))
    end
    return best[2]
end

"""
    flim_start(data, K; irf=nothing, mask=nothing, fit_range=nothing)

Start values `(amps, τs, t0, offset)` for a fit of `data` (6-D) with `K` components from the
summed decay: the offset from the lowest bins, `t0` (with an IRF: the best whole-bin onset, see
`_estimate_t0`; else the peak), a mean
lifetime from the first moment after the peak (the components spread around it by factors of
2), and per-voxel amplitudes from the counts of each voxel above the offset, split equally.
`fit_range`: the bins of the IRF that `data` (cropped) covers (as for [`flim_setup`](@ref)).
"""
function flim_start(data, K; irf=nothing, mask=nothing, fit_range=nothing)
    d = Array(data)
    T = size(d, T_DIM)
    decay = vec(sum(d; dims=1:5))
    nvox = length(d) ÷ T
    srt = sort(decay)
    off_bin = max(mean(srt[1:max(1, T ÷ 10)]), 0.0)        # summed background per bin
    off = Float32(off_bin / nvox)
    ipk = argmax(decay)
    t0 = isnothing(irf) ? Float32(ipk - 1) : 0f0
    tail = max.(decay[ipk:end] .- off_bin, 0.0)
    τm = sum(tail) > 0 ? sum((0:length(tail)-1) .* tail) / sum(tail) : T / 8
    τm = clamp(τm, 0.5, 2.0 * T)
    isnothing(irf) || (t0 = _estimate_t0(decay, irf, τm; fit_range=fit_range))
    τs = Float32[τm * 2.0^((k - 1) - (K - 1) / 2) for k in 1:K]
    counts = sum(d; dims=T_DIM) .- off * T                     # (x,y,z,e,m,1)
    amps = max.(counts, 0f0) ./ K
    amps = reshape(amps, size(amps)..., 1) .* ones(Float32, ntuple(_ -> 1, 6)..., K)
    return (amps=Float32.(amps), τs=τs, t0=t0, offset=off)
end

"""
    flim_fit_model(data, setup, params; loss=loss_poisson_cont, optimizer=:vmlmb, iterations=100,
                   callback=nothing)

Fits the model to `data` (6-D, counts) with the parameters `params` (from [`flim_params`](@ref);
use the same `optimizer` there). `callback(iteration, loss_value)` is called after every
iteration; returning `true` stops the fit. Returns `(res, fit, trace)`: the parameter values
(named tuple, arrays of the parameters' shapes), the model `μ` and the loss after each iteration.
"""
function flim_fit_model(data, setup::FLIMSetup, params; loss=loss_poisson_cont, optimizer=:vmlmb,
                        iterations=100, callback=nothing)
    fwd = flim_forward(setup; scatter=haskey(params, :scatter))
    opt = optimizer === :vmlmb ? VMLMB() : optimizer === :lbfgs ? InverseModeling.LBFGS() : optimizer
    kw = (;)
    if !isnothing(callback)
        it = Ref(0)
        cb = optimizer === :vmlmb ? (s -> callback(s.iteration, s.f_x) === true) :
             (os -> (it[] += 1; callback(it[], hasproperty(os, :value) ? os.value : os.f_x) === true))
        kw = (callback=cb,)
    end
    res, trace = optimize_model(params, fwd, data, loss; optimizer=opt, iterations=iterations, kw...)
    res = NamedTuple(k => (res[k] isa AbstractArray ? res[k] : [res[k]]) for k in keys(res))
    fit = fwd(k -> res[k])
    return res, fit, trace
end

"""
    flim_maps(res)

Derived quantities of a fit result (arrays over dims 1-5): `total` photons per period,
`fractions` (intensity fraction of each component, dim 7), `tau_int` (intensity-weighted mean
lifetime Σ a_k τ_k / Σ a_k) and `tau_amp` (amplitude-weighted mean lifetime Σ α_k τ_k / Σ α_k with
the pre-exponential factors α_k = a_k / τ_k), in bins.
"""
function flim_maps(res)
    a = res.amps .* one.(res.τs); τ = res.τs .* one.(res.amps)
    tot = sum(a; dims=K_DIM)
    safe = max.(tot, eps(Float32))
    return (total=dropdims(tot; dims=(T_DIM, K_DIM)),
            fractions=a ./ safe,
            tau_int=dropdims(sum(a .* τ; dims=K_DIM) ./ safe; dims=(T_DIM, K_DIM)),
            tau_amp=dropdims(tot ./ max.(sum(a ./ τ; dims=K_DIM), eps(Float32)); dims=(T_DIM, K_DIM)))
end

"""
    pack_voxels(x, mask)

The voxels of `x` selected by `mask` (a Bool array over dims 1-5, or broadcastable to them),
packed along dimension 1 (dims 2-5 become 1), the other dimensions kept: fits then only process
these voxels. See [`unpack_voxels`](@ref).
"""
pack_voxels(x, mask) = broadcast_mask(x, mask)

"""
    unpack_voxels(xp, mask)

Inverse of [`pack_voxels`](@ref): the packed voxels back at their positions, zero elsewhere.
"""
unpack_voxels(xp, mask) = fill_into_mask(xp, mask)
