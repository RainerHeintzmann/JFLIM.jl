using Test, Random, Statistics
import FFTL            # the FFT backend for CPU arrays (AbstractFFTs)
using Zygote, FiniteDifferences, ComponentArrays
using JFLIM, InverseModeling

# Poisson samples without extra packages (inversion of the CDF)
function poisson_sample(m)
    u = rand(); k = 0; p = exp(-m); c = p
    while u > c && k < 100_000
        k += 1; p *= m / k; c += p
    end
    return k
end

# direct (time-domain) reference of the model: wrapped decay, cyclic convolution over one period
function reference_model(T, P, irf, a, τ, t0, off, width)
    L = max(T, ceil(Int, P))
    t = 0:L-1
    D = [JFLIM.flim_decay(Float32(ti), Float32(τk), Float32(t0), Float32(P), Float32(width)) for ti in t, τk in τ]
    D ./= sum(D; dims=1)
    if irf !== nothing
        h = zeros(Float32, L); h[1:T] .= irf ./ sum(irf)
        D = [sum(h[s+1] * D[mod(ti - s, L)+1, k] for s in 0:L-1) for ti in 0:L-1, k in 1:length(τ)]
    end
    return D[1:T, :] * a .+ off
end

@testset "JFLIM 6-D model" begin
    T = 48; P = 56.0f0
    irf = Float32.(exp.(-((0:T-1) .- 10) .^ 2 ./ (2 * 1.5^2)))
    data = zeros(Float32, 1, 1, 1, 1, 1, T)
    s = flim_setup(data; irf=irf, period=P)
    @test s.L == 56 && s.T == T
    p = (amps=reshape(Float32[300, 120], 1, 1, 1, 1, 1, 1, 2), τs=reshape(Float32[3, 12], 1, 1, 1, 1, 1, 1, 2),
         t0=fill(1.5f0, ntuple(_ -> 1, 7)), offset=fill(0.2f0, ntuple(_ -> 1, 7)))
    μ = flim_evaluate(s, p)
    @test size(μ) == (1, 1, 1, 1, 1, T)
    ref = reference_model(T, P, irf, Float32[300, 120], Float32[3, 12], 1.5f0, 0.2f0, s.width)
    @test vec(μ) ≈ ref rtol=1e-4
    # no IRF: the decay starts at t0, normalized photons per period
    s0 = flim_setup(zeros(Float32, 1, 1, 1, 1, 1, 64); period=64)
    μ0 = flim_evaluate(s0, (amps=fill(100f0, ntuple(_ -> 1, 7)), τs=fill(5f0, ntuple(_ -> 1, 7)),
                            t0=fill(10f0, ntuple(_ -> 1, 7)), offset=zeros(Float32, ntuple(_ -> 1, 7))))
    @test sum(μ0) ≈ 100 rtol=1e-4
    @test argmax(vec(μ0)) in 11:12
    # per-voxel amplitudes (matrix-product path) and per-voxel lifetimes (broadcast path) agree
    a = rand(Float32, 3, 2, 1, 1, 1, 1, 2) .* 100
    pv = (amps=a, τs=reshape(Float32[3, 12], 1, 1, 1, 1, 1, 1, 2), t0=fill(1.5f0, ntuple(_ -> 1, 7)),
          offset=fill(0.2f0, ntuple(_ -> 1, 7)))
    pτ = merge(pv, (τs=reshape(Float32[3, 12], 1, 1, 1, 1, 1, 1, 2) .* ones(Float32, 3, 2, 1, 1, 1, 1, 2),))
    d32 = zeros(Float32, 3, 2, 1, 1, 1, T)
    s3 = flim_setup(d32; irf=irf, period=P)
    @test flim_evaluate(s3, pv) ≈ flim_evaluate(s3, pτ) rtol=1e-5
end

@testset "JFLIM gradients" begin
    T = 32
    irf = Float32.(exp.(-((0:T-1) .- 6) .^ 2 ./ 4))
    data = Float32.(poisson_sample.(fill(3.0, 2, 2, 1, 1, 1, T)))
    s = flim_setup(data; irf=irf)
    fwd = flim_forward(s)
    f(x) = loss_poisson_cont(data, fwd(k -> getproperty(x, k)))
    x0 = ComponentArray(amps=fill(40.0, 2, 2, 1, 1, 1, 1, 2), τs=reshape([2.0, 7.0], 1, 1, 1, 1, 1, 1, 2),
                        t0=fill(0.7, ntuple(_ -> 1, 7)), offset=fill(0.3, ntuple(_ -> 1, 7)))
    g = Zygote.gradient(f, x0)[1]
    gfd = FiniteDifferences.grad(central_fdm(5, 1), f, x0)[1]
    @test collect(g) ≈ collect(gfd) rtol=1e-3
end

@testset "JFLIM fits at low counts" begin
    Random.seed!(11)
    T = 64; sz = (8, 8, 1, 1, 1)
    irf = Float32.(exp.(-((0:T-1) .- 8) .^ 2 ./ (2 * 1.2^2)))
    dz = zeros(Float32, sz..., T)
    s = flim_setup(dz; irf=irf)
    τ_true = Float32[2.5, 10]
    frac = rand(Float32, sz..., 1, 1)
    tot = 60f0 .* (0.3f0 .+ rand(Float32, sz..., 1, 1))             # ≈ 1 count per bin at the peak
    amps = cat(tot .* frac, tot .* (1 .- frac); dims=7)
    truth = (amps=amps, τs=reshape(τ_true, 1, 1, 1, 1, 1, 1, 2), t0=fill(0.8f0, ntuple(_ -> 1, 7)),
             offset=fill(0.01f0, ntuple(_ -> 1, 7)))
    μ = flim_evaluate(s, truth)
    data = Float32.(poisson_sample.(Float64.(μ)))
    @test mean(data .== 0) > 0.5                                       # mostly empty bins
    st = flim_start(data, 2; irf=irf)
    # stage 1: global lifetimes free, amplitudes per voxel
    spec = Dict(:amps => FLIMParam(:voxel), :τs => FLIMParam(:global), :t0 => FLIMParam(:global),
                :offset => FLIMParam(:global))
    for opt in (:vmlmb, :lbfgs)
        params = flim_params(data, 2, spec, st; optimizer=opt)
        res, fit, trace = flim_fit_model(data, s, params; optimizer=opt, iterations=300)
        @test all(isfinite, fit) && all(isfinite, trace)
        @test sort(vec(res.τs)) ≈ τ_true rtol=0.2
        @test all(res.amps .>= 0) && all(res.offset .>= 0)
        @test trace[end] < trace[1]
        if opt === :vmlmb
            # stage 2: switch the lifetimes to per voxel, continue from the result
            spec2 = merge(spec, Dict(:τs => FLIMParam(:voxel), :t0 => FLIMParam(:global, false)))
            p2 = flim_params(data, 2, spec2, res; optimizer=:vmlmb)
            @test size(p2.τs.data) == (8, 8, 1, 1, 1, 1, 2)
            res2, fit2, trace2 = flim_fit_model(data, s, p2; iterations=50)
            @test all(isfinite, fit2)
            @test res2.t0 == res.t0                                     # fixed
            @test loss_poisson_cont(data, fit2) <= loss_poisson_cont(data, fit) + 1e-3
            m = flim_maps(res)
            @test size(m.tau_int) == (8, 8, 1, 1, 1)
            @test all(minimum(τ_true) * 0.7 .<= m.tau_amp .<= maximum(τ_true) * 1.3)
        end
    end
    # voxels without any counts: no NaN, amplitudes go to zero
    data0 = copy(data); data0[1:2, :, :, :, :, :] .= 0
    params = flim_params(data0, 2, spec, flim_start(data0, 2; irf=irf))
    res0, fit0, _ = flim_fit_model(data0, s, params; iterations=100)
    @test all(isfinite, fit0)
    @test maximum(res0.amps[1:2, :, :, :, :, :, :]) < 0.5
    # callback stops the fit
    n = Ref(0)
    _, _, tr = flim_fit_model(data, s, flim_params(data, 2, spec, st); iterations=100,
                              callback=(i, f) -> (n[] = i; i >= 3))
    @test n[] == 3
    # packing / unpacking voxels
    mask = rand(Bool, sz...)
    pk = pack_voxels(data, mask)
    @test size(pk) == (count(mask), 1, 1, 1, 1, T)
    @test unpack_voxels(pk, mask)[mask, :] == data[mask, :]
end

@testset "JFLIM legacy flim_fit" begin
    Random.seed!(3)
    T = 64
    t = reshape(0:T-1, 1, 1, 1, T)
    μ = 40 .* exp.(-t ./ 8f0) .* ones(Float32, 4, 4, 1, 1) .+ 0.1f0
    data = Float32.(poisson_sample.(μ))
    res, fit = flim_fit(data; iterations=30, num_exponents=1, fixed_tau=false, verbose=false, off_start=0.1f0)
    @test all(isfinite, fit)
    @test isapprox(res.τs[1], 8; rtol=0.25)
    irf = Float32.(exp.(-((0:T-1) .- 5) .^ 2 ./ 2)); irf0 = copy(irf)
    res2, fit2 = flim_fit(data; irf=reshape(irf, 1, 1, 1, T), iterations=10, verbose=false)
    @test all(isfinite, fit2)
    @test irf == irf0                                                  # the caller's IRF is unchanged
end

@testset "JFLIM fit range" begin
    T = 48
    irf = Float32.(exp.(-((0:T-1) .- 10) .^ 2 ./ 3))
    d = zeros(Float32, 1, 1, 1, 1, 1, T)
    p = (amps=fill(500f0, ntuple(_ -> 1, 7)), τs=fill(6f0, ntuple(_ -> 1, 7)),
         t0=zeros(Float32, ntuple(_ -> 1, 7)), offset=fill(0.5f0, ntuple(_ -> 1, 7)))
    full = flim_evaluate(flim_setup(d; irf=irf), p)
    r = 12:40
    part = flim_evaluate(flim_setup(d[:, :, :, :, :, r]; irf=irf, fit_range=r), p)
    @test size(part, 6) == length(r)
    @test part ≈ full[:, :, :, :, :, r]
end
