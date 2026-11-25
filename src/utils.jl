"""
    soft_theta_pw(x, ϵ=0.01)

A soft step function (0 for `x < -ϵ`, 1 for `x > ϵ`, a cosine ramp in between): differentiable,
piecewise defined. (From MicroscopyTools, which is not a dependency, since it loads FFTW.)
"""
function soft_theta_pw(x::T, ϵ=T(0.01)) where T
    if x > ϵ
        one(T)
    elseif x < -ϵ
        zero(T)
    else
        (one(T) - cos((x + ϵ) * (T(π) / (T(2) * ϵ)))) / T(2)
    end
end

# GPU helpers: defined by the CUDA extension (JFLIMCUDAExt)
"""
    to_gpu(x)

Copies `x` to the GPU (a `CuArray`). Needs `using CUDA` (package extension).
"""
function to_gpu end
to_gpu(x::Nothing) = nothing
function _gpu_reclaim end   # (CUDA extension; called only after `_check_gpu`)
_check_gpu() = isempty(methods(to_gpu, (AbstractArray,))) &&
    error("use_cuda=true needs CUDA: run `using CUDA` first (JFLIM's CUDA extension)")
