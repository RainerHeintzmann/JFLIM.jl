module JFLIMCUDAExt

using JFLIM, CUDA

JFLIM.to_gpu(x::AbstractArray) = CuArray(x)
JFLIM.to_gpu(x::Number) = CuArray([x])
JFLIM._gpu_reclaim() = CUDA.reclaim()

end
