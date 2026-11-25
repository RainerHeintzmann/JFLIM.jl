module JFLIM

# Fluorescence lifetime imaging (FLIM): models, start values and fits of multi-exponential decays
# convolved with an instrument response function (IRF), built on InverseModeling.
#
# Licensing: no GPL code in the package's dependency tree. FFTs go through AbstractFFTs; load an
# FFT backend yourself (e.g. `import FFTL`, or CUDA for GPU arrays). FourierTools is the private
# (FFTL-based) version. Plotting (Plots), SDT loading (BioformatsLoader) and CUDA helpers are
# package extensions, loaded only together with those packages.

using Statistics, LinearAlgebra, NDTools, FourierTools, IndexFunArrays
using AbstractFFTs
using InverseModeling
using ChainRulesCore

# from the DeconvOptim toolbox:
include("conv.jl")
include("forward_models.jl")

export loss_gaussian, loss_anscombe_pos, loss_anscombe, loss_poisson
export loss_poisson_cont, loss_anscombe_cont, PoissonContinued, AnscombeContinued

include("utils.jl")
include("flim_load.jl")
include("flim_fit.jl")
include("flim_model.jl")
include("show_fit.jl")

end # module JFLIM
