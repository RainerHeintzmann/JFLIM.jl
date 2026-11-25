export show_fit, show_fit_log, show_flim

# Plotting functions: implemented in the Plots extension (`using Plots, Colors`), see ext/JFLIMPlotsExt.jl

"""
    show_fit(to_fit, fit, Δt=12.5/1024; positions)

Plots data and fit at a few positions and their means (needs `using Plots, Colors`).
"""
function show_fit end

"""
    show_fit_log(to_fit, fit, Δt=12.5/1024; positions)

Like [`show_fit`](@ref) with a logarithmic intensity axis (needs `using Plots, Colors`).
"""
function show_fit_log end

"""
    show_flim(res, binsize=1; tau_min=nothing, tau_max=nothing, gamma=1.0, colorbar_title="lifetime / bins")

Displays the amplitude-weighted mean lifetime coloured, the brightness given by the total
amplitude (needs `using Plots, Colors`).
"""
function show_flim end
