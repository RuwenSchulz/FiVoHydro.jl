# example_common.jl: loads the 1+1D solver and the plot style, included by each example
const ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(ROOT, "main.jl"))
const H = hydro
using Printf

const T_FO = 0.1565        # freeze-out temperature [GeV]

# Plots and LaTeXStrings are needed for the figures only. Without them, or with FIVO_NOPLOT=1, the
# examples print their numbers.
const PLOTS = get(ENV, "FIVO_NOPLOT", "0") != "1" && all(p -> Base.find_package(p) !== nothing, ("Plots", "LaTeXStrings"))
PLOTS && include(joinpath(ROOT, "docs", "plot_style.jl"))

"Write the panels of an example to examples1d/figures/`name`."
function save_example(name, panels...; kw...)
    save_panels(joinpath(@__DIR__, "figures", name), panels...; kw...)
    println("\nfigure: examples1d/figures/$name")
end
