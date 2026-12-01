module FiVoHydro

# main.jl defines the solver module `hydro` and is also the script entry point.

include(joinpath(@__DIR__, "..", "main.jl"))

export hydro

end # module FiVoHydro
