# src/logging_setup.jl: console logger

function setup_logger!(; level::LogLevel=Logging.Info)
    global_logger(ConsoleLogger(stderr, level))
    return nothing
end
