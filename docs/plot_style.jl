# plot_style.jl: the plot style of the examples and the documentation
#
# Every panel has the same size. Results of the solver are markers or coloured lines and exact results are black lines.
# The colours can be told apart with a red-green colour deficiency.
using Plots, LaTeXStrings, Plots.Measures
ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
gr()

const BLUE, GOLD, PURPLE, SKY = :royalblue3, :goldenrod2, :purple3, :deepskyblue2
const BLACK, GREY = :black, :gray55

default(; fontfamily = "Computer Modern", framestyle = :box, grid = true, gridcolor = RGB(0.9, 0.9, 0.9),
        gridalpha = 1, gridlinewidth = 0.6, minorticks = false,
        titlefontsize = 15, guidefontsize = 15, tickfontsize = 12, legendfontsize = 11,
        linewidth = 2.2, markersize = 4.5, markerstrokewidth = 0,
        foreground_color_legend = nothing, background_color_legend = RGBA(1, 1, 1, 0.85))

"LaTeX text for an axis or a legend, from a raw string."
tex(s) = latexstring(s)

"Draw panels side by side, `ncol` per row, and write them to `path`."
function save_panels(path, panels...; ncol = length(panels), width = 560, height = 420)
    nrow = cld(length(panels), ncol)
    m = (ncol == 1 ? 4 : ncol == 2 ? 8 : 14) * mm        # GR needs more room for the labels of a wide figure
    fig = plot(panels...; layout = (nrow, ncol), size = (width * ncol, height * nrow), dpi = 130,
               left_margin = m, right_margin = 4mm, top_margin = 3mm, bottom_margin = m)
    mkpath(dirname(path))
    savefig(fig, path)
end

# maps: temperature from white over gold to brown, charm from white over sky blue to dark blue
const HEAT  = cgrad([:white, RGB(1.0, 0.94, 0.76), RGB(0.99, 0.82, 0.42), RGB(0.95, 0.62, 0.16), RGB(0.80, 0.40, 0.08), RGB(0.45, 0.18, 0.05)])
const CHARM = cgrad([:white, RGB(0.82, 0.92, 0.99), RGB(0.50, 0.78, 0.97), RGB(0.18, 0.50, 0.86), RGB(0.10, 0.22, 0.55)])

"Line segments of the level set f = c of `f[i, j]` at (x[i], y[j]), as two vectors with NaN between the segments."
function level_line(x, y, f, c)
    X, Y = Float64[], Float64[]
    for i in 1:length(x)-1, j in 1:length(y)-1
        corner = ((x[i], y[j], f[i, j]), (x[i+1], y[j], f[i+1, j]), (x[i+1], y[j+1], f[i+1, j+1]), (x[i], y[j+1], f[i, j+1]))
        n = 0
        for k in 1:4
            (xa, ya, a), (xb, yb, b) = corner[k], corner[mod1(k + 1, 4)]
            (a - c)*(b - c) < 0 || continue
            t = (c - a)/(b - a)
            push!(X, xa + t*(xb - xa)); push!(Y, ya + t*(yb - ya)); n += 1
            n % 2 == 0 && (push!(X, NaN); push!(Y, NaN))
        end
    end
    X, Y
end
