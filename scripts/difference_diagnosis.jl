using CSV, DataFrames, Statistics, HypothesisTests, Dates, DrWatson, Connectomes
include(projectdir("helpers/functions.jl"))
neighbour_normalize = true
tau_PVC = false
FBP_only = true
include(projectdir("helpers/read_data.jl"))  # defines ab_data_all, tau_data_all
include(projectdir("helpers/braak-regions.jl"))
include(projectdir("helpers/read_L.jl"))
import .Read_L: get_laplacian
_, L_labels, L_hemi, cortex = get_laplacian()

# ─── Load demographics ───────────────────────────────────────────────────────
demo_df = CSV.read(projectdir("data", "adni_merge.csv"), DataFrame)
rename!(demo_df, Dict(:PTEDUCAT => :Education, :DX_bl => :DiagnosisRaw))

# Clean diagnosis labels
demo_df = transform(demo_df, :DiagnosisRaw => ByRow(dx -> dx == "CN" || dx == "SMC" ? "CN" :
                                                   dx == "AD" ? "AD" :
                                                   occursin("MCI", dx) ? "MCI" : missing) => :Diagnosis)

# ─── PET preprocessing ───────────────────────────────────────────────────────
ab_dict = convert_adni_dataset_to_dict(ab_data_all)
ab_dict = smooth_all_suvrs(ab_dict, L_labels, L_hemi; suvr_field = :ab_suvr, date_field = :ab_date)

fdg_dict = parse_fdg_folder("data/FDG_all_subjects")
fdg_dict = filter_fdg_by_cortical_nodes(fdg_dict, cortical_nodes)
fdg_dict = smooth_all_suvrs(fdg_dict, L_labels, L_hemi; suvr_field = :fdg_suvr, date_field = :fdg_date)

# ─── Braak ROIs ─────────────────────────────────────────────────────────────
cortical_braak = [filter(x -> x ∈ get_node_id.(cortex), b) for b in braak_stages]
braak_stages = [findall(x -> x ∈ br, get_node_id.(cortex)) for br in cortical_braak]  # list of indices for stage 1, stage 2, etc...
# Remove hippocampus (off-target binding)
for br in braak_stages
    filter!(i -> !occursin("Hippocampus", cortex_labels[i]), br)
end
braak1 = braak_stages[1]

# ─── Seeding prediction helper ────────────────────────────────────────────────
function simulate_tau_spread(pet_vector::Vector{Float64}; initial=0.1, pars=[0.7, 0.7*0.02, 0.7*0.2], d=5.0, tspan=(0., 50.))
    L, _, _ = get_laplacian()
    N = size(L, 1)
    La = activity_laplacian(L, d .* pet_vector)
    f! = (du, u, p, t; L=La) -> du .= -p[1]*L*u .+ p[2] .- p[3].*u
    sol = solve(ODEProblem(f!, fill(initial, N), tspan, pars), Tsit5(), saveat=0.1, abstol=1e-10, reltol=1e-10)
    return sol.u[end]
end

function predict_braak1_from_pet(pet_dict, demo_df, suvr_field::Symbol, date_field::Symbol)
    braak1_by_diag = Dict("CN" => Float64[], "MCI" => Float64[], "AD" => Float64[])

    for (rid, scans) in pet_dict
        row = demo_df[demo_df.RID .== rid, :]
        if nrow(row) == 0 || isnothing(row.Diagnosis[1]) || row.Diagnosis[1] === missing
            continue
        end
        diag = row.Diagnosis[1]

        sorted = sort(scans, by = x -> getfield(x, date_field))
        suvr = getfield(first(sorted), suvr_field)
        if !(isa(suvr, Vector{Float64}) && !isempty(suvr))
            continue
        end

        pred = simulate_tau_spread(suvr)
        b1 = mean(pred[braak1])
        push!(braak1_by_diag[diag], b1)
    end

    return braak1_by_diag
end

# ─── Run predictions ─────────────────────────────────────────────────────────
braak1_fdg = predict_braak1_from_pet(fdg_dict, demo_df, :fdg_suvr, :fdg_date)
braak1_ab  = predict_braak1_from_pet(ab_dict,  demo_df, :ab_suvr,  :ab_date)

# ─── Plot distributions ─────────────────────────────────────────────────────
using GLMakie

groups = ["CN", "MCI", "AD"]

function plot_group_distributions(data::Dict{String, Vector{Float64}}, title_str::String, file::String; step_size=0.04, star_adj=0.004)
    fig = Figure(resolution = (800, 600))
    ax = Axis(fig[1, 1], xlabel = "Diagnosis", ylabel = "Predicted entorhinal seeding")

    colors = [RGBAf(0.4, 0.6, 0.8, 1.0),  # soft blue
              RGBAf(0.95, 0.65, 0.2, 1.0), # muted orange
              RGBAf(0.8, 0.3, 0.3, 1.0)]   # soft red

    for (i, g) in enumerate(groups)
        boxplot!(ax, fill(i, length(data[g])), data[g], color = colors[i])
        scatter!(ax, fill(i, length(data[g])), data[g], color = RGBAf(0, 0, 0, 0.3), markersize = 4)
    end

    ax.xticks = (1:3, groups)
    ax.xlabelsize = 38
    ax.ylabelsize = 38
    ax.xticklabelsize = 36
    ax.yticklabelsize = 36

    # Add significance annotations
    comparisons = [(1, 2), (1, 3), (2, 3)]
    y_max = maximum(vcat(data["CN"]..., data["MCI"]..., data["AD"]...))
    y_step = step_size * y_max
    y_start = y_max

    for (i, (g1, g2)) in enumerate(comparisons)
        x1, x2 = g1, g2
        d1, d2 = groups[x1], groups[x2]
        pval = pvalue(UnequalVarianceTTest(data[d1], data[d2]))
        mark = pval < 0.001 ? "***" : pval < 0.01 ? "**" : pval < 0.05 ? "*" : "n.s."
        ypos = y_start + (i-1) * y_step
        lines!(ax, [x1, x1, x2, x2], [ypos - 0.002, ypos, ypos, ypos - 0.002], color=:black, linewidth=4)
        fs = mark == "n.s." ? 36 : 52
        offset = mark == "n.s." ? -star_adj/5 : -star_adj
        text!(ax, mark, position = ((x1 + x2)/2, ypos + offset), align = (:center, :bottom), fontsize = fs)
        
    end

    save("$(file).png", fig)
    save("$(file).pdf", fig)
    return fig
end
    

plot_group_distributions(braak1_fdg, "FDG-based predictions", "visualisation/difference_diagnosis/braak1_fdg_diagnosis");

plot_group_distributions(braak1_ab, "Aβ-based predictions", "visualisation/difference_diagnosis/braak1_ab_diagnosis", star_adj=0.006);

# ─── Welch's test helper ─────────────────────────────────────────────────────
println("
=== Welch's t-tests for Braak 1 predictions (FDG input) ===")
println("CN vs MCI: ", UnequalVarianceTTest(braak1_fdg["CN"], braak1_fdg["MCI"]))
println("CN vs AD:  ", UnequalVarianceTTest(braak1_fdg["CN"], braak1_fdg["AD"]))
println("MCI vs AD: ", UnequalVarianceTTest(braak1_fdg["MCI"], braak1_fdg["AD"]))

println("
=== Welch's t-tests for Braak 1 predictions (Aβ input) ===")
println("CN vs MCI: ", UnequalVarianceTTest(braak1_ab["CN"], braak1_ab["MCI"]))
println("CN vs AD:  ", UnequalVarianceTTest(braak1_ab["CN"], braak1_ab["AD"]))
println("MCI vs AD: ", UnequalVarianceTTest(braak1_ab["MCI"], braak1_ab["AD"]))

# ------ NEW STuFF
using HypothesisTests, Printf

"""
save_welch_tests(dict, stem)

Write Welch–Satterthwaite t-tests for every pair of groups in `dict`
to a plain-text file whose name is `"$stem.txt"`.  
`dict` must map String ⟶ Vector{<:Real}.
The order of rows follows the `groups` vector used for plotting.
"""
function save_welch_tests(dict::Dict{String,<:Vector}, stem::String)
    groups = ["CN", "MCI", "AD"]
    n_comparisons = binomial(length(groups), 2)  # Bonferroni correction factor

    open("$(stem).txt", "w") do io
        println(io, "Welch’s unequal-variance t-tests for $(stem).png")
        println(io, repeat("=", 60))
        for i in 1:length(groups)-1, j in i+1:length(groups)
            g1, g2 = groups[i], groups[j]
            test  = UnequalVarianceTTest(dict[g1], dict[g2])
            raw_p = pvalue(test)
            corrected_p = min(raw_p * n_comparisons, 1.0)  # Bonferroni correction

            @printf(io, "%s vs %s\n", g1, g2)
            println(io, test)
            @printf(io, "Bonferroni-corrected p-value: %.4g\n\n", corrected_p)
        end
    end
end

# ── Produce plots and paired .txt summaries ──────────────────────────────────
save_welch_tests(braak1_fdg,               "visualisation/difference_diagnosis/braak1_fdg_diagnosis")
save_welch_tests(braak1_ab,                "visualisation/difference_diagnosis/braak1_ab_diagnosis")
