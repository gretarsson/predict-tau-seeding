using CSV, DataFrames, Statistics, HypothesisTests, Dates, DrWatson, Connectomes, GLMakie
include(projectdir("helpers/functions.jl"))
neighbour_normalize = true
tau_PVC = false
FBP_only = true
include(projectdir("helpers/read_data.jl"))
include(projectdir("helpers/braak-regions.jl"))
include(projectdir("helpers/read_L.jl"))
import .Read_L: get_laplacian
_, L_labels, L_hemi, cortex = get_laplacian()
include(projectdir("helpers/pet_by_biomarker.jl"));

# ─── Load and process PET classification data ───────────────────────────────
#demo_df = CSV.read(projectdir("data", "adni_merge.csv"), DataFrame)
#cent_df = CSV.read(projectdir("data/PET-Data/UCBERKELEY_AMY_6MM_29Nov2024.csv"), DataFrame)
#demo_df = leftjoin(demo_df, cent_df[:, [:RID, :CENTILOIDS]], on = :RID)
#rename!(demo_df, Dict(:CENTILOIDS => :Centiloids, :PTEDUCAT => :Education, :AGE => :Age, :PTGENDER => :Sex))
#
#ab_dict  = convert_adni_dataset_to_dict(ab_data_all)
#ab_dict  = smooth_all_suvrs(ab_dict, L_labels, L_hemi; suvr_field = :ab_suvr, date_field = :ab_date)
#
#tau_dict = convert_adni_dataset_to_dict_generic(tau_data_all; suvr_symbol=:tau_suvr, date_symbol=:tau_date)
#
#fdg_dict = parse_fdg_folder("data/FDG_all_subjects")
#fdg_dict = filter_fdg_by_cortical_nodes(fdg_dict, cortical_nodes)
#fdg_dict = smooth_all_suvrs(fdg_dict, L_labels, L_hemi; suvr_field = :fdg_suvr, date_field = :fdg_date)
#
#latest_tau_date = Dict(rid => maximum([scan.tau_date for scan in scans]) for (rid, scans) in tau_dict if !isempty(scans))
#latest_ab_date  = Dict(rid => maximum([scan.ab_date for scan in scans]) for (rid, scans) in ab_dict  if !isempty(scans))
#
#
## ─── Define 12-month criteria based on latest tau and amyloid scans ──────────
#function months_between(d1::Date, d2::Date)
#    ydiff = year(d1) - year(d2)
#    mdiff = month(d1) - month(d2)
#    return abs(12 * ydiff + mdiff)
#end
#
#function get_suvr_near_classification(dict::Dict, suvr_field::Symbol, date_field::Symbol, ref_dates::Dict{Int, Date}; max_months=12)
#    suvr_map = Dict{Int, Vector{Float64}}()
#    used_ids = Int[]
#    for (rid, scans) in dict
#        if !haskey(ref_dates, rid); continue; end
#        target_date = ref_dates[rid]
#        close_scans = filter(scan -> abs(months_between(getfield(scan, date_field), target_date)) <= max_months, scans)
#        sorted = sort(close_scans, by = x -> abs(months_between(getfield(x, date_field), target_date)))
#        for scan in sorted
#            suvr = getfield(scan, suvr_field)
#            if isa(suvr, Vector{Float64}) && !isempty(suvr)
#                suvr_map[rid] = suvr
#                push!(used_ids, rid)
#                break
#            end
#        end
#    end
#    return suvr_map, used_ids
#end
#
#
#ab_suvr_map_12mo, _ = get_suvr_near_classification(ab_dict,  :ab_suvr,  :ab_date,  latest_tau_date)
#fdg_suvr_map_12mo, _ = get_suvr_near_classification(fdg_dict, :fdg_suvr, :fdg_date,
#    Dict(k => min(latest_tau_date[k], latest_ab_date[k]) for k in intersect(keys(latest_tau_date), keys(latest_ab_date))))
#
#id_ABn             = get_id(ab_data_neg)
#id_ABp_MTLn_NEOn   = get_id(aptn)
#id_ABp_MTLp_NEOn   = get_id(aptrans)
#id_ABp_MTLp_NEOp   = get_id(aptau)
#
#fdg_groups = Dict(
#    "ABn"             => filter(x -> haskey(fdg_suvr_map_12mo, x), id_ABn),
#    "ABp_MTLn_NEOn"   => filter(x -> haskey(fdg_suvr_map_12mo, x), id_ABp_MTLn_NEOn),
#    "ABp_MTLp_NEOn"   => filter(x -> haskey(fdg_suvr_map_12mo, x), id_ABp_MTLp_NEOn),
#    "ABp_MTLp_NEOp"   => filter(x -> haskey(fdg_suvr_map_12mo, x), id_ABp_MTLp_NEOp)
#)
#ab_groups = Dict(
#    "ABn"             => filter(x -> haskey(ab_suvr_map_12mo, x), id_ABn),
#    "ABp_MTLn_NEOn"   => filter(x -> haskey(ab_suvr_map_12mo, x), id_ABp_MTLn_NEOn),
#    "ABp_MTLp_NEOn"   => filter(x -> haskey(ab_suvr_map_12mo, x), id_ABp_MTLp_NEOn),
#    "ABp_MTLp_NEOp"   => filter(x -> haskey(ab_suvr_map_12mo, x), id_ABp_MTLp_NEOp)
#)

# ─── Braak 1 regions ─────────────────────────────────────────────────────────
cortical_braak = [filter(x -> x ∈ get_node_id.(cortex), b) for b in braak_stages]
braak_stages = [findall(x -> x ∈ br, get_node_id.(cortex)) for br in cortical_braak]
for br in braak_stages
    filter!(i -> !occursin("Hippocampus", cortex_labels[i]), br)
end
braak1 = braak_stages[1]

# ─── Simulation and aggregation ──────────────────────────────────────────────
function simulate_tau_spread(pet_vector::Vector{Float64}; initial=0.1, pars=[0.7, 0.7*0.02, 0.7*0.2], d=10.0, tspan=(0., 25.))
    L, _, _ = get_laplacian()
    La = activity_laplacian(L, d .* pet_vector)
    f! = (du, u, p, t; L=La) -> du .= -p[1]*L*u .+ p[2] .- p[3].*u
    sol = solve(ODEProblem(f!, fill(initial, size(L, 1)), tspan, pars), Tsit5(), saveat=0.1, abstol=1e-10, reltol=1e-10)
    return sol.u[end]
end

function get_braak1_values(group_ids, suvr_map)
    Dict(g => [mean(simulate_tau_spread(suvr_map[r])[braak1]) for r in group_ids[g] if haskey(suvr_map, r)] for g in groups)
end
function get_braak1_values2(suvr_dict)
    Dict(g => [mean(simulate_tau_spread(suvr)[braak1]) for suvr in suvr_dict[g] ] for g in keys(suvr_dict))
end

#braak1_fdg = get_braak1_values(fdg_groups, fdg_suvr_map_12mo)
#braak1_ab  = get_braak1_values(ab_groups,  ab_suvr_map_12mo)
#ab_suvr

groups = ["ABn", "ABp_MTLn_NEOn", "ABp_MTLp_NEOn", "ABp_MTLp_NEOp"]
braak1_ab = get_braak1_values2(ab_suvr)
braak1_fdg = get_braak1_values2(fdg_suvr)

function plot_pet_class_distributions(data::Dict{String, Vector{Float64}}, file::String)
    fig = Figure(resolution = (900, 600))
    ax = Axis(fig[1, 1], xlabel = "PET classification", ylabel = "Predicted entorhinal seeding")

    colors = [RGBAf(0.4, 0.6, 0.8, 1.0), RGBAf(0.95, 0.65, 0.2, 1.0), RGBAf(0.8, 0.3, 0.3, 1.0), RGBAf(0.5, 0.4, 0.8, 1.0)]

    for (i, g) in enumerate(groups)
        boxplot!(ax, fill(i, length(data[g])), data[g], color = colors[i])
        scatter!(ax, fill(i, length(data[g])), data[g], color = RGBAf(0, 0, 0, 0.3), markersize = 4)
    end

    ax.xticks = (1:4, ["Aβ⁻", "Aβ⁺𝛕MTL⁻𝛕NEO⁻", "Aβ⁺𝛕MTL⁺𝛕NEO⁻", "Aβ⁺𝛕MTL⁺𝛕NEO⁺"])
    ax.xlabelsize = 36
    ax.ylabelsize = 36
    ax.xticklabelsize = 21
    ax.yticklabelsize = 34

    # Significance stars
    comparisons = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
    y_max = maximum(reduce(vcat, values(data)))
    y_step = 0.035 * y_max
    y_start = y_max
    display(comparisons)

    for (i, (g1, g2)) in enumerate(comparisons)
        x1, x2 = g1, g2
        d1, d2 = groups[x1], groups[x2]
        pval = pvalue(UnequalVarianceTTest(data[d1], data[d2])) * length(comparisons)
        mark = pval < 0.001 ? "***" : pval < 0.01 ? "**" : pval < 0.05 ? "*" : "n.s."
        ypos = y_start + (i - 1) * y_step
        lines!(ax, [x1, x1, x2, x2], [ypos - 0.002, ypos, ypos, ypos - 0.002], color=:black, linewidth=3)
        fs = mark == "n.s." ? 36 : 52
        offset = mark == "n.s." ? -y_step/5 : -y_step
        text!(ax, mark, position = ((x1 + x2)/2, ypos + offset), align = (:center, :bottom), fontsize = fs)
    end

    save("$(file).png", fig)
    save("$(file).pdf", fig)
end

# Plot FDG and Aβ PET class predictions
#plot_pet_class_distributions(braak1_fdg, "visualisation/difference_classification/braak1_fdg_petclass")
#plot_pet_class_distributions(braak1_ab,  "visualisation/difference_classification/braak1_ab_petclass")

# Print Welch test summaries
println("\n=== Welch's t-tests for FDG PET classifications ===")
for (i, g1) in enumerate(groups), j in i+1:length(groups)
    println("$(groups[i]) vs $(groups[j]): ", UnequalVarianceTTest(braak1_fdg[groups[i]], braak1_fdg[groups[j]]))
end

println("\n=== Welch's t-tests for Aβ PET classifications ===")
for (i, g1) in enumerate(groups), j in i+1:length(groups)
    println("$(groups[i]) vs $(groups[j]): ", UnequalVarianceTTest(braak1_ab[groups[i]], braak1_ab[groups[j]]))
end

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
    groups = ["ABn", "ABp_MTLn_NEOn", "ABp_MTLp_NEOn", "ABp_MTLp_NEOp"]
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
plot_pet_class_distributions(braak1_fdg, "visualisation/difference_classification/braak1_fdg_petclass")
save_welch_tests(braak1_fdg,               "visualisation/difference_classification/braak1_fdg_petclass")

plot_pet_class_distributions(braak1_ab,  "visualisation/difference_classification/braak1_ab_petclass")
save_welch_tests(braak1_ab,                "visualisation/difference_classification/braak1_ab_petclass")
