using CSV, DataFrames, Statistics, GLM, PrettyTables, HypothesisTests, CategoricalArrays, Printf
using DifferentialEquations, DrWatson, Connectomes, Dates, LinearAlgebra
using HypothesisTests  # for OneSampleTTest / EqualVarianceTTest
using Statistics    # for mean, etc.
using GLMakie
include(projectdir("helpers/functions.jl"))
neighbour_normalize = true
tau_PVC = false
FBP_only=true
include(projectdir("helpers/read_data.jl"))
include(projectdir("helpers/braak-regions.jl"))
include(projectdir("helpers/process_HABS_dataframes.jl"))
import .process_HABS_dataframes: HABS_tau_dataframe
include(projectdir("helpers/read_L.jl"))
import .Read_L: get_laplacian
_, L_labels, L_hemi, cortex = get_laplacian()

const INCLUDE_APOE4     = true
const INCLUDE_EDUCATION = false
const INCLUDE_AGE       = true
const INCLUDE_SEX       = true
const INCLUDE_YEARS_BL  = false
const INCLUDE_DIAGNOSIS = false
const SPLIT_GROUPS = true  # for diagnosis stratification plot
const USE_BASELINE_PET = false  # for diagnosis stratification plot

# HABS DATASET
# Build tau-centered dataset
df_habs = HABS_tau_dataframe(USE_BASELINE_PET)
df_habs.Diagnosis = categorical(df_habs.Diagnosis; levels=["CN", "MCI", "AD"])
df_habs.Sex = categorical(df_habs.Sex; levels=["Female", "Male"])
df_habs.APOE4_status = categorical(df_habs.APOE4_status, levels=["APOE4-", "APOE4+"])
df_habs.APOE4 = ifelse.(df_habs.APOE4_status .== "APOE4+", 1, 0)  # just for summarise demographics to work
df_habs.Centiloids .= -1.  # also just to make summarise demographics to work


# Select latest scans (HABS are cognitively normal)
if USE_BASELINE_PET
    ab_df_habs = unique(sort(df_habs[.!ismissing.(df_habs.ab_suvr), :], [:RID, :tau_date], rev = [false,true]), :RID)
    fdg_df_habs = unique(sort(df_habs[.!ismissing.(df_habs.fdg_suvr), :], [:RID, :tau_date], rev=[false,true]), :RID)
else
    ab_df_habs = unique(sort(df_habs[.!ismissing.(df_habs.ab_suvr), :], [:RID, :tau_date], rev = [false,true]), :RID)
    fdg_df_habs = unique(sort(df_habs[.!ismissing.(df_habs.fdg_suvr), :], [:RID, :tau_date], rev=[false,true]), :RID)
end


# ADNI DATASET
# Load base demographics file
demo_df = CSV.read(projectdir("data", "adni_merge.csv"), DataFrame)
rename!(demo_df, Dict(:PTEDUCAT => :Education))
cent_df = CSV.read(projectdir("data/PET-Data/UCBERKELEY_AMY_6MM_29Nov2024.csv"), DataFrame)
demo_df = leftjoin(demo_df, cent_df[:, [:RID, :CENTILOIDS]], on=:RID)
rename!(demo_df, Dict(:CENTILOIDS => :Centiloids))
rename!(demo_df, Dict(:Years_bl => :YearsSinceBaseline))
rename!(demo_df, Dict(:AGE => :Age_bl))
demo_df.AGE = demo_df.Age_bl .+ demo_df.YearsSinceBaseline  # :Age is originally age at baseline, we change it to age at scan
println(names(demo_df))

# Create binary APOE4 status
demo_df = filter(:APOE4 => x -> !ismissing(x), demo_df)
demo_df.APOE4_status = ifelse.(demo_df.APOE4 .== 0, "APOE4−", "APOE4+")
demo_df.APOE4_status = categorical(demo_df.APOE4_status, levels=["APOE4−", "APOE4+"])

# Process PET data
ab_dict = convert_adni_dataset_to_dict(ab_data_all)
ab_dict = smooth_all_suvrs(ab_dict,L_labels,L_hemi; suvr_field=:ab_suvr, date_field=:ab_date)
fdg_dict = parse_fdg_folder("data/FDG_all_subjects")
fdg_dict = filter_fdg_by_cortical_nodes(fdg_dict, cortical_nodes)
fdg_dict = smooth_all_suvrs(fdg_dict,L_labels,L_hemi, suvr_field=:fdg_suvr, date_field=:fdg_date)

# Build tau-centered dataset
df_adni = build_tau_centered_dataset(tau_data_all, ab_dict, demo_df, fdg_data=fdg_dict, use_baseline_PET=USE_BASELINE_PET)
df_adni.Diagnosis = categorical(df_adni.Diagnosis; levels=["CN", "MCI", "AD"])
df_adni = leftjoin(df_adni, select(demo_df, [:RID, :APOE4_status]), on=:RID)
df_adni = leftjoin(df_adni, select(demo_df, [:RID, :YearsSinceBaseline]), on=:RID)

# Select earliest scans
if USE_BASELINE_PET
    ab_df_adni = unique(sort(df_adni[.!ismissing.(df_adni.ab_suvr), :], [:RID, :tau_date], rev = [false,true]), :RID)
    fdg_df_adni = unique(sort(df_adni[.!ismissing.(df_adni.fdg_suvr), :], [:RID, :tau_date], rev=[false,true]), :RID)
else
    ab_df_adni = unique(sort(df_adni[.!ismissing.(df_adni.ab_suvr), :], [:RID, :ab_date]), :RID)
    fdg_df_adni = unique(sort(df_adni[.!ismissing.(df_adni.fdg_suvr), :], [:RID, :fdg_date]), :RID)
end

# Define Braak stages
cortical_braak = [filter(x -> x ∈ get_node_id.(cortex), b) for b in braak_stages]
braak_stages = [findall(x -> x ∈ br, get_node_id.(cortex)) for br in cortical_braak]
for br in braak_stages
    filter!(i -> !occursin("Hippocampus", cortex_labels[i]), br)
end
braak_stages[1]

# store the average entorhinal cortex empirical tau for our tau datasets we are regressing on to see how different they are
ab_adni = []
ab_habs = []

fdg_adni = []
fdg_habs = []

# adni
for i in 1:nrow(ab_df_adni)
    push!(ab_adni, mean(ab_df_adni[i,:tau_suvr][braak_stages[1]]))
end
for i in 1:nrow(fdg_df_adni)
    push!(fdg_adni, mean(fdg_df_adni[i,:tau_suvr][braak_stages[1]]))
end
# HABS
for i in 1:nrow(ab_df_habs)
    push!(ab_habs, mean(ab_df_habs[i,:tau_suvr][braak_stages[1]]))
end
for i in 1:nrow(fdg_df_habs)
    push!(fdg_habs, mean(fdg_df_habs[i,:tau_suvr][braak_stages[1]]))
end


"""
    compare_distributions(x, y;
        labels   = ["x", "y"],
        title    = "Distribution Comparison",
        savepath = "dist_comparison.png")

Draw side-by-side boxplots of `x` vs. `y` (two calls to `boxplot!`),
save the figure to `savepath`, and return an `EqualVarianceTTest`.
"""
function compare_distributions(
    x::AbstractVector,
    y::AbstractVector;
    labels   = ["x", "y"],
    title    = "Distribution Comparison",
    savepath = "dist_comparison.png",
)
    @assert length(labels) == 2 "Must supply exactly two labels"

    # 1) Coerce to Float64
    x_vals = Float64.(x)
    y_vals = Float64.(y)

    # 2) Create figure + axis
    fig = Figure(resolution = (700, 500))
    ax  = Axis(fig[1, 1];
        title        = title,
        ylabel       = "Value",
        xticksize    = 25,
        yticksize    = 25,
        xgridvisible = false,
    )

    # 3) Draw two boxplots at x=1 and x=2
    for (i, vals) in enumerate((x_vals, y_vals))
        boxplot!(
            ax,
            fill(i, length(vals)),   # all x-positions = i
            vals;
            show_notch        = true,
            show_outliers     = true,
            whiskerwidth      = 0.3,
            whiskerlinewidth  = 1.2,
            mediancolor       = :black,
            medianlinewidth   = 2.0,
            width             = 0.6,
            strokewidth       = 0.0,
            #fillcolor         = RGBAf(0.2 + 0.3*i, 0.5, 0.8 - 0.3*i, 0.6)
        )
    end

    # 4) Label the ticks
    ax.xticks = ([1, 2], labels)

    # 5) Save the figure
    save(savepath, fig)

    # 6) Run & return t-test
    return EqualVarianceTTest(x_vals, y_vals)
end


"""
    compare_distributions_hist(x, y;
        labels   = ["x", "y"],
        title    = "Distribution Comparison",
        savepath = "dist_comparison_hist.png",
        bins     = 30)

Overlay two semi-transparent histograms of `x` and `y` on the same axis,
run an equal-variance t-test, save the figure, and return the test object.
"""
function compare_distributions_hist(
    x::AbstractVector,
    y::AbstractVector;
    labels   = ["x", "y"],
    title    = "Distribution Comparison",
    savepath = "dist_comparison_hist.png",
    bins     = 30,
)
    @assert length(labels) == 2 "Need exactly two labels"

    # 1) coerce data
    xv = Float64.(x)
    yv = Float64.(y)

    # 2) make Figure & Axis (use size=, not resolution=)
    fig = Figure(size = (800, 500))
    ax  = Axis(fig[1, 1];
        title    = title,
        xlabel   = "Value",
        ylabel   = "Count",
        xlabelsize   = 30,
        ylabelsize   = 30,
        xticksize = 20,
        yticksize = 20,
        xticklabelsize = 25,
        yticklabelsize = 25,
        titlesize = 32
        # no `legend=` here
    )

    # 3) overlay two histograms
    hist!(
        ax, xv;
        bins         = bins,
        color        = (:steelblue, 0.5),
        label        = labels[1],
        normalization = :none,
    )
    hist!(
        ax, yv;
        bins         = bins,
        color        = (:tomato, 0.5),
        label        = labels[2],
        normalization = :none,
    )

    # 4) add legend properly
    axislegend(ax; position = :rt, labelsize=30)

    # 5) save
    save(savepath, fig)

    # 6) t-test
    return ApproximateTwoSampleKSTest(xv, yv)
end

compare_distributions(ab_adni, ab_habs, labels=["ADNI entorhinal tau", "HABS entorhinal tau"], title="Aβ-based regression", savepath=projectdir("visualisation/exp_tau_distributions/ab_tau.png"))
compare_distributions(fdg_adni, fdg_habs, labels=["ADNI entorhinal tau", "HABS entorhinal tau"], title="FDG-based regression", savepath=projectdir("visualisation/exp_tau_distributions/fdg_tau.png"))

ab_result = compare_distributions_hist(ab_adni, ab_habs, labels=["ADNI entorhinal tau PET", "HABS entorhinal tau PET"], title="Aβ-based regression cohort", savepath=projectdir("visualisation/exp_tau_distributions/ab_tau_hist.png"))
fdg_result = compare_distributions_hist(fdg_adni, fdg_habs, labels=["ADNI entorhinal tau PET", "HABS entorhinal tau PET"], title="FDG-based regression cohort", savepath=projectdir("visualisation/exp_tau_distributions/fdg_tau_hist.png"))

# 2) open a file and print the test result into it
open(projectdir("visualisation/exp_tau_distributions/t_test_ab.txt"), "w") do io
    # this will pretty-print the full test summary
    println(io, ab_result)
    # if you want more control you can do, e.g.:
    # @printf(io, "t = %.3f, df = %.1f, p = %.3g\n", test.t, test.df, test.pvalue)
end
# 2) open a file and print the test result into it
open(projectdir("visualisation/exp_tau_distributions/t_test_fdg.txt"), "w") do io
    # this will pretty-print the full test summary
    println(io, fdg_result)
    # if you want more control you can do, e.g.:
    # @printf(io, "t = %.3f, df = %.1f, p = %.3g\n", test.t, test.df, test.pvalue)
end
