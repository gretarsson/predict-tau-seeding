#!/usr/bin/env julia --project

using CSV, DataFrames, Statistics, HypothesisTests, GLMakie, Connectomes, CategoricalArrays, DrWatson
include(projectdir("helpers/read_L.jl"))
include(projectdir("helpers/braak-regions.jl"))
include(projectdir("helpers/functions.jl"))
neighbour_normalize=true
tau_PVC = false
FBP_only = true
include(projectdir("helpers/read_data.jl"))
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
df = build_tau_centered_dataset(tau_data_all, ab_dict, demo_df, fdg_data=fdg_dict, use_baseline_PET=USE_BASELINE_PET)
df.Diagnosis = categorical(df.Diagnosis; levels=["CN", "MCI", "AD"])
df = leftjoin(df, select(demo_df, [:RID, :APOE4_status]), on=:RID)
df = leftjoin(df, select(demo_df, [:RID, :YearsSinceBaseline]), on=:RID)

# Select earliest scans
if USE_BASELINE_PET
    ab_df = unique(sort(df[.!ismissing.(df.ab_suvr), :], [:RID, :tau_date], rev = [false,true]), :RID)
    fdg_df = unique(sort(df[.!ismissing.(df.fdg_suvr), :], [:RID, :tau_date], rev=[false,true]), :RID)
else
    ab_df = unique(sort(df[.!ismissing.(df.ab_suvr), :], [:RID, :ab_date]), :RID)
    fdg_df = unique(sort(df[.!ismissing.(df.fdg_suvr), :], [:RID, :fdg_date]), :RID)
end

# get predicted tau seeding value from computational model
compute_predictions!(ab_df, suvr_col=:ab_suvr, out_col =:Predicted_ab)
compute_predictions!(fdg_df, suvr_col=:fdg_suvr, out_col =:Predicted_fdg)

# Define Braak stages
#cortical_braak = [filter(x -> x ∈ get_node_id.(cortex), b) for b in braak_stages]
#braak_stages = [findall(x -> x ∈ br, get_node_id.(cortex)) for br in cortical_braak]
#for br in braak_stages
#    filter!(i -> !occursin("Hippocampus", cortex_labels[i]), br)
#end

function select_covariates(df::DataFrame, base_cols::Vector{Symbol})
    covariates = Symbol[]
    if INCLUDE_AGE;       push!(covariates, :Age); end
    if INCLUDE_SEX;       push!(covariates, :Sex); end
    if INCLUDE_EDUCATION; push!(covariates, :Education); end
    if INCLUDE_YEARS_BL; push!(covariates, :YearsSinceBaseline); end
    if INCLUDE_APOE4;     push!(covariates, :APOE4_status); end
    if INCLUDE_DIAGNOSIS; push!(covariates, :Diagnosis); end
    return dropmissing(select(df, vcat(base_cols, covariates)))
end
function generate_ylabels(pred_label::String)
    labels = [pred_label]
    if INCLUDE_AGE;       push!(labels, "Age"); end
    if INCLUDE_SEX;       push!(labels, "Sex: M"); end
    if INCLUDE_EDUCATION;       push!(labels, "Educ"); end
    if INCLUDE_YEARS_BL;       push!(labels, "Years bl"); end
    if INCLUDE_APOE4;     push!(labels, "APOE4+"); end
    if INCLUDE_DIAGNOSIS
        push!(labels, "Dx: MCI")
        push!(labels, "Dx: AD")
    end
    return labels
end


# create equation
ab_df_conf_dx = select_covariates(ab_df, [:tau_suvr, :Predicted_ab, :Diagnosis])
fdg_df_conf_dx = select_covariates(fdg_df, [:tau_suvr, :Predicted_fdg, :Diagnosis])
ab_df = select(ab_df_conf_dx, Not(:Diagnosis))
fdg_df = select(fdg_df_conf_dx, Not(:Diagnosis))

# remove subjects without confounder data
#fdg_df = dropmissing(select(fdg_df, [:tau_suvr, :Predicted_fdg, :Age, :Education, :Sex, :APOE4, :Diagnosis]))

# --- Choose stage ---
stage = 1  # set to 2 for Braak stage 2
cortical_braak = [filter(x -> x ∈ get_node_id.(cortex), b) for b in braak_stages]
braak_stages = [findall(x -> x ∈ br, get_node_id.(cortex)) for br in cortical_braak]  # list of indices for stage 1, stage 2, etc...
# Remove hippocampus (off-target binding)
for br in braak_stages
    filter!(i -> !occursin("Hippocampus", cortex_labels[i]), br)
end
braak_stage = braak_stages[stage]

# --- Filter for FDG entries with all needed data ---
df = dropmissing(select(fdg_df, [:tau_suvr, :Predicted_fdg]))
observed = [mean(x[braak_stage]) for x in df.tau_suvr]
predicted = [mean(x[braak_stage]) for x in df.Predicted_fdg]

# --- Correlation test helper ---
function compute_p_value(pred::Vector, obs::Vector)
    result = CorrelationTest(obs, pred)
    return pvalue(result)
end

# --- Power via resampling ---
function resample_power(predictions, observations; n=116, reps=1000, alpha=0.05)
    N = length(predictions)
    count_significant = 0
    for _ in 1:reps
        idx = rand(1:N, n)
        pred_sample = predictions[idx]
        obs_sample = observations[idx]
        p = compute_p_value(pred_sample, obs_sample)
        if p < alpha
            count_significant += 1
        end
    end
    return count_significant / reps
end

function power_curve(pred, obs; range_n=20:20:length(pred), reps=10000, alpha=0.05)
    return [(n, resample_power(pred, obs; n=n, reps=reps, alpha=alpha)) for n in range_n]
end

# --- Run power analysis ---
curve = power_curve(predicted, observed; reps=100000)
ns = first.(curve)
powers = last.(curve)

# --- Plot ---
fig = Figure(fontsize=26)
linewidth=9
ax = Axis(fig[1, 1],
    xlabel="Sample size",
    ylabel="Statistical power",
    title="",
    yticks=(0:0.25:1, string.(0:0.25:1))
)
ylims!(ax, 0, 1)
lines!(ax, ns, powers, linewidth=linewidth, color=:steelblue)
vlines!(ax, [116], color=:red, linewidth=linewidth / 2, linestyle=:dash, label="HABS cohort size")
if stage == 1
    axislegend(ax; position=:rb)
end
save("visualisation/statistical_power/statistical_power_FDG_stage$(stage).png", fig)
save("visualisation/statistical_power/statistical_power_FDG_stage$(stage).pdf", fig)

# --- Power at key points ---
power_at_116 = resample_power(predicted, observed; n=116, reps=100000)
power_at_N = resample_power(predicted, observed; n=length(predicted), reps=100000)
println("Estimated power at n = 116: ", round(power_at_116, digits=3))
println("Estimated power at full sample (n = $(length(predicted))): ", round(power_at_N, digits=3))
