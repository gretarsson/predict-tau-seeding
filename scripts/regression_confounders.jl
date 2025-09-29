using CSV, DataFrames, Statistics, GLM, PrettyTables, HypothesisTests, CategoricalArrays, Printf
using DifferentialEquations, DrWatson, Connectomes, Dates
include(projectdir("helpers/functions.jl"))
neighbour_normalize = true
tau_PVC = false
FBP_only=true
include(projectdir("helpers/read_data.jl"))
include(projectdir("helpers/braak-regions.jl"))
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

# Run computational prediction
compute_predictions!(ab_df, suvr_col=:ab_suvr, out_col=:Predicted_ab)
compute_predictions!(fdg_df, suvr_col=:fdg_suvr, out_col=:Predicted_fdg)

# Define Braak stages
cortical_braak = [filter(x -> x ∈ get_node_id.(cortex), b) for b in braak_stages]
braak_stages = [findall(x -> x ∈ br, get_node_id.(cortex)) for br in cortical_braak]
for br in braak_stages
    filter!(i -> !occursin("Hippocampus", cortex_labels[i]), br)
end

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
ab_df_conf = select(ab_df_conf_dx, Not(:Diagnosis))
fdg_df_conf = select(fdg_df_conf_dx, Not(:Diagnosis))
ylabels_ab = generate_ylabels("Aβ-Pred")
ylabels_fdg = generate_ylabels("FDG-Pred")
# diagnosis vector for plotting
# match RID rows before they were dropped
ab_diag_vec  = string.(vec(ab_df_conf_dx.Diagnosis))
fdg_diag_vec = string.(vec(fdg_df_conf_dx.Diagnosis))
groups = ["CN", "MCI", "AD", "All"]

# Simple regression
run_simple_regression(select(ab_df_conf, [:tau_suvr, :Predicted_ab]), braak_stages[1], "visualisation/pred_vs_obs_ADNI/AB_SIMPLE_stage1")
run_simple_regression(select(ab_df_conf, [:tau_suvr, :Predicted_ab]), braak_stages[2], "visualisation/pred_vs_obs_ADNI/AB_SIMPLE_stage2")
run_simple_regression(select(fdg_df_conf, [:tau_suvr, :Predicted_fdg]), braak_stages[1], "visualisation/pred_vs_obs_ADNI/FDG_SIMPLE_stage1")
run_simple_regression(select(fdg_df_conf, [:tau_suvr, :Predicted_fdg]), braak_stages[2], "visualisation/pred_vs_obs_ADNI/FDG_SIMPLE_stage2")

# Multiple regression
run_multiple_regression(ab_df_conf, braak_stages[1], "visualisation/pred_vs_obs_ADNI/AB_MULTIPLE_stage1"; ylabels=ylabels_ab, diagnosis_vec=ab_diag_vec, split_groups=SPLIT_GROUPS, groups=groups)
run_multiple_regression(ab_df_conf, braak_stages[2], "visualisation/pred_vs_obs_ADNI/AB_MULTIPLE_stage2"; ylabels=ylabels_ab, diagnosis_vec=ab_diag_vec, split_groups=SPLIT_GROUPS, groups=groups)
run_multiple_regression(fdg_df_conf, braak_stages[1], "visualisation/pred_vs_obs_ADNI/FDG_MULTIPLE_stage1"; ylabels=ylabels_fdg, diagnosis_vec=fdg_diag_vec, split_groups=SPLIT_GROUPS, groups=groups)
run_multiple_regression(fdg_df_conf, braak_stages[2], "visualisation/pred_vs_obs_ADNI/FDG_MULTIPLE_stage2"; ylabels=ylabels_fdg, diagnosis_vec=fdg_diag_vec, split_groups=SPLIT_GROUPS, groups=groups)


# define dataframes to get demographics for the analysis
ab_df_demo = dropmissing(select(ab_df, [:tau_suvr, :Predicted_ab, :Age, :Diagnosis, :Sex, :Education, :Centiloids, :APOE4, :APOE4_status, :YearsSinceBaseline]))
fdg_df_demo = dropmissing(select(fdg_df, [:tau_suvr, :Predicted_fdg, :Age, :Diagnosis, :Sex, :Education, :Centiloids, :APOE4, :APOE4_status, :YearsSinceBaseline]))


# DEMOGRAPHICS
println("AB MULTIPLE STAGE 1:")
display(summarize_demographics(ab_df_demo))
println("\nFDG MULTIPLE STAGE 1:")
display(summarize_demographics(fdg_df_demo))

# Demographics table
latex_str = make_latex_table(Dict(
    "FDG" => summarize_demographics(fdg_df_demo),
    "AB"  => summarize_demographics(ab_df_demo)
))
println(latex_str)
write("visualisation/pred_vs_obs_ADNI/demographics.txt", latex_str)



# LOOKING INTO GROUPS
groups = ["CN", "MCI", "AD"]
groups = ["CN", "MCI", "AD", "CN-MCI"]

tracers = Dict("FDG" => (df=fdg_df_demo, pred_col=:Predicted_fdg),
               "AB"  => (df=ab_df_demo,  pred_col=:Predicted_ab))

for group in groups
    for (tracer, info) in tracers
        println("\nRunning $tracer regression for $group only")

        # 1) filter by diagnosis
        #sub_df = info.df[.!ismissing.(info.df.Diagnosis) .&& info.df.Diagnosis .== group, :]
        sub_df = info.df[.!ismissing.(info.df.Diagnosis) .&&
                 (group == "CN-MCI" ? in.(info.df.Diagnosis, Ref(["CN", "MCI"])) : info.df.Diagnosis .== group), :]



        # 0) make sure folder exists
        group_dir = joinpath("visualisation", "pred_vs_obs_ADNI", group)
        isdir(group_dir) || mkpath(group_dir)

        # 2) simple regression
        simple = dropmissing(select(sub_df, [:tau_suvr, info.pred_col]))
        run_simple_regression(simple, braak_stages[1],
            "visualisation/pred_vs_obs_ADNI/$group/$(tracer)_SIMPLE_stage1_$group")
        run_simple_regression(simple, braak_stages[2],
            "visualisation/pred_vs_obs_ADNI/$group/$(tracer)_SIMPLE_stage2_$group")

        # 3) multiple regression (with optional APOE4)
        multi = select_covariates(sub_df, [:tau_suvr, info.pred_col])
        ylabels = generate_ylabels(tracer)

        run_multiple_regression(multi, braak_stages[1],
            "visualisation/pred_vs_obs_ADNI/$group/$(tracer)_MULTIPLE_stage1_$group"; ylabels=ylabels)
        run_multiple_regression(multi, braak_stages[2],
            "visualisation/pred_vs_obs_ADNI/$group/$(tracer)_MULTIPLE_stage2_$group")

        # 4) demographics
        demo_cols = [:tau_suvr, info.pred_col, :Age, :Diagnosis, :Sex, :Education, :Centiloids, :APOE4]
        demo_df = dropmissing(select(sub_df, demo_cols))
        println("Demographics for $tracer $group:")
        display(summarize_demographics(demo_df))
    end
end
