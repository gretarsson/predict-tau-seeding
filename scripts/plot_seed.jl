using DrWatson
using ColorSchemes, Colors
using Random, GLMakie
using StatsBase
using ProgressMeter
Random.seed!(123);
distinct_colors = ColorScheme(distinguishable_colors(10, transform=protanopic));
distinct_colors = colorschemes[:tol_light];
neighbour_normalize = true;
tau_PVC = false;
FBP_only = true
include(projectdir("helpers/read_data.jl"));
include(projectdir("helpers/null_functions.jl"));
include(projectdir("helpers/plot_seed_function.jl"));
include(projectdir("helpers/functions.jl"));
use_earliest=false
include(projectdir("helpers/process_HABS.jl"))
include(projectdir("helpers/process_HABS_average.jl"))
include(projectdir("helpers/process_HABS_classified.jl"))
include(projectdir("helpers/pet_by_diagnosis.jl"))
include(projectdir("helpers/ab-tau_groups.jl"))
include(projectdir("helpers/ab-tau_groups_12mo.jl"))
include(projectdir("helpers/pet_by_biomarker.jl"));
#=
Here we plot a 3D heatmap of the brain showing the 
predicted seeding regions using AB/FDG under different statuses 
=#
# ------- PROCESS HABS DATA --------------
AvgFDG_HABS = vec(mean(AvgSUVR_mats["FDG"],dims=2))
AvgAB_HABS = vec(mean(AvgSUVR_mats["PIB"],dims=2))
FDG_Apos_HABS = vec(mean(FDG_SUVR["Apos"],dims=2))
FDG_Aneg_HABS = vec(mean(FDG_SUVR["Aneg"],dims=2))
PIB_Apos_HABS = vec(mean(PIB_SUVR["Apos"],dims=2))
PIB_Aneg_HABS = vec(mean(PIB_SUVR["Aneg"],dims=2))
# ------------------------------------------------------

# -------- MODELING PARAMETERS ------------------
ds = [5.0]  # impact of activity on spreading
M = 2;  # number of null iterations


# ------- PICK THE PET DATA ---------------
# ========================================
# PET BY DIAGNOSIS (ADNI) — FDG ONLY (colobar - 0.08--0.122)
# ========================================
#PETs = [
#    group_avg_suvrs["FDG_ALL"],
#    fdg_avg["CN"],
#    fdg_avg["MCI"],
#    fdg_avg["AD"]
#]
#folders = [
#    "DIAGNOSIS_FDG_ALL",
#    "DIAGNOSIS_FDG_CN",
#    "DIAGNOSIS_FDG_MCI",
#    "DIAGNOSIS_FDG_AD"
#]

# ========================================
# PET BY DIAGNOSIS (ADNI) — AB ONLY (colorbar - 0.08--0.122)
# ========================================
#PETs = [
#    group_avg_suvrs["AB_ALL"],
#    ab_avg["CN"],
#    ab_avg["MCI"],
#    ab_avg["AD"]
#]
#folders = [
#    "DIAGNOSIS_AB_ALL",
#    "DIAGNOSIS_AB_CN",
#    "DIAGNOSIS_AB_MCI",
#    "DIAGNOSIS_AB_AD"
#]


# ========================================================================
# PET CLASSIFICATIONS (SCANS WITHIN 12 MONTHS OF CLASSIFICATION, ADNI) — FDG (colorbar - 0.08-0.122)
# ========================================================================
#PETs = [
#    mean(fdg_suvr["ABn"]),
#    mean(fdg_suvr["ABp_MTLn_NEOn"]),
#    mean(fdg_suvr["ABp_MTLp_NEOn"]),
#    mean(fdg_suvr["ABp_MTLp_NEOp"])
#]
#folders = [
#    "12moPETCLASS_FDG_ABn",
#    "12moPETCLASS_FDG_ABp_MTLn_NEOn",
#    "12moPETCLASS_FDG_ABp_MTLp_NEOn",
#    "12moPETCLASS_FDG_ABp_MTLp_NEOp"
#]
#
# ========================================================================
# PET CLASSIFICATIONS (SCANS WITHIN 12 MONTHS OF CLASSIFICATION, ADNI) — AB  (colorbar - 0.08-0.122)
# ========================================================================
#PETs = [
#    mean(ab_suvr["ABn"]),
#    mean(ab_suvr["ABp_MTLn_NEOn"]),
#    mean(ab_suvr["ABp_MTLp_NEOn"]),
#    mean(ab_suvr["ABp_MTLp_NEOp"])
#]
#folders = [
#    "12moPETCLASS_AB_ABn",
#    "12moPETCLASS_AB_ABp_MTLn_NEOn",
#    "12moPETCLASS_AB_ABp_MTLp_NEOn",
#    "12moPETCLASS_AB_ABp_MTLp_NEOp"
#]

# ========================================================================
# PET FROM HABS (AVERAGE)
# ========================================================================
#PETs = [AvgFDG_HABS, AvgAB_HABS]
#folders = ["HABS_AVG_FDG", "HABS_AVG_AB"]

# ========================================================================
# PET FROM HABS (PET CLASSIFICATION)
# ========================================================================
PETs = [FDG_Apos_HABS, FDG_Aneg_HABS,PIB_Apos_HABS,PIB_Aneg_HABS]
folders = ["HABS_FDG_ABp", "HABS_FDG_ABn","HABS_AB_ABn","HABS_AB_ABp"]

# PLOT SEEDING PREDICTIONS AND NULL HYPOTHESIS TESTING
@showprogress for i in eachindex(PETs)
    plot_seed(PETs[i],folders[i];M=M,normalize_weights=false,normalize_L=false,printout=false,ds=ds,pars=(1.) .* [1.,0.02,0.2],initial=0.1) 
end

