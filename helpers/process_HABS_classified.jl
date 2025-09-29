#!/usr/bin/env julia --project

using CSV, DataFrames, Dates
using Statistics

# --- Load paired SUVR matrices for PET-Tau matches ---
include(projectdir("helpers/process_HABS_pairs.jl"))  # provides: mat_FDG, mat_tau_FDG, ids_FDG, mat_PIB, mat_tau_PIB, ids_PIB
# --- Load structural connectome labels ---
include(projectdir("helpers/Read_L.jl")); import .Read_L: get_laplacian
include(projectdir("helpers/functions.jl"))


L, L_labels, L_hemi = get_laplacian()

nROIs = length(L_labels)

# --- Composite ROI definitions ---
const TAU_ROIS = ("entorhinal", "inferiortemporal", "middletemporal", "fusiform", "amygdala")
const AB_ROIS  = ("precuneus", "posteriorcingulate", "anteriorcingulate",
                  "lateralorbitofrontal", "medialorbitofrontal",
                  "rostralmiddlefrontal", "superiortemporal", "inferiorparietal")

# helper: get indices for given ROI list
function roi_inds(rois)
    inds = Int[]
    for roi in rois, hemi in ("left","right")
        idx = findfirst(k -> begin
            raw = L_labels[k]
            base = occursin('-', raw) ? split(raw, '-', limit=2)[end] : raw
            lowercase(base)==lowercase(roi) && L_hemi[k]==hemi
        end, 1:nROIs)
        if idx === nothing
            # fallback: substring anywhere in base label
        if idx === nothing
            idx = findfirst(k -> begin
                raw = L_labels[k]
                base = occursin('-', raw) ? split(raw, '-', limit=2)[end] : raw
                occursin(lowercase(roi), lowercase(base)) && L_hemi[k]==hemi
            end, 1:nROIs)
        end
        end
        if idx === nothing
            error("ROI '$roi' not found for hemisphere '$hemi'.")
        end
        push!(inds, idx)
    end
    return inds
end

tau_idx = roi_inds(TAU_ROIS)
ab_idx  = roi_inds(AB_ROIS)

# --- Compute global composites ---
# For FDG-Tau subjects
nFDG = length(ids_FDG)
global_tau_FDG   = [mean(mat_tau_FDG[tau_idx, j]) for j in 1:nFDG]
# For PIB-Tau subjects
nPIB = length(ids_PIB)
global_ab_PIB    = [mean(mat_PIB[ab_idx, j])      for j in 1:nPIB]
global_tau_PIB   = [mean(mat_tau_PIB[tau_idx, j]) for j in 1:nPIB]

# --- Thresholds for positivity ---
const TAU_THRESH = 1.30
const AB_THRESH  = 1.20

# --- FDG classification: need both FDG, Tau, AND AB → subjects = intersect(ids_FDG, ids_PIB)
common_ids = intersect(ids_FDG, ids_PIB)
# extract composites for those
tau_comp_common = [ global_tau_FDG[findfirst(ids_FDG .== id)] for id in common_ids ]
ab_comp_common  = [ global_ab_PIB[ findfirst(ids_PIB .== id)] for id in common_ids ]
# classify
isApos_c = ab_comp_common .>= AB_THRESH
isTpos_c = tau_comp_common .>= TAU_THRESH
AnegTneg_c = common_ids[.!isApos_c .&& .!isTpos_c]
AposTneg_c = common_ids[ isApos_c .&& .!isTpos_c]
AnegTpos_c = common_ids[.!isApos_c .&&  isTpos_c]
AposTpos_c = common_ids[ isApos_c .&&  isTpos_c]

# --- PIB classification: need only PIB and Tau → subjects = ids_PIB
# classify
isApos_p = global_ab_PIB  .>= AB_THRESH
isTpos_p = global_tau_PIB .>= TAU_THRESH
AnegTneg_p = ids_PIB[.!isApos_p .&& .!isTpos_p]
AposTneg_p = ids_PIB[ isApos_p .&& .!isTpos_p]
AnegTpos_p = ids_PIB[.!isApos_p .&&  isTpos_p]
AposTpos_p = ids_PIB[ isApos_p .&&  isTpos_p]

# helper to subset a matrix by ids
subset_mat(mat, src_ids, sel_ids) = mat[:, findall(id->id in sel_ids, src_ids)]

# --- Build FDG matrices for each common group ---
mat_FDG_AnegTneg     = subset_mat(mat_FDG,     ids_FDG, AnegTneg_c)
mat_tau_FDG_AnegTneg = subset_mat(mat_tau_FDG, ids_FDG, AnegTneg_c)
mat_FDG_AposTneg     = subset_mat(mat_FDG,     ids_FDG, AposTneg_c)
mat_tau_FDG_AposTneg = subset_mat(mat_tau_FDG, ids_FDG, AposTneg_c)
mat_FDG_AnegTpos     = subset_mat(mat_FDG,     ids_FDG, AnegTpos_c)
mat_tau_FDG_AnegTpos = subset_mat(mat_tau_FDG, ids_FDG, AnegTpos_c)
mat_FDG_AposTpos     = subset_mat(mat_FDG,     ids_FDG, AposTpos_c)
mat_tau_FDG_AposTpos = subset_mat(mat_tau_FDG, ids_FDG, AposTpos_c)

# --- Build PIB matrices for full PIB classification ---
mat_PIB_AnegTneg     = subset_mat(mat_PIB,     ids_PIB, AnegTneg_p)
mat_tau_PIB_AnegTneg = subset_mat(mat_tau_PIB, ids_PIB, AnegTneg_p)
mat_PIB_AposTneg     = subset_mat(mat_PIB,     ids_PIB, AposTneg_p)
mat_tau_PIB_AposTneg = subset_mat(mat_tau_PIB, ids_PIB, AposTneg_p)
mat_PIB_AnegTpos     = subset_mat(mat_PIB,     ids_PIB, AnegTpos_p)
mat_tau_PIB_AnegTpos = subset_mat(mat_tau_PIB, ids_PIB, AnegTpos_p)
mat_PIB_AposTpos     = subset_mat(mat_PIB,     ids_PIB, AposTpos_p)
mat_tau_PIB_AposTpos = subset_mat(mat_tau_PIB, ids_PIB, AposTpos_p)

println("Built classification matrices:")
println(" FDG‑Tau set (n=$(length(common_ids))): A-/T-=$(length(AnegTneg_c)), A+/T-=$(length(AposTneg_c)), A-/T+=$(length(AnegTpos_c)), A+/T+=$(length(AposTpos_c))")
println(" PIB‑Tau set (n=$(length(ids_PIB))): A-/T-=$(length(AnegTneg_p)), A+/T-=$(length(AposTneg_p)), A-/T+=$(length(AnegTpos_p)), A+/T+=$(length(AposTpos_p))")

# Expose variables for downstream analysis:
# common_ids; ids_PIB
# AnegTneg_c, AposTneg_c, AnegTpos_c, AposTpos_c
# AnegTneg_p, AposTneg_p, AnegTpos_p, AposTpos_p
# mat_FDG_*, mat_tau_FDG_*
# mat_PIB_*, mat_tau_PIB_*



# FDG dictionaries (use _c suffix groups + amyloid-only)
FDG_SUVR = Dict(
    "AnegTneg" => mat_FDG_AnegTneg,
    "AposTneg" => mat_FDG_AposTneg,
    "AnegTpos" => mat_FDG_AnegTpos,
    "AposTpos" => mat_FDG_AposTpos,
    "Aneg"     => hcat(mat_FDG_AnegTneg, mat_FDG_AnegTpos),
    "Apos"     => hcat(mat_FDG_AposTneg, mat_FDG_AposTpos)
)
FDG_TAU = Dict(
    "AnegTneg" => mat_tau_FDG_AnegTneg,
    "AposTneg" => mat_tau_FDG_AposTneg,
    "AnegTpos" => mat_tau_FDG_AnegTpos,
    "AposTpos" => mat_tau_FDG_AposTpos,
)
FDG_IDS = Dict(
    "AnegTneg" => AnegTneg_c,
    "AposTneg" => AposTneg_c,
    "AnegTpos" => AnegTpos_c,
    "AposTpos" => AposTpos_c,
)

# PIB dictionaries (use _p suffix groups + amyloid-only)
PIB_SUVR = Dict(
    "AnegTneg" => mat_PIB_AnegTneg,
    "AposTneg" => mat_PIB_AposTneg,
    "AnegTpos" => mat_PIB_AnegTpos,
    "AposTpos" => mat_PIB_AposTpos,
    "Aneg"     => hcat(mat_PIB_AnegTneg, mat_PIB_AnegTpos),
    "Apos"     => hcat(mat_PIB_AposTneg, mat_PIB_AposTpos)
)
PIB_TAU = Dict(
    "AnegTneg" => mat_tau_PIB_AnegTneg,
    "AposTneg" => mat_tau_PIB_AposTneg,
    "AnegTpos" => mat_tau_PIB_AnegTpos,
    "AposTpos" => mat_tau_PIB_AposTpos,
)
PIB_IDS = Dict(
    "AnegTneg" => AnegTneg_p,
    "AposTneg" => AposTneg_p,
    "AnegTpos" => AnegTpos_p,
    "AposTpos" => AposTpos_p,
)

# Done; now FDG_SUVR["AposTneg"], PIB_TAU["AposTpos"], etc. are available

smooth_suvr!(FDG_SUVR, L_labels, L_hemi)
smooth_suvr!(PIB_SUVR, L_labels, L_hemi)
smooth_suvr!(FDG_TAU, L_labels, L_hemi)
smooth_suvr!(PIB_TAU, L_labels, L_hemi)