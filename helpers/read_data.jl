using Connectomes
using ADNIDatasets
using DrWatson
using CSV, DataFrames
using DelimitedFiles
using LinearAlgebra
using ColorSchemes
using Statistics
using DifferentialEquations
using GLMakie
include(projectdir("helpers/functions.jl"))

# read connectome and filter link weights below threshold
connectome_path = Connectomes.connectome_path()
all_c = filter(Connectome(connectome_path; norm=true, weight_function = (n, l) -> n ), 1e-2);

# create dictionary of region names and divide into cortex,subcortex,neocortical, and medial temporal lobe
#cortex = filter(x -> get_lobe(x) != "subcortex" && !contains(get_label(x), "Hippocampus"), all_c.parc)
cortex = filter(x -> get_lobe(x) != "subcortex", all_c.parc)
subcortex = filter(x -> get_node_id(x) ∉ get_node_id.(cortex), all_c.parc)
print(get_label.(cortex))
cortical_nodes = get_node_id.(cortex)
dktdict = Connectomes.node2FS()
dktnames = [dktdict[i] for i in get_node_id.(cortex)]

get_node_id.(all_c.parc)
# these regions will be used to classify subjects into tau-negative
mtl_regions = ["entorhinal", "Left-Amygdala", "Right-Amygdala"]
mtl = findall(x -> x ∈ mtl_regions, get_label.(cortex))
neo_regions = ["inferiortemporal", "middletemporal"]
neo = findall(x -> x ∈ neo_regions, get_label.(cortex))

c = slice(all_c, cortex) |> filter;

L = laplacian_matrix(c)

#abparams = CSV.read(projectdir("data/av45_params.csv"), DataFrame)
#u0 = abparams.u0
#ui = abparams.ui

right_cortex = filter(x -> get_hemisphere(x) == "right", cortex)
right_cortex_ids = Connectomes.get_node_id.(right_cortex)
right_nodes = get_node_id.(right_cortex)

max_norm(x) = x ./ maximum(x)

#------------------------------------------------------------------------------------
# tau data 
#------------------------------------------------------------------------------------
if tau_PVC
    tau_sub_data_path = projectdir("data/PET-Data/UCBERKELEY_TAUPVC_6MM_02Jun2025-AB-Status.csv")
else
    tau_sub_data_path = projectdir("data/PET-Data/UCBERKELEY_TAU_6MM_29Nov2024-AB-Status.csv")
end
tau_alldf = CSV.read(tau_sub_data_path, DataFrame)

# Filter out rows with missing AB_Status
tau_alldf = filter(:AB_Status => x -> !ismissing(x), tau_alldf)

pos_tau_df = filter(x -> x.AB_Status == 1, tau_alldf)

#tau_data = ADNIDataset(pos_tau_df, dktnames; min_scans=2, qc=true)
tau_data = ADNIDataset(pos_tau_df, dktnames; min_scans=1, qc=true)
tau_data_all = ADNIDataset(tau_alldf, dktnames; min_scans=1, qc=true)

mtl_cutoff = 1.375
neo_cutoff = 1.395

tau_pos, tau_neg = tau_positivity(tau_data, mtl, neo, mtl_cutoff, neo_cutoff)
mtl_pos_neo_neg, mtl_neg = mtl_positivity_neo_negativity(tau_data, mtl, neo, mtl_cutoff, neo_cutoff)
mtl_pos_neo_pos, all_neg = mtl_positivity_neo_positivity(tau_data, mtl, neo, mtl_cutoff, neo_cutoff)
# tau_pos_first, tau_neg_first = tau_positivity(tau_data, mtl, neo, mtl_cutoff, neo_cutoff, 1)
# tau_pos_end_ids = get_id.(tau_pos_end)
# tau_neg_first_ids = get_id.(tau_neg_first)

# _tau_transition = filter(x -> get_id(x) ∈ tau_pos_end_ids, tau_neg_first)
# _transition_ids = get_id.(_tau_transition)

#------------------------------------------------------------------------------------
# Amyloid Data
#------------------------------------------------------------------------------------
#ab_sub_data_path = projectdir("data/UCBERKELEY_AMY_6MM_24Jun2023.csv")
#ab_sub_data_path = projectdir("data/PET-Data/UCBERKELEY_AMY_6MM_29Nov2024.csv")
#alldf = CSV.read(ab_sub_data_path, DataFrame)
#ab_alldf = copy(alldf)
#dropmissing!(alldf, :AMYLOID_STATUS_COMPOSITE_REF)


#——————————————————————————————————————————
# Amyloid Data
#------------------------------------------------------------------------------------
#ab_sub_data_path = projectdir("data/UCBERKELEY_AMY_6MM_24Jun2023.csv")
ab_sub_data_path = projectdir("data/PET-Data/UCBERKELEY_AMY_6MM_29Nov2024.csv")
alldf = CSV.read(ab_sub_data_path, DataFrame)
if FBP_only
    filter!(x -> x.TRACER == "FBP", alldf)
end
ab_alldf = copy(alldf)
dropmissing!(alldf, :AMYLOID_STATUS)


ab_alldf.AMYLOID_STATUS_COMPOSITE_REF == ab_alldf.AMYLOID_STATUS


#pos_ab_df = filter(x -> x["AMYLOID_STATUS_COMPOSITE_REF"] == 1, alldf)
pos_ab_df = filter(x -> x["AMYLOID_STATUS"] == 1, alldf)
neg_ab_df = filter(x -> x["AMYLOID_STATUS"] == 0, alldf)

#ab_data = ADNIDataset(pos_ab_df, dktnames; min_scans=1, reference_region="COMPOSITE_REF")
#ab_data_all = ADNIDataset(alldf, dktnames; min_scans=1, reference_region="COMPOSITE_REF")
#ab_data_neg = ADNIDataset(neg_ab_df, dktnames; min_scans=1, reference_region="COMPOSITE_REF")
ab_data = ADNIDataset(pos_ab_df, dktnames; min_scans=1, reference_region="WHOLECEREBELLUM")
ab_data_all = ADNIDataset(alldf, dktnames; min_scans=1, reference_region="WHOLECEREBELLUM")
ab_data_neg = ADNIDataset(neg_ab_df, dktnames; min_scans=1, reference_region="WHOLECEREBELLUM")
#ab_data = ADNIDataset(pos_ab_df, dktnames; min_scans=1, reference_region="brainstem")
aptn = filter(x -> get_id(x) ∈ get_id.(tau_neg), ab_data)
aptrans = filter(x -> get_id(x) ∈ get_id.(mtl_pos_neo_neg), ab_data)
aptau = filter(x -> get_id(x) ∈ get_id.(mtl_pos_neo_pos), ab_data)
inits = get_initial_conditions.(aptn)
trans_inits = get_initial_conditions.(aptrans)
tau_inits = get_initial_conditions.(aptau)
abp_inits = get_initial_conditions.(ab_data)
all_inits = get_initial_conditions.(ab_data_all)
abn_inits = get_initial_conditions.(ab_data_neg)

# IDs of groups
id_ABn = get_id(ab_data_neg)
id_ABp_MTLn_NEOn = get_id(aptn)
id_ABp_MTLp_NEOn = get_id(aptrans)
id_ABp_MTLp_NEOp = get_id(aptau)


# find regions of interest to normalize by neighbours (PET scans unreliable in these regions)
roi_dict = Dict("bankssts" => ["inferiorparietal", "middletemporal", "superiortemporal"],
                "frontalpole" => ["lateralorbitofrontal", "medialorbitofrontal", "rostralmiddlefrontal", "superiorfrontal"],
                "temporalpole" => ["inferiortemporal", "middletemporal", "superiortemporal", "entorhinal"])
roi_idx = [findall(x -> x == roi, get_label.(cortex)) for roi in keys(roi_dict)]
roi_adjacent_idx =  [findall(x -> x ∈ roi_dict[roi], get_label.(cortex)) for roi in keys(roi_dict)]

function normalise_to_neighbour(in, parc, roi_dict)
    _in = copy(in)
    for hem in ["right", "left"]
        for (roi, roi_adj) in roi_dict
            roi_idx = findall(x -> get_label(x) == roi && get_hemisphere(x) == hem, parc)
            roi_adjacent_idx =  findall(x -> get_label(x) ∈ roi_adj && get_hemisphere(x) == hem , parc)
            _in[roi_idx] .= mean(_in[[roi_idx; roi_adjacent_idx]])
        end
    end
    return _in
end

# take mean of amyloid-beta for tau-negative subjects (inits) and normalise to neighbour
mean_inits = mean(inits)
if neighbour_normalize
    mean_inits = normalise_to_neighbour(mean_inits, cortex, roi_dict)
    inits = [normalise_to_neighbour(init, cortex, roi_dict) for init in inits]
    trans_inits = [normalise_to_neighbour(trans_init, cortex, roi_dict) for trans_init in trans_inits]
    tau_inits = [normalise_to_neighbour(tau_init, cortex, roi_dict) for tau_init in tau_inits]
end
#norm_mean_inits = (mean_inits .- minimum(u0)) ./ (maximum(ui) .- minimum(u0))

# GET NODE LABELS
right_cortex = filter(x -> get_hemisphere(x) == "right", cortex)
left_cortex = filter(x -> get_hemisphere(x) == "left", cortex)
#cortical_nodes = get_node_id.(cortex)
right_nodes = get_node_id.(right_cortex)
left_nodes = get_node_id.(left_cortex)
cortex_labels = get_label.(cortex)
cortex_side = get_hemisphere.(cortex)
# left and right indices in the connectome
right_idxs = findall(x -> x == "right", cortex_side)
left_idxs = findall(x -> x == "left", cortex_side)

# GET DATES FOR AB AND FDG
# ── tau data ──
tau_alldf = CSV.read(tau_sub_data_path, DataFrame)
if eltype(tau_alldf.SCANDATE) <: AbstractString
    # parse strings once
    tau_alldf.SCANDATE = Date.(tau_alldf.SCANDATE, dateformat"yyyy-mm-dd")
end

# ── amyloid data ──
alldf = CSV.read(ab_sub_data_path, DataFrame)
if eltype(alldf.SCANDATE) <: AbstractString
    alldf.SCANDATE = Date.(alldf.SCANDATE,    dateformat"yyyy-mm-dd")
end