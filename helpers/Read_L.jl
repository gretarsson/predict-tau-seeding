# Read_L.jl
module Read_L
export get_laplacian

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
#include(projectdir("functions.jl"))

# read connectome and filter link weights below threshold
function get_laplacian()
    connectome_path = Connectomes.connectome_path()
    all_c = filter(Connectome(connectome_path; norm=true, weight_function = (n, l) -> n ), 1e-2);

    # create dictionary of region names and divide into cortex,subcortex,neocortical, and medial temporal lobe
    #cortex = filter(x -> get_lobe(x) != "subcortex" && !contains(get_label(x), "Hippocampus"), all_c.parc)
    cortex = filter(x -> get_lobe(x) != "subcortex", all_c.parc)
    subcortex = filter(x -> get_node_id(x) ∉ get_node_id.(cortex), all_c.parc)
    #print(get_label.(cortex))
    cortical_nodes = get_node_id.(cortex)
    dktdict = Connectomes.node2FS()
    dktnames = [dktdict[i] for i in get_node_id.(cortex)]

    #get_node_id.(all_c.parc)
    # these regions will be used to classify subjects into tau-negative
    mtl_regions = ["entorhinal", "Left-Amygdala", "Right-Amygdala"]
    mtl = findall(x -> x ∈ mtl_regions, get_label.(cortex))
    neo_regions = ["inferiortemporal", "middletemporal"]
    neo = findall(x -> x ∈ neo_regions, get_label.(cortex))

    c = slice(all_c, cortex) |> filter;

    L = laplacian_matrix(c)
    L_labels = get_label.(c.parc)
    L_hemisphere = get_hemisphere.(c.parc)
    return L, L_labels, L_hemisphere, cortex
end
end