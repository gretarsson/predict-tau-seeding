using CSV, DataFrames, Statistics, DrWatson, Connectomes, Dates
include(projectdir("helpers/functions.jl"))
neighbour_normalize = true
include(projectdir("helpers/read_data.jl"))  # defines ab_data_all, tau_data_all
include(projectdir("helpers/braak-regions.jl"))
include(projectdir("helpers/read_L.jl"))
import .Read_L: get_laplacian
_, L_labels, L_hemi, cortex = get_laplacian()

# ─── Load demographics and centiloids ────────────────────────────────────────
demo_df = CSV.read(projectdir("data", "adni_merge.csv"), DataFrame)
rename!(demo_df, Dict(:PTEDUCAT => :Education, :AGE => :Age, :PTGENDER => :Sex))
cent_df = CSV.read(projectdir("data/PET-Data/UCBERKELEY_AMY_6MM_29Nov2024.csv"), DataFrame)
demo_df = leftjoin(demo_df, cent_df[:, [:RID, :CENTILOIDS]], on = :RID)
rename!(demo_df, Dict(:CENTILOIDS => :Centiloids))

# ─── Process PET data ────────────────────────────────────────────────────────
ab_dict = convert_adni_dataset_to_dict(ab_data_all)
ab_dict = smooth_all_suvrs(ab_dict, L_labels, L_hemi; suvr_field = :ab_suvr, date_field = :ab_date)

fdg_dict = parse_fdg_folder("data/FDG_all_subjects/")
fdg_dict = filter_fdg_by_cortical_nodes(fdg_dict, cortical_nodes)
fdg_dict = smooth_all_suvrs(fdg_dict, L_labels, L_hemi; suvr_field = :fdg_suvr, date_field = :fdg_date)

# ─── Extract earliest scan per subject and store used RIDs ───────────────────
function get_earliest_suvr(dict::Dict, suvr_field::Symbol, date_field::Symbol)
    suvr_map = Dict{Int, Vector{Float64}}()
    used_ids = Int[]
    for (rid, scans) in dict
        sorted = sort(scans, by = x -> getfield(x, date_field))
        for scan in sorted
            suvr = getfield(scan, suvr_field)
            if isa(suvr, Vector{Float64}) && !isempty(suvr)
                suvr_map[rid] = suvr
                push!(used_ids, rid)
                break
            end
        end
    end
    return suvr_map, used_ids
end

ab_suvr_map, ab_used_ids  = get_earliest_suvr(ab_dict, :ab_suvr, :ab_date)
fdg_suvr_map, fdg_used_ids = get_earliest_suvr(fdg_dict, :fdg_suvr, :fdg_date)

# ─── Compute group averages ──────────────────────────────────────────────────
function group_mean_from_map(ids::Vector{Int}, suvr_map::Dict{Int, Vector{Float64}})
    valid = [suvr_map[id] for id in ids if haskey(suvr_map, id)]
    return isempty(valid) ? missing : mean(reduce(hcat, valid); dims=2)[:, 1]
end

function summarize_demographics(suvr_map::Dict{Int, Vector{Float64}}, demo_df::DataFrame)
    rids = collect(keys(suvr_map))
    sub = demo_df[in.(demo_df.RID, Ref(rids)), [:RID, :Age, :Sex, :Education, :Centiloids]]
    sub = unique(sub, :RID)
    n = nrow(sub)
    mean_age = round(mean(skipmissing(sub.Age)), digits=1)
    mean_edu = round(mean(skipmissing(sub.Education)), digits=1)
    mean_cent = round(mean(skipmissing(sub.Centiloids)), digits=1)
    std_cent = round(std(skipmissing(sub.Centiloids)), digits=1)
    sex_counts = combine(groupby(sub, :Sex), nrow => :Count)
    return (N = n, Age = mean_age, Education = mean_edu, Centiloids = mean_cent, Centiloids_std = std_cent, Sex = sex_counts)
end

# Replace these with your actual group ID vectors
global id_ABn = get_id(ab_data_neg)
global id_ABp_MTLn_NEOn = get_id(aptn)
global id_ABp_MTLp_NEOn = get_id(aptrans)
global id_ABp_MTLp_NEOp = get_id(aptau)

# Filter IDs based on PET data actually used
id_ab_groups = Dict(
    "ABn"             => filter(x -> haskey(ab_suvr_map, x), id_ABn),
    "ABp_MTLn_NEOn"   => filter(x -> haskey(ab_suvr_map, x), id_ABp_MTLn_NEOn),
    "ABp_MTLp_NEOn"   => filter(x -> haskey(ab_suvr_map, x), id_ABp_MTLp_NEOn),
    "ABp_MTLp_NEOp"   => filter(x -> haskey(ab_suvr_map, x), id_ABp_MTLp_NEOp)
)

id_fdg_groups = Dict(
    "ABn"             => filter(x -> haskey(fdg_suvr_map, x), id_ABn),
    "ABp_MTLn_NEOn"   => filter(x -> haskey(fdg_suvr_map, x), id_ABp_MTLn_NEOn),
    "ABp_MTLp_NEOn"   => filter(x -> haskey(fdg_suvr_map, x), id_ABp_MTLp_NEOn),
    "ABp_MTLp_NEOp"   => filter(x -> haskey(fdg_suvr_map, x), id_ABp_MTLp_NEOp)
)

# AB means
mean_ab_dict = Dict(k => group_mean_from_map(id_ab_groups[k], ab_suvr_map) for k in keys(id_ab_groups))

# FDG means
mean_fdg_dict = Dict(k => group_mean_from_map(id_fdg_groups[k], fdg_suvr_map) for k in keys(id_fdg_groups))

# PET by PET CLASSIFICATIONS
PETs = [
    mean_fdg_dict["ABn"],
    mean_fdg_dict["ABp_MTLn_NEOn"],
    mean_fdg_dict["ABp_MTLp_NEOn"],
    mean_fdg_dict["ABp_MTLp_NEOp"],
    mean_ab_dict["ABn"],
    mean_ab_dict["ABp_MTLn_NEOn"],
    mean_ab_dict["ABp_MTLp_NEOn"],
    mean_ab_dict["ABp_MTLp_NEOp"]
]

folders = [
    "PETCLASS_FDG_ABn",
    "PETCLASS_FDG_ABp_MTLn_NEOn",
    "PETCLASS_FDG_ABp_MTLp_NEOn",
    "PETCLASS_FDG_ABp_MTLp_NEOp",
    "PETCLASS_AB_ABn",
    "PETCLASS_AB_ABp_MTLn_NEOn",
    "PETCLASS_AB_ABp_MTLp_NEOn",
    "PETCLASS_AB_ABp_MTLp_NEOp"
]

# Print demographic summaries
println("\nDemographics by PET classification group:")
for label in keys(mean_ab_dict)
    println("
Group: $label")
    ab_ids = Dict("ABn" => id_ab_groups["ABn"], "ABp_MTLn_NEOn" => id_ab_groups["ABp_MTLn_NEOn"],
                  "ABp_MTLp_NEOn" => id_ab_groups["ABp_MTLp_NEOn"], "ABp_MTLp_NEOp" => id_ab_groups["ABp_MTLp_NEOp"])
    fdg_ids = Dict("ABn" => id_fdg_groups["ABn"], "ABp_MTLn_NEOn" => id_fdg_groups["ABp_MTLn_NEOn"],
                   "ABp_MTLp_NEOn" => id_fdg_groups["ABp_MTLp_NEOn"], "ABp_MTLp_NEOp" => id_fdg_groups["ABp_MTLp_NEOp"])
    ab_demo = summarize_demographics(Dict(id => ab_suvr_map[id] for id in ab_ids[label]), demo_df)
    fdg_demo = summarize_demographics(Dict(id => fdg_suvr_map[id] for id in fdg_ids[label]), demo_df)
    println("AB group demographics: ", ab_demo)
    println("FDG group demographics: ", fdg_demo)
end

println("
Done computing group-wise SUVR averages and demographics.")

function make_latex_table_PETclass(demo_dict)
    rows = ["N", "Age", "Gender", "Education", "Cent.", "Cent. std."]
    output = String[]
    push!(output, "\begin{tabular}{l" * "c"^length(demo_dict) * "}")
    push!(output, "\toprule")
    header = "Measure & " * join(keys(demo_dict), " & ") * " \\" 
    push!(output, header)
    push!(output, "\\midrule")
    for row in rows
        vals = String[]
        for (_, demo) in demo_dict
            if row == "N"
                push!(vals, string(demo.N))
            elseif row == "Age"
                push!(vals, string(demo.Age))
            elseif row == "Gender"
                total = demo.N
                counts = combine(groupby(demo.Sex, :Sex), :Count => sum)
                female = get(Dict(counts.Sex .=> counts.Count_sum), "Female", 0)
                pct = round(female / total, digits=2)
                push!(vals, string(pct))
            elseif row == "Education"
                push!(vals, string(demo.Education))
            elseif row == "Cent."
                push!(vals, string(demo.Centiloids))
            elseif row == "Cent. std."
                push!(vals, string(demo.Centiloids_std))
            end
        end
        push!(output, row * " & " * join(vals, " & ") * " \\")
    end
    push!(output, "\bottomrule")
    push!(output, "\end{tabular}")
    return join(output, "
")
end

ab_demo_dict = Dict(label => summarize_demographics(Dict(id => ab_suvr_map[id] for id in id_ab_groups[label]), demo_df) for label in keys(id_ab_groups))
fdg_demo_dict = Dict(label => summarize_demographics(Dict(id => fdg_suvr_map[id] for id in id_fdg_groups[label]), demo_df) for label in keys(id_fdg_groups))

println("
LaTeX table for AB demographics:")
println(make_latex_table_PETclass(ab_demo_dict))

println("
LaTeX table for FDG demographics:")
println(make_latex_table_PETclass(fdg_demo_dict))
