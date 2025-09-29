#!/usr/bin/env julia --project

using CSV, DataFrames, Dates
include("Read_L.jl")
import .Read_L: get_laplacian
include("functions.jl")

# --- 1) Define PET files and helper to parse dates ---
const PET_FILES = Dict(
  "FDG" => (file = "data/habs/HABS_PDR3_FDG_FS6_SUVR.csv", datecol = :FDG_date, suvr_prefix = "FDG_FS_SUVR_"),
  "PIB" => (file = "data/habs/HABS_PDR3_PIB_FS6_DVR_SUVR.csv", datecol = :PIB_date, suvr_prefix = "PIB_FS_DVR_"),
  "TAU" => (file = "data/habs/HABS_PDR3_FTP_FS6_SUVR.csv", datecol = :TAU_date, suvr_prefix = "TAU_FS_SUVR_")
)

function load_pet(info)
    df = CSV.read(info.file, DataFrame)
    col = df[!, info.datecol]
    if eltype(col) <: AbstractString
        df[!, info.datecol] = Date.(col, dateformat"yyyy-mm-dd")
    end
    return df
end

# load all tables
pet_tables = Dict(name => load_pet(info) for (name, info) in PET_FILES)

# --- 2) find within‐1‐year pairs for two modalities ---
#function find_pairs(m1::String, m2::String)
#    df1, df2 = pet_tables[m1], pet_tables[m2]
#    common = intersect(unique(df1.subject_id), unique(df2.subject_id))
#    sel = Dict{String,Tuple{Int,Int}}()
#    for sid in common
#        idx1 = findall(df1.subject_id .== sid)
#        idx2 = findall(df2.subject_id .== sid)
#        best_max = Date(9999,12,31)
#        best_idx = (0,0)
#        for (i1, d1) in zip(idx1, df1[idx1, PET_FILES[m1].datecol])
#            for (i2, d2) in zip(idx2, df2[idx2, PET_FILES[m2].datecol])
#                if max(d1,d2) <= min(d1,d2) + Year(1)
#                    mxd = max(d1,d2)
#                    if mxd < best_max
#                        best_max = mxd
#                        best_idx = (i1, i2)
#                    end
#                end
#            end
#        end
#        if best_idx[1] > 0
#            sel[sid] = best_idx
#        end
#    end
#    return sel
#end
function find_pairs(m1::String, m2::String; earliest::Bool = true)
    df1, df2 = pet_tables[m1], pet_tables[m2]
    common = intersect(unique(df1.subject_id), unique(df2.subject_id))
    sel = Dict{String,Tuple{Int,Int}}()

    for sid in common
        idx1 = findall(df1.subject_id .== sid)
        idx2 = findall(df2.subject_id .== sid)

        best_date = earliest ? Date(9999,12,31) : Date(0)
        best_idx = (0, 0)

        for (i1, d1) in zip(idx1, df1[idx1, PET_FILES[m1].datecol])
            for (i2, d2) in zip(idx2, df2[idx2, PET_FILES[m2].datecol])
                if max(d1, d2) <= min(d1, d2) + Year(1)
                    mxd = max(d1, d2)
                    if (earliest && mxd < best_date) || (!earliest && mxd > best_date)
                        best_date = mxd
                        best_idx = (i1, i2)
                    end
                end
            end
        end

        if best_idx[1] > 0
            sel[sid] = best_idx
        end
    end
    return sel
end



sel_FDG_TAU = find_pairs("FDG", "TAU", earliest=use_earliest)
sel_PIB_TAU = find_pairs("PIB", "TAU", earliest=use_earliest)

# subject lists
ids_FDG = collect(keys(sel_FDG_TAU))
ids_PIB = collect(keys(sel_PIB_TAU))

# --- 3) build SUVR matrices for each pair ---
L, L_labels, L_hemi = get_laplacian()
nROIs = length(L_labels)
nFDG = length(ids_FDG)
nPIB = length(ids_PIB)

mat_FDG = Matrix{Float64}(undef, nROIs, nFDG)
mat_tau_FDG = Matrix{Float64}(undef, nROIs, nFDG)
for (j, sid) in enumerate(ids_FDG)
    (r1, r2) = sel_FDG_TAU[sid]
    df1, df2 = pet_tables["FDG"], pet_tables["TAU"]
    for i in 1:nROIs
        raw = L_labels[i]
        base = occursin("-", raw) ? split(raw, "-", limit=2)[end] : raw
        hemi = L_hemi[i] == "left"  ? "lh" : "rh"
        c1 = Symbol(PET_FILES["FDG"].suvr_prefix * base * "_" * hemi)
        c2 = Symbol(PET_FILES["TAU"].suvr_prefix * base * "_" * hemi)
        mat_FDG[i,j] = df1[r1, c1]
        mat_tau_FDG[i,j] = df2[r2, c2]
    end
end

mat_PIB = Matrix{Float64}(undef, nROIs, nPIB)
mat_tau_PIB = Matrix{Float64}(undef, nROIs, nPIB)
for (j, sid) in enumerate(ids_PIB)
    (r1, r2) = sel_PIB_TAU[sid]
    df1, df2 = pet_tables["PIB"], pet_tables["TAU"]
    for i in 1:nROIs
        raw = L_labels[i]
        base = occursin("-", raw) ? split(raw, "-", limit=2)[end] : raw
        hemi = L_hemi[i] == "left"  ? "lh" : "rh"
        c1 = Symbol(PET_FILES["PIB"].suvr_prefix * base * "_" * hemi)
        c2 = Symbol(PET_FILES["TAU"].suvr_prefix * base * "_" * hemi)
        mat_PIB[i,j] = df1[r1, c1]
        mat_tau_PIB[i,j] = df2[r2, c2]
    end
end

# 4) expose variables
# mat_FDG, mat_tau_FDG, ids_FDG
# mat_PIB, mat_tau_PIB, ids_PIB

println("Built FDG‐TAU and PIB‐TAU SUVR matrices:")
println("  FDG‐TAU: ", nFDG, " subjects; PIB‐TAU: ", nPIB, " subjects.")

SUVR_tau_pair = Dict(
    "FDG" => mat_FDG,
    "PIB" => mat_PIB,
    "FDG_TAU" => mat_tau_FDG,
    "PIB_TAU" => mat_tau_PIB
)
SUVR_tau_pair_ids = Dict(
    "FDG" => ids_FDG,
    "PIB" => ids_PIB
)
smooth_suvr!(SUVR_tau_pair, L_labels, L_hemi)



# ─── Demographics summary for HABS regression subset ────────────────
using CSV, Statistics

# Load demographics and diagnosis
demo = CSV.read("data/habs/HABS_PDR3_demographics.csv", DataFrame)
dx   = CSV.read("data/habs/HABS_PDR3_ClinicalMeasures.csv", DataFrame)

if use_earliest
    sort!(dx, [:subject_id, :NP_date])
else
    sort!(dx, [:subject_id, :NP_date], rev = true)
end
dx = unique(dx, :subject_id)

meta = leftjoin(demo[:, [:subject_id, :NP_Age, :BiologicalSex, :YrsEd, :E4_Status]],
                dx[:, [:subject_id, :NP_Diag_HABS_Dx]],
                on = :subject_id)
meta.subject_id = string.(meta.subject_id)

function summarize_habs_demographics(subject_ids, meta::DataFrame)
    sub = meta[in.(meta.subject_id, Ref(subject_ids)), :]
    n = nrow(sub)
    age = round(mean(skipmissing(sub.NP_Age)), digits=1)
    edu = round(mean(skipmissing(sub.YrsEd)), digits=1)
    female_pct = round(count(x -> x == "F", sub.BiologicalSex) / n, digits=3)
    apoe4_valid = filter(x -> x ∈ ("e4+", "e4-"), sub.E4_Status)
    apoe4_pct = isempty(apoe4_valid) ? missing : round(count(==("e4+"), apoe4_valid) / length(apoe4_valid), digits=3)

    # diagnosis proportions
    diag_counts = countmap(skipmissing(sub.NP_Diag_HABS_Dx))
    cn_pct  = round(get(diag_counts, "CN", 0) / n, digits=3)
    mci_pct = round(get(diag_counts, "MCI", 0) / n, digits=3)
    ad_pct  = round(get(diag_counts, "AD", 0) / n, digits=3)

    return (; N=n, Age=age, Gender=female_pct, Education=edu, APOE4=apoe4_pct, CN=cn_pct, MCI=mci_pct, AD=ad_pct)
end


demo_table_tau = Dict(
    "FDG" => summarize_habs_demographics(string.(SUVR_tau_pair_ids["FDG"]), meta),
    "AB"  => summarize_habs_demographics(string.(SUVR_tau_pair_ids["PIB"]), meta)
)

function make_latex_table_habs(demo_dict::Dict)
    rows = ["N", "Age", "Gender", "Education", "APOE4", "CN", "MCI", "AD"]
    output = String[]
    push!(output, "\\begin{tabular}{lcc}")
    push!(output, "\\hline")
    push!(output, "Measure & FDG & AB \\\\")
    push!(output, "\\hline")
    for row in rows
        vals = [string(demo[Symbol(row)]) for (_, demo) in demo_dict]
        push!(output, "\\text{$row} & " * join(vals, " & ") * " \\\\")
    end
    push!(output, "\\hline")
    push!(output, "\\end{tabular}")
    return join(output, "\n")
end


println("\nLaTeX table for HABS regression subset (TAU within 12mo):")
println(make_latex_table_habs(demo_table_tau))
