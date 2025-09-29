#!/usr/bin/env julia --project=.

using CSV, DataFrames, Dates, Statistics, StatsBase
include("Read_L.jl")
import .Read_L: get_laplacian

# 1) PET‐file definitions
const TRACERS = (
  (name = "FDG",
   file = "data/habs/HABS_PDR3_FDG_FS6_SUVR.csv",
   datecol = :FDG_date,
   suvr_prefix = "FDG_FS_SUVR_"),
  (name = "TAU",
   file = "data/habs/HABS_PDR3_FTP_FS6_SUVR.csv",
   datecol = :TAU_date,
   suvr_prefix = "TAU_FS_SUVR_"),
  (name = "PIB",
   file = "data/habs/HABS_PDR3_PIB_FS6_DVR_SUVR.csv",
   datecol = :PIB_date,
   suvr_prefix = "PIB_FS_DVR_"),
)

# 2) Regions to re‑normalize by neighbor averages
const ROI_NEIGHBORS = Dict(
  "bankssts"     => ["inferiorparietal", "middletemporal", "superiortemporal"],
  "frontalpole"  => ["lateralorbitofrontal", "medialorbitofrontal",
                     "rostralmiddlefrontal", "superiorfrontal"],
  "temporalpole" => ["inferiortemporal", "middletemporal",
                     "superiortemporal", "entorhinal"]
)

# 3) helper to load & parse dates
function load_pet(dfinfo)
    df = CSV.read(dfinfo.file, DataFrame)
    col = df[!, dfinfo.datecol]
    if eltype(col) <: AbstractString
        df[!, dfinfo.datecol] = Date.(col, dateformat"yyyy-mm-dd")
    elseif eltype(col) <: Date
        # OK
    else
        throw(ArgumentError(
          "Expected String or Date in column $(dfinfo.datecol)"))
    end
    return df
end

# 4) get your anatomical labels + hemisphere tags
_, L_labels, L_hemi, _ = get_laplacian()
nROIs = length(L_labels)

# 5) prepare container
AvgSUVR_mats = Dict{String,Matrix{Float64}}()

for tracer in TRACERS
    # a) load and parse
    df    = load_pet(tracer)
    subjs = unique(df.subject_id)
    nSubs = length(subjs)

    # b) build raw per‐subject average‐across‐all‐scans matrix
    mat = zeros(Float64, nROIs, nSubs)
    for (j, sid) in enumerate(subjs)
        idxs = findall(df.subject_id .== sid)
        for i in 1:nROIs
            # reconstruct the column name
            raw_roi  = L_labels[i]
            base_roi = occursin("-", raw_roi) ?
                       split(raw_roi, "-", limit=2)[end] :
                       raw_roi
            hemi_tag = L_hemi[i] == "left"  ? "lh" :
                       L_hemi[i] == "right" ? "rh" :
                       error("Unknown hemi $(L_hemi[i])")
            col_sym  = Symbol(tracer.suvr_prefix * base_roi * "_" * hemi_tag)
            mat[i, j] = Statistics.mean(df[idxs, col_sym])
        end
    end

    # c) apply neighbor‐averaging correction for troublesome ROIs
    for hemi in ("left", "right")
      for (region, nbrs) in ROI_NEIGHBORS
        # find the target row
        ridx = findfirst(i ->
          L_labels[i] == region && L_hemi[i] == hemi,
          1:nROIs)
        # find neighbor rows
        nidx = [
          findfirst(i ->
            L_labels[i] == nb && L_hemi[i] == hemi,
            1:nROIs)
          for nb in nbrs
        ]
        # compute per‐subject mean (1×nSubs), drop singleton dim
        avg_vals = dropdims(sum(mat[nidx, :], dims=1) ./ length(nidx),
                            dims=1)
        # overwrite the row
        mat[ridx, :] .= avg_vals
      end
    end

    # d) store and write out for inspection
    AvgSUVR_mats[tracer.name] = mat

    # build unique column names
    col_syms = [ Symbol(
      L_labels[i] * "_" *
      (L_hemi[i] == "left" ? "lh" : "rh")
    ) for i in 1:nROIs ]

    outdf = DataFrame(mat', col_syms)
    outdf[!, :subject_id] = subjs
    #CSV.write("AvgSUVR_$(tracer.name).csv", outdf)
end

println("Done! Generated AvgSUVR_mats and CSVs with neighbor‐normalized SUVRs.")



# ─── HABS demographics summary by tracer (overall cohort) ─────────────
println("\nLoading HABS demographics...")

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
  age = round(Statistics.mean(skipmissing(sub.NP_Age)), digits=1)
  edu = round(Statistics.mean(skipmissing(sub.YrsEd)), digits=1)
  female_pct = round(count(x -> x == "F", sub.BiologicalSex) / n, digits=3)
  apoe4_valid = filter(x -> x ∈ ("e4+", "e4-"), sub.E4_Status)
  apoe4_pct = isempty(apoe4_valid) ? missing : round(count(==("e4+"), apoe4_valid) / length(apoe4_valid), digits=3)

  # diagnosis proportions
  diag_counts = StatsBase.countmap(skipmissing(sub.NP_Diag_HABS_Dx))
  cn_pct  = round(get(diag_counts, "CN", 0) / n, digits=3)
  mci_pct = round(get(diag_counts, "MCI", 0) / n, digits=3)
  ad_pct  = round(get(diag_counts, "AD", 0) / n, digits=3)

  return (; N=n, Age=age, Gender=female_pct, Education=edu, APOE4=apoe4_pct, CN=cn_pct, MCI=mci_pct, AD=ad_pct)
end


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

demo_table = Dict(
    "FDG" => summarize_habs_demographics(string.(collect(unique(CSV.read(TRACERS[1].file, DataFrame).subject_id))), meta),
    "AB"  => summarize_habs_demographics(string.(collect(unique(CSV.read(TRACERS[3].file, DataFrame).subject_id))), meta)
)

println("\nLaTeX table for HABS overall demographics:")
println(make_latex_table_habs(demo_table))
