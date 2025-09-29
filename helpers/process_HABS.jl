#!/usr/bin/env julia --project=.

using CSV, DataFrames, Dates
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

# 2) Helper to read & parse dates safely
function load_pet(dfinfo)
    df = CSV.read(dfinfo.file, DataFrame)
    col = df[!, dfinfo.datecol]
    if eltype(col) <: AbstractString
        df[!, dfinfo.datecol] = Date.(col, dateformat"yyyy-mm-dd")
    elseif eltype(col) <: Date
        # already parsed
    else
        throw(ArgumentError(
          "Expected String or Date in column $(dfinfo.datecol), got $(eltype(col))"))
    end
    return df
end

# 3) Load all PET tables
pet_tables = Dict{String,DataFrame}()
for t in TRACERS
    pet_tables[t.name] = load_pet(t)
end

# 4) Find subjects common to all three tracers
all_ids    = [unique(df.subject_id) for df in values(pet_tables)]
common_ids = sort(reduce(intersect, all_ids))

# 5) For each subject, pick the “earliest” triplet within one year
selection = Dict(name => Dict{String,Int}() for name in keys(pet_tables))

for sid in common_ids
    # gather (dates, row‐indices)
    recs = Dict{String,Tuple{Vector{Date},Vector{Int}}}()
    for t in TRACERS
        df  = pet_tables[t.name]
        idx = findall(df.subject_id .== sid)
        recs[t.name] = (df[idx, t.datecol], idx)
    end

    best_max  = Date(9999,12,31)
    best_idxs = nothing

    for (d1,i1) in zip(recs["FDG"]...)
      for (d2,i2) in zip(recs["TAU"]...)
        for (d3,i3) in zip(recs["PIB"]...)
            dates = (d1, d2, d3)
            if maximum(dates) <= minimum(dates) + Year(1)
              mx = maximum(dates)
              if mx < best_max
                best_max  = mx
                best_idxs = (i1, i2, i3)
              end
            end
        end
      end
    end

    if best_idxs === nothing
      @warn "No within‑1yr triplet for $sid; skipping"
    else
      # ←——— CHANGE IS HERE: zip *TRACERS*, not keys(selection)
      for (t, idx) in zip(TRACERS, best_idxs)
        selection[t.name][sid] = idx
      end
    end
end

# 6) Filter out any subjects that never got a valid triplet
valid_ids = [sid for sid in common_ids if all(haskey(selection[t.name], sid) for t in TRACERS)]
if length(valid_ids) < length(common_ids)
  dropped = setdiff(common_ids, valid_ids)
  @warn "Dropping $(length(dropped)) subjects with no valid PET‐triplet: $(dropped)"
end
common_ids = valid_ids
nSubs = length(common_ids)

# 7) Load structural labels AND hemisphere info
_, L_labels, L_hemi, _ = get_laplacian()
nROIs = length(L_labels)

# 8) Build SUVR matrices, stripping any "Left-"/"Right-" from ROI names
SUVR_mats = Dict{String,Matrix{Float64}}()
for t in TRACERS
    df  = pet_tables[t.name]
    sel = selection[t.name]
    mat = Matrix{Float64}(undef, nROIs, nSubs)

    for (j, sid) in enumerate(common_ids)
      row = sel[sid]
      for i in 1:nROIs
        raw_roi  = L_labels[i]
        base_roi = occursin('-', raw_roi) ? split(raw_roi, '-', limit=2)[end] : raw_roi
        hemi_tag = L_hemi[i] == "left"  ? "lh" :
                   L_hemi[i] == "right" ? "rh" :
                   error("Unknown hemisphere: $(L_hemi[i])")
        col_sym  = Symbol(t.suvr_prefix * base_roi * "_" * hemi_tag)
        mat[i, j] = df[row, col_sym]
      end
    end

    SUVR_mats[t.name] = mat
end

# --- temporal‑pole SUVR correction (replace old block) ---
# 1) Define your “temporal pole” neighbors
#const TEMP_NEIGHBORS = (
#  "entorhinal",
#  "inferiortemporal",
#  "middletemporal",
#  "superiortemporal",
#)
#
## 2) Precompute the row‑indices for temporalpole and its neighbors, per hemisphere
#temporal_idx = Dict{String,Int}()
#neighbor_idx = Dict{String,Vector{Int}}()
#
#for hemi in ("left","right")
#    # find the row for temporalpole in this hemisphere
#    temporal_idx[hemi] = findfirst(i ->
#      L_labels[i] == "temporalpole" && L_hemi[i] == hemi,
#      1:length(L_labels))
#
#    # find the neighbor rows (returns a Vector{Int})
#    neighbor_idx[hemi] = [
#      findfirst(i ->
#        L_labels[i] == name && L_hemi[i] == hemi,
#        1:length(L_labels)
#      )
#      for name in TEMP_NEIGHBORS
#    ]
#end
#
## 3) Replace each temporalpole row by the mean of its 4 neighbors
#for (tname, mat) in SUVR_mats
#    for hemi in ("left","right")
#        tp_row  = temporal_idx[hemi]
#        nb_rows = neighbor_idx[hemi]
#        # compute mean across those 4 rows, then drop the singleton dim
#        avg_vals = dropdims(sum(mat[nb_rows, :], dims=1) ./ length(nb_rows), dims=1)
#        mat[tp_row, :] .= avg_vals
#    end
#end
# --- generalized ROI SUVR correction by neighbors ---

# mapping of each target ROI to its neighbor list
const ROI_NEIGHBORS = Dict(
  "bankssts"    => ["inferiorparietal", "middletemporal", "superiortemporal"],
  "frontalpole" => ["lateralorbitofrontal", "medialorbitofrontal",
                    "rostralmiddlefrontal", "superiorfrontal"],
  "temporalpole"=> ["inferiortemporal", "middletemporal",
                    "superiortemporal", "entorhinal"]
)

# apply neighbor‐averaging correction to each tracer matrix
for (tname, mat) in SUVR_mats
  for hemi in ("left","right")
    for (region, nbrs) in ROI_NEIGHBORS
      # 1) find the row index for the target region in this hemisphere
      ridx = findfirst(i -> L_labels[i] == region && L_hemi[i] == hemi,
                       1:length(L_labels))
      # 2) find the row indices for each neighbor in the same hemi
      nidx = [
        findfirst(i -> L_labels[i] == nb && L_hemi[i] == hemi,
                  1:length(L_labels))
        for nb in nbrs
      ]
      # 3) compute the mean across those neighbor‐rows (1×nSubs), drop dims
      avg_vals = dropdims(sum(mat[nidx, :], dims=1) ./ length(nidx), dims=1)
      # 4) overwrite the target‐ROI row with that mean
      mat[ridx, :] .= avg_vals
    end
  end
end




# 9) (Optional) Save out per‑tracer CSVs for inspection
for t in TRACERS
    # build exactly the same column symbols we used above
    col_syms = map(i -> Symbol(
      L_labels[i] * "_" * (L_hemi[i] == "left"  ? "lh" :
                           L_hemi[i] == "right" ? "rh" :
                           error("Unknown hemi"))),
      1:nROIs)
  
    # now make a DataFrame with those column names
    outdf = DataFrame(SUVR_mats[t.name]', col_syms)
  
    # tack on your subject IDs as another column
    outdf[!, :subject_id] = common_ids
  
    #CSV.write("SUVR_" * t.name * ".csv", outdf)
  end
println("Done! Produced SUVR matrices for $(nSubs) subjects.")
