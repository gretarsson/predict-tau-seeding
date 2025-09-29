using CSV, DataFrames, Statistics, DrWatson, Connectomes, Dates
include(projectdir("helpers/functions.jl"))
neighbour_normalize = true
tau_PVC = false
FBP_only =true   # should be false for FDG data (then what tracer we use dont matter, but it does for amyloid)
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

tau_dict = convert_adni_dataset_to_dict_generic(tau_data_all; suvr_symbol=:tau_suvr, date_symbol=:tau_date)

fdg_dict = parse_fdg_folder("data/FDG_all_subjects")
fdg_dict = filter_fdg_by_cortical_nodes(fdg_dict, cortical_nodes)
fdg_dict = smooth_all_suvrs(fdg_dict, L_labels, L_hemi; suvr_field = :fdg_suvr, date_field = :fdg_date)

# ─── Define 12-month criteria based on latest tau and amyloid scans ──────────
function months_between(d1::Date, d2::Date)
    ydiff = year(d1) - year(d2)
    mdiff = month(d1) - month(d2)
    return abs(12 * ydiff + mdiff)
end

function get_suvr_near_classification(dict::Dict, suvr_field::Symbol, date_field::Symbol, ref_dates::Dict{Int, Date}; max_months=12)
    suvr_map = Dict{Int, Vector{Float64}}()
    used_ids = Int[]
    for (rid, scans) in dict
        if !haskey(ref_dates, rid); continue; end
        target_date = ref_dates[rid]
        close_scans = filter(scan -> abs(months_between(getfield(scan, date_field), target_date)) <= max_months, scans)
        sorted = sort(close_scans, by = x -> abs(months_between(getfield(x, date_field), target_date)))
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

latest_tau_date = Dict(rid => maximum([scan.tau_date for scan in scans]) for (rid, scans) in tau_dict if !isempty(scans))
latest_ab_date = Dict(rid => maximum([scan.ab_date for scan in scans]) for (rid, scans) in ab_dict if !isempty(scans))

ab_suvr_map_12mo, ab_used_ids_12mo = get_suvr_near_classification(ab_dict, :ab_suvr, :ab_date, latest_tau_date)
#fdg_suvr_map_12mo, fdg_used_ids_12mo = get_suvr_near_classification(fdg_dict, :fdg_suvr, :fdg_date, Dict(k => min(latest_tau_date[k], latest_ab_date[k]) for k in intersect(keys(latest_tau_date), keys(latest_ab_date))))

fdg_suvr_map_12mo, fdg_used_ids_12mo = get_suvr_near_classification(
    fdg_dict,
    :fdg_suvr,
    :fdg_date,
    latest_tau_date       # use exactly the same “latest tau” map as the AB side does
)
fdg_suvr_map_all, fdg_used_ids_12 = get_suvr_near_classification(
    fdg_dict,
    :fdg_suvr,
    :fdg_date,
    latest_ab_date,       # use exactly the same “latest tau” map as the AB side does
)

# ─── Group IDs for PET classification ───────────────────────────────────────────────
global id_ABn = get_id(ab_data_neg)
global id_ABp_MTLn_NEOn = get_id(aptn)
global id_ABp_MTLp_NEOn = get_id(aptrans)
global id_ABp_MTLp_NEOp = get_id(aptau)

id_ab_groups_12mo = Dict(
    "ABn"             => filter(x -> haskey(ab_suvr_map_12mo, x), id_ABn),
    "ABp_MTLn_NEOn"   => filter(x -> haskey(ab_suvr_map_12mo, x), id_ABp_MTLn_NEOn),
    "ABp_MTLp_NEOn"   => filter(x -> haskey(ab_suvr_map_12mo, x), id_ABp_MTLp_NEOn),
    "ABp_MTLp_NEOp"   => filter(x -> haskey(ab_suvr_map_12mo, x), id_ABp_MTLp_NEOp)
)

id_fdg_groups_12mo = Dict(
    "ABn"             => filter(x -> haskey(fdg_suvr_map_12mo, x), id_ABn),
    "ABp_MTLn_NEOn"   => filter(x -> haskey(fdg_suvr_map_12mo, x), id_ABp_MTLn_NEOn),
    "ABp_MTLp_NEOn"   => filter(x -> haskey(fdg_suvr_map_12mo, x), id_ABp_MTLp_NEOn),
    "ABp_MTLp_NEOp"   => filter(x -> haskey(fdg_suvr_map_12mo, x), id_ABp_MTLp_NEOp)
)

id_ab_groups_12mo["ABn"]
id_ab_groups_12mo["ABp_MTLn_NEOn"]
id_ab_groups_12mo["ABp_MTLp_NEOn"]
id_ab_groups_12mo["ABp_MTLp_NEOp"]

id_fdg_groups_12mo["ABn"]
id_fdg_groups_12mo["ABp_MTLn_NEOn"]
id_fdg_groups_12mo["ABp_MTLp_NEOn"]
id_fdg_groups_12mo["ABp_MTLp_NEOp"]

function group_mean_from_map(ids::Vector{Int}, suvr_map::Dict{Int, Vector{Float64}})
    valid = [suvr_map[id] for id in ids if haskey(suvr_map, id)]
    return isempty(valid) ? missing : mean(reduce(hcat, valid); dims=2)[:, 1]
end

mean_ab_dict_12mo = Dict(k => group_mean_from_map(id_ab_groups_12mo[k], ab_suvr_map_12mo) for k in keys(id_ab_groups_12mo))
mean_fdg_dict_12mo = Dict(k => group_mean_from_map(id_fdg_groups_12mo[k], fdg_suvr_map_12mo) for k in keys(id_fdg_groups_12mo))

function summarize_demographics(suvr_map::Dict{Int, Vector{Float64}},
    demo_df::DataFrame)

rids = collect(keys(suvr_map))
sub  = demo_df[in.(demo_df.RID, Ref(rids)),
[:RID, :Age, :Sex, :Education, :Centiloids, :APOE4, :DX_bl]]
sub  = unique(sub, :RID)
n    = nrow(sub)

# ── simple means ───────────────────────────────────────────────────────
mean_age  = round(mean(skipmissing(sub.Age)),        digits=1)
mean_edu  = round(mean(skipmissing(sub.Education)),  digits=1)
mean_cent = round(mean(skipmissing(sub.Centiloids)), digits=1)
std_cent  = round(std(skipmissing(sub.Centiloids)),  digits=1)

female_pct = round(count(==("Female"), sub.Sex) / n, digits=2)

apoe4_pos  = count(x -> !ismissing(x) && x in (1,2), sub.APOE4)
apoe4_prop = round(apoe4_pos / count(!ismissing, sub.APOE4), digits=2)

# ── collapse diagnosis:  “MC”  → MCI  ─────────────────────────────────
cn_cnt  = 0
mci_cnt = 0
ad_cnt  = 0

for dx in skipmissing(sub.DX_bl)
dx_u = uppercase(String(dx))
if occursin("AD", dx_u)
ad_cnt  += 1
elseif occursin("MC", dx_u)      # ← single rule covers lMCI, eMCI, SMC, etc.
mci_cnt += 1
else
cn_cnt  += 1                 # everything else counts as CN
end
end

cn_prop  = round(cn_cnt  / n, digits=2)
mci_prop = round(mci_cnt / n, digits=2)
ad_prop  = round(ad_cnt  / n, digits=2)

return (
N               = n,
Age             = mean_age,
Gender          = female_pct,
Education       = mean_edu,
APOE4           = apoe4_prop,
Centiloids      = mean_cent,
Centiloids_std  = std_cent,
CN   = cn_prop,
MCI  = mci_prop,
AD   = ad_prop
)
end




ab_demo_dict_12mo = Dict(label => summarize_demographics(Dict(id => ab_suvr_map_12mo[id] for id in id_ab_groups_12mo[label]), demo_df) for label in keys(id_ab_groups_12mo))
fdg_demo_dict_12mo = Dict(label => summarize_demographics(Dict(id => fdg_suvr_map_12mo[id] for id in id_fdg_groups_12mo[label]), demo_df) for label in keys(id_fdg_groups_12mo))

function make_latex_table_PETclass(demo_dict)
    rows = ["N", "Age", "Gender", "Education", "APOE4",
            "CN", "MCI", "AD",               # ← new rows
            "Cent.", "Cent. std."]

    output = String[]
    push!(output, "\\begin{tabular}{l" * "c"^length(demo_dict) * "}")
    push!(output, "\\toprule")
    header = "Measure & " * join(keys(demo_dict), " & ") * " \\\\"
    push!(output, header)
    push!(output, "\\midrule")

    for row in rows
        vals = [string(getfield(demo, Symbol(row == "Cent."      ? :Centiloids :
                                             row == "Cent. std." ? :Centiloids_std :
                                             row)))
                for (_, demo) in demo_dict]
        push!(output, row * " & " * join(vals, " & ") * " \\\\")
    end

    push!(output, "\\bottomrule")
    push!(output, "\\end{tabular}")
    return join(output, "\n")
end



println("
LaTeX table for AB demographics (12mo):")
println(make_latex_table_PETclass(ab_demo_dict_12mo))

println("
LaTeX table for FDG demographics (12mo):")
println(make_latex_table_PETclass(fdg_demo_dict_12mo))
