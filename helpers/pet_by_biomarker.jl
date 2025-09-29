using ADNIDatasets
using Connectomes
using DrWatson
using CSV, DataFrames
using DelimitedFiles
using Statistics
using Dates
include(projectdir("helpers/functions.jl"))
include(projectdir("helpers/read_L.jl"))
import .Read_L: get_laplacian
_, L_labels, L_hemi, cortex = get_laplacian()


# GET DKT ATLAS NAMES
# read connectome and filter link weights below threshold, and get DKT names
connectome_path = Connectomes.connectome_path()
all_c = filter(Connectome(connectome_path; norm=true, weight_function = (n, l) -> n ), 1e-2);
cortex = filter(x -> get_lobe(x) != "subcortex", all_c.parc)
subcortex = filter(x -> get_node_id(x) ∉ get_node_id.(cortex), all_c.parc)
cortical_nodes = get_node_id.(cortex)
dktdict = Connectomes.node2FS()
dktnames = [dktdict[i] for i in get_node_id.(cortex)]

# these regions will be used to classify subjects into tau-negative
mtl_regions = ["entorhinal", "Left-Amygdala", "Right-Amygdala"]
mtl = findall(x -> x ∈ mtl_regions, get_label.(cortex))
neo_regions = ["inferiortemporal", "middletemporal"]
neo = findall(x -> x ∈ neo_regions, get_label.(cortex))
mtl_cutoff = 1.375
neo_cutoff = 1.395


# read tau data
tau_data_path = projectdir("data/PET-Data/UCBERKELEY_TAU_6MM_29Nov2024-AB-Status.csv")
tau_df = CSV.read(tau_data_path, DataFrame)
# Filter out rows with missing AB_Status and lacking qc
tau_df = filter(:AB_Status => x -> !ismissing(x), tau_df)
tau_df = filter(:qc_flag => x -> x>1, tau_df)


# read AB data
ab_data_path = projectdir("data/PET-Data/UCBERKELEY_AMY_6MM_29Nov2024.csv")
ab_df = CSV.read(ab_data_path, DataFrame)
unique(ab_df.qc_flag)
ab_df = filter(:qc_flag => >(1), ab_df)
dropmissing!(ab_df, :AMYLOID_STATUS)  # only keep scans with amyloid status
rename!(ab_df, :AMYLOID_STATUS => :AB_Status)
ab_df_fbp = filter(x -> x.TRACER == "FBP", ab_df)  # create copy with only FBP scans (for amyloid suvr, for fdg suvr we wanna keep all tracers)

# PUT TAU ROIS AND STATUS INTO TAU DATAFRAME
tau_data = ADNIDataset(tau_df, dktnames; min_scans=1, qc=true)

# put final ROI vectors into dataframe from ADNIDataset
tau_subjects = 1:(size(tau_data.SubjectData)[1])
tau_df.rois = Vector{Union{Missing, Vector{Float64}}}(missing, nrow(tau_df))
tau_df.MTL_Status = Vector{Union{Missing, Int}}(missing, nrow(tau_df))
tau_df.NEO_Status = Vector{Union{Missing, Int}}(missing, nrow(tau_df))
for subject in tau_subjects
    # number of scans per person
    n_scans = 1:tau_data.SubjectData[subject].n_scans
    ID = tau_data.SubjectData[subject].ID

    for scan in n_scans
        date = tau_data.SubjectData[subject].Data[scan].Date
        PET_SUVR = tau_data.SubjectData[subject].Data[scan].SUVR
        #  match the RID and SCANDATE to Dataframe and update the ROIS column
        idx = findfirst(row -> row.RID == ID && row.SCANDATE == date, eachrow(tau_df))
        if isnothing(idx)
            @warn "No match for RID=$ID and SCANDATE=$date"
            continue  # skip this scan
        end
        # add PET SUVR to ROIS
        tau_df.rois[idx] = PET_SUVR

        # now check what the MTL and NEO status is for that particular scan
        mtl_status = mean(PET_SUVR[mtl]) > mtl_cutoff ? 1 : 0
        neo_status = mean(PET_SUVR[neo]) > neo_cutoff ? 1 : 0
        tau_df.MTL_Status[idx] = mtl_status
        tau_df.NEO_Status[idx] = neo_status
    end
end
@info "missing roi scans" count(ismissing, tau_df.rois)

function assign_tau_status!(ab_df::DataFrame, tau_df::DataFrame)
    ab_df.MTL_Status = Vector{Union{Missing, Int}}(missing, nrow(ab_df))
    ab_df.NEO_Status = Vector{Union{Missing, Int}}(missing, nrow(ab_df))

    for i in 1:nrow(ab_df)
        rid = ab_df.RID[i]
        scan_date = ab_df.SCANDATE[i]

        # Match tau scans by RID
        tau_matches = filter(row -> row.RID == rid, eachrow(tau_df))

        # Compute time differences
        time_diffs = [abs(Dates.value(row.SCANDATE - scan_date)) for row in tau_matches]

        # Keep only matches within ±12 months
        within_range = findall(d -> d ≤ round(Int, 365.25 * 1), time_diffs)

        if isempty(within_range)
            continue  # no valid tau scan
        end

        # Pick closest in time
        closest_idx = within_range[argmin(time_diffs[within_range])]
        closest_tau = tau_matches[closest_idx]

        ab_df.MTL_Status[i] = closest_tau.MTL_Status
        ab_df.NEO_Status[i] = closest_tau.NEO_Status
    end

    @info "Assigned tau status to $(nrow(ab_df) - count(ismissing, ab_df.MTL_Status)) / $(nrow(ab_df)) amyloid scans"
    return ab_df
end
ab_df = assign_tau_status!(ab_df, tau_df)
ab_df_fbp = assign_tau_status!(ab_df_fbp, tau_df)




# NOW WE FILTER THE AMYLOID SCANS BY BIOMARKER STATUS
function select_scans(df::DataFrame; ab::Int, mtl::Union{Int, Nothing}=nothing, neo::Union{Int, Nothing}=nothing)
    filtered = filter(eachrow(df)) do row
        # Always require AB_Status to be present and match
        if ismissing(row.AB_Status) || row.AB_Status != ab
            return false
        end

        # If MTL_Status is specified, it must be non-missing and match
        if mtl !== nothing
            if ismissing(row.MTL_Status) || row.MTL_Status != mtl
                return false
            end
        end

        # If NEO_Status is specified, it must be non-missing and match
        if neo !== nothing
            if ismissing(row.NEO_Status) || row.NEO_Status != neo
                return false
            end
        end

        return true
    end |> DataFrame

    sort!(filtered, [:RID, :SCANDATE])
    grouped = groupby(filtered, :RID)
    return combine(grouped) do subdf
        first(subdf, 1)
    end
end

# BIOMARKER STATUS AMYLOID DATAFRAMES, ONE SCAN PER SUBJECT
ab_ABn_df = select_scans(ab_df_fbp; ab=0)
ab_ABp_MTLn_NEOn_df = select_scans(ab_df_fbp; ab=1, mtl=0, neo=0)
ab_ABp_MTLp_NEOn_df = select_scans(ab_df_fbp; ab=1, mtl=1, neo=0)
ab_ABp_MTLp_NEOp_df = select_scans(ab_df_fbp; ab=1, mtl=1, neo=1)
# weird ones
ab_ABn_MTLp_NEOn_df = select_scans(ab_df_fbp; ab=0, mtl=1, neo=0) 
ab_ABn_MTLp_NEOp_df = select_scans(ab_df_fbp; ab=0, mtl=1, neo=1) 
ab_ABn_MTLn_NEOp_df = select_scans(ab_df_fbp; ab=0, mtl=0, neo=1) 
ab_ABp_MTLn_NEOp_df = select_scans(ab_df_fbp; ab=1, mtl=0, neo=1) 


# BIOMARKER STATUS, AMYLOID ROIS
ab_ABn = ADNIDataset(ab_ABn_df, dktnames; min_scans=1, reference_region="WHOLECEREBELLUM")
ab_ABp_MTLn_NEOn = ADNIDataset(ab_ABp_MTLn_NEOn_df, dktnames; min_scans=1, reference_region="WHOLECEREBELLUM")
ab_ABp_MTLp_NEOn = ADNIDataset(ab_ABp_MTLp_NEOn_df, dktnames; min_scans=1, reference_region="WHOLECEREBELLUM")
ab_ABp_MTLp_NEOp = ADNIDataset(ab_ABp_MTLp_NEOp_df, dktnames; min_scans=1, reference_region="WHOLECEREBELLUM")


# get rois
ab_ABn_rois = get_initial_conditions.(ab_ABn)
ab_ABp_MTLn_NEOn_rois = get_initial_conditions.(ab_ABp_MTLn_NEOn)
ab_ABp_MTLp_NEOn_rois = get_initial_conditions.(ab_ABp_MTLp_NEOn)
ab_ABp_MTLp_NEOp_rois = get_initial_conditions.(ab_ABp_MTLp_NEOp)



# find regions of interest to normalize by neighbours (PET scans unreliable in these regions)
roi_dict = Dict("bankssts" => ["inferiorparietal", "middletemporal", "superiortemporal", "bankssts"],
                "frontalpole" => ["lateralorbitofrontal", "medialorbitofrontal", "rostralmiddlefrontal", "superiorfrontal", "frontalpole"],
                "temporalpole" => ["inferiortemporal", "middletemporal", "superiortemporal", "entorhinal", "temporalpole"])
roi_idx = [findall(x -> x == roi, get_label.(cortex)) for roi in keys(roi_dict)]
roi_adjacent_idx =  [findall(x -> x ∈ roi_dict[roi], get_label.(cortex)) for roi in keys(roi_dict)]
ab_ABn_rois = [smooth_rois!(r, roi_idx, roi_adjacent_idx) for r in ab_ABn_rois]
ab_ABp_MTLn_NEOn_rois = [smooth_rois!(r, roi_idx, roi_adjacent_idx) for r in ab_ABp_MTLn_NEOn_rois]
ab_ABp_MTLp_NEOn_rois = [smooth_rois!(r, roi_idx, roi_adjacent_idx) for r in ab_ABp_MTLp_NEOn_rois]
ab_ABp_MTLp_NEOp_rois = [smooth_rois!(r, roi_idx, roi_adjacent_idx) for r in ab_ABp_MTLp_NEOp_rois]

# save in dictionary
ab_suvr = Dict("ABn" => ab_ABn_rois, "ABp_MTLn_NEOn" => ab_ABp_MTLn_NEOn_rois, "ABp_MTLp_NEOn" => ab_ABp_MTLp_NEOn_rois, "ABp_MTLp_NEOp" => ab_ABp_MTLp_NEOp_rois )
ab_suvr["ABp_MTLp_NEOp"]
# NOW MOVE ON TO FDG
fdg_dict = parse_fdg_folder("data/FDG_all_subjects")
fdg_dict = filter_fdg_by_cortical_nodes(fdg_dict, cortical_nodes)
fdg_dict = smooth_all_suvrs(fdg_dict, L_labels, L_hemi; suvr_field = :fdg_suvr, date_field = :fdg_date)

# CREATE FDG DATAFRAME WITH RID, DATE, ROIS, AND AB/TAU STATUS
fdg_rows = []
for (rid, scans) in fdg_dict
    for scan in scans
        push!(fdg_rows, (
            RID = rid,
            SCANDATE = scan.fdg_date,
            rois = scan.fdg_suvr,
            AB_Status = missing::Union{Missing, Int},
            MTL_Status = missing::Union{Missing, Int},
            NEO_Status = missing::Union{Missing, Int}
        ))
    end
end
# Turn into a DataFrame
fdg_df = DataFrame(fdg_rows)
fdg_df.AB_Status   = Vector{Union{Missing, Int}}(missing, nrow(fdg_df))
fdg_df.MTL_Status  = Vector{Union{Missing, Int}}(missing, nrow(fdg_df))
fdg_df.NEO_Status  = Vector{Union{Missing, Int}}(missing, nrow(fdg_df))



# GET AB/TAU STATUS INTO FDG DATAFRAME, ONLY MATCH TO AMYLOID SCANS TAKEN WITHIN 12 MONTHS, AND PREFER SCANS THAT HAVE NONMISSING TAU STATUS
for i in 1:nrow(fdg_df)
    rid = fdg_df.RID[i]
    fdg_date = fdg_df.SCANDATE[i]

    # Filter amyloid scans for same subject
    ab_matches = filter(row -> row.RID == rid, eachrow(ab_df))

    # Compute time differences
    time_diffs = [abs(Dates.value(row.SCANDATE - fdg_date)) for row in ab_matches]
    within_12mo = findall(d -> d ≤ round(Int, 365.25 * 1), time_diffs)

    if isempty(within_12mo)
        continue  # no eligible amyloid scans
    end

    # Restrict to eligible rows
    eligible = ab_matches[within_12mo]
    eligible_diffs = time_diffs[within_12mo]

    # Prefer non-missing MTL_Status
    has_tau = findall(i -> !ismissing(eligible[i].MTL_Status), 1:length(eligible))

    if !isempty(has_tau)
        # Pick closest among those with tau status
        closest_idx = has_tau[argmin(eligible_diffs[has_tau])]
    else
        # Pick closest among all eligible
        closest_idx = argmin(eligible_diffs)
    end

    matched = eligible[closest_idx]

    # Fill in the status columns
    fdg_df.AB_Status[i] = matched.AB_Status
    fdg_df.MTL_Status[i] = matched.MTL_Status
    fdg_df.NEO_Status[i] = matched.NEO_Status
end

# Select scans
fdg_ABn_df = select_scans(fdg_df,ab=0)
fdg_ABp_MTLn_NEOn_df = select_scans(fdg_df,ab=1, mtl=0, neo=0)
fdg_ABp_MTLp_NEOn_df = select_scans(fdg_df,ab=1, mtl=1, neo=0)
fdg_ABp_MTLp_NEOp_df = select_scans(fdg_df,ab=1, mtl=1, neo=1)
# weird ones
fdg_ABn_MTLp_NEOn_df = select_scans(fdg_df; ab=0, mtl=1, neo=0) 
fdg_ABn_MTLp_NEOp_df = select_scans(fdg_df; ab=0, mtl=1, neo=1) 
fdg_ABn_MTLn_NEOp_df = select_scans(fdg_df; ab=0, mtl=0, neo=1) 
fdg_ABp_MTLn_NEOp_df = select_scans(fdg_df; ab=1, mtl=0, neo=1) 


# GET FDG ROIs
fdg_ABn_rois = fdg_ABn_df.rois
fdg_ABp_MTLn_NEOn_rois = fdg_ABp_MTLn_NEOn_df.rois
fdg_ABp_MTLp_NEOn_rois = fdg_ABp_MTLp_NEOn_df.rois
fdg_ABp_MTLp_NEOp_rois = fdg_ABp_MTLp_NEOp_df.rois
fdg_suvr = Dict("ABn" => fdg_ABn_rois, "ABp_MTLn_NEOn" => fdg_ABp_MTLn_NEOn_rois, "ABp_MTLp_NEOn" => fdg_ABp_MTLp_NEOn_rois, "ABp_MTLp_NEOp" => fdg_ABp_MTLp_NEOp_rois )


# GET DEMOGRAPHICS
demo_df = CSV.read(projectdir("data", "adni_merge.csv"), DataFrame)
rename!(demo_df, Dict(:PTEDUCAT => :Education, :AGE => :Age, :PTGENDER => :Sex))
cent_df = CSV.read(projectdir("data/PET-Data/UCBERKELEY_AMY_6MM_29Nov2024.csv"), DataFrame)
demo_df = leftjoin(demo_df, cent_df[:, [:RID, :CENTILOIDS]], on = :RID)
rename!(demo_df, Dict(:CENTILOIDS => :Centiloids))

function summarize_demographics(df::DataFrame, demo_df::DataFrame)
    rids = unique(df.RID)
    sub = demo_df[in.(demo_df.RID, Ref(rids)),
                  [:RID, :Age, :Sex, :Education, :Centiloids, :APOE4, :DX_bl]]
    sub = unique(sub, :RID)
    n = nrow(sub)

    mean_age = round(mean(skipmissing(sub.Age)), digits=1)
    mean_edu = round(mean(skipmissing(sub.Education)), digits=1)
    mean_cent = round(mean(skipmissing(sub.Centiloids)), digits=1)
    std_cent  = round(std(skipmissing(sub.Centiloids)), digits=1)

    female_pct = round(count(==("Female"), sub.Sex) / n, digits=2)

    apoe4_pos = count(x -> !ismissing(x) && x in (1,2), sub.APOE4)
    apoe4_prop = round(apoe4_pos / count(!ismissing, sub.APOE4), digits=2)

    cn_cnt, mci_cnt, ad_cnt = 0, 0, 0
    for dx in skipmissing(sub.DX_bl)
        dx_u = uppercase(String(dx))
        if occursin("AD", dx_u)
            ad_cnt += 1
        elseif occursin("MC", dx_u)
            mci_cnt += 1
        else
            cn_cnt += 1
        end
    end

    cn_prop  = round(cn_cnt / n, digits=2)
    mci_prop = round(mci_cnt / n, digits=2)
    ad_prop  = round(ad_cnt / n, digits=2)

    return (
        N               = n,
        Age             = mean_age,
        Gender          = female_pct,
        Education       = mean_edu,
        APOE4           = apoe4_prop,
        Centiloids      = mean_cent,
        Centiloids_std  = std_cent,
        CN              = cn_prop,
        MCI             = mci_prop,
        AD              = ad_prop
    )
end
function make_latex_table_PETclass(demo_dict, ordered_keys)
    rows = ["N", "Age", "Gender", "Education", "APOE4",
            "CN", "MCI", "AD", "Cent.", "Cent. std."]

    output = String[]
    push!(output, "\\begin{tabular}{l" * "c"^length(ordered_keys) * "}")
    push!(output, "\\toprule")
    header = "Measure & " * join(ordered_keys, " & ") * " \\\\"
    push!(output, header)
    push!(output, "\\midrule")

    for row in rows
        vals = [string(getfield(demo_dict[k], Symbol(row == "Cent."      ? :Centiloids :
                                                     row == "Cent. std." ? :Centiloids_std :
                                                     row)))
                for k in ordered_keys]
        push!(output, row * " & " * join(vals, " & ") * " \\\\")
    end

    push!(output, "\\bottomrule")
    push!(output, "\\end{tabular}")
    return join(output, "\n")
end


ordered_keys = ["ABn", "ABp_MTLn_NEOn", "ABp_MTLp_NEOn", "ABp_MTLp_NEOp"]

ab_demo_dict = Dict(
    "ABn"             => summarize_demographics(ab_ABn_df, demo_df),
    "ABp_MTLn_NEOn"   => summarize_demographics(ab_ABp_MTLn_NEOn_df, demo_df),
    "ABp_MTLp_NEOn"   => summarize_demographics(ab_ABp_MTLp_NEOn_df, demo_df),
    "ABp_MTLp_NEOp"   => summarize_demographics(ab_ABp_MTLp_NEOp_df, demo_df)
)

fdg_demo_dict = Dict(
    "ABn"             => summarize_demographics(fdg_ABn_df, demo_df),
    "ABp_MTLn_NEOn"   => summarize_demographics(fdg_ABp_MTLn_NEOn_df, demo_df),
    "ABp_MTLp_NEOn"   => summarize_demographics(fdg_ABp_MTLp_NEOn_df, demo_df),
    "ABp_MTLp_NEOp"   => summarize_demographics(fdg_ABp_MTLp_NEOp_df, demo_df)
)

println("\nLaTeX table for AB demographics:")
println(make_latex_table_PETclass(ab_demo_dict, ordered_keys))

println("\nLaTeX table for FDG demographics:")
println(make_latex_table_PETclass(fdg_demo_dict, ordered_keys))
