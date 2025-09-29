#!/usr/bin/env julia --project
module process_HABS_dataframes
export HABS_tau_dataframe

using CSV, DataFrames, Dates, Connectomes
using CategoricalArrays
include("Read_L.jl")
import .Read_L: get_laplacian
include("functions.jl")

# find regions of interest to normalize by neighbours (PET scans unreliable in these regions)
function HABS_tau_dataframe(use_baseline_PET)
    connectome_path = Connectomes.connectome_path()
    all_c = filter(Connectome(connectome_path; norm=true, weight_function = (n, l) -> n ), 1e-2);
    cortex = filter(x -> get_lobe(x) != "subcortex", all_c.parc)
    roi_dict = Dict("bankssts" => ["inferiorparietal", "middletemporal", "superiortemporal", "bankssts"],
                    "frontalpole" => ["lateralorbitofrontal", "medialorbitofrontal", "rostralmiddlefrontal", "superiorfrontal", "frontalpole"],
                    "temporalpole" => ["inferiortemporal", "middletemporal", "superiortemporal", "entorhinal", "temporalpole"])
    roi_idx = [findall(x -> x == roi, get_label.(cortex)) for roi in keys(roi_dict)]
    roi_adjacent_idx =  [findall(x -> x ∈ roi_dict[roi], get_label.(cortex)) for roi in keys(roi_dict)]


    # --- 1) Define PET files and helper to parse dates ---
    PET_FILES = Dict(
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
    FDG_dataframe = load_pet(PET_FILES["FDG"])
    PIB_dataframe = load_pet(PET_FILES["PIB"])
    TAU_dataframe = load_pet(PET_FILES["TAU"])
    # get structural connectome labels
    L, L_labels, L_hemi = get_laplacian()
    nROIs = length(L_labels)

    function create_suvr_col!(df, labels, suvr_prefix)
        df.suvrs = Vector{Union{Missing, Vector{Float64}}}(missing, nrow(df))
        for r in 1:nrow(df)
            SUVRs = zeros(size(L_labels)[1])
            for i in 1:nROIs
                raw = labels[i]
                base = occursin("-", raw) ? split(raw, "-", limit=2)[end] : raw
                hemi = L_hemi[i] == "left"  ? "lh" : "rh"
                suvr_col = Symbol(suvr_prefix * base * "_" * hemi)
                SUVRs[i] = Float64(df[r,suvr_col])
            end
            SUVRs = smooth_rois!(SUVRs, roi_idx, roi_adjacent_idx)
            df[r,:suvrs] = SUVRs
        end
        return df
    end


    # get column :suvrs in each dataframe that has the relevant PET suvrs (72 vectors)
    FDG_dataframe = create_suvr_col!(FDG_dataframe, L_labels, PET_FILES["FDG"].suvr_prefix)
    PIB_dataframe = create_suvr_col!(PIB_dataframe, L_labels, PET_FILES["PIB"].suvr_prefix)
    TAU_dataframe = create_suvr_col!(TAU_dataframe, L_labels, PET_FILES["TAU"].suvr_prefix)


    # normalize FDG by the pons
    for i in nrow(FDG_dataframe)
        FDG_dataframe[i,:suvrs] = FDG_dataframe[i,:suvrs] ./ FDG_dataframe[i,:FDG_FS_SUVR_Pons]
    end



    # make tau-centered dataframe, add ab_suvr, ab_date, fdg_suvr, and fdg_date to TAU_dataframe, dependent on use_baseline_PET
    function centered_dataframe!(tau_df, ab_df, fdg_df; use_baseline_PET=false, max_months=12)
        tau_df.ab_suvr = Vector{Union{Missing, Vector{Float64}}}(missing, nrow(tau_df))
        tau_df.fdg_suvr = Vector{Union{Missing, Vector{Float64}}}(missing, nrow(tau_df))
        tau_df.ab_date = Vector{Union{Missing, Date}}(missing, nrow(tau_df))
        tau_df.fdg_date = Vector{Union{Missing, Date}}(missing, nrow(tau_df))
        # go through each tau scan
        for i in 1:nrow(tau_df) 
            tau_date = tau_df[i,:TAU_date] 
            subject_id = tau_df[i,:subject_id]

            if use_baseline_PET
                # PIB
                ab_df_id = ab_df[findall(ab_df.subject_id .== subject_id),:]
                idx = isempty(ab_df_id) ? missing : argmin(ab_df_id.PIB_date)
                ab_suvr = ismissing(idx) ? missing : ab_df_id[idx,:suvrs]
                # FDG
                fdg_df_id = fdg_df[findall(fdg_df.subject_id .== subject_id),:]
                idx = isempty(fdg_df_id) ? missing : argmin(fdg_df_id.FDG_date)
                fdg_suvr = ismissing(idx) ? missing : fdg_df_id[idx,:suvrs]
            else
                # PIB
                ab_df_id = ab_df[findall(ab_df.subject_id .== subject_id), :]
                if isempty(ab_df_id)
                    idx = missing
                else
                    day_diffs = abs.(ab_df_id.PIB_date - tau_date)
                    min_idx = argmin(day_diffs)
                    threshold = Day(30* max_months)
                    idx = day_diffs[min_idx] > threshold ? missing : min_idx
                end
                ab_suvr = ismissing(idx) ? missing : ab_df_id[idx,:suvrs]
                # FDG
                fdg_df_id = fdg_df[findall(fdg_df.subject_id .== subject_id), :]
                if isempty(fdg_df_id)
                    idx = missing
                else
                    day_diffs = abs.(fdg_df_id.FDG_date - tau_date)
                    min_idx = argmin(day_diffs)
                    @info "day diff" day_diffs[min_idx]
                    threshold = Day(30* max_months)
                    idx = day_diffs[min_idx] > threshold ? missing : min_idx
                end
                fdg_suvr = ismissing(idx) ? missing : fdg_df_id[idx,:suvrs]


            end
            tau_df[i,:ab_suvr] = ab_suvr
            tau_df[i,:fdg_suvr] = fdg_suvr
            #tau_df[i,:ab_date] = ab_df_id[min_idx, :PIB_date]
            #tau_df[i,:fdg_date] = fdg_df_id[min_idx, :FDG_date]

        end
        return nothing
    end

    # add relevant PIB and FDG suvrs to tau dataframe
    centered_dataframe!(TAU_dataframe, PIB_dataframe, FDG_dataframe; use_baseline_PET=use_baseline_PET)
    rename!(TAU_dataframe, :suvrs => :tau_suvr)



    # ADD DEMOGRAPHICS TO TAU DATAFRAME
    # ── Load demographics ─────────────────────────────────────────────────────────
    demo = CSV.read("data/habs/HABS_PDR3_demographics.csv", DataFrame)
    dx   = CSV.read("data/habs/HABS_PDR3_ClinicalMeasures.csv", DataFrame)

    # change demo names to be consistent with ADNI
    rename!(demo, :NP_Age => :Age_bl)
    rename!(demo, :np_date => :date_bl)
    rename!(demo, :BiologicalSex => :Sex)
    rename!(demo, :YrsEd => :Education)
    rename!(demo, :E4_Status => :APOE4)
    # same for dx
    rename!(dx, :NP_Diag_HABS_Dx => :Diagnosis)
    rename!(dx, :NP_date => :Diagnosis_date)

    # add demographics to tau dataframe
    function add_demographics!(tau_df, demo, dx)
        tau_df.Diagnosis = Vector{Union{Missing, String}}(missing, nrow(tau_df))
        tau_df.Age = Vector{Union{Missing, Float64}}(missing, nrow(tau_df))
        tau_df.Sex = Vector{Union{Missing, String}}(missing, nrow(tau_df))
        tau_df.Education = Vector{Union{Missing, Float64}}(missing, nrow(tau_df))
        tau_df.APOE4_status = Vector{Union{Missing, String}}(missing, nrow(tau_df))
        for i in 1:nrow(tau_df)
            # get right subject row for demo df
            subject_id = tau_df[i,:subject_id]
            demo_row = findall(demo[!,:subject_id] .== subject_id)[1]

            # get correct age at scan
            tau_date = tau_df[i,:TAU_date]
            bl_date = demo[demo_row,:date_bl]
            scan_age = Dates.value(tau_date - bl_date) / 365.0 + demo[demo_row,:Age_bl]
            tau_df[i,:Age] = scan_age

            # get gender
            if demo[demo_row,:Sex] == "F"
                tau_df[i,:Sex] = "Female"
            else
                tau_df[i,:Sex] = "Male"
            end

            # education 
            tau_df[i,:Education] = demo[demo_row,:Education]

            # APOE4
            if demo[demo_row,:APOE4] == "e4+"
                tau_df[i,:APOE4_status] = "APOE4+"
            else
                tau_df[i,:APOE4_status] = "APOE4-"
            end


            # DIAGNOSIS
            dx_rows = findall(dx[!,:subject_id] .== subject_id)
            dx_id = dx[dx_rows,:]


            # find diagnosis closest to tau scan date
            day_diffs = abs.(dx_id.Diagnosis_date - tau_date)
            min_idx = argmin(day_diffs)  # closest date
            diagn = dx_id[min_idx,:Diagnosis]
            if diagn == "Dementia"
                diagn = "AD"
            elseif diagn == "NaN"
                diagn = missing
            end
            tau_df[i,:Diagnosis] = diagn
    

        end
        return nothing
    end

    # add the demographics 
    add_demographics!(TAU_dataframe, demo, dx)
    rename!(TAU_dataframe, :subject_id => :RID)    
    rename!(TAU_dataframe, :TAU_date => :tau_date)    

    # finished!
    return TAU_dataframe
end
end