using CSV, DataFrames, Statistics, GLM, PrettyTables, HypothesisTests, CategoricalArrays, Printf
using DifferentialEquations, DrWatson, Connectomes, Dates
include(projectdir("helpers/functions.jl"))  # contains average_pet_by_diagnosis
neighbour_normalize = true
tau_PVC = false
FBP_only = true
include(projectdir("helpers/read_data.jl"))  # defines ab_data, tau_data
include(projectdir("helpers/braak-regions.jl"))
include(projectdir("helpers/read_L.jl"))
import .Read_L: get_laplacian
_, L_labels, L_hemi, cortex = get_laplacian()

# ─── Load and merge demographics ─────────────────────────────────────────────
demo_df = CSV.read(projectdir("data", "adni_merge.csv"), DataFrame)
rename!(demo_df, Dict(:PTEDUCAT => :Education))

cent_df = CSV.read(projectdir("data/PET-Data/UCBERKELEY_AMY_6MM_29Nov2024.csv"), DataFrame)
demo_df = leftjoin(demo_df, cent_df[:, [:RID, :CENTILOIDS]], on=:RID)
println(names(demo_df))
rename!(demo_df, Dict(:CENTILOIDS => :Centiloids))


unique(names(demo_df))
unique(demo_df.DX)

# ─── Process Aβ PET ──────────────────────────────────────────────────────────
ab_dict = convert_adni_dataset_to_dict(ab_data_all)
ab_dict = smooth_all_suvrs(ab_dict, L_labels, L_hemi; suvr_field=:ab_suvr, date_field=:ab_date)

# ─── Process FDG PET ─────────────────────────────────────────────────────────
fdg_dict = parse_fdg_folder("data/FDG_all_subjects/")
fdg_dict = filter_fdg_by_cortical_nodes(fdg_dict, cortical_nodes)
fdg_dict = smooth_all_suvrs(fdg_dict, L_labels, L_hemi; suvr_field=:fdg_suvr, date_field=:fdg_date)

# ---- average pet
ab_avg, ab_counts = average_pet_by_diagnosis(ab_dict, demo_df, :ab_suvr, :ab_date)
fdg_avg, fdg_counts = average_pet_by_diagnosis(fdg_dict, demo_df, :fdg_suvr, :fdg_date)
ab_avg
fdg_avg

# get average across groups too
function weighted_average(group_avgs::Dict{String, Vector{Float64}}, group_counts::Dict{String, Int})
    vecs, weights = [], []
    for g in ["CN", "MCI", "AD"]
        if haskey(group_avgs, g) && haskey(group_counts, g)
            push!(vecs, group_counts[g] .* group_avgs[g])
            push!(weights, group_counts[g])
        end
    end
    return sum(vecs) ./ sum(weights)
end
ab_all_avg  = weighted_average(ab_avg, ab_counts)
fdg_all_avg = weighted_average(fdg_avg, fdg_counts)

group_avg_suvrs = Dict(
    "AB_CN"   => ab_avg["CN"],
    "AB_MCI"  => ab_avg["MCI"],
    "AB_AD"   => ab_avg["AD"],
    "AB_ALL"  => ab_all_avg,
    "FDG_CN"  => fdg_avg["CN"],
    "FDG_MCI" => fdg_avg["MCI"],
    "FDG_AD"  => fdg_avg["AD"],
    "FDG_ALL" => fdg_all_avg
)

println("Computed group-averaged SUVR vectors for FDG and Aβ (subjects for which we have diagnosis, but not necessarily AB/tau classifications):")
for g in ["CN", "MCI", "AD"]
    println("  AB  $g: $(get(ab_counts, g, 0)) subjects")
    println("  FDG $g: $(get(fdg_counts, g, 0)) subjects")
end

# ---- PRINT DEMOGRAPHICS ---------------------------------------
# ─── Demographic Summary Helper ──────────────────────────────────────────────
function summarize_demographics_group(df::DataFrame)
    n = nrow(df)
    mean_age = mean(skipmissing(df.AGE))
    sex_counts = combine(groupby(df, :PTGENDER), nrow => :Count)
    education = mean(skipmissing(df.Education))
    return (
        N = n,
        Age_mean = round(mean_age, digits=1),
        Sex = sex_counts,
        Education_mean = round(education, digits=1)
    )
end


# ─── Remap DX_bl into Diagnosis consistent with average_pet_by_diagnosis ─────
demo_df = transform(demo_df, :DX => ByRow(dx -> dx == "CN" || dx == "SMC" ? "CN" :
                                             dx == "AD" ? "AD" :
                                             occursin("MCI", dx) ? "MCI" : missing) => :Diagnosis)


function average_pet_by_diagnosis2(pet_dict::Dict, demo_df::DataFrame, suvr_field::Symbol, date_field::Symbol)
    subject_ids = intersect(keys(pet_dict), demo_df.RID)

    rows = []
    for rid in subject_ids
        scans = get(pet_dict, rid, [])
        if isempty(scans)
            continue
        end
        sorted = sort(scans, by = x -> getfield(x, date_field))
        earliest = first(sorted)
        suvr = getfield(earliest, suvr_field)
        if !(isa(suvr, Vector{Float64}) && length(suvr) > 0)
            continue
        end
        push!(rows, (
            RID = rid,
            SUVR = suvr
        ))
    end

    df = DataFrame(rows)
    df = leftjoin(df, demo_df[:, [:RID, :AGE, :PTGENDER, :Education, :DX_bl, :Centiloids, :APOE4]], on = :RID)

    df.Diagnosis = map(dx -> dx == "CN" || dx == "SMC" ? "CN" :
                                dx == "AD" ? "AD" :
                                occursin("MCI", dx) ? "MCI" : missing,
                        df.DX_bl)

    df = dropmissing(df, [:SUVR, :Diagnosis])
    df = unique(df, :RID)

    out = Dict{String, Vector{Float64}}()
    counts = Dict{String, Int}()
    for g in ["CN", "MCI", "AD"]
        sub = df[df.Diagnosis .== g, :]
        if nrow(sub) == 0
            continue
        end
        suvr_mat = reduce(hcat, sub.SUVR)
        out[g] = mean(suvr_mat; dims=2)[:, 1]
        counts[g] = nrow(sub)
    end

    return out, counts, df  # <── ADD THIS!
end
                                            
                                            

ab_avg, ab_counts, ab_subject_df = average_pet_by_diagnosis2(ab_dict, demo_df, :ab_suvr, :ab_date)
fdg_avg, fdg_counts, fdg_subject_df = average_pet_by_diagnosis2(fdg_dict, demo_df, :fdg_suvr, :fdg_date)


# Now get demographics
ab_demo_dict = Dict()
fdg_demo_dict = Dict()

for diag in ["CN", "MCI", "AD"]
    demo_ab  = ab_subject_df[ab_subject_df.Diagnosis .== diag, :]
    demo_fdg = fdg_subject_df[fdg_subject_df.Diagnosis .== diag, :]

    # Count APOE4+ (1 or 2), ignoring missing values
    ab_apoe4_pos = count(x -> !ismissing(x) && x in (1, 2), demo_ab.APOE4)
    fdg_apoe4_pos = count(x -> !ismissing(x) && x in (1, 2), demo_fdg.APOE4)


    ab_demo_dict[diag] = (
        N = nrow(demo_ab),
        Age = round(mean(skipmissing(demo_ab.AGE)), digits=1),
        Education = round(mean(skipmissing(demo_ab.Education)), digits=1),
        Centiloids = round(mean(skipmissing(demo_ab.Centiloids)), digits=1),
        Centiloids_std = round(std(skipmissing(demo_ab.Centiloids)), digits=1),
        Sex = combine(groupby(demo_ab, :PTGENDER), nrow => :Count),
        APOE4 = round(ab_apoe4_pos / nrow(demo_ab), digits=2)
    )

    fdg_demo_dict[diag] = (
        N = nrow(demo_fdg),
        Age = round(mean(skipmissing(demo_fdg.AGE)), digits=1),
        Education = round(mean(skipmissing(demo_fdg.Education)), digits=1),
        Centiloids = round(mean(skipmissing(demo_fdg.Centiloids)), digits=1),
        Centiloids_std = round(std(skipmissing(demo_fdg.Centiloids)), digits=1),
        Sex = combine(groupby(demo_fdg, :PTGENDER), nrow => :Count),
        APOE4 = round(fdg_apoe4_pos / nrow(demo_fdg), digits=2)
    )


    println("
Diagnosis group: $diag")
    println("  Aβ subjects: $(nrow(demo_ab))")
    display(ab_demo_dict[diag])
    println("  FDG subjects: $(nrow(demo_fdg))")
    display(fdg_demo_dict[diag])
end

function make_latex_table_diagnosis(demo_dict)
    rows = ["N", "Age", "Gender", "Education", "APOE4", "Cent.", "Cent. std."]
    output = String[]
    push!(output, "\begin{tabular}{lccc}")
    push!(output, "\toprule")
    header = "Measure & CN & MCI & AD \\" 
    push!(output, header)
    push!(output, "\\midrule")
    for row in rows
        vals = String[]
        for key in ["CN", "MCI", "AD"]
            demo = demo_dict[key]
            if row == "N"
                push!(vals, string(demo.N))
            elseif row == "Age"
                push!(vals, string(demo.Age))
            elseif row == "Gender"
                total = demo.N
                counts = Dict(demo.Sex.PTGENDER .=> demo.Sex.Count)
                female = get(counts, "Female", 0)
                pct = round(female / total, digits=2)
                push!(vals, string(pct))
            elseif row == "Education"
                push!(vals, string(demo.Education))
            elseif row == "APOE4"
                push!(vals, string(demo.APOE4))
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
    return join(output, "\n")
end


println("
LaTeX table for AB by diagnosis:")
println(make_latex_table_diagnosis(ab_demo_dict))

println("
LaTeX table for FDG by diagnosis:")
println(make_latex_table_diagnosis(fdg_demo_dict))

