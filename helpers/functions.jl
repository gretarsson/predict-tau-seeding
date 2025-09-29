using CSV, DataFrames, Connectomes, ADNIDatasets
using GLMakie, Statistics, Distributions, StatsModels, StatsBase, HypothesisTests, Colors
using DataFrames: names
using Dates, Printf, LinearAlgebra
using Makie


function normalise!(data, lower)
    for i in 1:size(data, 1)
        lower_mask = data[i,:] .< lower[i]
        data[i, lower_mask] .= lower[i]
    end
end

function normalise(data, lower)
    _data = deepcopy(data)
    normalise!(_data, lower)
    _data
end

function normalise!(data, lower, upper)
    for i in 1:size(data, 1)
        lower_mask = data[i,:] .< lower[i]
        data[i, lower_mask] .= lower[i]
        upper_mask = data[i,:] .> upper[i]
        data[i, upper_mask] .= upper[i]
    end
end

function normalise(data, lower, upper)
    _data = deepcopy(data)
    normalise!(_data, lower, upper)
    _data
end

function regional_mean(data::ADNIDataset, rois, sub)
    subsuvr = calc_suvr(data, sub)
    mean(subsuvr[rois,end])  # last scan
    #mean(subsuvr[rois,1])  # first scan
end

function regional_mean(data::ADNISubject, rois)
    subsuvr = calc_suvr(data)
    mean(subsuvr[rois,end]) # last scan
    #mean(subsuvr[rois,1])  # first scan
end

function regional_mean(data::ADNISubject, rois, idx)
    subsuvr = calc_suvr(data)
    mean(subsuvr[rois,idx])
end

function mtl_neo_status(data, mtl, neo, mtl_cutoff, neo_cutoff)
    tau_pos = filter(x -> regional_mean(x, mtl) >= mtl_cutoff || regional_mean(x, neo) >= neo_cutoff, data)
    tau_neg = filter(x -> regional_mean(x, mtl) < mtl_cutoff && regional_mean(x, neo) < neo_cutoff, data)
    return tau_pos, tau_neg
end

function tau_positivity(data, mtl, neo, mtl_cutoff, neo_cutoff)
    tau_pos = filter(x -> regional_mean(x, mtl) >= mtl_cutoff || regional_mean(x, neo) >= neo_cutoff, data)
    tau_neg = filter(x -> regional_mean(x, mtl) < mtl_cutoff && regional_mean(x, neo) < neo_cutoff, data)
    return tau_pos, tau_neg
end

function tau_positivity(data, mtl, neo, mtl_cutoff, neo_cutoff, idx)
    tau_pos = filter(x -> regional_mean(x, mtl, idx) >= mtl_cutoff || regional_mean(x, neo) >= neo_cutoff, data)
    tau_neg = filter(x -> regional_mean(x, mtl, idx) < mtl_cutoff && regional_mean(x, neo) < neo_cutoff, data)
    return tau_pos, tau_neg
end

function mtl_positivity_neo_negativity(data, mtl, neo, mtl_cutoff, neo_cutoff)
    tau_pos = filter(x -> regional_mean(x, mtl) >= mtl_cutoff && regional_mean(x, neo) <= neo_cutoff, data)
    tau_neg = filter(x -> regional_mean(x, mtl) < mtl_cutoff, data)
    return tau_pos, tau_neg
end

function mtl_positivity_neo_positivity(data, mtl, neo, mtl_cutoff, neo_cutoff)
    tau_pos = filter(x -> regional_mean(x, mtl) >= mtl_cutoff && regional_mean(x, neo) >= neo_cutoff, data)
    tau_neg = filter(x -> regional_mean(x, mtl) < mtl_cutoff && regional_mean(x, neo) < neo_cutoff , data)
    return tau_pos, tau_neg
end

function mtl_negativity_neo_positivity(data, mtl, neo, mtl_cutoff, neo_cutoff)
    tau_pos = filter(x -> regional_mean(x, mtl) < mtl_cutoff && regional_mean(x, neo) >= neo_cutoff, data)
    tau_neg = filter(x -> regional_mean(x, mtl) >= mtl_cutoff && regional_mean(x, neo) < neo_cutoff , data)
    return tau_pos, tau_neg
end

function calc_times(ab::ADNISubject, tau::ADNISubject)
    ab_dates = get_dates(ab)
    tau_dates = get_dates(tau)
    min_date = minimum([ab_dates; tau_dates])
    _ab_dates = ab_dates .- min_date
    _tau_dates = tau_dates .- min_date
    ab_times = [d.value for d in _ab_dates] ./ 365
    tau_times = [d.value for d in _tau_dates] ./ 365
    return ab_times, tau_times
end

function calc_times(ab::ADNIDataset, tau::ADNIDataset)
    ab_times = Vector{Vector{Float64}}()
    tau_times = Vector{Vector{Float64}}()

    for (a, t) in zip(ab, tau)
        _ab_times, _tau_times = calc_times(a, t)
        push!(ab_times, _ab_times)
        push!(tau_times, _tau_times)
    end
    return ab_times, tau_times
end

function align_times(ab, tau)  
    idx = Vector{Bool}()
    for (i, j) in zip(ab, tau)
        push!(idx, (abs(i[1] - j[1]) < 0.2))
    end
    findall(x -> x == true, idx)
end

function align_data(ab_data, tau_data)
    pos_ids = get_id.(tau_data)
    ab_tau_pos = filter(x -> get_id(x) ∈ pos_ids, ab_data)
    ab_tau_pos_ids = get_id.(ab_tau_pos)
    
    tau_pos = filter(x -> get_id(x) ∈ ab_tau_pos_ids, tau_data)
    
    idx = align_times(calc_times(ab_tau_pos, tau_pos)...)

    ab_tau_pos[idx], tau_pos[idx]
end

# for finding index closest to timepoint in ODE solution
function time_index(x,a)
    for i in eachindex(x)
        if x[i] >= a
            return i
        else
            continue
        end
    end
end



function load_csvs_as_array(directory::String)
    # Get all CSV files in the directory
    csv_files = filter(file -> endswith(file, ".csv"), readdir(directory, join=true))

    # Initialize an array to store the data
    data_array = []

    # Load each CSV file into the array
    for file in csv_files
        df = CSV.File(file, header=false) |> DataFrame
        push!(data_array, Vector(df[:, 1]))  # Convert the single column to a Vector
    end

    return data_array
end

function activity_laplacian(L,A)
    Lhat = L * (I + diagm(A))
    N = size(L)[1]
    for i in 1:N
        mask = [k != i for k in 1:N]
        Lhat[i,i] = -1 * sum(Lhat[mask,i])
    end
    return Lhat
end

function closest_indices_to_times(sol_t::Vector{Float64}, targets::Vector{Float64})
    indices = []
    
    for target in targets
        # Find the index of the value closest to the target
        closest_idx = argmin(abs.(sol_t .- target))
        push!(indices, closest_idx)
    end
    
    return indices
end


# functions.jl

# --- Neighbor‐averaging correction for unreliable ROIs ---
# Regions whose SUVR values should be smoothed by their neighbors
const ROI_NEIGHBORS = Dict(
    "bankssts"     => ["inferiorparietal", "middletemporal", "superiortemporal", "bankssts"],
    "frontalpole"  => ["lateralorbitofrontal", "medialorbitofrontal", "rostralmiddlefrontal", "superiorfrontal", "frontalpole"],
    "temporalpole" => ["inferiortemporal", "middletemporal", "superiortemporal", "entorhinal", "temporalpole"]
)

"""
    smooth_suvr!(mat, L_labels, L_hemi; neighbors=ROI_NEIGHBORS)

Apply neighbor‐averaging correction in place to a SUVR matrix `mat` of size (nROIs × nSubjects).
`L_labels` is a Vector of ROI names, `L_hemi` is a Vector of hemisphere tags ("left"/"right").
Optionally pass a custom `neighbors` Dict mapping target ROI base names to neighbor base-name lists.
"""
function smooth_suvr!(mat::AbstractMatrix{<:Real}, L_labels::Vector{String}, L_hemi::Vector{String};
                      neighbors::Dict{String,Vector{String}} = ROI_NEIGHBORS)
    nROIs = size(mat,1)
    for hemi in ("left","right")
        for (region, nbrs) in neighbors
            # find index of target region in this hemisphere
            ridx = findfirst(i -> begin
                    raw = L_labels[i]
                    base = occursin('-', raw) ? split(raw,'-',limit=2)[end] : raw
                    lowercase(base)==lowercase(region) && L_hemi[i]==hemi
                end, 1:nROIs)
            @assert ridx !== nothing "Region $region not found for hemi=$hemi"
            # find neighbor indices
            nidx = [ findfirst(i -> begin
                        raw = L_labels[i]
                        base = occursin('-', raw) ? split(raw,'-',limit=2)[end] : raw
                        lowercase(base)==lowercase(nb) && L_hemi[i]==hemi
                    end, 1:nROIs) for nb in nbrs ]
            @assert all(nidx .!== nothing) "Neighbors for $region in hemi=$hemi not all found"
            # compute mean across neighbor rows
            avgv = dropdims(sum(mat[nidx, :], dims=1) ./ length(nidx), dims=1)
            mat[ridx, :] .= avgv
        end
    end
    return nothing
end

"""
    smooth_suvr!(dict, L_labels, L_hemi; neighbors=ROI_NEIGHBORS)

Apply smoothing to every matrix in a Dict of SUVR matrices (values are matrices).
"""
function smooth_suvr!(dict::Dict{String,<:AbstractMatrix{<:Real}},
                      L_labels::Vector{String}, L_hemi::Vector{String};
                      neighbors::Dict{String,Vector{String}} = ROI_NEIGHBORS)
    for mat in values(dict)
        smooth_suvr!(mat, L_labels, L_hemi; neighbors=neighbors)
    end
    return nothing
end

function get_matched_amyloid_tau_pairs(
    ab_data, tau_data; max_gap_days=365
)::Dict{Int, Tuple{Date, Vector{Float64}, Vector{Float64}}}

    matched = Dict{Int, Tuple{Date, Vector{Float64}, Vector{Float64}}}()

    tau_dict = Dict(s.ID => s.Data for s in tau_data.SubjectData)
    for s in ab_data.SubjectData
        rid = s.ID
        haskey(tau_dict, rid) || continue

        ab_scans  = s.Data
        tau_scans = tau_dict[rid]

        candidate_pairs = Tuple{Date, Vector{Float64}, Vector{Float64}}[]

        for ab_scan in ab_scans
            for tau_scan in tau_scans
                date_diff = abs(Dates.value(ab_scan.Date - tau_scan.Date))
                if date_diff ≤ max_gap_days
                    push!(candidate_pairs, (ab_scan.Date, ab_scan.SUVR, tau_scan.SUVR))
                end
            end
        end

        if !isempty(candidate_pairs)
            # Sort by amyloid scan date and keep earliest
            sort!(candidate_pairs, by = x -> x[1])
            matched[rid] = first(candidate_pairs)
        end
    end

    return matched
end



function smooth_rois!(rois::Vector{Float64}, roi_idx::Vector{Vector{Int}}, roi_adjacent_idx::Vector{Vector{Int}})
    @assert length(roi_idx) == length(roi_adjacent_idx)

    for i in 1:length(roi_idx)
        adj_mean = mean(rois[roi_adjacent_idx[i]])
        for j in roi_idx[i]
            rois[j] = adj_mean
        end
    end

    return rois  # not strictly needed since it's modified in-place
end


function annotate_with_demographics(
    matched_dict::Dict{Int, Tuple{Date, Vector{Float64}, Vector{Float64}}},
    demo_df::DataFrame
)::Dict{Int, NamedTuple{(:ab_date, :ab_suvr, :tau_suvr, :age, :diagnosis)}}

    annotated = Dict{Int, NamedTuple{(:ab_date, :ab_suvr, :tau_suvr, :age, :diagnosis)}}()

    # Convert date column if needed
    if !isa(demo_df.EXAMDATE[1], Date)
        demo_df.EXAMDATE = Date.(demo_df.EXAMDATE)
    end

    for (rid, (ab_date, ab_suvr, tau_suvr)) in matched_dict
        subset = demo_df[demo_df.RID .== rid, :]
        if nrow(subset) == 0
            continue  # no demographic info found
        end

        # Find row with closest EXAMDATE to ab_date
        closest_idx = argmin(abs.(Dates.value.(subset.EXAMDATE .- ab_date)))
        age = subset.AGE[closest_idx]
        dx  = subset.DX_bl[closest_idx]

        # Clean diagnosis string
        diagnosis = dx == "CN" || dx == "SMC" ? "CN" :
                dx == "AD" ? "AD" :
                occursin("MCI", dx) ? "MCI" : missing

        annotated[rid] = (
            ab_date   = ab_date,
            ab_suvr   = ab_suvr,
            tau_suvr  = tau_suvr,
            age       = age,
            diagnosis = diagnosis
        )
    end

    return annotated
end

function compute_predictions!(
    df::DataFrame;
    suvr_col::Symbol = :ab_suvr,
    out_col::Symbol  = :Predicted,
    initial = 0.1,
    pars = [0.7, 0.7 * 0.02, 0.7 * 0.2],
    d = 5.0,
    tspan = (0., 50.)
)
    L, _, _ = get_laplacian()
    N = size(L,1)

    preds = Vector{Vector{Float64}}()  # store full predictions

    for row in eachrow(df)
        pet_vector = row[suvr_col]
        La = activity_laplacian(L, d .* pet_vector)
        f! = (du, u, p, t; L = La) -> du .= -p[1]*L*u .+ p[2] .- p[3].*u

        sol = solve(ODEProblem(f!, fill(initial, N), tspan, pars),
                    Tsit5(), saveat=0.1, abstol=1e-10, reltol=1e-10)

        push!(preds, sol.u[end])  # full vector at final timepoint
    end

    df[!, out_col] = preds
    return df
end



function plot_predicted_vs_observed(df::DataFrame, model, r_val, p_val, regions::Vector{Int}, file_name::String)
    fig = Figure(resolution=(700,600), figure_padding=25)
    ax  = Axis(fig[1,1];
        xlabel           = "Predicted entorhinal seeding",
        ylabel           = "Observed entorhinal tau",
        title            = "",
        xlabelsize       = 40,
        ylabelsize       = 40,
        titlesize        = 30,
        xticklabelsize   = 35,
        yticklabelsize   = 35,
    )


    scatter!(ax, df.PredictedMean, df.ObservedMean;
        color = :steelblue, markersize = 18)

    # Regression line + CI + PI
    xs = range(minimum(df.PredictedMean), maximum(df.PredictedMean), length=200)
    β = coef(model)
    y_fit = β[1] .+ β[2] .* xs

    n   = nrow(df)
    σ²  = deviance(model) / (n - 2)
    X   = hcat(ones(n), df.PredictedMean)
    XtXinv = inv(X'X)
    se_fit = [sqrt(σ² * ([1 x] * XtXinv * [1; x])[1]) for x in xs]
    tcrit  = quantile(TDist(n - 2), 0.975)

    ci_lo = y_fit .- tcrit .* se_fit
    ci_hi = y_fit .+ tcrit .* se_fit
    pi_lo = y_fit .- tcrit .* sqrt.(σ² .+ se_fit.^2)
    pi_hi = y_fit .+ tcrit .* sqrt.(σ² .+ se_fit.^2)
    label_text = p_val < 0.001 ?
    @sprintf("r = %.2f, P < 0.001", round(r_val, digits=2)) :
    @sprintf("r = %.2f, P = %.3f", round(r_val, digits=2), p_val)


    label_rich = Makie.rich(
        Makie.rich("r", font = :italic),
        @sprintf(" = %.2f, ", round(r_val; digits=2)),
        Makie.rich("P", font = :italic),
        p_val < 0.001 ? " < 0.001, " : @sprintf(" = %.3f, ", p_val),
        Makie.rich("n", font = :italic)
    )



    line_color = RGBf(0.25, 0.25, 0.4)

    band!(ax, xs, pi_lo, pi_hi; color = (:gray, 0.3))  # Prediction interval
    band!(ax, xs, ci_lo, ci_hi; color = (line_color, 0.2))   # Confidence interval
    #lines!(ax, xs, y_fit; color = line_color, linewidth = 7, label = label_text)
    lines!(ax, xs, y_fit; color = line_color, linewidth = 7, label = label_rich)  # with italic

    axislegend(ax; position = :rt, labelsize = 26)
    save(file_name * ".png", fig)
    save(file_name * ".pdf", fig)

    # ─── Write regression statistics ───────────────────────────────
    stats_file = file_name * ".txt"
    open(stats_file, "w") do io
        println(io, "Simple linear regression (ObservedMean ~ PredictedMean)")
        println(io, "N = $n")
        println(io, @sprintf("Pearson r = %.3f", r_val))
        println(io, @sprintf("p-value (correlation) = %.10f", p_val))

        ct   = coeftable(model)
        ci   = confint(model)
        β0, β1 = coef(model)
        t1    = ct.cols[3][2]    # t‐statistic for slope
        p1    = ct.cols[4][2]    # p-value for slope

        println(io, "")
        println(io, @sprintf("Intercept (β₀) = %.3f (95%% CI [%.3f, %.3f])", β0, ci[1,1], ci[1,2]))
        println(io, @sprintf("Slope     (β₁) = %.3f (95%% CI [%.3f, %.3f])", β1, ci[2,1], ci[2,2]))
        println(io, @sprintf("  t = %.3f, p = %.10f", t1, p1))
    end

    println("→ saved: $(file_name).png and $(file_name).txt")
end




#function run_simple_regression(df::DataFrame, regions::Vector{Int}, file_name::String)
#    df = copy(df)
#    obs_col, pred_col = names(df)[1:2]
#
#    df.ObservedMean  = [mean(x[regions]) for x in df[!, obs_col]]
#    df.PredictedMean = [mean(x[regions]) for x in df[!, pred_col]]
#
#    # Run simple linear regression
#    lm_model = lm(@formula(ObservedMean ~ PredictedMean), df)
#    r_val = cor(df.ObservedMean, df.PredictedMean)
#    p_val = pvalue(CorrelationTest(df.ObservedMean, df.PredictedMean))
#
#    # Plot
#    plot_predicted_vs_observed(df, lm_model, r_val, p_val, regions, file_name)
#end
function run_simple_regression(
    df::DataFrame,
    regions::Vector{Int},
    file_name::String;
    return_r2::Bool = false
)
    df = copy(df)
    # first two columns are Observed and Predicted lists
    obs_col, pred_col = DataFrames.names(df)[1:2]

    # compute regional means
    df.ObservedMean  = [mean(x[regions]) for x in df[!, obs_col]]
    df.PredictedMean = [mean(x[regions]) for x in df[!, pred_col]]

    # fit simple linear model
    lm_model = lm(@formula(ObservedMean ~ PredictedMean), df)

    # compute R and p
    r_val = cor(df.ObservedMean, df.PredictedMean)
    p_val = pvalue(CorrelationTest(df.ObservedMean, df.PredictedMean))

    if return_r2
        return r_val^2
    else
        # plot & save (using your existing helper)
        plot_predicted_vs_observed(df, lm_model, r_val, p_val, regions, file_name)
        return nothing
    end
end



#function plot_effect_sizes2(df::DataFrame, model, file_name::String)
#    names     = coefnames(model)[2:end]
#    estimates = coef(model)[2:end]
#    ci_mat    = confint(model)[2:end, :]
#    lowers    = ci_mat[:,1]
#    uppers    = ci_mat[:,2]
#
#    fig = Figure(size=(600,400))
#    ax  = Axis(fig[1,1];
#        xlabel         = "β estimate",
#        title          = "",
#        xlabelsize     = 28,
#        titlesize      = 28,
#        xticklabelsize = 24,
#        yticklabelsize = 24,
#        yticks         = (1:length(names), names),
#    )
#
#    for (i,(lo,up)) in enumerate(zip(lowers, uppers))
#        poly!(ax,
#            Point2f[(lo, i-0.3), (up, i-0.3), (up, i+0.3), (lo, i+0.3)],
#            color = (:red, 0.2), strokewidth = 0)
#    end
#
#    scatter!(ax, estimates, 1:length(estimates); color = :black, markersize = 10)
#    lines!(ax, [0,0], [0,length(names)+1]; color = :gray, linestyle = :dash, linewidth = 2)
#
#    save(file_name * "_betas.png", fig)
#end
#
#function plot_standardized_effect_sizes2(df::DataFrame, file_name::String)
#    df_std = copy(df)
#    df_std.Obs_z  = (df.ObservedMean .- mean(df.ObservedMean)) ./ std(df.ObservedMean)
#    df_std.Pred_z = (df.PredictedMean .- mean(df.PredictedMean)) ./ std(df.PredictedMean)
#    df_std.Age_z  = (df.Age .- mean(df.Age)) ./ std(df.Age)
#    df_std.Educ_z  = (df.Education .- mean(df.Education)) ./ std(df.Education)
#
#    model = lm(@formula(Obs_z ~ Pred_z + Age_z + Diagnosis + Sex + Education), df_std)
#
#    names     = coefnames(model)[2:end]
#    estimates = coef(model)[2:end]
#    ci_mat    = confint(model)[2:end, :]
#    lowers    = ci_mat[:,1]
#    uppers    = ci_mat[:,2]
#
#    fig = Figure(size=(600,400))
#    ax  = Axis(fig[1,1];
#        xlabel         = "Standardized β estimate",
#        title          = "",
#        xlabelsize     = 28,
#        titlesize      = 28,
#        xticklabelsize = 24,
#        yticklabelsize = 24,
#        yticks         = (1:length(names), names),
#    )
#
#    for (i,(lo,up)) in enumerate(zip(lowers, uppers))
#        poly!(ax,
#            Point2f[(lo, i-0.3), (up, i-0.3), (up, i+0.3), (lo, i+0.3)],
#            color = (:red, 0.2), strokewidth = 0)
#    end
#
#    scatter!(ax, estimates, 1:length(estimates); color = :black, markersize = 10)
#    lines!(ax, [0,0], [0,length(names)+1]; color = :gray, linestyle = :dash, linewidth = 2)
#
#    save(file_name * "_betas_standardized.png", fig)
#end
#
#function save_multiple_regression_stats(df::DataFrame, model, file_name::String)
#    stats_file = file_name * ".txt"
#    open(stats_file, "w") do io
#        n   = nrow(df)
#        p   = length(coef(model)) - 1
#        R2  = r2(model)
#        R   = sqrt(R2)
#
#        RSS  = deviance(model)
#        TSS  = sum((df.ObservedMean .- mean(df.ObservedMean)).^2)
#        ESS  = TSS - RSS
#        MSR  = ESS / p
#        MSE  = RSS / (n - p - 1)
#        Fval = MSR / MSE
#        pF   = 1 - cdf(FDist(p, n - p - 1), Fval)
#
#        println(io, "Multiple linear regression (ObservedMean ~ PredictedMean + Age + Diagnosis + Sex)")
#        println(io, "N = $n")
#        println(io, @sprintf("Multiple R  = %.3f", R))
#        println(io, @sprintf("R²           = %.3f", R2))
#        println(io, @sprintf("F(%d,%d)     = %.2f, p = %.4f", p, n - p - 1, Fval, pF))
#        println(io)
#
#        println(io, "Unstandardized coefficients:")
#        ct = coeftable(model)
#        ci = confint(model)
#        for i in 1:length(coefnames(model))
#            name = coefnames(model)[i]
#            β    = coef(model)[i]
#            lo   = ci[i,1]
#            hi   = ci[i,2]
#            t_i  = ct.cols[3][i]
#            p_i  = ct.cols[4][i]
#            println(io,
#                lpad(name, 14), " : ",
#                @sprintf("β=% .3f  95%%CI=[% .3f,% .3f]  t=% .2f  p=%.4f",
#                         β, lo, hi, t_i, p_i))
#        end
#
#        # --- Standardized coefficients ---
#        println(io, "\nStandardized coefficients:")
#        df_std = copy(df)
#        df_std.Obs_z  = (df.ObservedMean .- mean(df.ObservedMean)) ./ std(df.ObservedMean)
#        df_std.Pred_z = (df.PredictedMean .- mean(df.PredictedMean)) ./ std(df.PredictedMean)
#        df_std.Age_z  = (df.Age .- mean(df.Age)) ./ std(df.Age)
#
#        std_model = lm(@formula(Obs_z ~ Pred_z + Age_z + Diagnosis + Sex), df_std)
#        ct2 = coeftable(std_model)
#        ci2 = confint(std_model)
#
#        for i in 1:length(coefnames(std_model))
#            name = coefnames(std_model)[i]
#            βs   = coef(std_model)[i]
#            lo2  = ci2[i,1]
#            hi2  = ci2[i,2]
#            t2   = ct2.cols[3][i]
#            p2   = ct2.cols[4][i]
#            println(io,
#                lpad(name, 14), " : ",
#                @sprintf("std β=% .3f  95%%CI=[% .3f,% .3f]  t=% .2f  p=%.4f",
#                         βs, lo2, hi2, t2, p2))
#        end
#    end
#end



#function run_multiple_regression(df::DataFrame, regions::Vector{Int}, file_name::String)
#    df = copy(df)
#    obs_col, pred_col = names(df)[1:2]
#    df.ObservedMean  = [mean(x[regions]) for x in df[!, obs_col]]
#    df.PredictedMean = [mean(x[regions]) for x in df[!, pred_col]]
#
#    df = dropmissing(df, [:ObservedMean, :PredictedMean, :Age, :Diagnosis, :Sex, :Education])
#    df.Diagnosis = categorical(df.Diagnosis)
#    df.Sex = categorical(df.Sex)
#
#    model = lm(@formula(ObservedMean ~ PredictedMean + Age + Diagnosis + Sex + Education), df)
#
#    plot_effect_sizes2(df, model, file_name)
#    plot_standardized_effect_sizes2(df, file_name)
#
#    save_multiple_regression_stats(df, model, file_name)
#    plot_multilinear_predicted_vs_observed(df, model, file_name)
#
#
#    println("→ saved: $(file_name).png, std_coef_plot.png, and $(file_name).txt")
#    return model
#end




function convert_adni_dataset_to_dict(adni_dataset)
    ab_dict = Dict{Int, Vector{NamedTuple{(:ab_date, :ab_suvr)}}}()

    for subject in adni_dataset.SubjectData
        rid = subject.ID
        for scan in subject.Data
            entry = (ab_date = scan.Date, ab_suvr = scan.SUVR)
            push!(get!(ab_dict, rid, Vector()), entry)
        end
    end

    return ab_dict
end


function convert_adni_dataset_to_dict_generic(adni_dataset; suvr_symbol=:ab_suvr, date_symbol=:ab_date)
    dict = Dict{Int, Vector{NamedTuple{(date_symbol, suvr_symbol)}}}()

    for subject in adni_dataset.SubjectData
        rid = subject.ID
        for scan in subject.Data
            entry = NamedTuple{(date_symbol, suvr_symbol)}((scan.Date, scan.SUVR))
            push!(get!(dict, rid, Vector()), entry)
        end
    end

    return dict
end


using Dates, DataFrames

### `build_tau_centered_dataset` Function with APOE4 Support

function build_tau_centered_dataset(
    tau_data,
    ab_data,
    demo_df::DataFrame;
    fdg_data = nothing,
    max_diff_days = 365,
    use_baseline_PET=false
)
    if !isa(demo_df.EXAMDATE[1], Date)
        demo_df.EXAMDATE = Date.(demo_df.EXAMDATE)
    end

    # Precompute APOE4 lookup table by RID
    apoe4_lookup = Dict{Int, Union{Missing, Int}}()
    for rid in unique(demo_df.RID)
        subrows = demo_df[demo_df.RID .== rid, :]
        values = skipmissing(subrows.APOE4)
        apoe4_lookup[rid] = isempty(values) ? missing : first(values)
    end

    df = DataFrame(
        RID         = Int[],
        tau_date    = Date[],
        tau_suvr    = Vector{Float64}[],
        ab_date     = Union{Date,Missing}[],
        ab_suvr     = Union{Vector{Float64},Missing}[],
        fdg_date    = Union{Date,Missing}[],
        fdg_suvr    = Union{Vector{Float64},Missing}[],
        Age         = Union{Float64,Missing}[],
        Diagnosis   = Union{String,Missing}[],
        Sex         = Union{String, Missing}[],
        Education   = Union{Float64, Missing}[],
        Centiloids  = Union{Float64, Missing}[],
        APOE4       = Union{Int, Missing}[]
    )

    for subject in tau_data.SubjectData
        rid = subject.ID
        for scan in subject.Data
            tau_date = scan.Date
            tau_suvr = scan.SUVR

            # OLD AND WORKS
            #ab_entry = missing
            #min_ab_diff = Day(max_diff_days + 1)
            #for entry in get(ab_data, rid, [])
            #    diff = abs(tau_date - entry.ab_date)
            #    if diff ≤ Day(max_diff_days) && diff < min_ab_diff
            #        ab_entry = entry
            #        min_ab_diff = diff
            #    end
            #end
            #fdg_entry = missing
            #if fdg_data !== nothing
            #    min_fdg_diff = Day(max_diff_days + 1)
            #    for entry in get(fdg_data, rid, [])
            #        diff = abs(tau_date - entry.fdg_date)
            #        if diff ≤ Day(max_diff_days) && diff < min_fdg_diff
            #            fdg_entry = entry
            #            min_fdg_diff = diff
            #        end
            #    end
            #end


            ab_entry = missing
            entries = get(ab_data, rid, [])
            if use_baseline_PET
                if !isempty(entries)
                    ab_entry = argmin(e -> e.ab_date, entries)
                end
            else
                min_ab_diff = Day(max_diff_days + 1)
                for entry in entries
                    diff = abs(tau_date - entry.ab_date)
                    if diff ≤ Day(max_diff_days) && diff < min_ab_diff
                        ab_entry = entry
                        min_ab_diff = diff
                    end
                end
            end

            fdg_entry = missing
            entries = get(fdg_data, rid, [])
            if use_baseline_PET
                if !isempty(entries)
                    fdg_entry = argmin(e -> e.fdg_date, entries)
                end
            else
                min_fdg_diff = Day(max_diff_days + 1)
                for entry in entries
                    diff = abs(tau_date - entry.fdg_date)
                    if diff ≤ Day(max_diff_days) && diff < min_fdg_diff
                        fdg_entry = entry
                        min_fdg_diff = diff
                    end
                end
            end
            

            subset = demo_df[demo_df.RID .== rid, :]
            age, dx, sex, education, centiloids = missing, missing, missing, missing, missing
            apoe4 = get(apoe4_lookup, rid, missing)

            if nrow(subset) > 0
                closest_idx = argmin(abs.(Dates.value.(subset.EXAMDATE .- tau_date)))
                age = subset.AGE[closest_idx]
                #raw_dx = subset.DX_bl[closest_idx]
                raw_dx = subset.DX[closest_idx]
                dx = raw_dx == "CN" || raw_dx == "SMC" ? "CN" :
                raw_dx == "AD" || raw_dx == "Dementia" ? "AD" :
                occursin("MCI", raw_dx) ? "MCI" : missing
                sex = subset.PTGENDER[closest_idx]

                education = subset.Education[closest_idx]
                if ismissing(education)
                    if ab_entry !== missing
                        ed_idx = argmin(abs.(Dates.value.(subset.EXAMDATE .- ab_entry.ab_date)))
                        education = subset.Education[ed_idx]
                    end
                    if ismissing(education)
                        nonmissing_edu = skipmissing(subset.Education)
                        education = isempty(nonmissing_edu) ? missing : first(nonmissing_edu)
                    end
                end

                centiloids = subset.Centiloids[closest_idx]
                if ismissing(centiloids)
                    if ab_entry !== missing
                        cl_idx = argmin(abs.(Dates.value.(subset.EXAMDATE .- ab_entry.ab_date)))
                        centiloids = subset.Centiloids[cl_idx]
                    end
                    if ismissing(centiloids)
                        nonmissing_cent = skipmissing(subset.Centiloids)
                        centiloids = isempty(nonmissing_cent) ? missing : first(nonmissing_cent)
                    end
                end
            end

            push!(df, (
                rid,
                tau_date,
                tau_suvr,
                ab_entry === missing ? missing : ab_entry.ab_date,
                ab_entry === missing ? missing : ab_entry.ab_suvr,
                fdg_entry === missing ? missing : fdg_entry.fdg_date,
                fdg_entry === missing ? missing : fdg_entry.fdg_suvr,
                age,
                dx,
                sex,
                education,
                centiloids,
                apoe4
            ))
        end
    end

    return df
end





function parse_fdg_folder_old(fdg_dir::String)
    fdg_dict = Dict{Int, Vector{NamedTuple{(:fdg_date, :fdg_suvr)}}}()

    for file in readdir(fdg_dir, join=true)
        if endswith(file, "_roi_summary.csv")
            # Example filename: 002_S_0413_2022-05-01_roi_summary.csv
            parts = split(basename(file), '_')
            rid = parse(Int, parts[3])
            date = Date(parts[4], dateformat"yyyy-mm-dd")

            df = CSV.read(file, DataFrame; header=false)
            suvr = Vector{Float64}(df[:, 1])  # assumes 1 column of 84 ROI values

            entry = (fdg_date = date, fdg_suvr = suvr)
            push!(get!(fdg_dict, rid, Vector()), entry)
        end
    end

    return fdg_dict
end
# for new co-registered data
function parse_fdg_folder(fdg_dir::String)
    fdg_dict = Dict{Int, Vector{NamedTuple{(:fdg_date, :fdg_suvr)}}}()

    for file in readdir(fdg_dir, join=true)
        if endswith(file, "_roi_summary.csv")
            # Example filename: 002_S_0413__2011-06-17_roi_summary.csv
            parts = split(basename(file), "__")
            id_str = parts[1]  # e.g., "002_S_0413"
            rid = parse(Int, split(id_str, "_")[3])
            date = Date(split(parts[2], "_")[1], dateformat"yyyy-mm-dd")

            df = CSV.read(file, DataFrame; header=false)
            suvr = Vector{Float64}(df[:, 1])  # 84 ROI values

            entry = (fdg_date = date, fdg_suvr = suvr)
            push!(get!(fdg_dict, rid, Vector()), entry)
        end
    end

    return fdg_dict
end

# filters by cortical nodes and uses the pons as reference region
function filter_fdg_by_cortical_nodes(fdg_dict::Dict, cortical_nodes::Vector{Int})
    filtered = Dict{Int, Vector{NamedTuple{(:fdg_date, :fdg_suvr)}}}()

    for (rid, scans) in fdg_dict
        filtered_scans = [
            (
                fdg_date = scan.fdg_date,
                fdg_suvr = scan.fdg_suvr[cortical_nodes] ./ scan.fdg_suvr[end]  # normalize before filtering
            )
            for scan in scans
        ]
        filtered[rid] = filtered_scans
    end

    return filtered
end

function smooth_all_suvrs(
    suvr_dict,
    L_labels::Vector{String},
    L_hemi::Vector{String};
    suvr_field::Symbol,
    date_field::Symbol,
    neighbors::Dict{String, Vector{String}} = ROI_NEIGHBORS
)
    new_dict = Dict{Int, Vector{NamedTuple{(date_field, suvr_field), Tuple{Date, Vector{Float64}}}}}()

    for (rid, scans) in suvr_dict
        new_scans = NamedTuple[]
        for scan in scans
            mat = reshape(getfield(scan, suvr_field), :, 1)
            smooth_suvr!(mat, L_labels, L_hemi; neighbors=neighbors)
            new_scan = NamedTuple{(date_field, suvr_field)}((getfield(scan, date_field), vec(mat)))
            push!(new_scans, new_scan)
        end
        new_dict[rid] = new_scans
    end

    return new_dict
end

#function plot_multilinear_predicted_vs_observed(dfm::DataFrame, model, file_name::String)
#    y_obs  = dfm.ObservedMean
#    y_pred = predict(model)
#
#    fig = Figure()
#    ax  = Axis(fig[1,1];
#        xlabel = "Predicted entorhinal seeding\n(adjusted for confounders)",
#        ylabel = "Observed entorhinal tau",
#        xlabelsize = 30,
#        ylabelsize = 30,
#        titlesize = 30,
#        xticklabelsize = 26,
#        yticklabelsize = 26,
#    )
#
#    scatter!(ax, y_pred, y_obs; color = :steelblue, markersize = 14)
#
#    x_min, x_max = extrema(y_pred)
#    y_min, y_max = extrema(y_obs)
#    #xlims!(ax, x_min, x_max)
#    #ylims!(ax, y_min, y_max)
#
#    # Fit regression line from model using only predicted mean
#    lm_simple = lm(@formula(y_obs ~ y_pred), DataFrame(y_obs = y_obs, y_pred = y_pred))
#    xs = range(x_min, x_max, length=200)
#    β = coef(lm_simple)
#    y_fit = β[1] .+ β[2] .* xs
#
#    # Confidence interval
#    Xmat = hcat(ones(length(xs)), xs)
#    XtXinv = inv(Xmat' * Xmat)
#    n = length(y_pred)
#    p = 2
#    σ² = deviance(lm_simple) / (n - p)
#    tcrit = quantile(TDist(n - p), 0.975)
#    se_fit = sqrt.(sum((Xmat * XtXinv) .* Xmat, dims=2))[:]
#    ci_lo = y_fit .- tcrit .* sqrt(σ²) .* se_fit
#    ci_hi = y_fit .+ tcrit .* sqrt(σ²) .* se_fit
#    band!(ax, xs, ci_lo, ci_hi; color = (:red, 0.2))
#
#    # Correlation
#    r = cor(y_pred, y_obs)
#    pval = pvalue(CorrelationTest(y_pred, y_obs))
#    label_text = pval < 0.001 ?
#        @sprintf("r = %.2f, F-test p < 0.001", round(r, digits=2)) :
#        @sprintf("r = %.2f, F-test p = %.3f", round(r, digits=2), pval)
#
#    #lines!(ax, [NaN], [NaN]; label = label_text)
#    lines!(ax, Point2f.(xs, y_fit); color = :red, linewidth = 4, label = label_text)
#    axislegend(ax; position = :rb, labelsize = 25)
#
#    save(file_name * "_pred_vs_obs.png", fig)
#end
function plot_multilinear_predicted_vs_observed(dfm::DataFrame, model, file_name::String)
    y_obs  = dfm.ObservedMean
    y_pred = predict(model)

    fig = Figure()
    ax  = Axis(fig[1,1];
        xlabel = "Predicted entorhinal seeding\n(simulation + covariates)",
        ylabel = "Observed entorhinal tau",
        xlabelsize = 30,
        ylabelsize = 30,
        titlesize = 30,
        xticklabelsize = 26,
        yticklabelsize = 26,
    )

    scatter!(ax, y_pred, y_obs; color = :steelblue, markersize = 12)

    # Add identity line y = x
    min_val = min(minimum(y_pred), minimum(y_obs))
    max_val = max(maximum(y_pred), maximum(y_obs))
    lines!(ax, [min_val, max_val], [min_val, max_val]; color = :gray, linestyle = :dash, linewidth = 3)

    # Correlation
    r = cor(y_pred, y_obs)
    pval = pvalue(CorrelationTest(y_pred, y_obs))
    label_text = pval < 0.001 ?
        @sprintf("r = %.2f, F-test p < 0.001", round(r, digits=2)) :
        @sprintf("r = %.2f, F-test p = %.3f", round(r, digits=2), pval)

    lines!(ax, [NaN], [NaN]; label = label_text)
    axislegend(ax; position = :rb, labelsize = 25)

    save(file_name * "_pred_vs_obs.png", fig)
    save(file_name * "_pred_vs_obs.pdf", fig)
end



function summarize_demographics(df::DataFrame)
    age_mean = mean(skipmissing(df.Age))
    age_std  = std(skipmissing(df.Age))

    edu_mean = mean(skipmissing(df.Education))

    cent_mean = mean(skipmissing(df.Centiloids))
    cent_std  = std(skipmissing(df.Centiloids))

    female_count = count(x -> x == "Female", df.Sex)

    diagnosis_counts = combine(groupby(df, :Diagnosis), nrow => :Count)

    apoe4_positive = count(x -> x in (1, 2), df.APOE4)

    return (; 
        N = nrow(df),
        Age = @sprintf("%.1f ± %.1f", age_mean, age_std),
        Education = round(edu_mean, digits=1),
        Female = female_count,
        Centiloids = @sprintf("%.1f ± %.1f", cent_mean, cent_std),
        Diagnosis = diagnosis_counts,
        APOE4 = apoe4_positive
    )
end



function make_latex_table(demo_dict::AbstractDict{String, <:NamedTuple})

    rows = ["N", "Age", "Gender", "Education", "CN", "MCI", "AD", "APOE4", "Cent.", "Cent. std."]
    output = String[]

    # header
    push!(output, "\\begin{tabular}{l" * "c"^length(demo_dict) * "}")
    push!(output, "\\toprule")
    header = " & " * join(keys(demo_dict), " & ") * " \\\\"
    push!(output, header)
    push!(output, "\\midrule")

    for row in rows
        vals = String[]
        for (_, demo) in demo_dict
            if row == "N"
                push!(vals, string(demo.N))
            elseif row == "Age"
                push!(vals, demo.Age)
            elseif row == "Gender"
                pct = round(demo.Female / demo.N, digits=2)
                push!(vals, string(pct))
            elseif row == "Education"
                push!(vals, string(demo.Education))
            elseif row == "Cent."
                cent_mean = split(demo.Centiloids, " ± ")[1]
                push!(vals, cent_mean)
            elseif row == "Cent. std."
                cent_std = split(demo.Centiloids, " ± ")[2]
                push!(vals, cent_std)
            elseif row in ["CN", "MCI", "AD"]
                counts = Dict(demo.Diagnosis.Diagnosis .=> demo.Diagnosis.Count)
                total = demo.N
                prop = round(get(counts, row, 0) / total, digits=2)
                push!(vals, string(prop))
            elseif row == "APOE4"
                prop = round(demo.APOE4 / demo.N, digits=2)
                push!(vals, string(prop))
            end
        end
        push!(output, row * " & " * join(vals, " & ") * " \\\\")
    end

    push!(output, "\\bottomrule")
    push!(output, "\\end{tabular}")

    return join(output, "\n")
end



function average_pet_by_diagnosis(pet_dict::Dict, demo_df::DataFrame, suvr_field::Symbol, date_field::Symbol)
    subject_ids = intersect(keys(pet_dict), demo_df.RID)

    # Build table of earliest PET scan per subject
    rows = []
    for rid in subject_ids
        scans = get(pet_dict, rid, [])
        if isempty(scans)
            continue
        end
        sorted = sort(scans, by = x -> getfield(x, date_field))
        earliest = first(sorted)
        push!(rows, (
            RID = rid,
            SUVR = getfield(earliest, suvr_field)
        ))
    end

    df = DataFrame(rows)

    # Add diagnosis
    df = leftjoin(df, demo_df[:, [:RID, :DX]], on = :RID)
    df.Diagnosis = map(dx -> dx == "CN" || dx == "SMC" ? "CN" :
                            dx == "AD" || dx == "Dementia" ? "AD" :
                              occursin("MCI", dx) ? "MCI" : missing,
                       df.DX)

    # Remove missing diagnoses or SUVRs
    df = dropmissing(df, [:SUVR, :Diagnosis])
    df = unique(df, :RID)  # ensure one scan per subject (should already be true, but safe to double-check)
    df = filter(row -> isa(row.SUVR, Vector{Float64}) && length(row.SUVR) > 0, df)

    # Group average + counts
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

    return out, counts
end

# ----------- TESTING

using DataFrames, StatsModels, GLM, Statistics, Distributions, CairoMakie

# ────────────────────────────────────────────────────────────────────────────────
# 1) Analytic standardized‐beta helper
# ────────────────────────────────────────────────────────────────────────────────
"""
standardized_effects(model, df)

Given a fitted StatsModels.TableRegressionModel `model` (Intercept + predictors)
and the DataFrame `df` used to fit it (which has df.ObservedMean),
return a NamedTuple with:

  names      :: Vector{String}
  std_betas  :: Vector{Float64}
  std_lo     :: Vector{Float64}
  std_hi     :: Vector{Float64}
"""
#using DataFrames, StatsModels, GLM, Statistics, Distributions, CairoMakie

# -----------------------------------------------------------------------------
# 1) Analytic standardized‐beta helper
# -----------------------------------------------------------------------------
using DataFrames, StatsModels, GLM, Statistics, Distributions, CairoMakie

# -----------------------------------------------------------------------------
# 1) Analytic standardized‐beta helper
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# 1) Analytic standardized‐beta helper
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# 1) Analytic standardized‐beta helper
# -----------------------------------------------------------------------------
function standardized_effects(model::StatsModels.TableRegressionModel, df::DataFrame)
    Y  = df.ObservedMean
    σY = std(skipmissing(Y))

    all_coef_names = coefnames(model)
    varnames       = all_coef_names[2:end]
    betas          = coef(model)[2:end]
    CI             = confint(model)[2:end, :]

    std_betas = Float64[]
    std_lo    = Float64[]
    std_hi    = Float64[]

    for (i, nm) in enumerate(varnames)
        nm_str = nm   # it's already a String
        Xcol   = nothing
        is_categorical = false

        # 1) Direct continuous column?
        if nm_str ∈ DataFrames.names(df)
            Xcol = df[!, Symbol(nm_str)]

        # 2) Dummy‐coded cat "Var: Level"?
        elseif occursin(": ", nm_str)
            parts = split(nm_str, ": ")
            @assert length(parts) == 2 "Expected exactly one ': ' in '$nm_str'"
            var, level = parts[1], parts[2]
            #Xcol = Int.(df[!, Symbol(var)] .== level)  # old and works
            Xcol = Int.(string.(df[!, Symbol(var)]) .== level)
            is_categorical = true

        else
            error("Cannot reconstruct predictor column for '$nm_str'")
        end

        σX = std(skipmissing(Xcol))
        scaling = is_categorical ? (σX / σY) : (σX / σY)

        push!(std_betas, betas[i] * scaling)
        push!(std_lo,    CI[i, 1] * scaling)
        push!(std_hi,    CI[i, 2] * scaling)
    end

    return (names=varnames,
            std_betas=std_betas,
            std_lo=std_lo,
            std_hi=std_hi)
end










# -----------------------------------------------------------------------------
# 2) Plot standardized β estimates
# -----------------------------------------------------------------------------
function plot_standardized_effect_sizes2(df::DataFrame, model, file_name::String; ylabels=nothing)
    se        = standardized_effects(model, df)
    if isnothing(ylabels)
        names     = se.names
    else
        names = ylabels
    end
    estimates = se.std_betas
    lowers    = se.std_lo
    uppers    = se.std_hi

    fig = Figure(size=(600,400))
    ax  = Axis(fig[1,1];
        xlabel         = "Standardized effect (β)",
        xticklabelsize = 26,
        yticklabelsize = 22,
        xlabelsize     = 28,
        yticks         = (1:length(names), names),
    )
    for (i,(lo,up)) in enumerate(zip(lowers, uppers))
        poly!(ax, Point2f[(lo, i-0.3), (up, i-0.3), (up, i+0.3), (lo, i+0.3)],
              color = (:red, 0.2), strokewidth = 0)
    end
    scatter!(ax, estimates, 1:length(estimates); color=:black, markersize=10)
    lines!(ax, [0,0], [0,length(names)+1]; color=:gray, linestyle=:dash, linewidth=4)

    save(file_name * "_betas_standardized.png", fig)
    save(file_name * "_betas_standardized.pdf", fig)
end

# -----------------------------------------------------------------------------
# 3) Save un‐ and standardized stats to text
# -----------------------------------------------------------------------------
function save_multiple_regression_stats(df::DataFrame, model, file_name::String)
    stats_file = file_name * ".txt"
    open(stats_file, "w") do io
        # Unstandardized summary
        n   = nrow(df)
        p   = length(coef(model)) - 1
        R2  = r2(model)
        R   = sqrt(R2)
        RSS = deviance(model)
        TSS = sum((df.ObservedMean .- mean(df.ObservedMean)).^2)
        ESS = TSS - RSS
        MSR = ESS/p
        MSE = RSS/(n-p-1)
        Fval = MSR/MSE
        pF   = 1 - cdf(FDist(p, n-p-1), Fval)

        println(io, "Multiple linear regression (ObservedMean ~ PredictedMean + ...)")
        println(io, "N = $n")
        println(io, @sprintf("Multiple R  = %.3f", R))
        println(io, @sprintf("R²           = %.3f", R2))
        println(io, @sprintf("F(%d,%d)     = %.2f, p = %.4f\n", p, n-p-1, Fval, pF))

        println(io, "Unstandardized coefficients:")
        ct = coeftable(model)
        ci = confint(model)
        for i in 1:length(coefnames(model))
            nm = coefnames(model)[i]
            β  = coef(model)[i]
            lo = ci[i,1]; hi = ci[i,2]
            t  = ct.cols[3][i]; pv = ct.cols[4][i]
            println(io, lpad(nm,14), " : ",
                    @sprintf("β=% .3f  95%%CI=[% .3f,% .3f]  t=% .2f  p=%.4f",
                             β, lo, hi, t, pv))
        end

        println(io, "\nStandardized coefficients:")
        se = standardized_effects(model, df)
        for (nm, βs, lo, hi) in zip(se.names, se.std_betas, se.std_lo, se.std_hi)
            println(io, lpad(nm,14), " : ",
                    @sprintf("std β=% .3f  95%%CI=[% .3f,% .3f]",
                             βs, lo, hi))
        end
    end
end




function plot_effect_sizes2(df::DataFrame, model, file_name::String)
    pred_names     = coefnames(model)[2:end]
    estimates = coef(model)[2:end]
    ci_mat    = confint(model)[2:end, :]
    lowers    = ci_mat[:,1]
    uppers    = ci_mat[:,2]

    fig = Figure(size=(600,400))
    ax  = Axis(fig[1,1];
        xlabel         = "β estimate",
        title          = "",
        xlabelsize     = 28,
        titlesize      = 28,
        xticklabelsize = 24,
        yticklabelsize = 24,
        yticks         = (1:length(pred_names), pred_names),
    )

    for (i,(lo,up)) in enumerate(zip(lowers, uppers))
        poly!(ax,
            Point2f[(lo, i-0.3), (up, i-0.3), (up, i+0.3), (lo, i+0.3)],
            color = (:red, 0.2), strokewidth = 0)
    end

    scatter!(ax, estimates, 1:length(estimates); color = :black, markersize = 10)
    lines!(ax, [0,0], [0,length(pred_names)+1]; color = :gray, linestyle = :dash, linewidth = 2)

    save(file_name * "_betas.png", fig)
end

# plot purple line only
function plot_diagnosis_colored_pred_vs_obs(df::DataFrame, model, diagnosis_vec::Vector, file_name::String; split_groups=true, groups=missing)
    @assert length(diagnosis_vec) == nrow(df)

    y_obs = df.ObservedMean
    y_pred = predict(model)
    diag_strs = string.(diagnosis_vec)


    # Soft scatter colors
    #scatter_color_map = Dict(
    #    "All" => RGBf(0.45, 0.65, 0.95),  # tad less soft, still distinct
    #    "CN+MCI+AD" => RGBf(0.45, 0.65, 0.95),  # tad less soft, still distinct
    #    "CN+MCI" => RGBf(0.45, 0.65, 0.95),  # tad less soft, still distinct
    #    "AD"     => RGBf(0.9, 0.4, 0.4),      # soft red
    #    "CN"      => RGBf(0.6, 0.8, 1.0),  # light blue
    #    "MCI"     => RGBAf(0.1, 0.3, 0.7, 0.95),  # dark blue
    #)
    ## Strong line colors
    #line_color_map = Dict(
    #    #"All" => RGBf(0.29, 0.0, 0.51)   ,   # strong blue
    #    "All" => RGBAf(0.,0.,0., 0.5),      # strong blue
    #    "CN+MCI+AD" => RGBf(0.29, 0.0, 0.51)   ,   # strong blue
    #    "CN+MCI" => RGBf(0.15, 0.35, 0.9),   # strong blue
    #    "AD"     => RGBf(0.8, 0.0, 0.0),      # strong red
    #    "CN"      => RGBf(0.3, 0.5, 0.9),  # medium blue
    #    "MCI"     => RGBf(0.1, 0.3, 0.7),  # dark blue
    #)

    # More transparent scatter colors (alpha = 0.4)
    #scatter_color_map = Dict(
    #    "All"       => RGBAf(0.5,  0.5,  0.5, 0.7),   # neutral gray
    #    "CN+MCI+AD" => RGBAf(0.5,  0.5,  0.5, 0.7),   # same as “All”
    #    "CN+MCI"    => RGBAf(0.3,  0.7,  0.6, 0.7),   # same as “MCI” below
    #    "CN"        => RGBAf(0.3,  0.7,  0.6, 0.7),   # teal-green
    #    "MCI"       => RGBAf(0.6,  0.2,  0.7, 0.7),   # muted purple
    #    "AD"        => RGBAf(0.8,  0.2,  0.2, 0.7)    # brick red
    #)

    ## Strong line colors
    #line_color_map = Dict(
    #    "All"       => RGBf(0.3,  0.3,  0.3),   # neutral gray
    #    "CN+MCI+AD" => RGBf(0.5,  0.5,  0.5),   # same as “All”
    #    "CN+MCI"    => RGBf(0.3,  0.7,  0.6),   # teal-green
    #    "CN"        => RGBf(0.3,  0.7,  0.6),   # teal-green
    #    "MCI"       => RGBf(0.6,  0.2,  0.7),   # muted purple
    #    "AD"        => RGBf(0.8,  0.2,  0.2)    # brick red
    #)
    #colors = map(d -> get(color_map, d, :gray), diag_strs)

    # gradient
    scatter_color_map = Dict(
        "All"       => RGBAf(0.5, 0.5, 0.5, 0.7),
        "CN+MCI+AD" => RGBAf(0.5, 0.5, 0.5, 0.7),
        "CN+MCI"    => RGBAf(0.3, 0.7, 0.6, 0.7),
        "CN"        => RGBAf(0.3, 0.6, 1.0, 0.7),  # Light blue
        "MCI"       => RGBAf(0.6, 0.2, 0.7, 0.7),  # Muted purple
        "AD"        => RGBAf(0.8, 0.2, 0.2, 0.7)   # Brick red
    )
    
    line_color_map = Dict(
        "All"       => RGBf(0.3, 0.3, 0.3),
        "CN+MCI+AD" => RGBf(0.5, 0.5, 0.5),
        "CN+MCI"    => RGBf(0.3, 0.7, 0.6),
        "CN"        => RGBf(0.3, 0.6, 1.0),
        "MCI"       => RGBf(0.6, 0.2, 0.7),
        "AD"        => RGBf(0.8, 0.2, 0.2)
    )

    # color-blind
#    scatter_color_map = Dict(
#    "All"       => RGBAf(0.5, 0.5, 0.5, 0.7),
#    "CN"        => RGBAf(0.0, 0.45, 0.70, 0.7),  # Blue
#    "MCI"       => RGBAf(0.87, 0.56, 0.05, 0.7), # Goldenrod
#    "AD"        => RGBAf(0.84, 0.15, 0.16, 0.7)  # Crimson
#)
#
#line_color_map = Dict(
#    "All"       => RGBf(0.3, 0.3, 0.3),
#    "CN"        => RGBf(0.0, 0.45, 0.70),
#    "MCI"       => RGBf(0.87, 0.56, 0.05),
#    "AD"        => RGBf(0.84, 0.15, 0.16)
#)

   # HUE 
   scatter_color_map = Dict(
    "All"       => RGBAf(0.4, 0.4, 0.4, 0.7),
    "CN"        => RGBAf(0.4, 0.7, 1.0, 0.7),   # Sky blue
    "MCI"       => RGBAf(0.5, 0.4, 0.9, 0.7),   # Indigo-violet
    "AD"        => RGBAf(0.9, 0.2, 0.3, 0.7)    # Cherry red
)

line_color_map = Dict(
    "All"       => RGBf(0.2, 0.2, 0.2),
    "CN"        => RGBf(0.4, 0.7, 1.0),
    "MCI"       => RGBf(0.5, 0.4, 0.9),
    "AD"        => RGBf(0.9, 0.2, 0.3)
)

     # PASTEL   
#     scatter_color_map = Dict(
#    "All"       => RGBAf(0.4, 0.4, 0.4, 0.6),
#    "CN"        => RGBAf(0.6, 0.8, 1.0, 0.7),   # Pastel blue
#    "MCI"       => RGBAf(0.8, 0.7, 1.0, 0.7),   # Pastel violet
#    "AD"        => RGBAf(1.0, 0.6, 0.6, 0.7)    # Pastel red
#)
#
#line_color_map = Dict(
#    "All"       => RGBAf(0.3, 0.3, 0.3, 1.),
#    "CN"        => RGBAf(0.6, 0.8, 1.0, 1.),
#    "MCI"       => RGBAf(0.8, 0.7, 1.0, 1.),
#    "AD"        => RGBAf(1.0, 0.6, 0.6, 1.)
#)


# weak and bold blue
scatter_color_map = Dict(
    "All"       => RGBAf(0.5, 0.5, 0.5, 0.6),   # Neutral gray
    "CN"        => RGBAf(0.75, 0.85, 1.0, 0.7), # Very pale blue
    "MCI"       => RGBAf(0.1, 0.4, 0.9, 0.7),   # Bold saturated blue
    "AD"        => RGBAf(0.85, 0.2, 0.2, 0.7)   # Classic AD red
)
line_color_map = Dict(
    "All"       => RGBf(0.3, 0.3, 0.3),
    "CN"        => RGBf(0.75, 0.85, 1.0),       # Pale blue
    "MCI"       => RGBf(0.1, 0.4, 0.9),         # Strong blue
    "AD"        => RGBf(0.85, 0.2, 0.2)         # Deep red
)

# sky blue CN
scatter_color_map = Dict(
    "All" => RGBAf(0.5, 0.5, 0.5, 0.6),        # Neutral gray
    "CN"  => RGBAf(0.55, 0.75, 1.0, 0.7),      # Sky blue
    "MCI" => RGBAf(0.1, 0.4, 0.9, 0.7),        # Bold blue
    "AD"  => RGBAf(0.85, 0.2, 0.2, 0.7)        # Red
)

line_color_map = Dict(
    "All" => RGBf(0.3, 0.3, 0.3),
    "CN"  => RGBf(0.55, 0.75, 1.0),
    "MCI" => RGBf(0.1, 0.4, 0.9),
    "AD"  => RGBf(0.85, 0.2, 0.2)
)

# turquoise CN
scatter_color_map = Dict(
    "All" => RGBAf(0.5, 0.5, 0.5, 0.6),         # Neutral gray
    "CN"  => RGBAf(0.25, 0.75, 0.85, 0.7),       # Turquoise
    "MCI" => RGBAf(0.1, 0.4, 0.9, 0.7),         # Bold blue
    "AD"  => RGBAf(0.85, 0.2, 0.2, 0.7)         # Deep red
)

line_color_map = Dict(
    "All" => RGBf(0.3, 0.3, 0.3),
    "CN" => RGBf(0.25, 0.75, 0.85),             # Turquoise
    "MCI" => RGBf(0.1, 0.4, 0.9),               # Bold blue
    "AD"  => RGBf(0.85, 0.2, 0.2)               # Deep red
)




    fig = Figure(resolution=(700,650), fontsize=30, figure_padding=25)
    ax = Axis(fig[1, 1];
        xlabel="Predicted entorhinal seeding",
        ylabel="Observed entorhinal tau",
        xlabelsize=40, ylabelsize=40, titlesize=32,
        xticklabelsize=35, yticklabelsize=35,
        #aspect=DataAspect()
        )

    #scatter!(ax, y_pred, y_obs; color=colors, markersize=18, transparency=true, alpha=0.9)
    #min_val, max_val = extrema(vcat(y_pred, y_obs))
    #lines!(ax, [min_val, max_val], [min_val, max_val]; color=:gray, linestyle=:dash, linewidth=4)

    function add_fit_line!(model, df_sub::DataFrame, color, label_prefix::String, group, groups; just_scatter=false)
        y_obs = df_sub.ObservedMean
        x_obs = df_sub.PredictedMean
        n_samples = nrow(df_sub)
        y_pred = predict(model)
    
        # Correlation and p-value (full model diagnostic)
        r_val = cor(y_pred, y_obs)
        p_val = pvalue(CorrelationTest(y_pred, y_obs))

        # GET P VALUE FOR COEFFICIENT IN MULTIPLE REGRESSION
        # 2. Get the coefficient table
        ct = coeftable(model)
        # 3. Extract coefficient names
        names_ct = coefnames(model)  # e.g., ["(Intercept)", "PredictedMean", "Age", ...]
        # 4. Find the index of the one you're interested in
        ix = findfirst(==( "PredictedMean" ), names_ct)
        # 5. Get the p-value (column 4 is the p-value in coeftable)
        p_predictedmean = ct.cols[4][ix]
        beta = round(coef(model)[ix], digits=2)

    
        # x-axis: PredictedMean input range
        x_range_vec = collect(range(minimum(df_sub.PredictedMean), maximum(df_sub.PredictedMean), length=200))
        pred_df = DataFrame(PredictedMean = x_range_vec)
    
        # Other covariates (skip target and PredictedMean)
        other_vars = setdiff(names(df_sub)[3:end], ["ObservedMean", "PredictedMean"])
    
        # Add fixed mean for numeric predictors only
        for var in other_vars
            col = df_sub[!, var]
            if eltype(col) <: Number
                pred_df[!, var] = fill(mean(col), length(x_range_vec))
            elseif eltype(col) <: CategoricalValue
                pred_df[!, var] = fill(mode(col), length(x_range_vec))  # use mode for categorical
            else
                error("Unsupported predictor type for variable $var")
            end
        end
    
        # Predict outcome + confidence band
        preds = predict(model, pred_df; interval = :confidence)
        y_fit = Float64.(preds[:, 1])
        lower = Float64.(preds[:, 2])
        upper = Float64.(preds[:, 3])
    
        if group == "All"
            linestyle = :dash
        else 
            linestyle = :solid
        end
        band!(ax, x_range_vec, lower, upper, color=(line_color_map[label_prefix], 0.20))
        #lines!(ax, x_range_vec, y_fit, color=line_color_map[label_prefix], linewidth=7,
        #    label = @sprintf("%s: r = %.2f, p %s", label_prefix, r_val,
        #                     p_predictedmean < 0.001 ? "< 0.001" : "= $(round(p_predictedmean, digits=3))"))

        lines!(ax, x_range_vec, y_fit, color=line_color_map[label_prefix], linewidth=7,
        label = @sprintf("%s: β = %.2f, p %s, n = %d", label_prefix, beta,
        p_predictedmean < 0.001 ? "< 0.001" : "= $(round(p_predictedmean, digits=3))",
        n_samples), linestyle=linestyle)
    end

    # OLD BUT WORKS
    #for (group, label) in [("CN+MCI",  "CN+MCI"), ("AD", "AD")]
    #    keep_idx = findall(d -> (group == "AD") ? d == "AD" : d in ["CN", "MCI"], diag_strs)
    #    if !isempty(keep_idx)
    #        df_sub = df[keep_idx, :]
    #        explanatory_cols = Symbol.(names(df_sub)[3:end])
    #        rhs = ["PredictedMean"; string.(setdiff(explanatory_cols, [:ObservedMean, :PredictedMean]))]
    #        f = Term(:ObservedMean) ~ sum(Term.(Symbol.(rhs)))
    #        model_sub = lm(f, df_sub)
    #        add_fit_line!(model_sub, df_sub, color, label)
    #    end
    #end

    if ismissing(groups)
        groups = split_groups ? ["CN", "MCI", "AD"] : ["CN+MCI", "AD"]
    end
    CN_idx = findall(d -> d in ["CN"], diag_strs)
    MCI_idx = findall(d -> d in ["MCI"], diag_strs)
    AD_idx = findall(d -> d in ["AD"], diag_strs)
    for (idx, label) in [(CN_idx, "CN"), (MCI_idx, "MCI"), (AD_idx, "AD")]
        df_sub = df[idx, :]
        scatter!(ax, df_sub.PredictedMean, df_sub.ObservedMean, markersize=18, color=scatter_color_map[label], alpha=0.8)
    end

    for group in groups
        label = group
        keep_idx = findall(d -> begin
            if group == "CN+MCI"
                d in ["CN", "MCI"]
            elseif group == "CN+MCI+AD" || group == "All"
                d in ["CN", "MCI", "AD"]
            else
                d == group
            end
        end, diag_strs)

        # new
        #CN_idx = findall(d -> d in ["CN"], diag_strs)
        #MCI_idx = findall(d -> d in ["MCI"], diag_strs)
        #AD_idx = findall(d -> d in ["AD"], diag_strs)
        #for (idx, label) in [(CN_idx, "CN"), (MCI_idx, "MCI"), (AD_idx, "AD")]
        #    df_sub = df[idx, :]
        #    scatter!(ax, df_sub.PredictedMean, df_sub.ObservedMean, markersize=18, color=scatter_color_map[label], alpha=0.8)
        #end
    
        if !isempty(keep_idx)
            # plot scatters for all diagnoses *if* we only plot All line
            #if (group == "All" || group == "CN+MCI+AD") && length(groups) == 1
            #    CN_idx = findall(d -> d in ["CN"], diag_strs)
            #    MCI_idx = findall(d -> d in ["MCI"], diag_strs)
            #    AD_idx = findall(d -> d in ["AD"], diag_strs)
            #    for (idx, label) in [(CN_idx, "CN"), (MCI_idx, "MCI"), (AD_idx, "AD")]
            #        df_sub = df[idx, :]
            #        scatter!(ax, df_sub.PredictedMean, df_sub.ObservedMean, markersize=18, color=scatter_color_map[label], alpha=0.8)
            #    end
            #end

            df_sub = df[keep_idx, :]
            explanatory_cols = Symbol.(names(df_sub)[3:end])
            rhs = ["PredictedMean"; string.(setdiff(explanatory_cols, [:ObservedMean, :PredictedMean]))]
            f = Term(:ObservedMean) ~ sum(Term.(Symbol.(rhs)))
            if length(explanatory_cols) >= nrow(df_sub) 
                @info "too few samples for p-test" group
                lines!(ax, [NaN], [NaN], color=line_color_map[label], linewidth=7,
                label = @sprintf("%s: too few samples, n = %d", label, nrow(df_sub)))
            else
                model_sub = lm(f, df_sub)
                add_fit_line!(model_sub, df_sub, color, label, group, groups)
            end
        end

    end
    


    axislegend(ax; position=:lt, labelsize=26, backgroundcolor=RGBA(1.,1.,1.,0.8), stroke_color=:transparent)
    save(file_name * "_pred_vs_obs_diagnosiscolor.png", fig)
    save(file_name * "_pred_vs_obs_diagnosiscolor.pdf", fig)
    println("\u2192 saved: $(file_name)_pred_vs_obs_diagnosiscolor.png")
end

function run_multiple_regression(df::DataFrame, regions::Vector{Int}, file_name::String;
    ylabels=nothing, diagnosis_vec::Union{Vector,Nothing}=nothing, split_groups=true, groups=missing)

    df = copy(df)
    obs_col, pred_col = names(df)[1:2]
    df.ObservedMean  = [mean(x[regions]) for x in df[!, obs_col]]
    df.PredictedMean = [mean(x[regions]) for x in df[!, pred_col]]

    explanatory_cols = Symbol.(names(df)[3:end])
    drop_cols = [:ObservedMean, :PredictedMean]
    clean_cols = vcat(drop_cols, setdiff(explanatory_cols, drop_cols))
    df = dropmissing(df, clean_cols)

    # Convert categorical columns
    categorical_vars = [:Diagnosis, :Sex, :APOE4]
    for col in explanatory_cols
        if col in categorical_vars || eltype(df[!, col]) <: AbstractString
            df[!, col] = categorical(df[!, col])
        end
    end

    #rhs = ["PredictedMean"; explanatory_cols]
    #formula_str = "ObservedMean ~ " * join(rhs, " + ")
    ##f = @eval @formula($(Meta.parse(formula_str)))
    #f = Term(:Obs_z) ~ sum(Term.(Symbol.(rhs_z)))
    rhs = ["PredictedMean"; string.(setdiff(explanatory_cols, [:ObservedMean, :PredictedMean]))]
    f = Term(:ObservedMean) ~ sum(Term.(Symbol.(rhs)))

    model = lm(f, df)

    #@show coefnames(model)
    #@show coef(model)

    plot_effect_sizes2(df, model, file_name)
    plot_standardized_effect_sizes2(df, model, file_name; ylabels=ylabels)
    save_multiple_regression_stats(df, model, file_name)
    plot_multilinear_predicted_vs_observed(df, model, file_name)
    if diagnosis_vec !== nothing
        if length(diagnosis_vec) != nrow(df)
            @warn "diagnosis_vec length mismatch; skipping diagnosis-colored plot"
        else
            plot_diagnosis_colored_pred_vs_obs(df, model, diagnosis_vec, file_name; split_groups=split_groups, groups=groups)
        end
    end
    

    # === Q-Q Plot of residuals using Makie ===
    resid = sort(residuals(model))
    n = length(resid)
    theoretical = quantile(Normal(0, std(resid)), (1:n) ./(n+1))

    fig = Figure(fontsize=28)  # global font size for the figure
    ax = Axis(
        fig[1, 1],
        xlabel = "Theoretical Quantiles",
        ylabel = "Sample Quantiles",
        title = "Q-Q Plot of Residuals",
        xlabelsize = 32,
        ylabelsize = 32,
        titlesize  = 36,
        xticklabelsize = 26,
        yticklabelsize = 26,
    )

    scatter!(ax, theoretical, resid; markersize=14, color=:steelblue)
    lines!(ax, theoretical, theoretical; linestyle=:dash, color=:gray, linewidth=4)
    save(file_name * "_qqplot.png", fig)
    println("→ saved: $(file_name).png, std_coef_plot.png, $(file_name)_qqplot.png, and $(file_name).txt")
    return model
end


