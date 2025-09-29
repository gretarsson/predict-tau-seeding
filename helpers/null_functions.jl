using CairoMakie
function compute_threshold_gap_statistic(concentrations::Vector{Float64})
    # Sort concentrations in descending order
    sorted_concentrations = sort(concentrations)
    
    # Compute gaps between consecutive values
    gaps = diff(sorted_concentrations)
    
    # Find the index of the largest gap
    gap_index = argmax(gaps)
    
    # Determine the threshold as the value below the largest gap
    #threshold = sorted_concentrations[gap_index + 1]
    threshold = (sorted_concentrations[gap_index + 1] + sorted_concentrations[gap_index]) / 2
    
    return threshold
end

#function compute_threshold_gap_statistic_above_median(concentrations::Vector{Float64})
#    only_above_median = true
#    # Sort concentrations in ascending order
#    sorted_concentrations = sort(concentrations)
#
#    # Compute gaps between consecutive values
#    gaps = diff(sorted_concentrations)
#
#    # If the flag is set, find the first index where both sides of the gap are above the median
#    if only_above_median
#        median_val = median(sorted_concentrations)
#        valid_indices = findall(i -> sorted_concentrations[i] > median_val && sorted_concentrations[i+1] > median_val, 1:length(gaps))
#
#        if isempty(valid_indices)
#            error("No gaps found above the median.")
#        end
#
#        # Among those, find the largest gap
#        largest_gap_index = valid_indices[argmax(gaps[valid_indices])]
#    else
#        # Use the full range
#        largest_gap_index = argmax(gaps)
#    end
#
#    # Return midpoint of the gap as threshold
#    threshold = (sorted_concentrations[largest_gap_index] + sorted_concentrations[largest_gap_index + 1]) / 2
#
#    return threshold
#end
function compute_threshold_gap_statistic_above_median(concentrations::Vector{Float64})
    med = median(concentrations)
    above_median = sort(filter(x -> x > med, concentrations))

    if length(above_median) < 2
        error("Not enough values above the median to compute a gap.")
    end

    gaps = diff(above_median)
    idx = argmax(gaps)
    return (above_median[idx] + above_median[idx + 1]) / 2
end

    

function seed_pval(predicted_seeding,L,weights,d,M, cortical_braak_idxs;save_folder="",initial=0.1,tspan=(0,30),pars=0.5,printout=false)
    #M = 10000;  # number of iterations to compute null
    #d = 10;  # activity parameter
    # iterate through our null models and find seeding regions
    N = length(predicted_seeding)
    null_concentrations = zeros(N,M);
    friendly_d = "$(round(d, digits=2))"  # Round to 2 decimal places
    friendly_d = replace(string(friendly_d), "." => "_")  # Replace dot with underscore
    @info "pars" pars
    @info "tspan" tspan

    # define weighed laplacian
    weight_L(L, w, p) = L * (I + (diagm((w) .* p)));
    for m in 1:M
        shuffled_weights = shuffle(weights)  # shuffle the activity
        La = weight_L(L, shuffled_weights, 1)  # define new Laplacian
        function pure_diffusion(du, u, p, t; L=La)
            x = @view u[1:end]
            ρ = p[1]
            k0 = p[2]
            k1 = p[3]

            du[1:end] .= -ρ * L * x .+ k0 .- k1 .* x
        end

        # solve ODE
        prob = ODEProblem(pure_diffusion, ones(72) .* initial, tspan, pars);
        sol = solve(prob, Tsit5(), saveat=1.0, abstol=10^(-10), reltol=1e-10);
        # store final concentration
        null_concentrations[:,m] = sol[:,end];
    end

    # define what counts as a seeded regions
    #alpha = 0.93;
    #seeding_threshold = quantile(vec(null_concentrations),alpha);
    seeding_threshold = compute_threshold_gap_statistic_above_median(vec(null_concentrations))
    #seeding_threshold = mean(vec(null_concentrations)) + 1*std(vec(null_concentrations))
    if printout
        println("The concentration threshold for seeding is: $(seeding_threshold)")
    end
    seeded_regions = [[] for _ in 1:M];
    for n in 1:N
        for m in 1:M
            if null_concentrations[n,m] > seeding_threshold
                push!(seeded_regions[m],n)
            end
        end
    end

    # Create a histogram
    begin
        CairoMakie.activate!()
        fig = Figure(fontsize=32);
        ax = Axis(fig[1, 1], xlabel="Tau seed concentration", ylabel="Frequency", title="Shuffled PET data by region");
        hist!(vec(null_concentrations), bins=20, color="#4A90E2");
        vlines!(ax, [seeding_threshold], color=:black, linestyle=:dash, linewidth=2, label="Seeding threshold", alpha=0.5)
        #axislegend(ax, position = :rt)  # Legend positioned at the top-right
        CairoMakie.save(projectdir(save_folder * "concentration_null_d=$(friendly_d).pdf"), fig);
    end

    # Create a histogram for a braak stage
    begin
        braak_stage = cortical_braak_idxs[1]
        CairoMakie.activate!()
        fig = Figure(fontsize=32);
        ax = Axis(fig[1, 1], xlabel="Tau seed concentration", ylabel="Frequency", title="Null concentrations for Braak stage 1");
        braak_null = null_concentrations[braak_stage,:]
        upper_percentile = quantile(vec(braak_null),0.95)  # TODO: find 95th percentile of braak null
        hist!(vec(braak_null), bins=20, color="#4A90E2");
        vlines!(ax, [predicted_seeding[i] for i in braak_stage], color=:black, linestyle=:dash, linewidth=3, label="Model prediction", alpha=0.5)
        vlines!(ax, [upper_percentile], color=:red, linestyle=:dash, linewidth=3, label="95th percentile", alpha=0.5)
        #legend = axislegend(ax)  # Legend positioned at the top-right
        #fig[1,2] = legend
        CairoMakie.save(projectdir(save_folder * "concentration_null_d=$(friendly_d)_braak1.pdf"), fig);
    end
    # Create a histogram for a braak stage
    begin
        braak_stage = cortical_braak_idxs[2]
        CairoMakie.activate!()
        fig = Figure(fontsize=32);
        ax = Axis(fig[1, 1], xlabel="Tau seed concentration", ylabel="Frequency", title="Null concentrations for Braak stage 2");
        braak_null = null_concentrations[braak_stage,:]
        upper_percentile = quantile(vec(braak_null),0.95)  # TODO: find 95th percentile of braak null
        hist!(vec(braak_null), bins=20, color="#4A90E2");
        vlines!(ax, [predicted_seeding[i] for i in braak_stage], color=:black, linestyle=:dash, linewidth=3, label="Model prediction", alpha=0.5)
        vlines!(ax, [upper_percentile], color=:red, linestyle=:dash, linewidth=3, label="95th percentile", alpha=0.5)
        #legend = axislegend(ax)  # Legend positioned at the top-right
        #fig[1,2] = legend
        CairoMakie.save(projectdir(save_folder * "concentration_null_d=$(friendly_d)_braak2.pdf"), fig);
    end


    # we ask what is the probability of observing the same number (or more) of stage 1 regions. 
    # As stage 1 only includes two regions, the entorhinal cortices, we may want to say stage 1/2. 
    # we then iterate through seeded_regions, and count the number of null iterations that include the same or more number of stage 1/2 regions.
    # Divide this number by the total number of null iterations to get the likelihood of observing at least that many stage 1/2 regions per chance
    predicted_regions = Int.(predicted_seeding .>= seeding_threshold)
    predicted_count_stage1 = sum(predicted_regions[cortical_braak_idxs[1]])
    predicted_count_stage2 = predicted_count_stage1 + sum(predicted_regions[cortical_braak_idxs[2]])
    #predicted_stage_count = 6
    null_hits1 = 0  # counts regions in stage 1
    null_hits2 = 0  # counts regions in both stage 1 and 2
    for null_seeds in seeded_regions
        null_count_stage1 = 0
        null_count_stage2 = 0
        for null_region in null_seeds
            if null_region in cortical_braak_idxs[1] 
                null_count_stage1 += 1
            end
            if null_region in cortical_braak_idxs[1] || null_region in cortical_braak_idxs[2]
                null_count_stage2 += 1
            end
        end
        if null_count_stage1 >= predicted_count_stage1
            null_hits1 += 1
        end
        if null_count_stage2 >= predicted_count_stage2
            null_hits2 += 1
        end
    end
    pvalue1 = null_hits1 / M
    pvalue2 = null_hits2 / M
    if printout
        println("#predicted stage 1 = $(predicted_count_stage1)")
        println("#predicted stage 1+2 = $(predicted_count_stage2)")
        println("null hits (stage 1) = $(null_hits1)")
        println("null hits (stage 1+2) = $(null_hits2)")
    end

    # build arrays of “how many Braak‐1 (and Braak‐1+2) seeds” in each null it
    null_counts1 = [count(r -> r in cortical_braak_idxs[1], regions) for regions in seeded_regions]
    null_counts2 = [count(r -> (r in cortical_braak_idxs[1] || r in cortical_braak_idxs[2]), regions)
                    for regions in seeded_regions]

    # compute null means and standard deviations
    mu0_1    = mean(null_counts1)
    sigma0_1 = std(null_counts1; corrected=true)
    mu0_2    = mean(null_counts2)
    sigma0_2 = std(null_counts2; corrected=true)

    # compute z‐scores
    z1 = (predicted_count_stage1 - mu0_1) / sigma0_1
    z2 = (predicted_count_stage2 - mu0_2) / sigma0_2

    if printout
        println("Stage1: obs=", predicted_count_stage1,
                ", null μ=", round(mu0_1,digits=2),
                ", σ=", round(sigma0_1,digits=2),
                ", z=", round(z1,digits=2),
                ", p=", round(pvalue1,digits=8))
        println("Stage2: obs=", predicted_count_stage2,
                ", null μ=", round(mu0_2,digits=2),
                ", σ=", round(sigma0_2,digits=2),
                ", z=", round(z2,digits=2),
                ", p=", round(pvalue2,digits=8))
    end
    open(projectdir(save_folder * "seed_pval_stats_d=$(friendly_d).txt"), "w") do io
    write(io, "Stage1: obs=$(predicted_count_stage1), null μ=$(round(mu0_1,digits=3)), " *
                "σ=$(round(sigma0_1,digits=3)), z=$(round(z1,digits=3)), p=$(pvalue1)\n")
    write(io, "Stage2: obs=$(predicted_count_stage2), null μ=$(round(mu0_2,digits=3)), " *
                "σ=$(round(sigma0_2,digits=3)), z=$(round(z2,digits=3)), p=$(pvalue2)\n")
    end


    return predicted_regions, seeding_threshold, pvalue1, pvalue2
end