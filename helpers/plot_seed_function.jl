using GLMakie, ColorSchemes, Colors, CairoMakie, LaTeXStrings
include(projectdir("helpers/null_functions.jl"));
include(projectdir("helpers/functions.jl"))
function plot_seed(PETs, folder; M=1000, normalize_weights=true, printout=false,ds=[1.,5.,10.,20.],normalize_L=true,pars=0.05,initial=0.1, ylims=nothing, ylimit_data=nothing)
    distinct_colors = colorschemes[:tol_light];
    # extract braak stages 
    include(projectdir("helpers/braak-regions.jl"));
    cortical_braak = [filter(x -> x ∈ get_node_id.(cortex), b) for b in braak_stages];
    cortical_braak_idxs = [findall(x -> x ∈ br, get_node_id.(cortex)) for br in cortical_braak];
    braak_labels = ["1", "2/3", "4", "5", "6"]

    # ODE settings
    tspan = (0.0,16.0);

    # check if PETs is tuple (in that case we are doing a combination thingy)
    if PETs isa Tuple
        base_weights = PETs[1]
        PETs = PETs[2]
        PETs_bool = true
    else
        base_weights = zeros(length(PETs))
        PETs_bool = false
    end

    # shift and normalize fdg and pet
    #norm1(vect) =  (vect .- minimum(vect)) ./ (maximum(vect) - minimum(vect));
    norm1(vect) = (maximum(vect) == minimum(vect)) ? zeros(length(vect)) : (vect .- minimum(vect)) ./ (maximum(vect) - minimum(vect))

    # define activity-dependent Laplacian
    if normalize_L
        #L_norm = L / mean(Matrix(L)[findall(x->x>0,L)]);  # normalize Laplacian by mean
        L_norm = L ./ maximum(L);  # normalize Laplacian (same as norm1 but for L)
    else
        L_norm = L 
    end
    if normalize_weights
        weights = norm1(PETs);
        #weights = PETs ./ mean(PETs);
    else
        weights = PETs 
    end
    N = size(L,1);

    # make L random
    #L = rand(N,N)

    # define the weighted laplacian
    weight_L(L, w, p) = L * (I + (diagm((w) .* p)));

    # Check if the directory exists and create directory
    save_folder = "visualisation/seeding_plots/" * folder * "/";
    if !isdir(save_folder)
        # Create the directory
        mkpath(save_folder)
        if printout
        println("Directory '$save_folder' created.")
        end
    else
        if printout
        println("Directory '$save_folder' already exists.")
        end
    end
    save_folder = "visualisation/seeding_plots/" * folder * "/" * folder * "_";

    # annoyingly, we need to find the colorbar limits now as it is not done automatically by GLMakie
    if ylims === nothing
        ymin,ymax = 0,1
        ymin_dmax = 0
        for d in [maximum(ds),minimum(ds)]
            if PETs_bool 
                La = activity_laplacian(L, base_weights + d .* weights)
            else
                La = activity_laplacian(L, d .* weights)
            end
            function pure_diffusion(du, u, p, t; L=La)
                x = @view u[1:end]
                ρ = p[1]
                k0 = p[2]
                k1 = p[3]

                du[1:end] .= -ρ * L * x .+ k0 .- k1 .* x
            end
            prob = ODEProblem(pure_diffusion, ones(72) .* initial, tspan, pars)
            sol = solve(prob, Tsit5(), saveat=1.0)
            if d == minimum(ds)
                ymin = minimum(sol[:,end])
            end
            if d == maximum(ds)
                ymin_dmax = minimum(sol[:,end])
                ymax = maximum(sol[:,end])
            end
        end
    else
        ymin, ymax = ylims
    end


    # plot the darn thing
    #cmap = ColorSchemes.plasma;
    cmap = ColorSchemes.viridis;
    #cmap =  cgrad(ColorSchemes.viridis.colors; scale = x -> x^0.7) # adjust the exponent (e.g., 0.6–0.8)

    #cmap = ColorSchemes.magma;
    for d in reverse(ds) 
        # friendly_d is type friendly for saving figures
        friendly_d = "$(round(d, digits=2))"  # Round to 2 decimal places
        friendly_d = replace(string(friendly_d), "." => "_")  # Replace dot with underscore

        # Define ODE proble and solve it to get seeding concentrations
        #La = weight_L(L_norm, weights, d)
        if PETs_bool
            La = activity_laplacian(L, base_weights + d .* weights)
        else
            La = activity_laplacian(L, d .* weights)
        end
        function pure_diffusion(du, u, p, t; L=La)
            x = @view u[1:end]
            ρ = p[1]
            k0 = p[2]
            k1 = p[3]

            du[1:end] .= -ρ * L * x .+ k0 .- k1 .* x
        end
        prob = ODEProblem(pure_diffusion, ones(72) .* initial, tspan, pars)
        sol = solve(prob, Tsit5(), saveat=0.1, abstol=1e-10, reltol=1e-10)

        # do null test
        predicted_seeding = sol[:,end]
        if PETs_bool
            true_weights = base_weights + d .* weights
        else
            true_weights = d .* weights
        end
        null_tspan = (0,16)  # test
        seed_regions, seeding_threshold, pval1, pval2 = seed_pval(predicted_seeding,L_norm,true_weights,d,M,cortical_braak_idxs;save_folder=save_folder,initial=initial,tspan=null_tspan,pars=pars,printout=false)
        seed_labels = cortex_labels[seed_regions .== 1]
        if printout
            println("------------------------------------------------")
            println("ε = $(d)")
            println("p-value (stage 1)    = $(pval1)")
            println("p-value (stage 1+2)  = $(pval2)")
            println("#significant regions = $(sum(seed_regions))")
            println("$(seed_labels)")
        end

        # save significant regions in a text file
        writedlm(save_folder*"significant_regions_d=$(friendly_d).txt", seed_labels, '\n')

        # make the highest yvalue constant among figures
        #if d == maximum(ds)
        #    ymax = maximum(predicted_seeding)
        #end

        # plot the time-series of seed concentrations
        begin
            f = Figure(size=(800,400),fontsize=30)    
            #ax = Axis(f[1,1], title="ε = $(round(d,digits=1))", xlabel="Time (years)", ylabel="Tau seed concentration",limits=(nothing,nothing,0.092,0.117))
            ax = Axis(f[1,1], title="ε = $(round(d,digits=1))", xlabel="Time (years)", ylabel="Tau seed concentration")
            alpha = 1.
            linewidth = 5
            timepoints = [5,10,15]
            if d == maximum(ds)
                for t in vcat([0],timepoints)
                    vlines!([t];color=:grey, linewidth=3, linestyle=:dash,alpha=0.7)
                end
            end

            for (i,braak_stage) in enumerate(cortical_braak_idxs)
                col = distinct_colors[i]

                braak_avg = vec(mean(sol[braak_stage,:], dims=1))
                braak_std = vec(std(sol[braak_stage, :], dims=1))
                lines!(ax, sol.t, braak_avg, color=col, alpha=alpha, linewidth=linewidth,label="Stage $(braak_labels[i])")
                # Add error bars at selected time points
                jitter = (i-3)/3
                subtimes = closest_indices_to_times(sol.t, timepoints .+ jitter)
                errorbars!(ax, sol.t[subtimes], braak_avg[subtimes], braak_std[subtimes], color=col, alpha=0.8, linewidth=linewidth, whiskerwidth=10)
            end

            legend = axislegend(ax;fontsize=20)
            f[1,2] = legend
        end
        CairoMakie.save(projectdir(save_folder * "seeding_d=$(friendly_d).pdf"), f)

        # plotting timeseries with 3D model
        if d == maximum(ds)
            t0 = 0
            begin
                GLMakie.activate!()
                subcortical = get_node_id.(subcortex)[1:6]
                f = Figure(size=(800,400),fontsize=30, title="")
                i0 = time_index(sol.t,t0)
                solu = sol[i0:end]
                time = sol.t[i0:end]
                timepoints = [0.,5,10.,15]
                writedlm(save_folder*"timepoints.txt", timepoints)
                N_3d = length(timepoints)  # number of 3d plots 
                ymini, ymaxi = minimum(solu), maximum(solu[left_idxs,:])
                colors = [distinct_colors[1], distinct_colors[2], "black", "black", "black", "black"]
                labels = ["Stage 1", "Stage 2", "Stage 3-6", "Stage 3-6", "Stage 3-6", "Stage 3-6"]
                # ---------------
                #ax = Axis(f[3:5,1:N_3d], title="", xlabel="Time (years)", ylabel="Tau seed concentration", limits=(nothing,nothing,nothing,nothing))
                ax = Axis(f[1:3,:], title="", xlabel="Time (years)", ylabel="Tau seed concentration", limits=(nothing,nothing,nothing,nothing))
                for i in reverse(eachindex(cortical_braak_idxs))
                    braak_stage = cortical_braak_idxs[i]
                    for n in eachindex(braak_stage)
                        region = braak_stage[n]
                        #lines!(ax,time, solu[region,:], color=colors[i], alpha=0.5)
                        lines!(ax,time, solu[region,:], color=colors[i], alpha=0.8, colormap=:tab10, colorrange=(1,10), linewidth=5)
                        #if n == 1 && i == 1 # Add label only for the first region in each stage
                        #    lines!(ax, time, solu[region, :], color=colors[i], alpha=0.8, linewidth=5, label=labels[1])
                        #end
                        #if n == 1 && i == 2
                        #    lines!(ax, time, solu[region, :], color=colors[i], alpha=0.8, linewidth=5, label=labels[2])
                        #end
                    end
                end
                for i in 1:2
                    lines!(ax, [0], [initial], color=colors[i], alpha=0.8, linewidth=5, label=labels[i])
                end

                for t in timepoints
                    vlines!([t];color=:grey, linewidth=5, linestyle=:dash,alpha=0.9)
                end
                axislegend(ax;position=:rb, fontsize=30)
                # ---------------
                # on top of the time series
                #for i in 1:N_3d
                #    time_ind = time_index(solu.t,timepoints[i])
                #    ax = Axis3(f[1:2,i], aspect = :data, azimuth = 0.0pi, elevation=0.0pi,  protrusions=0)
                #    hidedecorations!(ax)
                #    hidespines!(ax)
                #    plot_roi!(left_nodes, (solu[left_idxs, time_ind] .- ymini) ./ (ymaxi-ymini), cmap)
                #    plot_roi!(subcortical, ones(6) .* 0.5, ColorSchemes.Greys)
                #end
                for i in 1:N_3d
                    # each saved individually
                    time_ind = time_index(solu.t,timepoints[i])
                    fi = Figure(size = (375,250))
                    axi = Axis3(fi[1,1], aspect = :data, azimuth = 0.0pi, elevation=0.0pi,  protrusions=0)
                    hidedecorations!(axi)
                    hidespines!(axi)
                    plot_roi!(left_nodes, ((sol[left_idxs, time_ind] .- ymini) ./ (ymaxi-ymini)), cmap)
                    plot_roi!(subcortical, ones(6) .* 0.5, ColorSchemes.Greys)
                    CairoMakie.save(projectdir(save_folder * "timeseries_and_3D_d=$(friendly_d)_t=$(i).jpeg"), fi)
                end
            end
            save(projectdir(save_folder * "timeseries_and_3D_d=$(friendly_d).jpeg"), f)
            begin
                CairoMakie.activate!()
                colorbar_fig = Figure(size=(350, 700))  # Adjust resolution as needed
                ymin2 = minimum(sol)
                ymax2 = maximum(sol)
                Colorbar(colorbar_fig[1, 1], colormap=cmap, ticksize=50, limits=(ymin2, ymax2), label="Tau seed concentration", labelsize=65, ticklabelsize=78, width=45)
                CairoMakie.save(projectdir(save_folder * "timeseries_and_3D_colorbar_d=$(friendly_d).pdf"), colorbar_fig)
            end
        end


        # plot the steady-state concentration on 3D brain 
        begin
            #GLMakie.activate!()
            GLMakie.activate!()
            steadystate = sol[:,end]
            #yminz = minimum(steadystate)
            #ymaxz = maximum(steadystate)
            # z-score
            #steadystate = (sol[:,end] .- mean(sol[:,end])) ./ sqrt(var(sol[:,end]))

            #yminz = minimum(steadystate)
            #ymaxz = maximum(steadystate)
            #ymaxz = (ymax .- mean(sol[:,end])) ./ sqrt(var(sol[:,end]))
            #yminz = (ymin .- mean(sol[:,end])) ./ sqrt(var(sol[:,end]))
            ymaxz = ymax
            yminz = ymin

            @info "mean" mean(sol[:,end])
            @info "var" var(sol[:,end])
            @info "ymaxz" ymaxz
            @info "yminz" yminz
            subcortical = get_node_id.(subcortex)[1:6]
            f = Figure(size = (750, 250), fontsize=15)
            ax = Axis3(f[1,1], aspect = :data, azimuth = 0.0pi, elevation=0.0pi,  protrusions=(0.5,0.5,0.5,0.5))
            hidedecorations!(ax)
            hidespines!(ax)
            #plot_roi!(left_nodes, sol[left_idxs,end] ./ ymax, cmap)
            plot_roi!(left_nodes, ((steadystate[left_idxs] .- yminz) ./ (ymaxz-yminz)), cmap)
            plot_roi!(subcortical, ones(6) .* 0.5, ColorSchemes.Greys)

            ax = Axis3(f[1,2], aspect = :data, azimuth = 1.0pi, elevation=0.0pi,  protrusions=(0.5,0.5,0.5,0.5))
            hidedecorations!(ax)
            hidespines!(ax)
            plot_roi!(right_nodes, ((steadystate[right_idxs] .- yminz) ./ (ymaxz - yminz)), cmap)
            plot_roi!(subcortical, ones(6) .* 0.5, ColorSchemes.Greys)
            #Colorbar(f[1,3], colormap=cmap, ticksize=10, limits=(ymin,ymax), label="Tau seed concentration", labelsize=19, ticklabelsize=22)
            #Label(f[0,1:2], "d = $(round(d,digits=1))"; fontsize = 25)  # add a title 

        end
        save(projectdir(save_folder * "3D_d=$(friendly_d).jpeg"), f)
        # Create and save the colorbar separately
        begin
            CairoMakie.activate!()
            colorbar_fig = Figure(size=(350, 700))  # Adjust resolution as needed
            Colorbar(colorbar_fig[1, 1], colormap=cmap, ticksize=50, limits=(yminz, ymaxz), label="Tau seed concentration", labelsize=65, ticklabelsize=78, width=45)
            CairoMakie.save(projectdir(save_folder * "colorbar_d=$(friendly_d).pdf"), colorbar_fig)
        end

        # plot the PET data on the 3D brain and correlate predictions 
        if d == maximum(ds)  # just because we need only one
            begin
                if isnothing(ylimit_data)
                    ylimit_data = (minimum(norm1(PETs)), maximum(norm1(PETs)))
                end
                GLMakie.activate!()
                subcortical = get_node_id.(subcortex)[1:6]
                f = Figure(size = (750, 250), fontsize=15)
                ax = Axis3(f[1,1], aspect = :data, azimuth = 0.0pi, elevation=0.0pi,  protrusions=(0.5,0.5,0.5,0.5))
                hidedecorations!(ax)
                hidespines!(ax)
                plot_roi!(left_nodes, (PETs .- ylimit_data[1]) ./ (ylimit_data[2] - ylimit_data[1]), cmap)
                plot_roi!(subcortical, ones(6) .* 0.5, ColorSchemes.Greys)

                ax = Axis3(f[1,2], aspect = :data, azimuth = 1.0pi, elevation=0.0pi,  protrusions=(0.5,0.5,0.5,0.5))
                hidedecorations!(ax)
                hidespines!(ax)
                plot_roi!(right_nodes, (PETs .- ylimit_data[1]) ./ (ylimit_data[2] - ylimit_data[1]), cmap)
                plot_roi!(subcortical, ones(6) .* 0.5, ColorSchemes.Greys)
                @info "ylimit data" ylimit_data
                #Colorbar(f[1,3], colormap=cmap, ticksize=10, limits=ylimit_data, label="18FDG PET SUVr", labelsize=40, ticklabelsize=40)
                #Label(f[0,1:2], "d = $(round(d,digits=1))"; fontsize = 25)  # add a title 
            end
            save(projectdir(save_folder * "data_3D.jpeg"), f)
            # Create and save the colorbar separately
            begin
                CairoMakie.activate!()
                colorbar_fig = Figure(size=(350, 700),fontsize=30)  # Adjust resolution as needed
                Colorbar(colorbar_fig[1, 1], colormap=cmap, ticksize=50, limits=ylimit_data, label="PET SUVR", labelsize=65, ticklabelsize=78, width=45)
                CairoMakie.save(projectdir(save_folder * "data_colorbar_d=$(friendly_d).pdf"), colorbar_fig)
            end
            # correlate results with PET data
            # Plotting the vectors
            begin
                CairoMakie.activate!()
                f = Figure(fontsize=30)
                ax = Axis(f[1,1], title="", ylabel="Predicted seeding concentration", xlabel="18FDG PET SUVr")
                scatter!(PETs,predicted_seeding, color=RGB(0.0,0.0,0.5),markersize=15,alpha=0.8)
            end
            CairoMakie.save(projectdir(save_folder * "correlation.pdf"), f)
        end

        # barplot of seeding concentrations
        # Final seeding concentrations for all nodes at the last time point
        final_concentrations = sol[:, end]

        # Create the bar plot for the final seeding concentrations
        begin
            f_bar = Figure(figsize=(800, 600), fontsize=35)
            #ax_bar = Axis(f_bar[1, 1], title="d = $(round(d,digits=2))", xlabel="Regions", ylabel="Tau seed concentration", 
            #            limits=((nothing, nothing), (ymin - 0.001, ymax + 0.001)), xticklabelsvisible=false)
            ax_bar = Axis(f_bar[1, 1], title="", xlabel="Regions", ylabel="Tau seed concentration", 
                        limits=((nothing, nothing), (ymin - 0.001, ymax + 0.001)), xticklabelsvisible=false)
            bar_width = 1.5

            # Create the bar plot
            barplot!(ax_bar, 1:N, final_concentrations, color=:black, width=bar_width)

            # Optionally, highlight cortical regions in the bar plot
            for idx in cortical_braak_idxs[1]
                barplot!(ax_bar, idx, final_concentrations[idx], color=distinct_colors[1], width=bar_width)
            end
            for idx in cortical_braak_idxs[2]
                barplot!(ax_bar, idx, final_concentrations[idx], color=distinct_colors[2], width=bar_width)
            end

            # plot the seeding threshold
            hlines!(ax_bar, [seeding_threshold], color=:grey, linestyle=:dash, linewidth=8)

            # add pvalue stars to legend
            if pval1 < 0.001 
                lines!(ax_bar, [-0,-0], [-0, -0], color=distinct_colors[1], label="Stage 1 ***")
            elseif pval1 < 0.01 
                lines!(ax_bar, [-0,-0], [-0, -0], color=distinct_colors[1], label="Stage 1 **")
            elseif pval1 < 0.05 
                lines!(ax_bar, [-0,-0], [-0, -0], color=distinct_colors[1], label="Stage 1 *")
            else
                lines!(ax_bar, [-0,-0], [-0, -0], color=distinct_colors[1], label="Stage 1")
            end
            if pval2 < 0.001
                lines!(ax_bar, [-0,-0], [-0, -0], color=distinct_colors[2], label="Stage 1-3 ***")
            elseif pval2 < 0.01
                lines!(ax_bar, [-0,-0], [-0, -0], color=distinct_colors[2], label="Stage 1-3 **")
            elseif pval2 < 0.05
                lines!(ax_bar, [-0,-0], [-0, -0], color=distinct_colors[2], label="Stage 1-3 *")
            else
                lines!(ax_bar, [-0,-0], [-0, -0], color=distinct_colors[2], label="Stage 1-3")
            end
            axislegend(ax_bar;position=:lb, fontsize=30)

            # Save the bar plot figure
            CairoMakie.save(projectdir(save_folder * "barplot_d=$(friendly_d).pdf"), f_bar)
        end
    end
end
