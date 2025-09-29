#!/usr/bin/env julia

using CSV, DataFrames

# File paths (change these to your actual file paths)
file_with_ab      = projectdir("data/PET-Data/UCBERKELEY_TAU_6MM_29Nov2024-AB-Status.csv")
file_without_ab   = projectdir("data/PET-Data/UCBERKELEY_TAUPVC_6MM_02Jun2025.csv")
output_file       = projectdir("data/PET-Data/UCBERKELEY_TAUPVC_6MM_02Jun2025-AB-Status.csv")

# Read CSVs
df_with_ab    = CSV.read(file_with_ab, DataFrame)
df_without_ab = CSV.read(file_without_ab, DataFrame)

# Select only LONIUID and AB_Status from the AB dataset
ab_column = select(df_with_ab, [:LONIUID, :AB_Status, :qc_flag])

# Perform left join to add AB_Status to the dataset that didn't have it
merged_df = leftjoin(df_without_ab, ab_column, on = :LONIUID)

# Save the result
CSV.write(output_file, merged_df)

println("Merged file saved to $output_file")
