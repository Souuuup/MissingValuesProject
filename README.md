# MissingValuesProject
Benchmarking Methods for Handling Artificially Missing Data Across Multiple Columns

# Material
MCAR, MAR, MNAR 
https://rianneschouten.github.io/pyampute/build/html/index.html

The benchmark includes a 0% missing-data baseline and simulates missingness
in the first three breast-cancer features at each configured rate.
It also plots fit-and-predict runtime for each imputer; missing-data
generation time is excluded.

Each baseline and missingness condition is repeated across five seeds.
Reported values and plots use mean ± sample standard deviation:
`benchmark_results.csv` contains individual seed results, while
`benchmark_summary.csv` contains aggregate mean and standard-deviation columns.
