# 055: The example input my_cluster.input does not run
- Severity: Low
- Status: Confirmed (run)
- Location: inputs/cluster/my_cluster.input:93, inputs/cluster/my_cluster.input:189
- Affects: users starting from inputs/cluster/my_cluster.input
- Changes results: no
- Patch: [055-my-cluster-input-outdated.patch](055-my-cluster-input-outdated.patch)

## Problem
- `table_filename = updated_schure.cooling` does not exist in the repository (and never did under this name)
- `magnetic_tower/potential_type` is missing, but mandatory
- `magnetic_tower/alpha` has been renamed to `li_alpha`, i.e., the value given is ignored

## Impact
The run aborts during initialization.

## Evidence
- HEAD: "Input file 'updated_schure.cooling' could not be opened". After fixing the file name: "Unknown magnetic tower potential."
- With both fixed, the setup runs (tested with 32^3 cells for one cycle). `alpha` is listed as "set but unused".

## Fix
Adjust the input file, using the solar metallicity table and the Li tower as in cluster.in. Other unused parameters (`log_temp_col`, `log_lambda_col`, `min_timestep`) have been left as is. The notebook generate_cluster_input.ipynb refers to `schure.cooling`, which has been emptied on purpose, and needs to be updated as well (not in the patch).
