# Summary Outputs

## Overview
Based on the existing parthenon history outputs, the Summary output writes a 
.csv file containing summary statistics for each component of a provided
variable pack.

The summary statistics calculated are max, min, mean, mean of the squared value,
sum, and sum of the squared value.

One benefit of this sort of output over a post-processing step is that 
calculating these values is extremely inexpensive compared to running the 
simulation, and as such this output can be done at a very high cadence with 
little overall performance impact.

This is in contrast to a post-processed setup, where a very large number of data
 outputs would need to be written to match.

## Why Not a History Output?
Often, history outputs contain pgen-specific diagnostic variables, each of which
must be manually defined through a (somewhat clunky) interface.
By moving to a separate output for a more focused set of operations, its much
easier to add and remove these variables as needed, without needing to modify a
problem generator.

## Defining
To define a summary output in an input deck, define `output_type = "summary"`
under a regular output definition, then provide a list of variable pack names,
for example `variables = prim, cons, acc`.

The normal output cadence specifications work as expected.


## Limitations

The current implementation will always provide all 5 statistics.
The current implementation will provide the statistics for each individual 
component of a variable pack, but will not also generate the statistics for the 
magnitude of a vector contained within a variable pack.