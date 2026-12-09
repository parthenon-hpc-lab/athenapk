# Analysis Variables

## Summary
Analysis Variables are user-defined cell-centered VariablePacks that are constructed from the primitive variables, and are designed for use as direct output products.

They link directly up with any existing output type that accepts an arbitrary VariablePack (hdf5, openPMD, etc.), and are only allocated during the output step, and should not inflate the memory footprint of the overall simulation.

One example use case is for in-situ analysis; by defining a complete set of more complex analysis products, image slices, summary statistics, and data outputs can be calculated and output automatically via the simulation, reducing post-processing costs.

## Usage

### Defining New Variables
New variables are hard-coded into the `src/output/analysis_variables.cpp` file. They are defined within the `RegisterAnalysisVariables` function, and several examples are included to reference.

The general workflow is to use `push_back` to add the result of the `MakeAnalysisVariable` function to the analysis_variables vector, where it is then picked up and added to the list of variables to register.

The `MakeAnalysisVariable` function accepts three parameters:
1. Name of the new variable (treated as the VariablePack name).
2. How many components are in this new variable pack.
3. A `KOKKOS_LAMBDA` defined using the preprocessing substitution `ANALYSIS_CELL_FUNCTION`, representing the function to calculate your analysis variable at each cell.


Your `ANALYSIS_CELL_FUNCTION` has access to the following information to calculate your analysis variable.
- `VariablePack<Real> &prim`: primitive variable pack
- `Coordinates_t &coords`: Coordinate object, largely for use in the gradient calculation helper.
- `int n, int k, int j, int i`: block and position coordinates.
- `Real gamma`: the defined equation of state gamma of the simulation

For more complex mathematical operations inside these functions, make use of the functions provided by the `Kokkos` namespace, such as `Kokkos::sqrt`, as described in the [Kokkos Documentation](https://kokkos.org/kokkos-core-wiki/API/core/numerics/mathematical-functions.html).

As an example, here is what adding an Analysis Variable that describes the Sonic Mach Number would look like;
```
  analysis_variables.push_back(MakeAnalysisVariable(
      "SonicMach", 1, ANALYSIS_CELL_FUNCTION {
        // obtain current velocity;
        const auto vel2 = (prim(IV1, k, j, i) * prim(IV1, k, j, i) +
                           prim(IV2, k, j, i) * prim(IV2, k, j, i) +
                           prim(IV3, k, j, i) * prim(IV3, k, j, i));

        const auto c_s = Kokkos::sqrt(gamma * prim(IPR, k, j, i) /
                                      prim(IDN, k, j, i)); // speed of sound

        return Kokkos::sqrt(vel2) / c_s;
      }));
```

In addition, a `calc_grad` helper function is provided, which simplifies the process of calculating the gradient of primitive variables. To use this function, provide it with the following information, in this order;
1. Primitive variable pack: `prim`
2. Coordinates object: `coords`
3. Position indexing: `k, j, i`
4. Index of the variable pack to target, `IDN` or `IV1` or similar.
5. Which axis to calculate the gradient along; 0 (x), 1 (y), or 2 (z).

For example, to get the gradient of the density along the y-direction, you would make the call;
`Real dRhody = calc_grad(prim, coords, k, j, i, IDN, 1);`


### Adding to Problem Generator
To include these analysis variables, the setup functions must be included within a problem generator. the `turbulence.cpp` generator is one example. The process involves three changes;

1. Including the header: `#include "../output/analysis_variables.hpp"` 
2. Registering the variables inside the `ProblemInitPackageData` function: `AnalysisVariables::RegisterAnalysisVariables(pkg);`
3. Adding the calculate step to the `UserWorkBeforeOutput` function: `AnalysisVariables::CalculateAnalysisVariables(pmb);`

### Using in Outputs
Once an analysis variable is defined, it can be treated like any other VariablePack in an input file, e.g. `variables = prim, acc, VelocityMagnitude` in any output format that supports VariablePacks in this manner.

## Limitations
- Currently, only variables that can be fully defined by the primitive variables and gamma can be created; other VariablePacks outside of that cannot be accessed.

- Creating a new Analysis Variable requires modifying the `analysis_variables.cpp` file and recompiling.