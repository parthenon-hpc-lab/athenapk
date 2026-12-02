# Copyright (c) 2020-2021, AthenaPK Collaboration. All rights reserved.
# Licensed under the 3-Clause License (the "LICENSE");

add_executable(
    athenaPK
        main.cpp
        eos/adiabatic_glmmhd.cpp
        units.hpp
        bvals/boundary_conditions_apk.hpp
        eos/adiabatic_hydro.cpp
        hydro/diffusion/conduction.cpp
        hydro/diffusion/diffusion.cpp
        hydro/diffusion/diffusion.hpp
        hydro/diffusion/resistivity.cpp
        hydro/diffusion/viscosity.cpp
        hydro/hydro_driver.cpp
        hydro/hydro.cpp
        hydro/glmmhd/dedner_source.cpp
        hydro/prolongation/custom_ops.hpp
        hydro/srcterms/gravitational_field.hpp
        hydro/srcterms/tabular_cooling.hpp
        hydro/srcterms/tabular_cooling.cpp
        refinement/gradient.cpp
        refinement/other.cpp
        particles/tracers/tracers.cpp
        particles/tracers/tracers.hpp
        particles/particles_utils.cpp
        particles/particles_utils.hpp
        utils/few_modes_ft.cpp
        utils/few_modes_ft.hpp
)

if(PARTHENON_ENABLE_FFT)
    target_sources(athenaPK PRIVATE
        utils/generate_stochastic_b_field.cpp
        utils/generate_stochastic_b_field.hpp
    )
endif()

add_subdirectory(pgen)

target_link_libraries(athenaPK PRIVATE parthenon)
