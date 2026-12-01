cmake_minimum_required(VERSION 3.16)
project(task4_option_pricing C)

find_package(OpenMP REQUIRED)

add_executable(program
    main.c
    mcg59.c
    r2.c
    sobol.c
    normal.c
    black_scholes.c
)

target_link_libraries(program PRIVATE OpenMP::OpenMP_C m)

target_compile_options(program PRIVATE -Wall -Wextra -O2 -std=c11)