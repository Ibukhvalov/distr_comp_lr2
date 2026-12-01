cmake_minimum_required(VERSION 3.16)
project(task1_monte_carlo_pi C)

find_package(OpenMP REQUIRED)

add_executable(program
    main.c
    my_rand.c
)

target_link_libraries(program PRIVATE OpenMP::OpenMP_C m)

target_compile_options(program PRIVATE -Wall -Wextra -O2)