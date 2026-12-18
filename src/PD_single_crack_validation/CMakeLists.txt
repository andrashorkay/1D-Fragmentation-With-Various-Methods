cmake_minimum_required(VERSION 3.16)
project(fragmentation_pd_contact LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# This directory is intended to live at <project>/src/PD_contact_cpp.
# Reuse the user's actual MaterialField class, not a reimplemented parser.
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../common/material_field.cc")
    message(FATAL_ERROR "Place PD_contact_cpp next to your existing src/common folder")
endif()
add_library(pd_contact_core STATIC
    parameters.cc build_model.cc run_model.cc main_common.cc
    ../common/material_field.cc
)
target_include_directories(pd_contact_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../common)
target_include_directories(pd_contact_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
if(MSVC)
    target_compile_options(pd_contact_core PRIVATE /W4)
else()
    target_compile_options(pd_contact_core PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_executable(fragmentation_pd_contact_matlab main_reference.cc)
target_link_libraries(fragmentation_pd_contact_matlab PRIVATE pd_contact_core)
add_executable(fragmentation_pd_contact_field main_field.cc)
target_link_libraries(fragmentation_pd_contact_field PRIVATE pd_contact_core)
