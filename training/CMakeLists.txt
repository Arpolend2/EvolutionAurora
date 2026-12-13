cmake_minimum_required(VERSION 3.16)
project(EvolutionSimulator LANGUAGES CXX)

find_package(Qt5 REQUIRED COMPONENTS Core)

add_executable(evolution-simulator
    simulator.cpp
    ../EvolutionGame.cpp
    ../EvolutionGame.h
    ../EvolutionBot.cpp
)
target_compile_features(evolution-simulator PRIVATE cxx_std_17)
target_link_libraries(evolution-simulator PRIVATE Qt5::Core)
set_target_properties(evolution-simulator PROPERTIES AUTOMOC ON)

if(MSVC)
    target_compile_options(evolution-simulator PRIVATE /utf-8)
endif()

add_executable(evolution-gpu-round-oracle EXCLUDE_FROM_ALL
    gpu_round_oracle.cpp
    ../EvolutionGame.cpp
    ../EvolutionGame.h
    ../EvolutionBot.cpp
)
target_compile_features(evolution-gpu-round-oracle PRIVATE cxx_std_17)
target_link_libraries(evolution-gpu-round-oracle PRIVATE Qt5::Core)
set_target_properties(evolution-gpu-round-oracle PROPERTIES AUTOMOC ON)
if(MSVC)
    target_compile_options(evolution-gpu-round-oracle PRIVATE /utf-8)
endif()
if(WIN32)
    add_custom_command(TARGET evolution-gpu-round-oracle POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:Qt5::Core>" "$<TARGET_FILE_DIR:evolution-gpu-round-oracle>"
        VERBATIM
    )
endif()

add_executable(evolution-gpu-defense-oracle EXCLUDE_FROM_ALL
    gpu_defense_oracle.cpp
    ../EvolutionGame.cpp
    ../EvolutionGame.h
    ../EvolutionBot.cpp
)
target_compile_features(evolution-gpu-defense-oracle PRIVATE cxx_std_17)
target_link_libraries(evolution-gpu-defense-oracle PRIVATE Qt5::Core)
set_target_properties(evolution-gpu-defense-oracle PROPERTIES AUTOMOC ON)
if(MSVC)
    target_compile_options(evolution-gpu-defense-oracle PRIVATE /utf-8)
endif()
if(WIN32)
    add_custom_command(TARGET evolution-gpu-defense-oracle POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:Qt5::Core>" "$<TARGET_FILE_DIR:evolution-gpu-defense-oracle>"
        VERBATIM
    )
endif()

if(WIN32)
    add_custom_command(TARGET evolution-simulator POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:Qt5::Core>" "$<TARGET_FILE_DIR:evolution-simulator>"
        VERBATIM
    )
endif()
