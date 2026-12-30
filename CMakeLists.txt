cmake_minimum_required(VERSION 3.16)
project(NNCarSim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Export compile_commands.json for tooling
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Optimization flags for faster training
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# -----------------------------------------------------------------------------
# Core Libraries (No graphics dependencies)
# -----------------------------------------------------------------------------
add_library(nn_core STATIC
    src/nn/NeuralNetwork.cpp
    src/nn/GeneticTrainer.cpp
)
target_include_directories(nn_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_library(sim_core STATIC
    src/sim/RoadNetwork.cpp
    src/sim/Car.cpp
    src/sim/TrafficSim.cpp
    src/sim/Human.cpp
    src/sim/HumanWorldSim.cpp
)
target_include_directories(sim_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(sim_core PUBLIC nn_core)

# -----------------------------------------------------------------------------
# Headless Training Runner (No raylib dependency -> fast!)
# -----------------------------------------------------------------------------
add_executable(train_runner
    src/apps/train_main.cpp
)
target_link_libraries(train_runner PRIVATE sim_core nn_core)

# -----------------------------------------------------------------------------
# Fetch raylib for 3D World Runner
# -----------------------------------------------------------------------------
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
include(FetchContent)
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_GAMES OFF CACHE BOOL "" FORCE)
set(CUSTOMIZE_BUILD ON CACHE BOOL "" FORCE)
set(USE_AUDIO OFF CACHE BOOL "" FORCE)
set(SUPPORT_MODULE_RAUDIO OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    raylib
    GIT_REPOSITORY https://github.com/raysan5/raylib.git
    GIT_TAG 5.0
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(raylib)

# -----------------------------------------------------------------------------
# 3D World Runner
# -----------------------------------------------------------------------------
add_executable(world_runner
    src/apps/world_main.cpp
    src/render/WorldRenderer.cpp
)
target_include_directories(world_runner PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(world_runner PRIVATE sim_core nn_core raylib)

if(WIN32)
    target_link_libraries(world_runner PRIVATE winmm gdi32 opengl32)
endif()

