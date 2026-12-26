cmake_minimum_required(VERSION 3.16)

if(TARGET gpu_prof)
    return()
endif()

add_library(gpu_prof INTERFACE)
add_library(gpu_prof::gpu_prof ALIAS gpu_prof)

target_include_directories(gpu_prof INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_features(gpu_prof INTERFACE cxx_std_17)

option(GPU_PROF_ENABLE_NVTX "Enable NVTX3 markers when nvtx3/nvToolsExt.h is available" ON)

if(GPU_PROF_ENABLE_NVTX)
    find_path(GPU_PROF_NVTX3_INCLUDE_DIR
        NAMES nvtx3/nvToolsExt.h
        HINTS
            "$ENV{CUDA_HOME}/include"
            "$ENV{CUDA_PATH}/include"
            /usr/local/cuda/include
            /usr/local/cuda-12.4/include
            /usr/local/cuda-12/include
            /usr/include
    )
    if(GPU_PROF_NVTX3_INCLUDE_DIR)
        target_include_directories(gpu_prof SYSTEM INTERFACE "${GPU_PROF_NVTX3_INCLUDE_DIR}")
        target_compile_definitions(gpu_prof INTERFACE GPU_PROF_HAS_NVTX=1)
        if(UNIX)
            target_link_libraries(gpu_prof INTERFACE ${CMAKE_DL_LIBS})
        endif()
    else()
        target_compile_definitions(gpu_prof INTERFACE GPU_PROF_HAS_NVTX=0)
    endif()
else()
    target_compile_definitions(gpu_prof INTERFACE GPU_PROF_HAS_NVTX=0)
endif()

if(TARGET Vulkan::Vulkan)
    target_link_libraries(gpu_prof INTERFACE Vulkan::Vulkan)
    target_compile_definitions(gpu_prof INTERFACE GPU_PROF_HAS_VULKAN=1)
else()
    find_path(GPU_PROF_VULKAN_INCLUDE_DIR
        NAMES vulkan/vulkan.h
        HINTS
            "$ENV{VULKAN_SDK}/include"
            /usr/include
            /usr/local/include
    )
    if(GPU_PROF_VULKAN_INCLUDE_DIR)
        target_include_directories(gpu_prof SYSTEM INTERFACE "${GPU_PROF_VULKAN_INCLUDE_DIR}")
        target_compile_definitions(gpu_prof INTERFACE GPU_PROF_HAS_VULKAN=1)
    else()
        target_compile_definitions(gpu_prof INTERFACE GPU_PROF_HAS_VULKAN=0)
    endif()
endif()
