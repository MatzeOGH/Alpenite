# NOTE(MatthiasH): Vendored version of the loader.

alp_add_git_repository(meshoptimizer URL https://github.com/zeux/meshoptimizer.git COMMITISH v1.3)
alp_add_git_repository(zppbits_alp URL https://github.com/eyalz800/zpp_bits.git COMMITISH v4.7.3 DO_NOT_ADD_SUBPROJECT)

add_library(alp_reader STATIC
    alp_loader.cpp
    alp_loader.h
    alp/serialization.h
    alp/dag.h
    alp/bvh.h
)
target_include_directories(alp_reader PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(alp_reader SYSTEM PRIVATE ${zppbits_alp_SOURCE_DIR})
target_link_libraries(alp_reader PUBLIC glm::glm PRIVATE meshoptimizer)
target_compile_features(alp_reader PUBLIC cxx_std_20)

if (EMSCRIPTEN)
    target_compile_options(alp_reader PRIVATE -pthread)
    target_compile_options(meshoptimizer PRIVATE -pthread)
endif()
