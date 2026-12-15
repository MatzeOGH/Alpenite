#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include <glm/glm.hpp>

namespace alp_load {

struct AlpeniteMesh {
    std::vector<int32_t> positions_cm;
    std::vector<uint32_t> indices;
    std::vector<uint32_t> cluster_ids;
    std::vector<glm::uvec4> cluster_info;
};

struct DrawRange {
    uint32_t first_triangle;
    uint32_t triangle_count;
};

struct Frustum {
    glm::dvec3 eye;
    std::array<glm::dvec3, 5> normals;
};

struct DebugBox {
    glm::dvec3 min, max;
    uint32_t depth;
};

struct Dataset;

std::shared_ptr<const Dataset> load(const std::filesystem::path& dag_dir, AlpeniteMesh& mesh);

std::vector<DrawRange> select_cut(const Dataset& dataset, const Frustum& frustum, double projection_scale, double max_pixel_error, std::vector<DebugBox>* visited = nullptr);

} // namespace alp_load
