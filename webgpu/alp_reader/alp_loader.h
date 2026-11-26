#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

namespace alp_load {


struct Mesh {
    std::vector<int32_t> positions_cm;
    std::vector<uint32_t> indices;
    std::vector<uint32_t> cluster_ids;
};

Mesh load_level(const std::filesystem::path& dag_dir, uint8_t level);

} // namespace alp_load
