#pragma once

#include <compare>
#include <concepts>
#include <type_traits>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <glm/glm.hpp>
#include <meshoptimizer.h>
#include <zpp_bits.h>

#include "alp/serialization.h"

namespace alp::octree {

// A node of the octree a dag is stored in: its level and its Morton index on that level.
struct Id {
    static constexpr uint32_t MAX_LEVEL = 21;

    uint8_t level = 0;
    uint64_t index = 0;

    auto operator<=>(const Id &) const = default;

    // The node's x, y and z coordinates on its level.
    glm::u32vec3 coords() const {
        glm::u32vec3 result(0);
        for (uint32_t bit = 0; bit < MAX_LEVEL; bit++) {
            for (uint32_t dimension = 0; dimension < 3; dimension++) {
                result[dimension] |= static_cast<uint32_t>((this->index >> (3 * bit + dimension)) & 1u) << bit;
            }
        }
        return result;
    }

    // The node with `coords` on `level`.
    static Id from_coords(const uint8_t level, const glm::u32vec3 coords) {
        uint64_t index = 0;
        for (uint32_t bit = 0; bit < MAX_LEVEL; bit++) {
            for (uint32_t dimension = 0; dimension < 3; dimension++) {
                index |= static_cast<uint64_t>((coords[dimension] >> bit) & 1u) << (3 * bit + dimension);
            }
        }
        return Id{.level = level, .index = index};
    }

    // Where the node is stored, relative to the dataset directory.
    std::filesystem::path relative_path() const {
        const glm::u32vec3 c = this->coords();
        return std::filesystem::path(std::to_string(this->level)) / std::to_string(c.x) / std::to_string(c.y) /
               (std::to_string(c.z) + ".bin");
    }
};

} // namespace alp::octree

namespace alp::dag {

// The id of a dag batch, which is the octree node it is stored in.
using BatchId = octree::Id;

// A reference to a cluster within a dag cluster batch.
struct ClusterId {
    BatchId batch;
    uint32_t cluster_index = 0;

    auto operator<=>(const ClusterId &) const = default;
};

// A reference to a group within a dag cluster batch.
struct GroupId {
    BatchId batch;
    uint32_t group_index = 0;

    auto operator<=>(const GroupId &) const = default;
};

struct GroupMetadata {
    std::vector<ClusterId> children; // its child clusters, the higher-detail clusters it replaces
    double error = 0.0; // absolute error compared to the original mesh
    Aabb3d bounds; // union of its child clusters' lod bounds

    bool operator==(const GroupMetadata &) const = default;
};

struct ClusterMetadata {
    std::optional<uint32_t> group_index; // the group this is a parent cluster of, none for a leaf cluster
    Aabb3d bounds; // the cluster's own bounds

    bool operator==(const ClusterMetadata &) const = default;
};

// The lod relations of the clusters in a batch.
struct NodeMetadata {
    std::vector<ClusterMetadata> clusters; // by cluster index
    std::vector<GroupMetadata> groups;

    bool operator==(const NodeMetadata &) const = default;
};

struct LodMetrics {
    Aabb3d bounds;
    double error = 0.0;

    bool operator==(const LodMetrics &) const = default;
};

// The lod metrics of the cluster at `cluster_index`: the error and bounds of the group it is a parent cluster of, or its own bounds with error 0 for a leaf cluster.
inline LodMetrics get_lod_metrics_for_cluster(const NodeMetadata &metadata, const uint32_t cluster_index) {
    const ClusterMetadata &cluster = metadata.clusters.at(cluster_index);
    if (!cluster.group_index.has_value()) {
        return LodMetrics{.bounds = cluster.bounds, .error = 0.0};
    }

    const GroupMetadata &group = metadata.groups.at(cluster.group_index.value());
    return LodMetrics{.bounds = group.bounds, .error = group.error};
}

// An encoded image, as stored. Decode it with any image library (stb_image, OpenCV, ...).
struct Texture {
    std::string extension; // the format, e.g. ".jpeg"
    std::vector<uint8_t> encoded;

    bool operator==(const Texture &) const = default;
};

struct Cluster {
    uint32_t id = 0;
    std::vector<uint32_t> vertex_indices; // indices into Clustering::positions
    std::vector<glm::uvec3> local_triangles; // indices into this->vertex_indices
    std::vector<glm::dvec2> uvs; // per local vertex, empty if untextured
    std::optional<uint32_t> texture_id; // index into Clustering::textures
    double absolute_error = 0.0; // absolute error of this cluster compared to the original mesh

    bool operator==(const Cluster &) const = default;

    // The cluster's triangle as indices into Clustering::positions.
    glm::uvec3 global_triangle(const glm::uvec3 &local_triangle) const {
        return {
            this->vertex_indices[local_triangle.x],
            this->vertex_indices[local_triangle.y],
            this->vertex_indices[local_triangle.z]};
    }
};

// The clusters of a batch, which share one vertex position buffer and one set of textures.
struct Clustering {
    std::vector<glm::dvec3> positions; // earth-centred, earth-fixed (EPSG:4978), in metres
    std::vector<Cluster> clusters;
    std::vector<Texture> textures;

    bool operator==(const Clustering &) const = default;
};

// A batch of the dag: the clusters of one octree node and their lod relations.
struct ClusterBatch {
    NodeMetadata metadata;
    Clustering clustering;

    bool operator==(const ClusterBatch &) const = default;
};

// Reads the whole batch stored at `path`.
inline ClusterBatch read_batch(const std::filesystem::path &path) {
    return detail::read_from_path<ClusterBatch>(path);
}

// Reads only the metadata of the batch stored at `path`, without decoding its geometry.
inline NodeMetadata read_metadata(const std::filesystem::path &path) {
    return detail::read_from_path<NodeMetadata>(path);
}

// A dag stored in a directory, one file per octree node.
class Dataset {
public:
    explicit Dataset(std::filesystem::path directory) : _directory(std::move(directory)) {}

    const std::filesystem::path &directory() const {
        return this->_directory;
    }

    std::filesystem::path path_of(const BatchId &batch) const {
        return this->_directory / batch.relative_path();
    }

    bool contains(const BatchId &batch) const {
        return std::filesystem::is_regular_file(this->path_of(batch));
    }

    ClusterBatch read(const BatchId &batch) const {
        return read_batch(this->path_of(batch));
    }

    NodeMetadata read_metadata(const BatchId &batch) const {
        return dag::read_metadata(this->path_of(batch));
    }

    // Every batch stored in the dataset, in no particular order.
    std::vector<BatchId> list_batches() const {
        std::vector<BatchId> batches;
        for (const auto &entry : std::filesystem::recursive_directory_iterator(this->_directory)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".bin") {
                continue;
            }
            const std::filesystem::path relative = std::filesystem::relative(entry.path(), this->_directory);
            std::vector<std::string> parts;
            for (const auto &part : relative) {
                parts.push_back(part.string());
            }
            if (parts.size() != 4) {
                continue;
            }
            const uint8_t level = static_cast<uint8_t>(std::stoul(parts[0]));
            const glm::u32vec3 coords(std::stoul(parts[1]), std::stoul(parts[2]), std::stoul(std::filesystem::path(parts[3]).stem().string()));
            batches.push_back(octree::Id::from_coords(level, coords));
        }
        return batches;
    }

private:
    std::filesystem::path _directory;
};

namespace detail {

// Whether `R` is what a reading or writing archive returns, rather than the result of zpp_bits inspecting a type.
template <typename R>
concept ArchiveResult = std::same_as<std::remove_cvref_t<R>, zpp::bits::errc> || std::same_as<std::remove_cvref_t<R>, std::errc>;

template <typename T>
std::vector<T> decode_vertex_buffer(const size_t count, const std::span<const uint8_t> encoded) {
    std::vector<T> data(count);
    if (meshopt_decodeVertexBuffer(data.data(), count, sizeof(T), encoded.data(), encoded.size()) != 0) {
        throw ReadError("cannot decode a meshopt vertex buffer");
    }
    return data;
}

inline std::vector<glm::uvec3> decode_triangles(const size_t triangle_count, const std::span<const uint8_t> encoded) {
    std::vector<glm::uvec3> triangles(triangle_count);
    if (meshopt_decodeIndexBuffer(&triangles.data()->x, triangle_count * 3, sizeof(uint32_t), encoded.data(), encoded.size()) != 0) {
        throw ReadError("cannot decode a meshopt index buffer");
    }
    return triangles;
}

} // namespace detail

// The serialized layout, in the order the dag builder writes it.

template <typename Archive>
auto serialize(Archive &archive, ClusterId &id) {
    return archive(id.batch, id.cluster_index);
}

template <typename Archive>
auto serialize(Archive &archive, GroupId &id) {
    return archive(id.batch, id.group_index);
}

template <typename Archive>
auto serialize(Archive &archive, GroupMetadata &group) {
    return archive(group.children, group.error, group.bounds);
}

template <typename Archive>
auto serialize(Archive &archive, ClusterMetadata &cluster) {
    return archive(cluster.group_index, cluster.bounds);
}

template <typename Archive>
auto serialize(Archive &archive, NodeMetadata &metadata) {
    return archive(metadata.clusters, metadata.groups);
}

template <typename Archive>
auto serialize(Archive &archive, Texture &texture) {
    return archive(texture.extension, texture.encoded);
}

template <typename Archive>
auto serialize(Archive &archive, Cluster &cluster) {
    uint64_t triangle_count = 0;
    uint64_t vertex_count = 0;
    uint64_t uv_count = 0;
    std::vector<uint8_t> encoded_triangles;
    std::vector<uint8_t> encoded_vertex_indices;
    std::vector<uint8_t> encoded_uvs;

    auto result = archive(
        triangle_count,
        vertex_count,
        uv_count,
        encoded_triangles,
        encoded_vertex_indices,
        encoded_uvs,
        cluster.id,
        cluster.texture_id,
        cluster.absolute_error);
    if constexpr (detail::ArchiveResult<decltype(result)>) {
        if (zpp::bits::failure(result)) {
            return result;
        }
    } else {
        return result;
    }

    cluster.local_triangles = detail::decode_triangles(triangle_count, encoded_triangles);
    cluster.vertex_indices = detail::decode_vertex_buffer<uint32_t>(vertex_count, encoded_vertex_indices);
    cluster.uvs = detail::decode_vertex_buffer<glm::dvec2>(uv_count, encoded_uvs);
    return result;
}

template <typename Archive>
auto serialize(Archive &archive, Clustering &clustering) {
    uint64_t vertex_count = 0;
    std::vector<uint8_t> encoded_positions;
    uint64_t texture_count = 0;

    auto result = archive(vertex_count, encoded_positions, clustering.clusters, texture_count);
    if constexpr (detail::ArchiveResult<decltype(result)>) {
        if (zpp::bits::failure(result)) {
            return result;
        }

        clustering.textures.resize(texture_count);
        for (Texture &texture : clustering.textures) {
            result = archive(texture);
            if (zpp::bits::failure(result)) {
                return result;
            }
        }

        clustering.positions = detail::decode_vertex_buffer<glm::dvec3>(vertex_count, encoded_positions);
    }
    return result;
}

template <typename Archive>
auto serialize(Archive &archive, ClusterBatch &batch) {
    return archive(batch.metadata, batch.clustering);
}

} // namespace alp::dag

namespace alp::octree {

template <typename Archive>
auto serialize(Archive &archive, Id &id) {
    return archive(id.level, id.index);
}

} // namespace alp::octree
