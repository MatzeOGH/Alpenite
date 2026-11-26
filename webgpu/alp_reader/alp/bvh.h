#pragma once

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <zpp_bits.h>

#include "alp/dag.h"
#include "alp/serialization.h"

namespace alp::bvh {

using BatchIndex = uint32_t;
using NodeIndex = uint32_t;

// The parent error of a leaf whose clusters nothing replaces.
constexpr double ROOT_PARENT_ERROR = std::numeric_limits<double>::infinity();

// A node, by the batch it is stored in and its index there.
struct Reference {
    BatchIndex batch = 0;
    NodeIndex node = 0;

    auto operator<=>(const Reference &) const = default;
};

struct NodeHeader {
    double min_child_error = 0.0; // the smallest error of the groups that produced the clusters below
    double max_parent_error = 0.0; // the largest error of the groups listing the clusters below, ROOT_PARENT_ERROR if no group lists some of them
    Aabb3d lod_bounds; // the box the errors are projected from
    Aabb3d tight_bounds; // a tight box around the subtree's geometry, for culling

    bool operator==(const NodeHeader &) const = default;
};

// The dag group a leaf stands for, or the cluster if no group lists it.
using SourceId = std::variant<dag::GroupId, dag::ClusterId>;

struct Node {
    NodeHeader header;
    NodeIndex start = 0; // the first entry of Batch::children, or the leaf's entry in Batch::sources
    NodeIndex count = 0; // how many children it has, 0 for a leaf

    bool operator==(const Node &) const = default;

    bool is_leaf() const {
        return this->count == 0;
    }
};

// One file of the bvh, holding some of its nodes.
struct Batch {
    BatchIndex index = 0;
    std::vector<Node> nodes;
    std::vector<Reference> children;
    std::vector<SourceId> sources;

    bool operator==(const Batch &) const = default;

    // The children of the inner node `node`, which may live in other batches.
    std::span<const Reference> children_of(const Node &node) const {
        return std::span<const Reference>(this->children).subspan(node.start, node.count);
    }

    // The dag group or cluster the leaf `node` stands for.
    const SourceId &source_of(const Node &node) const {
        return this->sources.at(node.start);
    }
};

// A bvh stored in a directory as numbered batch files and an index.
class Storage {
public:
    explicit Storage(std::filesystem::path directory) : _directory(std::move(directory)) {
        this->_batch_count = detail::read_from_path<uint32_t>(this->_directory / "index.bin");
    }

    const std::filesystem::path &directory() const {
        return this->_directory;
    }

    uint32_t batch_count() const {
        return this->_batch_count;
    }

    std::filesystem::path path_of(const BatchIndex index) const {
        char name[32];
        std::snprintf(name, sizeof(name), "batch-%08u.bin", index);
        return this->_directory / name;
    }

    Batch read(const BatchIndex index) const {
        Batch batch = detail::read_from_path<Batch>(this->path_of(index));
        if (batch.index != index) {
            throw ReadError("batch file " + this->path_of(index).string() + " holds batch " + std::to_string(batch.index));
        }
        return batch;
    }

    // Finds the root, the one node of the last batch that no node of that batch references.
    // Returns nothing if there is no single such node.
    std::optional<Reference> find_root() const {
        if (this->_batch_count == 0) {
            return std::nullopt;
        }
        const Batch batch = this->read(this->_batch_count - 1);
        std::vector<bool> referenced(batch.nodes.size(), false);
        for (const Reference &child : batch.children) {
            if (child.batch == batch.index) {
                referenced.at(child.node) = true;
            }
        }

        std::optional<Reference> root;
        for (NodeIndex node = 0; node < referenced.size(); node++) {
            if (referenced[node]) {
                continue;
            }
            if (root.has_value()) {
                return std::nullopt;
            }
            root = Reference{.batch = batch.index, .node = node};
        }
        return root;
    }

private:
    std::filesystem::path _directory;
    uint32_t _batch_count = 0;
};

// The serialized layout, in the order the bvh builder writes it.

template <typename Archive>
auto serialize(Archive &archive, Reference &reference) {
    return archive(reference.batch, reference.node);
}

template <typename Archive>
auto serialize(Archive &archive, NodeHeader &header) {
    return archive(header.min_child_error, header.max_parent_error, header.lod_bounds, header.tight_bounds);
}

template <typename Archive>
auto serialize(Archive &archive, Node &node) {
    return archive(node.header, node.start, node.count);
}

template <typename Archive>
auto serialize(Archive &archive, Batch &batch) {
    return archive(batch.index, batch.nodes, batch.children, batch.sources);
}

} // namespace alp::bvh
