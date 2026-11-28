#include "alp_loader.h"

#include <algorithm>
#include <map>

#include "alp/bvh.h"
#include "alp/dag.h"

namespace alp_load {

namespace {

double nearest_distance(const alp::Aabb3d& box, const glm::dvec3& p)
{
    return glm::distance(p, glm::clamp(p, box.min, box.max));
}

bool is_inside(const Frustum& f, const alp::Aabb3d& box)
{
    for (const glm::dvec3& n : f.normals) {
        const glm::dvec3 corner = glm::mix(box.min, box.max, glm::dvec3(glm::greaterThan(n, glm::dvec3(0.0))));
        if (glm::dot(n, corner - f.eye) < 0.0) {
            return false;
        }
    }
    return true;
}

struct Batch {
    alp::dag::NodeMetadata metadata;
    uint32_t first_cluster;
};

} // namespace

struct Dataset {
    std::map<alp::dag::BatchId, Batch> batches;
    std::vector<uint32_t> first_triangle;
    std::vector<alp::bvh::Batch> bvh;
    alp::bvh::Reference root;
};

std::shared_ptr<const Dataset> load(const std::filesystem::path& dag_dir, AlpeniteMesh& mesh)
{
    auto m = std::make_shared<Dataset>();
    const alp::dag::Dataset dag(dag_dir);
    for (const alp::dag::BatchId& id : dag.list_batches()) {
        alp::dag::ClusterBatch b = dag.read(id);
        m->batches[id] = { std::move(b.metadata), uint32_t(m->first_triangle.size()) };

        // positions are shared within a batch
        const uint32_t base = uint32_t(mesh.positions_cm.size() / 3);
        for (const glm::dvec3& p : b.clustering.positions) {
            const glm::ivec3 cm(glm::round(p * 100.0));
            mesh.positions_cm.insert(mesh.positions_cm.end(), { cm.x, cm.y, cm.z });
        }

        for (const alp::dag::Cluster& c : b.clustering.clusters) {
            const uint32_t cluster = uint32_t(m->first_triangle.size());
            m->first_triangle.push_back(uint32_t(mesh.cluster_ids.size()));
            for (const glm::uvec3& t : c.local_triangles) {
                for (uint32_t k = 0; k < 3; ++k) {
                    mesh.indices.push_back(base + c.vertex_indices[t[k]]);
                }
                mesh.cluster_ids.push_back(cluster);
            }
        }
    }
    m->first_triangle.push_back(uint32_t(mesh.cluster_ids.size()));

    const alp::bvh::Storage storage(dag_dir.parent_path() / "bvh");
    for (uint32_t i = 0; i < storage.batch_count(); ++i) {
        m->bvh.push_back(storage.read(i));
    }
    const auto root = storage.find_root();
    if (!root) {
        throw alp::ReadError("the bvh has no single root");
    }
    m->root = *root;
    return m;
}

std::vector<DrawRange> select_cut(const Dataset& dataset, const Frustum& frustum, double projection_scale, double max_pixel_error)
{
    // Note(MatthiasH): recreating a dynamic vector each frame is just stupid but simple enough for now. This will be moved to the
    //                  GPU anyhow later on

    const auto projected_error = [&](double error, const alp::Aabb3d& lod_bounds)
    {
        if (error == 0.0) {
            return 0.0; // <- leaf clusters
        }
        return error / nearest_distance(lod_bounds, frustum.eye) * projection_scale; // TODO: optimize
    };

    std::vector<uint32_t> clusters;
    const auto offer = [&](const alp::dag::ClusterId& id, double parent_error, const alp::Aabb3d& parent_bounds)
    {
        const Batch& batch = dataset.batches.at(id.batch);
        const alp::dag::LodMetrics lod_metric = alp::dag::get_lod_metrics_for_cluster(batch.metadata, id.cluster_index);

        if (projected_error(lod_metric.error, lod_metric.bounds) <= max_pixel_error &&
            projected_error(parent_error, parent_bounds) > max_pixel_error &&
            is_inside(frustum, batch.metadata.clusters.at(id.cluster_index).bounds))
        {
            clusters.push_back(batch.first_cluster + id.cluster_index);
        }
    };

    // BVH walk
    std::vector<alp::bvh::Reference> stack = { dataset.root };
    while (!stack.empty()) {
        const alp::bvh::Reference ref = stack.back();
        stack.pop_back();
        const alp::bvh::Batch& b = dataset.bvh.at(ref.batch);
        const alp::bvh::Node& node = b.nodes.at(ref.node);

        // skip subtrees iff the parent node is already good enough
        const alp::bvh::NodeHeader& h = node.header;
        if (projected_error(h.max_parent_error, h.lod_bounds) <= max_pixel_error ||!is_inside(frustum, h.tight_bounds)) {
            continue;
        }

        if (!node.is_leaf()) {
            for (const alp::bvh::Reference& child : b.children_of(node)) {
                stack.push_back(child);
            }
            continue;
        }

        const alp::bvh::SourceId& source = b.source_of(node);
        if (const auto* id = std::get_if<alp::dag::GroupId>(&source)) { // <- group
            const alp::dag::GroupMetadata& group = dataset.batches.at(id->batch).metadata.groups.at(id->group_index);
            for (const alp::dag::ClusterId& child : group.children) {
                offer(child, group.error, group.bounds);
            }
        } else { // <- cluster
            offer(std::get<alp::dag::ClusterId>(source), h.max_parent_error, h.lod_bounds); // a root cluster, nothing replaces it
        }
    }

    // merge draw ranges
    std::sort(clusters.begin(), clusters.end());
    std::vector<DrawRange> ranges;
    for (const uint32_t c : clusters) {
        const uint32_t first = dataset.first_triangle[c];
        const uint32_t count = dataset.first_triangle[c + 1] - first;
        if (!ranges.empty() && ranges.back().first_triangle + ranges.back().triangle_count == first) {
            ranges.back().triangle_count += count;
        } else {
            ranges.push_back({ first, count });
        }
    }
    return ranges;
}

} // namespace alp_load
