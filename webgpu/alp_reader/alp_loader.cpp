#include "alp_loader.h"

#include "alp/dag.h"

namespace alp_load {

Mesh load_level(const std::filesystem::path& dag_dir, uint8_t level)
{
    const alp::dag::Dataset dataset(dag_dir);

    Mesh mesh;
    uint32_t cluster_id = 0;

    for (const alp::dag::BatchId& id : dataset.list_batches()) {
        if (id.level != level) {
            continue;
        }

        const alp::dag::ClusterBatch cb = dataset.read(id);
        const alp::dag::Clustering&  cl = cb.clustering;

        // positions are shared within a batch only
        const uint32_t base = uint32_t(mesh.positions_cm.size() / 3);
        for (const glm::dvec3& p : cl.positions) {
            const glm::ivec3 cm(glm::round(p * 100.0));
            mesh.positions_cm.insert(mesh.positions_cm.end(), { cm.x, cm.y, cm.z });
        }

        for (const alp::dag::Cluster& c : cl.clusters) {
            for (const glm::uvec3& t : c.local_triangles) {
                for (uint32_t k = 0; k < 3; ++k) {
                    mesh.indices.push_back(base + c.vertex_indices[t[k]]);
                }
                mesh.cluster_ids.push_back(cluster_id);
            }
            cluster_id++;
        }
    }

    return mesh;
}

} // namespace alp_load
