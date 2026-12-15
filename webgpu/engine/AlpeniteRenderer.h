/*****************************************************************************
 * Alpenite
 * Copyright (C) 2026 Matthias Huerbe
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 *****************************************************************************/
#pragma once


#include "Context.h"
#include "UniformBufferObjects.h"
#include "nucleus/event_parameter.h"
#include <QObject>
#include <filesystem>
#include <memory>
#include <alp_loader.h>
#include <webgpu/base/Buffer.h>
#include <webgpu/base/raii/BindGroup.h>
#include <webgpu/base/raii/BindGroupLayout.h>
#include <webgpu/base/raii/PipelineLayout.h>
#include <webgpu/base/raii/RawBuffer.h>
#include <webgpu/base/raii/base_types.h>
#include <webgpu/webgpu.h>

namespace webgpu::rg {
struct RenderGraph;
struct ResourceHandle;
struct TextureHandle;
}

namespace webgpu_engine {

// Orbit camera in ECEF
struct AlpeniteCamera
{
    double     yaw, pitch; // local ENU frame at the pivot, yaw is computed
    double     distance;   // distance from the pivot to the camera
    glm::dvec3 centre;     // pivot target in ECEF meters
    double     speed;
};

void ecef_to_geodetic(glm::dvec3 point, double& lat, double& lon, double& height);
void camera_eye(AlpeniteCamera camera, glm::dvec3& out_eye, glm::dvec3& out_fwd, glm::dvec3& out_right, glm::dvec3& out_up);

// keys held for camera controll
struct CameraKeys
{
    bool forward = false, back = false, left = false, right = false, down = false, up = false, fast = false;
};

struct AlpeniteUniform
{
    glm::vec4  eye;
    glm::vec4  right;
    glm::vec4  up;
    glm::vec4  fwd;
    glm::vec4  proj;     // f / aspect, f, near, f * height / 2 (error / distance to px)
    glm::ivec4 cam_cm;   // camera pos in cm
    glm::vec4  cam_frac; // fraction in meters from `cam_frac`

    glm::vec4  globe_eye; // ray traced globe
    glm::vec4  misc; // x: wireframe on/off, y: heatmap scale, z: colour mode, w: pixel error
    glm::vec4  debug; // x: error tile size (px), y: error tile value (0 projected px, 1 absolute m)
};


class AlpeniteRenderer : public QObject {
    Q_OBJECT
public:
    AlpeniteRenderer();
    ~AlpeniteRenderer() override;

    void set_context(Context* context);

    void initialise_gpu();
    void paint(webgpu::rg::RenderGraph* rg, webgpu::rg::TextureHandle target, glm::uvec2 size);
    void advance(double dt);

    void set_dag_dir(const std::filesystem::path& dir) { m_dag_dir = dir; m_reload_pending = true; }
    bool dataset_loaded() const { return m_dataset != nullptr; }
    float pixel_error() const { return m_pixel_error; }
    void set_pixel_error(float px) { m_pixel_error = px; }
    bool cut_frozen() const { return m_cut_frozen; }
    void set_cut_frozen(bool on) { m_cut_frozen = on; }
    bool wireframe_enabled() const { return m_wireframe_enabled; }
    void set_wireframe_enabled(bool on) { m_wireframe_enabled = on; }
    int color_mode() const { return m_color_mode; }
    void set_color_mode(int mode) { m_color_mode = mode; } // 0 cluster, 1 lod level, 2 group, 3 error, 4 batch, 5 triangle
    bool bvh_boxes_enabled() const { return m_bvh_boxes_enabled; }
    void set_bvh_boxes_enabled(bool on) { m_bvh_boxes_enabled = on; }
    size_t bvh_box_count() const { return m_bvh_boxes.size(); }
    bool bvh_heat_enabled() const { return m_bvh_heat_enabled; }
    void set_bvh_heat_enabled(bool on) { m_bvh_heat_enabled = on; }
    float bvh_heat_scale() const { return m_bvh_heat_scale; }
    void set_bvh_heat_scale(float percent) { m_bvh_heat_scale = percent; }
    bool error_tiles_enabled() const { return m_error_tiles_enabled; }
    void set_error_tiles_enabled(bool on) { m_error_tiles_enabled = on; }
    int error_tile_size() const { return m_error_tile_size; }
    void set_error_tile_size(int px) { m_error_tile_size = px; }
    bool error_tile_absolute() const { return m_error_tile_absolute; }
    void set_error_tile_absolute(bool on) { m_error_tile_absolute = on; }
    uint64_t cluster_triangle_count() const
    {
        uint64_t n = 0;
        for (const alp_load::DrawRange& r : m_draws) n += r.triangle_count;
        return n;
    }

public slots:
    void mouse_move(nucleus::event_parameter::Mouse m);
    void mouse_press(nucleus::event_parameter::Mouse m);
    void wheel_turn(nucleus::event_parameter::Wheel w);
    void key_press(QKeyCombination key);
    void key_release(QKeyCombination key);

public:
    Context* m_context = nullptr;

    AlpeniteCamera   m_camera;
    CameraKeys       m_keys;
    Qt::MouseButtons m_buttons;
    glm::uvec2       m_viewport{1,1};

    // webgpu camera
    std::unique_ptr<webgpu::Buffer<AlpeniteUniform>> m_camera_config_ubo;
    std::unique_ptr<webgpu::raii::BindGroupLayout> m_camera_bind_group_layout;
    std::unique_ptr<webgpu::raii::BindGroup> m_camera_bind_group;

    std::unique_ptr<webgpu::raii::ShaderModule> m_shader_module;
    std::unique_ptr<webgpu::raii::PipelineLayout> m_pipeline_layout;
    std::unique_ptr<webgpu::raii::RenderPipeline> m_pipeline;

    // cluster mesh
    std::unique_ptr<webgpu::raii::ShaderModule> m_mesh_shader_module;
    std::unique_ptr<webgpu::raii::PipelineLayout> m_mesh_pipeline_layout;
    std::unique_ptr<webgpu::raii::RenderPipeline> m_mesh_pipeline;

    std::unique_ptr<webgpu::raii::RawBuffer<int32_t>> m_mesh_positions;
    std::unique_ptr<webgpu::raii::RawBuffer<uint32_t>> m_mesh_indices;
    std::unique_ptr<webgpu::raii::RawBuffer<uint32_t>> m_mesh_cluster_ids;
    std::unique_ptr<webgpu::raii::RawBuffer<glm::uvec4>> m_mesh_cluster_info;
    std::unique_ptr<webgpu::raii::BindGroupLayout> m_mesh_vertex_bind_group_layout;
    std::unique_ptr<webgpu::raii::BindGroup> m_mesh_vertex_bind_group;

    // debug: bvh nodes the cut walk visited, drawn as line boxes
    std::unique_ptr<webgpu::raii::RenderPipeline> m_box_pipeline;
    std::unique_ptr<webgpu::raii::RawBuffer<glm::vec4>> m_box_buffer;
    std::unique_ptr<webgpu::raii::BindGroupLayout> m_box_bind_group_layout;
    std::unique_ptr<webgpu::raii::BindGroup> m_box_bind_group;
    std::vector<alp_load::DebugBox> m_bvh_boxes;
    bool m_bvh_boxes_enabled = false;
    std::unique_ptr<webgpu::raii::RenderPipeline> m_heat_count_pipeline;
    std::unique_ptr<webgpu::raii::RenderPipeline> m_heat_resolve_pipeline;
    std::unique_ptr<webgpu::raii::BindGroupLayout> m_heat_bind_group_layout;
    bool m_bvh_heat_enabled = false;
    float m_bvh_heat_scale = 15.0f;

    // debug: max projected error per screen tile
    bool m_error_tiles_enabled = false;
    int m_error_tile_size = 32;
    bool m_error_tile_absolute = false;
    std::unique_ptr<webgpu::raii::RenderPipeline> m_error_pixel_pipeline;
    std::unique_ptr<webgpu::raii::ComputePipeline> m_error_tile_pipeline;
    std::unique_ptr<webgpu::raii::BindGroupLayout> m_error_tile_bind_group_layout;
    std::unique_ptr<webgpu::raii::RenderPipeline> m_overlay_pipeline;

    std::shared_ptr<const alp_load::Dataset> m_dataset;
    std::vector<alp_load::DrawRange> m_draws; // only here because of the debug UI panel, and to freez the cut

    std::filesystem::path m_dag_dir;
    bool m_wireframe_enabled = false;
    int m_color_mode = 0;
    bool m_reload_pending = false;
    bool m_cut_frozen = false;
    float m_pixel_error = 1.0f;

    void reload();

    static constexpr WGPUTextureFormat m_depth_format = WGPUTextureFormat_Depth32Float;
    static constexpr WGPUTextureFormat m_heat_format = WGPUTextureFormat_R16Float;
};

} // namespace webgpu_engine
