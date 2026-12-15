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

#include "AlpenitePanel.h"

#include <IconsFontAwesome5.h>
#include <filesystem>
#include <imgui.h>
#include <string>
#include <vector>

#include "App.h"
#include "ImGuiManager.h"
#include "webgpu/engine/AlpeniteRenderer.h"

namespace webgpu_app {

AlpenitePanel::AlpenitePanel(App* app)
    : m_app(app)
{
}

void AlpenitePanel::draw_panel()
{
    if (!m_app->alpenite_mode()) {
        return;
    }

    auto* renderer = m_app->get_alpenite_renderer();
    if (renderer == nullptr) {
        return;
    }

    bool open_folder = false;
    if (ImGui::CollapsingHeader(ICON_FA_CUBES " Clusters", ImGuiTreeNodeFlags_DefaultOpen)) {
        open_folder = ImGui::Button(ICON_FA_FOLDER_OPEN " Open dataset folder");

        float px = renderer->pixel_error();
        if (ImGui::SliderFloat("Pixel error", &px, 0.25f, 32.0f, "%.2f px", ImGuiSliderFlags_Logarithmic)) {
            renderer->set_pixel_error(px);
        }
        bool frozen = renderer->cut_frozen();
        if (ImGui::Checkbox("Freeze cut", &frozen)) {
            renderer->set_cut_frozen(frozen);
        }

        int color_mode = renderer->color_mode();
        if (ImGui::Combo("Colour", &color_mode, "Cluster\0LOD level\0Group\0Error\0Batch\0Triangle\0")) {
            renderer->set_color_mode(color_mode);
        }

        bool wireframe = renderer->wireframe_enabled();
        if (ImGui::Checkbox("Wireframe", &wireframe)) {
            renderer->set_wireframe_enabled(wireframe);
        }

        bool boxes = renderer->bvh_boxes_enabled();
        if (ImGui::Checkbox("BVH boxes", &boxes)) {
            renderer->set_bvh_boxes_enabled(boxes);
        }
        if (boxes) {
            ImGui::SameLine();
            ImGui::TextDisabled("%zu nodes", renderer->bvh_box_count());
        }

        bool heat = renderer->bvh_heat_enabled();
        if (ImGui::Checkbox("BVH heatmap", &heat)) {
            renderer->set_bvh_heat_enabled(heat);
        }
        if (heat) {
            float heat_scale = renderer->bvh_heat_scale();
            if (ImGui::SliderFloat("Heat scale", &heat_scale, 0.1f, 100.0f, "%.1f %%", ImGuiSliderFlags_Logarithmic)) {
                renderer->set_bvh_heat_scale(heat_scale);
            }
        }

        bool error_tiles = renderer->error_tiles_enabled();
        if (ImGui::Checkbox("Error per tile", &error_tiles)) {
            renderer->set_error_tiles_enabled(error_tiles);
        }
        if (error_tiles) {
            int tile = renderer->error_tile_size();
            if (ImGui::SliderInt("Tile size", &tile, 16, 512, "%d px", ImGuiSliderFlags_Logarithmic)) {
                renderer->set_error_tile_size(tile);
            }
            int value = renderer->error_tile_absolute() ? 1 : 0;
            if (ImGui::Combo("Tile value", &value, "Projected (px)\0Absolute (m)\0")) {
                renderer->set_error_tile_absolute(value == 1);
            }
        }

        if (renderer->dataset_loaded()) {
            ImGui::TextDisabled("%llu triangles", (unsigned long long)renderer->cluster_triangle_count());
        } else {
            ImGui::TextDisabled("pick the dataset folder (with dag and bvh)");
        }
    }

    std::vector<std::string> paths;
    if (ImGuiManager::FilePicker("alpenite_dag", "Open dataset folder", nullptr, open_folder, paths, false, ".", ImGuiManager::FilePickerMode::Folder)) {
        std::filesystem::path dir(std::u8string(paths.front().begin(), paths.front().end()));
        std::error_code ec;
        if (std::filesystem::is_directory(dir / "dag", ec)) {
            dir /= "dag";
        }
        renderer->set_dag_dir(dir);
        m_app->schedule_update();
    }
}

} // namespace webgpu_app
