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

#include "AlpeniteRenderer.h"

#include "webgpu/base/RenderGraph.h"
#include <QDebug>
#include <QtAssert>
#include <array>
#include <glm/vec3.hpp>
#include <vector>

namespace webgpu_engine {

namespace {
    constexpr const char* kGlobeShader = R"(
struct Cam {
    eye       : vec4<f32>,
    right     : vec4<f32>,
    up        : vec4<f32>,
    fwd       : vec4<f32>,
    proj      : vec4<f32>,   // f / aspect, f, near, unused
    cam_cm    : vec4<i32>,
    cam_frac  : vec4<f32>,
    globe_eye : vec4<f32>,   // xyz: eye / (A, A, B), w: |eye / (A, A, B)|^2 - 1, from f64
}
@group(0) @binding(0) var<uniform> u : Cam;

struct VsOut {
    @builtin(position) clip : vec4<f32>,
    @location(0)       ndc  : vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi : u32) -> VsOut {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var out : VsOut;
    out.clip = vec4<f32>(p[vi], 0.0, 1.0);
    out.ndc  = p[vi];
    return out;
}

const RADII      : vec3<f32> = vec3<f32>(6378137.0, 6378137.0, 6356752.314245);
const SUN        : vec3<f32> = vec3<f32>(0.577, 0.577, 0.577);
const ATMOSPHERE : f32 = 0.012;

struct FsOut {
    @location(0)         color : vec4<f32>,
    @builtin(frag_depth) depth : f32,
}

fn level_fade(cells_per_px : f32) -> f32 {
    return 1.0 - smoothstep(0.03, 0.15, cells_per_px);
}

@fragment
fn fs_main(in : VsOut) -> FsOut {
    let dir = u.fwd.xyz + u.right.xyz * (in.ndc.x / u.proj.x) + u.up.xyz * (in.ndc.y / u.proj.y);

    let o = u.globe_eye.xyz;
    let d = dir / RADII;
    let a = dot(d, d);
    let b = dot(o, d);
    let c = u.globe_eye.w;
    let disc = b * b - a * c;
    let hit = c > 0.0 && b < 0.0 && disc >= 0.0;

    let t = select(1.0, c / (-b + sqrt(max(disc, 0.0))), hit);
    let n = normalize((o + d * t) / RADII);   // geodetic normal at the hit

    let lat_deg  = degrees(asin(clamp(n.z, -1.0, 1.0)));
    let lon_turn = atan2(n.y, n.x) / 6.2831853;   // (-0.5, 0.5]
    let lon_deg  = lon_turn * 360.0;

    let dlon = min(fwidth(lon_turn), fwidth(fract(lon_turn))) * 360.0;
    let dlat = fwidth(lat_deg);

    var grid = 0.0;
    var size = 10.0;
    for (var k = 0; k < 6; k++) {
        let g  = vec2<f32>(lon_deg, lat_deg) / size;
        let fw = max(vec2<f32>(dlon, dlat) / size, vec2<f32>(1e-6));
        let e  = abs(fract(g + 0.5) - 0.5) / fw;

        let lx = (1.0 - min(e.x, 1.0)) * level_fade(fw.x);
        let ly = (1.0 - min(e.y, 1.0)) * level_fade(fw.y);

        let major = mix(0.45, 1.0, level_fade(fw.y * 10.0));
        grid = max(grid, max(lx, ly) * major);
        size = size * 0.1;
    }

    let shade  = 0.35 + 0.65 * max(dot(n, -normalize(dir)), 0.0);
    let ground = mix(vec3<f32>(0.10, 0.12, 0.16), vec3<f32>(0.85, 0.90, 1.00), grid) * shade;

    let r2   = select(c + 1.0, c + 1.0 - b * b / a, b < 0.0);
    let glow = exp(-max(sqrt(max(r2, 0.0)) - 1.0, 0.0) / ATMOSPHERE);
    let sky  = vec3<f32>(0.25, 0.5, 1.0) * glow + vec3<f32>(0.01, 0.01, 0.03);

    var out : FsOut;
    out.color = vec4<f32>(select(sky, ground, hit), 1.0);
    out.depth = select(0.0, min(u.proj.z / t, 1.0), hit);
    return out;
}
)";

    constexpr const char* kPlasma = R"(
fn plasma(t : f32) -> vec3<f32> {
    let c0 = vec3<f32>(0.05873234392399702, 0.02333670892565664, 0.5433401826748754);
    let c1 = vec3<f32>(2.176514634195958, 0.2383834171260182, 0.7539604599784036);
    let c2 = vec3<f32>(-2.689460476458034, -7.455851135738909, 3.110799939717086);
    let c3 = vec3<f32>(6.130348345893603, 42.3461881477227, -28.51885465332158);
    let c4 = vec3<f32>(-11.10743619062271, -82.66631109428045, 60.13984767418263);
    let c5 = vec3<f32>(10.02306557647065, 71.41361770095349, -54.07218655560067);
    let c6 = vec3<f32>(-3.658713842777788, -22.93153465461149, 18.19190778539828);
    return clamp(c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * (c5 + t * c6))))), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn inferno(t : f32) -> vec3<f32> {
    let c0 = vec3<f32>(0.0002189403691192265, 0.001651004631001012, -0.01948089843709184);
    let c1 = vec3<f32>(0.1065134194856116, 0.5639564367884091, 3.932712388889277);
    let c2 = vec3<f32>(11.60249308247187, -3.972853965665698, -15.9423941062914);
    let c3 = vec3<f32>(-41.70399613139459, 17.43639888205313, 44.35414519872813);
    let c4 = vec3<f32>(77.162935699427, -33.40235894210092, -81.80730925738993);
    let c5 = vec3<f32>(-71.31942824499214, 32.62606426397723, 73.20951985803202);
    let c6 = vec3<f32>(25.13112622477341, -12.24266895238567, -23.07032500287172);
    let x = clamp(t, 0.0, 1.0);
    return clamp(c0 + x * (c1 + x * (c2 + x * (c3 + x * (c4 + x * (c5 + x * c6))))), vec3<f32>(0.0), vec3<f32>(1.0));
}
)";

    constexpr const char* kClusterShader = R"(
struct Cam {
    eye       : vec4<f32>,
    right     : vec4<f32>,
    up        : vec4<f32>,
    fwd       : vec4<f32>,
    proj      : vec4<f32>,
    cam_cm    : vec4<i32>,
    cam_frac  : vec4<f32>,
    globe_eye : vec4<f32>,
    misc      : vec4<f32>,   // x: wireframe on/off, y: heatmap scale, z: colour mode, w: pixel error
    debug     : vec4<f32>,   // x: error tile size (px), y: error tile value (0 projected px, 1 absolute m)
}
@group(0) @binding(0) var<uniform> u : Cam;

@group(1) @binding(0) var<storage, read> positions_cm : array<i32>;
@group(1) @binding(1) var<storage, read> indices      : array<u32>;
@group(1) @binding(2) var<storage, read> cluster_ids  : array<u32>;
@group(1) @binding(3) var<storage, read> cluster_info : array<vec4<u32>>;

// colour modes: 0 cluster, 1 lod level, 2 group, 3 error, 4 batch, 5 triangle
fn debug_color(cid : u32, tri : u32) -> vec3<f32> {
    let info = cluster_info[cid];
    switch u32(u.misc.z) {
        case 1u: {
            return plasma(f32(info.x) / 14.0);
        }
        case 2u: {
            return select(cluster_color(info.y), vec3<f32>(1.0), info.y == 0xffffffffu);
        }
        case 3u: {
            let e = bitcast<f32>(info.z);
            return select(plasma(clamp((log2(e) + 10.0) / 17.0, 0.0, 1.0)), vec3<f32>(0.2), e <= 0.0);
        }
        case 4u: {
            return cluster_color(info.w);
        }
        case 5u: {
            return cluster_color(tri);
        }
        default: {
            return cluster_color(cid);
        }
    }
}

fn to_rel(pos_cm : vec3<i32>) -> vec3<f32> {
    return vec3<f32>(pos_cm - u.cam_cm.xyz) * 0.01 - u.cam_frac.xyz;
}

fn to_clip(rel : vec3<f32>) -> vec4<f32> {
    let vx = dot(rel, u.right.xyz);
    let vy = dot(rel, u.up.xyz);
    let vz = dot(rel, u.fwd.xyz);
    return vec4<f32>(vx * u.proj.x, vy * u.proj.y, u.proj.z, vz);
}

// cluster id to color
fn cluster_color(i : u32) -> vec3<f32> {
    var x = i * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    let h = f32(x >> 8u) / 16777216.0;
    let r = abs(h * 6.0 - 3.0) - 1.0;
    let g = 2.0 - abs(h * 6.0 - 2.0);
    let b = 2.0 - abs(h * 6.0 - 4.0);
    let rgb = clamp(vec3<f32>(r, g, b), vec3<f32>(0.0), vec3<f32>(1.0));
    return mix(vec3<f32>(1.0), rgb, 0.8);
}

struct FillOut {
    @builtin(position) @invariant clip : vec4<f32>, // the error pass redraws with depth equal
    @location(0) rel  : vec3<f32>,
    @location(1) @interpolate(flat) cid : u32,
    @location(2) bary : vec3<f32>,
    @location(3) @interpolate(flat) tri : u32,
}

@vertex
fn vs_fill(@builtin(vertex_index) vi : u32) -> FillOut {
    let p = indices[vi] * 3u;
    let rel = to_rel(vec3<i32>(positions_cm[p], positions_cm[p + 1u], positions_cm[p + 2u]));
    var out : FillOut;
    out.clip = to_clip(rel);
    out.rel  = rel;
    out.cid  = cluster_ids[vi / 3u];
    let k = vi % 3u;
    out.bary = vec3<f32>(f32(k == 0u), f32(k == 1u), f32(k == 2u));
    out.tri  = vi / 3u;
    return out;
}

@fragment
fn fs_fill(in : FillOut) -> @location(0) vec4<f32> {

    let n = normalize(cross(dpdx(in.rel), dpdy(in.rel)));
    let sun = normalize(vec3<f32>(0.4, 0.3, 0.85));
    let l = 0.45 + 0.55 * abs(dot(n, sun));
    var col = debug_color(in.cid, in.tri) * l;

    // barycentric wireframe
    if (u.misc.x > 0.5) {
        let d = fwidth(in.bary);
        let a = smoothstep(vec3<f32>(0.0), d * 1.2, in.bary);
        col = mix(vec3<f32>(0.0), col, min(a.x, min(a.y, a.z)) * 0.7 + 0.3);
    }
    return vec4<f32>(col, 1.0);
}

@fragment
fn fs_error(in : FillOut) -> @location(0) vec4<f32> {
    let e = bitcast<f32>(cluster_info[in.cid].z);
    return vec4<f32>(select(e / length(in.rel) * u.proj.w, e, u.debug.y > 0.5), 0.0, 0.0, 0.0);
}
)";

    constexpr const char* kErrorTileShader = R"(
struct Cam {
    eye       : vec4<f32>,
    right     : vec4<f32>,
    up        : vec4<f32>,
    fwd       : vec4<f32>,
    proj      : vec4<f32>,
    cam_cm    : vec4<i32>,
    cam_frac  : vec4<f32>,
    globe_eye : vec4<f32>,
    misc      : vec4<f32>,
    debug     : vec4<f32>,   // x: error tile size (px), y: error tile value (0 projected px, 1 absolute m)
}
@group(0) @binding(0) var<uniform> u : Cam;

@group(1) @binding(0) var error_px : texture_2d<f32>;
@group(1) @binding(1) var overlay : texture_storage_2d<rgba8unorm, write>;

// 3 x 5 glyphs
const FONT = array<u32, 11>(0x7B6Fu, 0x2C97u, 0x73E7u, 0x73CFu, 0x5BC9u, 0x79CFu, 0x79EFu, 0x7249u, 0x7BEFu, 0x7BCFu, 0x0002u);

var<workgroup> tile_max : atomic<u32>;
var<workgroup> tile_hit : atomic<u32>;

fn glyphs(e : f32) -> array<u32, 4> {
    if (e < 0.9995) {
        let v = u32(round(e * 1000.0));
        return array<u32, 4>(10u, v / 100u % 10u, v / 10u % 10u, v % 10u);
    }
    if (e < 9.995) {
        let v = u32(round(e * 100.0));
        return array<u32, 4>(v / 100u % 10u, 10u, v / 10u % 10u, v % 10u);
    }
    if (e < 99.95) {
        let v = u32(round(e * 10.0));
        return array<u32, 4>(v / 100u % 10u, v / 10u % 10u, 10u, v % 10u);
    }
    let v = min(u32(round(e)), 9999u);
    return array<u32, 4>(v / 1000u % 10u, v / 100u % 10u, v / 10u % 10u, v % 10u);
}

@compute @workgroup_size(8, 8)
fn cs_error_tiles(@builtin(workgroup_id) wg : vec3<u32>, @builtin(local_invocation_id) lid : vec3<u32>, @builtin(local_invocation_index) li : u32) {
    if (li == 0u) {
        atomicStore(&tile_max, 0u);
        atomicStore(&tile_hit, 0u);
    }
    workgroupBarrier();

    // find max error and hit count per tile
    let tile = u32(u.debug.x);
    let per_thread = (tile + 7u) / 8u;
    let size = textureDimensions(error_px);
    let first = wg.xy * tile + lid.xy * per_thread;
    for (var y = 0u; y < per_thread; y++) {
        for (var x = 0u; x < per_thread; x++) {
            let p = first + vec2<u32>(x, y);
            if (any(p >= size) || any(p - wg.xy * tile >= vec2<u32>(tile))) { continue; }
            let e = textureLoad(error_px, p, 0).r;
            if (e >= 0.0) {
                atomicMax(&tile_max, bitcast<u32>(e));
                atomicStore(&tile_hit, 1u);
            }
        }
    }
    workgroupBarrier();

    let hit = atomicLoad(&tile_hit) != 0u;
    let e = bitcast<f32>(atomicLoad(&tile_max));
    let g = glyphs(e);

    // text color
    var text = select(vec3<f32>(1.0, 0.55, 0.2), vec3<f32>(0.4, 1.0, 0.4), e > u.misc.w * 0.5);

    if (u.debug.y > 0.5) {
        text = vec3<f32>(1.0);
    }

    for (var y = 0u; y < per_thread; y++) {
        for (var x = 0u; x < per_thread; x++) {
            let p = first + vec2<u32>(x, y);
            let t = p - wg.xy * tile; // within the tile
            if (any(p >= size) || any(t >= vec2<u32>(tile))) { continue; }
            var c = vec4<f32>(0.0);
            if (t.x == 0u || t.y == 0u) { c = vec4<f32>(1.0, 1.0, 1.0, 0.15); } // tile grid
            if (hit && t.x >= 1u && t.x < 36u && t.y >= 1u && t.y < 15u) {
                c = vec4<f32>(0.0, 0.0, 0.0, 0.6);
                // glyphs at 2x: 6 x 10 px, 8 px apart, from (3, 3)
                if (t.x >= 3u && t.y >= 3u && t.y < 13u) {
                    let k = (t.x - 3u) / 8u;
                    let gx = (t.x - 3u) % 8u / 2u;
                    let gy = (t.y - 3u) / 2u;
                    if (k < 4u && gx < 3u && ((FONT[g[k]] >> (14u - gy * 3u - gx)) & 1u) != 0u) {
                        c = vec4<f32>(text, 1.0);
                    }
                }
            }
            textureStore(overlay, p, c);
        }
    }
}
)";

    constexpr const char* kBoxShader = R"(
struct Cam {
    eye       : vec4<f32>,
    right     : vec4<f32>,
    up        : vec4<f32>,
    fwd       : vec4<f32>,
    proj      : vec4<f32>,
    cam_cm    : vec4<i32>,
    cam_frac  : vec4<f32>,
    globe_eye : vec4<f32>,
    misc      : vec4<f32>,
}
@group(0) @binding(0) var<uniform> u : Cam;

@group(1) @binding(0) var<storage, read> boxes : array<vec4<f32>>;

// 12 edges as corner pairs
const EDGES = array<u32, 24>(0u,1u, 2u,3u, 4u,5u, 6u,7u, 0u,2u, 1u,3u, 4u,6u, 5u,7u, 0u,4u, 1u,5u, 2u,6u, 3u,7u);

struct BoxOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) @interpolate(flat) depth : u32,
}

@vertex
fn vs_box(@builtin(vertex_index) vi : u32) -> BoxOut {
    let lo = boxes[(vi / 24u) * 2u];
    let hi = boxes[(vi / 24u) * 2u + 1u];
    let c = EDGES[vi % 24u];
    let rel = select(lo.xyz, hi.xyz, vec3<bool>((c & 1u) != 0u, (c & 2u) != 0u, (c & 4u) != 0u));
    var out : BoxOut;
    out.clip = vec4<f32>(dot(rel, u.right.xyz) * u.proj.x, dot(rel, u.up.xyz) * u.proj.y, u.proj.z, dot(rel, u.fwd.xyz));
    out.depth = u32(lo.w);
    return out;
}

@fragment
fn fs_box(in : BoxOut) -> @location(0) vec4<f32> {
    let h = fract(f32(in.depth) * 0.6180339887);
    let rgb = clamp(vec3<f32>(abs(h * 6.0 - 3.0) - 1.0, 2.0 - abs(h * 6.0 - 2.0), 2.0 - abs(h * 6.0 - 4.0)), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(rgb, 1.0);
}

struct FaceOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) rel : vec3<f32>,
    @location(1) @interpolate(flat) outward : vec3<f32>,
}

@vertex
fn vs_face(@builtin(vertex_index) vi : u32) -> FaceOut {
    let lo = boxes[(vi / 36u) * 2u].xyz;
    let hi = boxes[(vi / 36u) * 2u + 1u].xyz;
    let f = (vi % 36u) / 6u;
    let axis = f / 2u;
    let quad = array<vec2<u32>, 6>(vec2(0u, 0u), vec2(1u, 0u), vec2(1u, 1u), vec2(0u, 0u), vec2(1u, 1u), vec2(0u, 1u))[vi % 6u];
    var bits = vec3<u32>(0u);
    bits[axis] = f % 2u;
    bits[(axis + 1u) % 3u] = quad.x;
    bits[(axis + 2u) % 3u] = quad.y;
    let rel = select(lo, hi, bits == vec3<u32>(1u));
    var n = vec3<f32>(0.0);
    n[axis] = select(-1.0, 1.0, f % 2u == 1u);
    var out : FaceOut;
    out.clip = vec4<f32>(dot(rel, u.right.xyz) * u.proj.x, dot(rel, u.up.xyz) * u.proj.y, u.proj.z, dot(rel, u.fwd.xyz));
    out.rel = rel;
    out.outward = n;
    return out;
}

@fragment
fn fs_heat_count(in : FaceOut) -> @location(0) vec4<f32> {
    if (dot(in.outward, in.rel) <= 0.0) {
        discard;
    }
    return vec4<f32>(1.0, 0.0, 0.0, 0.0);
}

@group(1) @binding(1) var heat : texture_2d<f32>;

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi : u32) -> @builtin(position) vec4<f32> {
    let p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[vi], 0.0, 1.0);
}

@fragment
fn fs_heat_resolve(@builtin(position) pos : vec4<f32>) -> @location(0) vec4<f32> {
    let n = textureLoad(heat, vec2<i32>(pos.xy), 0).r;
    let t = 1.0 - exp2(-n * u.misc.y);
    return vec4<f32>(inferno(t), 1.0);
}

@fragment
fn fs_overlay(@builtin(position) pos : vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(heat, vec2<i32>(pos.xy), 0);
}
)";

    WGPUStringView str(const char* s) { return WGPUStringView { .data = s, .length = WGPU_STRLEN }; }
} // namespace


constexpr double WGS84_A = 6378137.0;
constexpr double WGS84_B = 6356752.314245;
constexpr double WGS84_A_SQ = WGS84_A * WGS84_A;
constexpr double WGS84_B_SQ = WGS84_B * WGS84_B;

constexpr double FOV      = 75.0 * 3.14159265358979323846 / 180.0;
constexpr double MAX_DIST = 8e6;  // max camera distance in meters


// ECEF to geodetic latitude, longitude and height
// Bowring (1976) seed refined by Heiskanen–Moritz (1967) iteration.
void ecef_to_geodetic(glm::dvec3 point, double& lat, double& lon, double& height)
{
    constexpr double e2 = 1.0 - WGS84_B_SQ / WGS84_A_SQ;  // first eccentricity²
    constexpr double ep2 = WGS84_A_SQ / WGS84_B_SQ - 1.0; // second eccentricity²

    double r = glm::sqrt(point.x * point.x + point.y * point.y);
    lon = glm::atan(point.y, point.x);
    double th = glm::atan(point.z * WGS84_A, r * WGS84_B);
    double th_sin = glm::sin(th);
    double th_cos = glm::cos(th);
    lat = glm::atan(point.z + ep2 * WGS84_B * th_sin * th_sin * th_sin,
                    r - e2 * WGS84_A * th_cos * th_cos * th_cos);

    for (int i = 0; i < 3; i++)
    {
        double lat_sin = glm::sin(lat);
        double n = WGS84_A /glm::sqrt(1.0 - e2 * lat_sin * lat_sin);
        height = r / glm::cos(lat) - n;
        lat = glm::atan(point.z, r * (1 - e2 * n / (n + height)));
    }

    double lat_sin = glm::sin(lat);
    double n = WGS84_A / glm::sqrt(1.0 - e2 * lat_sin * lat_sin);
    height = glm::abs(lat) < 1.5 ? r / glm::cos(lat) - n
                                 : point.z / glm::sin(lat) - n * ( 1 - e2);
}

// geodetic to ECEF
// https://arxiv.org/pdf/2405.05352
static glm::dvec3 geodetic_to_ecef(double lat, double lon, double height)
{
    constexpr double e2 = 1.0 - WGS84_B_SQ / WGS84_A_SQ;  // first eccentricity²
    double s = glm::sin(lat);
    double n = WGS84_A / glm::sqrt(1.0 - e2 * s * s);
    return { (n + height) * glm::cos(lat) * glm::cos(lon),
             (n + height) * glm::cos(lat) * glm::sin(lon),
             (n * (1.0 - e2) + height) * s};
}


// geodetic normal of an ECEF point
static glm::dvec3 ecef_up(glm::dvec3 point)
{
    glm::dvec3 n {
        point.x / (WGS84_A_SQ),
        point.y / (WGS84_A_SQ),
        point.z / (WGS84_B_SQ)
    };

    return glm::normalize(n);
}

// local east north up at an ECEF point
// input: ecef point
// output: east, north & up
static void local_enu( glm::dvec3 point, glm::dvec3& east, glm::dvec3& north, glm::dvec3& up)
{
    up = ecef_up(point);
    east = glm::cross(glm::dvec3(0.0, 0.0, 1.0), up);
    if (glm::length(east) < 1e-9) // at the pole
    {
        east = { 0, 1, 0};
    }
    east = glm::normalize(east);
    north = glm::cross(up, east);
}

// Cameras north and up follow the globe
// input: `AlpeniteCamera`
// output: `out_eye`   vector from the camera to the pivot time `distance`
//         `out_fwd`   points from the camera to the pivot
//         `out_right` points along the horizon
//         `out_up`    camera's screen up vector
void camera_eye(AlpeniteCamera camera, glm::dvec3& out_eye, glm::dvec3& out_fwd, glm::dvec3& out_right, glm::dvec3& out_up) {
    glm::dvec3 east, north, up;
    local_enu(camera.centre, east, north, up);

    double cp = glm::cos(camera.pitch);
    double sp = glm::sin(camera.pitch);
    double cy = glm::cos(camera.yaw);
    double sy = glm::sin(camera.yaw);

    out_fwd = -(east * cy + north * sy) * cp - up * sp;
    out_right = -east * sy + north * cy;
    out_up = glm::cross(out_right, out_fwd);

    out_eye = camera.centre - out_fwd * camera.distance;
}

// orbit camera
// input: `dx`
//        `dy`
static void camera_orbit(AlpeniteCamera& camera, double dx, double dy)
{
    constexpr double scale = 0.004;
    camera.yaw -= dx * scale;
    camera.pitch = glm::clamp(camera.pitch + dy * scale, glm::min(-0.2, camera.pitch), 1.55);
}

static void camera_aim(AlpeniteCamera& camera, glm::dvec3 eye, glm::dvec3 fwd)
{
    double lat, lon, height;
    ecef_to_geodetic(eye, lat, lon, height);

    double r = glm::length(geodetic_to_ecef(lat, lon, 0.0));
    double d = glm::clamp(glm::max(glm::abs(height), 20.0) * 10.0, 1.0, MAX_DIST);

    double b = glm::dot(eye, fwd);
    double disc = b * b - ( glm::dot(eye,eye) - r * r);
    if (disc > 0.0)
    {
        double t = -b - glm::sqrt(disc);
        if(t > 1.0) d = glm::min(d, t);
    }
    camera.distance = d;
    camera.centre = eye + fwd * d;

    // update new enu frame
    glm::dvec3 east, north, up;
    local_enu(camera.centre, east, north, up);
    camera.yaw = glm::atan(-glm::dot(fwd, north), -glm::dot(fwd, east));
    camera.pitch = glm::asin(glm::clamp(-glm::dot(fwd, up), -1.0, 1.0));
}

static void camera_look(AlpeniteCamera& camera, double dx, double dy)
{
    glm::dvec3 eye, fwd, right, up;
    camera_eye(camera, eye, fwd, right, up);
    glm::dvec3 e, n, u;
    local_enu(eye, e, n, u);

    double heading = glm::atan(glm::dot(fwd, e), glm::dot(fwd, n)) + dx * 0.003;   // from north
    double elevation = glm::clamp(glm::asin(glm::clamp(glm::dot(fwd, u), -1.0, 1.0)) - dy * 0.003, -1.55, 1.55);

    camera_aim(camera, eye, glm::cos(elevation) * (glm::sin(heading) * e + glm::cos(heading) * n) + glm::sin(elevation) * u);
}

static void camera_pan(AlpeniteCamera& camera, double dx, double dy, double viewport_height)
{
    glm::dvec3 eye, fwd, right, up;
    camera_eye(camera, eye, fwd, right, up);

    double lat, lon, height;
    ecef_to_geodetic(camera.centre, lat, lon, height);

    glm::dvec3 ahead = glm::cross(ecef_up(camera.centre), right);   // horizontal, so a steep view does not push the pivot into the ground
    double new_lat, new_lon, new_height;
    double metres_per_px = camera.distance * 2.0 * glm::tan(FOV * 0.5) / viewport_height;
    ecef_to_geodetic(camera.centre + (right * -dx + ahead * dy) * metres_per_px, new_lat, new_lon, new_height);
    camera.centre = geodetic_to_ecef(new_lat, new_lon, height);   // back to the pivot's height, or it leaves the surface
}


static bool* fly_key(CameraKeys& keys, Qt::Key key)
{
    switch (key) {
    case Qt::Key_W:     return &keys.forward;
    case Qt::Key_S:     return &keys.back;
    case Qt::Key_A:     return &keys.left;
    case Qt::Key_D:     return &keys.right;
    case Qt::Key_Q:     return &keys.down;
    case Qt::Key_E:     return &keys.up;
    case Qt::Key_Shift: return &keys.fast;
    default:            return nullptr;
    }
}

AlpeniteRenderer::AlpeniteRenderer()
{
    m_camera.centre   = geodetic_to_ecef(glm::radians(48.2085), glm::radians(16.3731), 170.0);
    m_camera.distance = 1500.0;
    m_camera.yaw      = -1.9;
    m_camera.pitch    = 0.6;
    m_camera.speed    = 1.0;
}

AlpeniteRenderer::~AlpeniteRenderer() = default;

void AlpeniteRenderer::set_context(Context* context) { m_context = context; }

void AlpeniteRenderer::initialise_gpu()
{
    Q_ASSERT(m_context != nullptr);
    WGPUDevice device = m_context->webgpu_ctx().device();

    m_camera_config_ubo = std::make_unique<webgpu::Buffer<AlpeniteUniform>>(device, WGPUBufferUsage(WGPUBufferUsage_CopyDst | WGPUBufferUsage_Uniform));

    WGPUBindGroupLayoutEntry camera_entry {
        .binding = 0,
        .visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment | WGPUShaderStage_Compute,
        .buffer = {
            .type = WGPUBufferBindingType_Uniform,
            .minBindingSize = sizeof(AlpeniteUniform),
        },
    };
    m_camera_bind_group_layout = std::make_unique<webgpu::raii::BindGroupLayout>(
        device, std::vector<WGPUBindGroupLayoutEntry> { camera_entry }, "alpenite camera layout");

    m_camera_bind_group = std::make_unique<webgpu::raii::BindGroup>(device, *m_camera_bind_group_layout,
        std::initializer_list<WGPUBindGroupEntry> { m_camera_config_ubo->raw_buffer().create_bind_group_entry(0) }, "alpenite camera bind group");

    m_shader_module = m_context->webgpu_ctx().resource_registry().compile_shader_from_code(device, kGlobeShader, "AlpeniteRenderer::grid");

    m_pipeline_layout = std::make_unique<webgpu::raii::PipelineLayout>(
        device, std::vector<WGPUBindGroupLayout> { m_camera_bind_group_layout->handle() }, "alpenite pipeline layout");

    const WGPUTextureFormat surface_format = m_context->webgpu_ctx().surface_texture_format();
    const WGPUMultisampleState no_msaa { .count = 1, .mask = 0xFFFFFFFFu };

    WGPUColorTargetState color_target {
        .format = surface_format,
        .writeMask = WGPUColorWriteMask_All,
    };

    WGPUFragmentState fragment {
        .module = m_shader_module->handle(),
        .entryPoint = str("fs_main"),
        .targetCount = 1,
        .targets = &color_target,
    };

    const WGPUStencilFaceState stencil_face {
        .compare = WGPUCompareFunction_Always,
        .failOp = WGPUStencilOperation_Keep,
        .depthFailOp = WGPUStencilOperation_Keep,
        .passOp = WGPUStencilOperation_Keep,
    };

    WGPUDepthStencilState depth_stencil {
        .format = m_depth_format,
        .depthWriteEnabled = WGPUOptionalBool_True,
        .depthCompare = WGPUCompareFunction_GreaterEqual,
        .stencilFront = stencil_face,
        .stencilBack = stencil_face,
        .stencilReadMask = 0,
        .stencilWriteMask = 0,
    };

    WGPURenderPipelineDescriptor desc {
        .label = str("AlpeniteRenderer::grid"),
        .layout = m_pipeline_layout->handle(),
        .vertex = { .module = m_shader_module->handle(), .entryPoint = str("vs_main") },
        .primitive = { .topology = WGPUPrimitiveTopology_TriangleList, .frontFace = WGPUFrontFace_CCW, .cullMode = WGPUCullMode_None },
        .depthStencil = &depth_stencil,
        .multisample = no_msaa,
        .fragment = &fragment,
    };

    m_pipeline = std::make_unique<webgpu::raii::RenderPipeline>(device, desc);

    m_mesh_shader_module = m_context->webgpu_ctx().resource_registry().compile_shader_from_code(device, std::string(kPlasma) + kClusterShader, "AlpeniteRenderer::cluster");

    // positions, indices, cluster ids, cluster info (fragment reads it for the colour modes)
    const auto storage_entry = [](uint32_t binding, WGPUShaderStage visibility) {
        return WGPUBindGroupLayoutEntry { .binding = binding, .visibility = visibility, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
    };
    m_mesh_vertex_bind_group_layout = std::make_unique<webgpu::raii::BindGroupLayout>(device,
        std::vector<WGPUBindGroupLayoutEntry> {
            storage_entry(0, WGPUShaderStage_Vertex),
            storage_entry(1, WGPUShaderStage_Vertex),
            storage_entry(2, WGPUShaderStage_Vertex),
            storage_entry(3, WGPUShaderStage_Fragment),
        },
        "alpenite mesh vertex storage layout");

    m_mesh_pipeline_layout = std::make_unique<webgpu::raii::PipelineLayout>(
        device, std::vector<WGPUBindGroupLayout> { m_camera_bind_group_layout->handle(), m_mesh_vertex_bind_group_layout->handle() },
        "alpenite mesh pipeline layout");

    WGPUColorTargetState mesh_color {
        .format = surface_format,
        .writeMask = WGPUColorWriteMask_All,
    };

    WGPUFragmentState mesh_fragment {
        .module = m_mesh_shader_module->handle(),
        .entryPoint = str("fs_fill"),
        .targetCount = 1,
        .targets = &mesh_color,
    };

    WGPURenderPipelineDescriptor mesh_desc {
        .label = str("AlpeniteRenderer::cluster_fill"),
        .layout = m_mesh_pipeline_layout->handle(),
        .vertex = { .module = m_mesh_shader_module->handle(), .entryPoint = str("vs_fill") },
        .primitive = { .topology = WGPUPrimitiveTopology_TriangleList, .frontFace = WGPUFrontFace_CCW, .cullMode = WGPUCullMode_None },
        .depthStencil = &depth_stencil,
        .multisample = no_msaa,
        .fragment = &mesh_fragment,
    };

    m_mesh_pipeline = std::make_unique<webgpu::raii::RenderPipeline>(device, mesh_desc);

    // bvh debug boxes, depth tested against the mesh but not written
    auto box_module = m_context->webgpu_ctx().resource_registry().compile_shader_from_code(device, std::string(kPlasma) + kBoxShader, "AlpeniteRenderer::bvh_boxes");
    m_box_bind_group_layout = std::make_unique<webgpu::raii::BindGroupLayout>(
        device, std::vector<WGPUBindGroupLayoutEntry> { storage_entry(0, WGPUShaderStage_Vertex) }, "alpenite bvh box layout");
    webgpu::raii::PipelineLayout box_layout(
        device, std::vector<WGPUBindGroupLayout> { m_camera_bind_group_layout->handle(), m_box_bind_group_layout->handle() }, "alpenite bvh box pipeline layout");

    WGPUDepthStencilState box_depth = depth_stencil;
    box_depth.depthWriteEnabled = WGPUOptionalBool_False;

    WGPUFragmentState box_fragment {
        .module = box_module->handle(),
        .entryPoint = str("fs_box"),
        .targetCount = 1,
        .targets = &mesh_color,
    };

    WGPURenderPipelineDescriptor box_desc {
        .label = str("AlpeniteRenderer::bvh_boxes"),
        .layout = box_layout.handle(),
        .vertex = { .module = box_module->handle(), .entryPoint = str("vs_box") },
        .primitive = { .topology = WGPUPrimitiveTopology_LineList, .frontFace = WGPUFrontFace_CCW, .cullMode = WGPUCullMode_None },
        .depthStencil = &box_depth,
        .multisample = no_msaa,
        .fragment = &box_fragment,
    };
    m_box_pipeline = std::make_unique<webgpu::raii::RenderPipeline>(device, box_desc);

    // heatmap count
    const WGPUBlendComponent add { .operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One, .dstFactor = WGPUBlendFactor_One };
    WGPUBlendState add_blend { .color = add, .alpha = add };
    WGPUColorTargetState count_target {
        .format = m_heat_format,
        .blend = &add_blend,
        .writeMask = WGPUColorWriteMask_Red,
    };
    WGPUFragmentState count_fragment {
        .module = box_module->handle(),
        .entryPoint = str("fs_heat_count"),
        .targetCount = 1,
        .targets = &count_target,
    };
    WGPURenderPipelineDescriptor count_desc {
        .label = str("AlpeniteRenderer::bvh_heat_count"),
        .layout = box_layout.handle(),
        .vertex = { .module = box_module->handle(), .entryPoint = str("vs_face") },
        .primitive = { .topology = WGPUPrimitiveTopology_TriangleList, .frontFace = WGPUFrontFace_CCW, .cullMode = WGPUCullMode_None },
        .depthStencil = nullptr,
        .multisample = no_msaa,
        .fragment = &count_fragment,
    };
    m_heat_count_pipeline = std::make_unique<webgpu::raii::RenderPipeline>(device, count_desc);

    // heatmap resolve
    const WGPUBindGroupLayoutEntry heat_entry {
        .binding = 1,
        .visibility = WGPUShaderStage_Fragment,
        .texture = { .sampleType = WGPUTextureSampleType_UnfilterableFloat, .viewDimension = WGPUTextureViewDimension_2D },
    };
    m_heat_bind_group_layout = std::make_unique<webgpu::raii::BindGroupLayout>(
        device, std::vector<WGPUBindGroupLayoutEntry> { heat_entry }, "alpenite bvh heat layout");
    webgpu::raii::PipelineLayout resolve_layout(
        device, std::vector<WGPUBindGroupLayout> { m_camera_bind_group_layout->handle(), m_heat_bind_group_layout->handle() }, "alpenite bvh heat resolve layout");
    WGPUBlendState over_blend {
        .color = { .operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_SrcAlpha, .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha },
        .alpha = { .operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_Zero, .dstFactor = WGPUBlendFactor_One },
    };
    WGPUColorTargetState resolve_target {
        .format = surface_format,
        .blend = &over_blend,
        .writeMask = WGPUColorWriteMask_All,
    };
    WGPUFragmentState resolve_fragment {
        .module = box_module->handle(),
        .entryPoint = str("fs_heat_resolve"),
        .targetCount = 1,
        .targets = &resolve_target,
    };
    WGPURenderPipelineDescriptor resolve_desc {
        .label = str("AlpeniteRenderer::bvh_heat_resolve"),
        .layout = resolve_layout.handle(),
        .vertex = { .module = box_module->handle(), .entryPoint = str("vs_fullscreen") },
        .primitive = { .topology = WGPUPrimitiveTopology_TriangleList, .frontFace = WGPUFrontFace_CCW, .cullMode = WGPUCullMode_None },
        .depthStencil = nullptr,
        .multisample = no_msaa,
        .fragment = &resolve_fragment,
    };
    m_heat_resolve_pipeline = std::make_unique<webgpu::raii::RenderPipeline>(device, resolve_desc);

    // error tiles: error per visible pixel (redraw, depth equal), max per tile and its text in compute, blended over the frame
    WGPUDepthStencilState equal_depth = depth_stencil;
    equal_depth.depthWriteEnabled = WGPUOptionalBool_False;
    equal_depth.depthCompare = WGPUCompareFunction_Equal;
    WGPUColorTargetState error_target {
        .format = WGPUTextureFormat_R32Float,
        .writeMask = WGPUColorWriteMask_Red,
    };
    WGPUFragmentState error_fragment {
        .module = m_mesh_shader_module->handle(),
        .entryPoint = str("fs_error"),
        .targetCount = 1,
        .targets = &error_target,
    };
    WGPURenderPipelineDescriptor error_desc {
        .label = str("AlpeniteRenderer::error_pixels"),
        .layout = m_mesh_pipeline_layout->handle(),
        .vertex = { .module = m_mesh_shader_module->handle(), .entryPoint = str("vs_fill") },
        .primitive = { .topology = WGPUPrimitiveTopology_TriangleList, .frontFace = WGPUFrontFace_CCW, .cullMode = WGPUCullMode_None },
        .depthStencil = &equal_depth,
        .multisample = no_msaa,
        .fragment = &error_fragment,
    };
    m_error_pixel_pipeline = std::make_unique<webgpu::raii::RenderPipeline>(device, error_desc);

    auto tile_module = m_context->webgpu_ctx().resource_registry().compile_shader_from_code(device, kErrorTileShader, "AlpeniteRenderer::error_tiles");
    m_error_tile_bind_group_layout = std::make_unique<webgpu::raii::BindGroupLayout>(device,
        std::vector<WGPUBindGroupLayoutEntry> {
            {
                .binding = 0,
                .visibility = WGPUShaderStage_Compute,
                .texture = { .sampleType = WGPUTextureSampleType_UnfilterableFloat, .viewDimension = WGPUTextureViewDimension_2D },
            },
            {
                .binding = 1,
                .visibility = WGPUShaderStage_Compute,
                .storageTexture = { .access = WGPUStorageTextureAccess_WriteOnly, .format = WGPUTextureFormat_RGBA8Unorm, .viewDimension = WGPUTextureViewDimension_2D },
            },
        },
        "alpenite error tile layout");
    webgpu::raii::PipelineLayout tile_layout(
        device, std::vector<WGPUBindGroupLayout> { m_camera_bind_group_layout->handle(), m_error_tile_bind_group_layout->handle() }, "alpenite error tile pipeline layout");
    const WGPUComputePipelineDescriptor tile_desc {
        .label = str("AlpeniteRenderer::error_tiles"),
        .layout = tile_layout.handle(),
        .compute = { .module = tile_module->handle(), .entryPoint = str("cs_error_tiles") },
    };
    m_error_tile_pipeline = std::make_unique<webgpu::raii::ComputePipeline>(device, tile_desc);

    WGPUFragmentState overlay_fragment {
        .module = box_module->handle(),
        .entryPoint = str("fs_overlay"),
        .targetCount = 1,
        .targets = &resolve_target,
    };
    WGPURenderPipelineDescriptor overlay_desc {
        .label = str("AlpeniteRenderer::overlay"),
        .layout = resolve_layout.handle(),
        .vertex = { .module = box_module->handle(), .entryPoint = str("vs_fullscreen") },
        .primitive = { .topology = WGPUPrimitiveTopology_TriangleList, .frontFace = WGPUFrontFace_CCW, .cullMode = WGPUCullMode_None },
        .depthStencil = nullptr,
        .multisample = no_msaa,
        .fragment = &overlay_fragment,
    };
    m_overlay_pipeline = std::make_unique<webgpu::raii::RenderPipeline>(device, overlay_desc);
}

void AlpeniteRenderer::reload()
{
    m_mesh_vertex_bind_group.reset();
    m_mesh_positions.reset();
    m_mesh_indices.reset();
    m_mesh_cluster_ids.reset();
    m_mesh_cluster_info.reset();
    m_dataset.reset();
    m_draws.clear();
    m_bvh_boxes.clear();
    if (!std::filesystem::is_directory(m_dag_dir) || !std::filesystem::exists(m_dag_dir.parent_path() / "bvh" / "index.bin")) {
        qWarning() << "alpenite: need a dag folder with a bvh folder next to it, got" << m_dag_dir.string();
        return;
    }
    WGPUDevice device = m_context->webgpu_ctx().device();
    WGPUQueue  queue  = m_context->webgpu_ctx().queue();
    const auto upload = [&](const auto& data, const char* label) {
        using T = typename std::decay_t<decltype(data)>::value_type;
        auto buffer = std::make_unique<webgpu::raii::RawBuffer<T>>(
            device, WGPUBufferUsage(WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst), data.size(), label);
        buffer->write(queue, data.data(), data.size());
        return buffer;
    };

    // upload alenite meshes to the GPU
    {
        alp_load::AlpeniteMesh mesh;
        m_dataset = alp_load::load(m_dag_dir, mesh);
        m_mesh_positions = upload(mesh.positions_cm, "alpenite cluster positions");
        m_mesh_indices = upload(mesh.indices, "alpenite cluster indices");
        m_mesh_cluster_ids = upload(mesh.cluster_ids, "alpenite cluster ids");
        m_mesh_cluster_info = upload(mesh.cluster_info, "alpenite cluster info");
    }

    m_mesh_vertex_bind_group = std::make_unique<webgpu::raii::BindGroup>(device, *m_mesh_vertex_bind_group_layout,
        std::initializer_list<WGPUBindGroupEntry> {
            m_mesh_positions->create_bind_group_entry(0),
            m_mesh_indices->create_bind_group_entry(1),
            m_mesh_cluster_ids->create_bind_group_entry(2),
            m_mesh_cluster_info->create_bind_group_entry(3),
        },
        "alpenite mesh vertex bind group");
}

void AlpeniteRenderer::paint(webgpu::rg::RenderGraph* rg, webgpu::rg::TextureHandle target, [[maybe_unused]] glm::uvec2 size)
{
    m_viewport = size;

    // reload mesh data
    if (m_reload_pending) {
        m_reload_pending = false;
        try {
            reload();
        } catch (const std::exception& e) {
            qWarning() << "alpenite: reload failed:" << e.what();
        }
    }

    // update alpenite uniform
    auto& uniform = m_camera_config_ubo->data;
    glm::dvec3 eye, fwd, right, up;
    camera_eye(m_camera, eye, fwd, right, up);

    double near = glm::max(m_camera.distance * 0.002, 0.05);
    double field_of_view = 1.0 / glm::tan(glm::radians(75.0) * 0.5);

    if (m_dataset && !m_cut_frozen) {

        const double sx = double(size.x) / (field_of_view * double(size.y));
        const double sy = 1.0 / field_of_view;
        const alp_load::Frustum frustum {
            eye,
            {
                fwd * sx + right,
                fwd * sx - right,
                fwd * sy + up,
                fwd * sy - up, fwd
            }
        };

        m_bvh_boxes.clear();
        m_draws = alp_load::select_cut(*m_dataset, frustum, field_of_view * double(size.y) / 2.0, m_pixel_error, m_bvh_boxes_enabled || m_bvh_heat_enabled ? &m_bvh_boxes : nullptr);
    }

    for ( int i = 0; i < 3; ++i)
    {
        // split into cm and fract part
        double cm = glm::floor(eye[i] * 100.0);
        uniform.cam_cm[i] = int32_t(cm);
        uniform.cam_frac[i] = float(eye[i] - cm*0.01);
    }

    uniform.eye = glm::vec4(glm::vec3(eye), 1.0);
    uniform.right = glm::vec4(glm::vec3(right), 1.0);
    uniform.up = glm::vec4(glm::vec3(up), 1.0);
    uniform.fwd = glm::vec4(glm::vec3(fwd), 1.0);
    uniform.proj = glm::vec4(float ( field_of_view * size.y / size.x), float(field_of_view), float(near), float(field_of_view * size.y / 2.0));

    glm::dvec3 eye_unit = eye / glm::dvec3(WGS84_A, WGS84_A, WGS84_B);
    uniform.globe_eye = glm::vec4(glm::vec3(eye_unit), float(glm::dot(eye_unit, eye_unit) - 1.0));

    uniform.misc = glm::vec4(m_wireframe_enabled ? 1.0f : 0.0f, m_bvh_heat_scale / 100.0f, float(m_color_mode), m_pixel_error);
    uniform.debug = glm::vec4(float(m_error_tile_size), m_error_tile_absolute ? 1.0f : 0.0f, 0.0f, 0.0f);

    m_camera_config_ubo->update_gpu_data(m_context->webgpu_ctx().queue());

    uint32_t box_count = 0;
    if ((m_bvh_boxes_enabled || m_bvh_heat_enabled) && !m_bvh_boxes.empty()) {
        std::vector<glm::vec4> rel;
        rel.reserve(m_bvh_boxes.size() * 2);
        for (const alp_load::DebugBox& b : m_bvh_boxes) {
            rel.emplace_back(glm::vec3(b.min - eye), float(b.depth));
            rel.emplace_back(glm::vec3(b.max - eye), 0.0f);
        }
        WGPUDevice device = m_context->webgpu_ctx().device();
        if (!m_box_buffer || m_box_buffer->size() < rel.size()) {
            m_box_buffer = std::make_unique<webgpu::raii::RawBuffer<glm::vec4>>(
                device, WGPUBufferUsage(WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst), rel.size() * 2, "alpenite bvh boxes");
            m_box_bind_group = std::make_unique<webgpu::raii::BindGroup>(device, *m_box_bind_group_layout,
                std::initializer_list<WGPUBindGroupEntry> { m_box_buffer->create_bind_group_entry(0) }, "alpenite bvh box bind group");
        }
        m_box_buffer->write(m_context->webgpu_ctx().queue(), rel.data(), rel.size());
        box_count = uint32_t(m_bvh_boxes.size());
    }

    // DRAWING

    auto depth = rg->create_transient_texture("alpenite.depth", webgpu::rg::texture_relative(m_depth_format, target, 1.0f));

    rg->add_pass("Alpenite", webgpu::rg::PassKind::Graphics,
        [target, depth](webgpu::rg::PassBuilder& b) {
            b.color(target, 0, { .clear = { 0.02, 0.02, 0.05, 1.0 } });
            b.depth_stencil(depth, { .clearDepth = 0.0f }); // reverse-Z
        },
        [this, line_count = m_bvh_boxes_enabled ? box_count : 0u](webgpu::rg::PassContext& c) {
            wgpuRenderPassEncoderSetPipeline(c.render_pass, m_pipeline->handle());
            wgpuRenderPassEncoderSetBindGroup(c.render_pass, 0, m_camera_bind_group->handle(), 0, nullptr);
            wgpuRenderPassEncoderDraw(c.render_pass, 3, 1, 0, 0);

            if (m_mesh_pipeline && m_mesh_vertex_bind_group && !m_draws.empty()) {
                wgpuRenderPassEncoderSetPipeline(c.render_pass, m_mesh_pipeline->handle());
                wgpuRenderPassEncoderSetBindGroup(c.render_pass, 0, m_camera_bind_group->handle(), 0, nullptr);
                wgpuRenderPassEncoderSetBindGroup(c.render_pass, 1, m_mesh_vertex_bind_group->handle(), 0, nullptr);
                for (const alp_load::DrawRange& r : m_draws) {
                    wgpuRenderPassEncoderDraw(c.render_pass, r.triangle_count * 3, 1, r.first_triangle * 3, 0);
                }
            }

            if (line_count > 0) {
                wgpuRenderPassEncoderSetPipeline(c.render_pass, m_box_pipeline->handle());
                wgpuRenderPassEncoderSetBindGroup(c.render_pass, 0, m_camera_bind_group->handle(), 0, nullptr);
                wgpuRenderPassEncoderSetBindGroup(c.render_pass, 1, m_box_bind_group->handle(), 0, nullptr);
                wgpuRenderPassEncoderDraw(c.render_pass, line_count * 24, 1, 0, 0);
            }
        });

    if (m_bvh_heat_enabled && box_count > 0) {
        auto heat = rg->create_transient_texture("alpenite.bvh_heat", webgpu::rg::texture_relative(m_heat_format, target, 1.0f));
        rg->add_pass("Alpenite.BvhHeatCount", webgpu::rg::PassKind::Graphics,
            [heat](webgpu::rg::PassBuilder& b) { b.color(heat, 0, { .clear = { 0, 0, 0, 0 } }); },
            [this, box_count](webgpu::rg::PassContext& c) {
                wgpuRenderPassEncoderSetPipeline(c.render_pass, m_heat_count_pipeline->handle());
                wgpuRenderPassEncoderSetBindGroup(c.render_pass, 0, m_camera_bind_group->handle(), 0, nullptr);
                wgpuRenderPassEncoderSetBindGroup(c.render_pass, 1, m_box_bind_group->handle(), 0, nullptr);
                wgpuRenderPassEncoderDraw(c.render_pass, box_count * 36, 1, 0, 0);
            });
        rg->add_pass("Alpenite.BvhHeatResolve", webgpu::rg::PassKind::Graphics,
            [target, heat](webgpu::rg::PassBuilder& b) {
                b.color(target, 0, { .load = WGPULoadOp_Load });
                b.sampled(heat);
            },
            [this, heat](webgpu::rg::PassContext& c) {
                webgpu::raii::BindGroup bind_group(c.device, *m_heat_bind_group_layout, { c.bind(1, heat) }, "alpenite bvh heat bind group");
                wgpuRenderPassEncoderSetPipeline(c.render_pass, m_heat_resolve_pipeline->handle());
                wgpuRenderPassEncoderSetBindGroup(c.render_pass, 0, m_camera_bind_group->handle(), 0, nullptr);
                wgpuRenderPassEncoderSetBindGroup(c.render_pass, 1, bind_group.handle(), 0, nullptr);
                wgpuRenderPassEncoderDraw(c.render_pass, 3, 1, 0, 0);
            });
    }

    if (m_error_tiles_enabled && m_mesh_vertex_bind_group && !m_draws.empty()) {

        auto error = rg->create_transient_texture("alpenite.error_px", webgpu::rg::texture_relative(WGPUTextureFormat_R32Float, target, 1.0f));
        auto overlay = rg->create_transient_texture("alpenite.error_tiles", webgpu::rg::texture_relative(WGPUTextureFormat_RGBA8Unorm, target, 1.0f));

        rg->add_pass("Alpenite.ErrorPixels", webgpu::rg::PassKind::Graphics,
            [error, depth](webgpu::rg::PassBuilder& b) {
                b.color(error, 0, { .clear = { -1.0, 0, 0, 0 } });
                b.depth_stencil_read_only(depth);
            },
            [this](webgpu::rg::PassContext& c) {
                wgpuRenderPassEncoderSetPipeline(c.render_pass, m_error_pixel_pipeline->handle());
                wgpuRenderPassEncoderSetBindGroup(c.render_pass, 0, m_camera_bind_group->handle(), 0, nullptr);
                wgpuRenderPassEncoderSetBindGroup(c.render_pass, 1, m_mesh_vertex_bind_group->handle(), 0, nullptr);
                for (const alp_load::DrawRange& r : m_draws) {
                    wgpuRenderPassEncoderDraw(c.render_pass, r.triangle_count * 3, 1, r.first_triangle * 3, 0);
                }
            });

        rg->add_pass("Alpenite.ErrorTiles", webgpu::rg::PassKind::Compute,
            [error, overlay](webgpu::rg::PassBuilder& b) {
                b.sampled(error);
                b.storage_write(overlay);
            },
            [this, error, overlay, size, tile = uint32_t(m_error_tile_size)](webgpu::rg::PassContext& c) {
                webgpu::raii::BindGroup bind_group(c.device, *m_error_tile_bind_group_layout, { c.bind(0, error), c.bind(1, overlay) }, "alpenite error tile bind group");
                wgpuComputePassEncoderSetPipeline(c.compute_pass, m_error_tile_pipeline->handle());
                wgpuComputePassEncoderSetBindGroup(c.compute_pass, 0, m_camera_bind_group->handle(), 0, nullptr);
                wgpuComputePassEncoderSetBindGroup(c.compute_pass, 1, bind_group.handle(), 0, nullptr);
                wgpuComputePassEncoderDispatchWorkgroups(c.compute_pass, (size.x + tile - 1) / tile, (size.y + tile - 1) / tile, 1);
            });

        rg->add_pass("Alpenite.ErrorOverlay", webgpu::rg::PassKind::Graphics,
            [target, overlay](webgpu::rg::PassBuilder& b) {
                b.color(target, 0, { .load = WGPULoadOp_Load });
                b.sampled(overlay);
            },
            [this, overlay](webgpu::rg::PassContext& c) {
                webgpu::raii::BindGroup bind_group(c.device, *m_heat_bind_group_layout, { c.bind(1, overlay) }, "alpenite error overlay bind group");
                wgpuRenderPassEncoderSetPipeline(c.render_pass, m_overlay_pipeline->handle());
                wgpuRenderPassEncoderSetBindGroup(c.render_pass, 0, m_camera_bind_group->handle(), 0, nullptr);
                wgpuRenderPassEncoderSetBindGroup(c.render_pass, 1, bind_group.handle(), 0, nullptr);
                wgpuRenderPassEncoderDraw(c.render_pass, 3, 1, 0, 0);
            });
    }
}

void AlpeniteRenderer::advance(double dt)
{
    double move_fwd   = (double(m_keys.forward) - double(m_keys.back));
    double move_right = (double(m_keys.right) - double(m_keys.left));
    double move_up    = (double(m_keys.up)- double(m_keys.down));

    if( glm::dvec3(move_fwd, move_right, move_up) == glm::dvec3(0.0)) return;


    glm::dvec3 eye, fwd, right, up;
    camera_eye(m_camera, eye, fwd, right, up);

    double lat, lon, alt;
    ecef_to_geodetic(eye, lat, lon, alt);

    double a = glm::max(glm::abs(alt), 20.0);
    if (a > 1000.0)
        a = 1000.0 * glm::pow(a / 1000.0, 0.75);

    double step = a * 0.5 * m_camera.speed * ( m_keys.fast ? 10.0 : 1.0) * glm::min(dt, 0.1);
    glm::dvec3 new_eye = eye + (fwd * move_fwd + ecef_up(eye) * move_up) * step;

    if (move_right != 0)
    {
        glm::dvec3 axis = glm::normalize(glm::cross(new_eye, right));
        glm::dquat turn = glm::angleAxis(move_right * step / glm::length(new_eye), axis);

        double height, unused, turned_lat, turned_lon;
        ecef_to_geodetic(new_eye, unused, unused, height);
        ecef_to_geodetic(turn * new_eye, turned_lat, turned_lon, unused);
        new_eye = geodetic_to_ecef(turned_lat, turned_lon, height);
        fwd = turn * fwd;
    }

    if (glm::length(new_eye) > 1.4e7) // |vertex - eye| bounds
    {
        return;
    }

    camera_aim(m_camera, new_eye, fwd);
}

void AlpeniteRenderer::mouse_move(nucleus::event_parameter::Mouse m)
{
    m_buttons = m.buttons;
    glm::dvec2 d = glm::dvec2(m.point.position - m.point.last_position);
    if (m.buttons & Qt::MiddleButton)
    {
        camera_orbit(m_camera, d.x, d.y);
    }
    else if (m.buttons & Qt::LeftButton)
    {
        camera_pan(m_camera, d.x, d.y, double(m_viewport.y));
    }
    else if (m.buttons & Qt::RightButton)
    {
        camera_look(m_camera, d.x, d.y);
    }
}

void AlpeniteRenderer::mouse_press(nucleus::event_parameter::Mouse m)
{
    m_buttons = m.buttons;
}

void AlpeniteRenderer::wheel_turn(nucleus::event_parameter::Wheel w)
{
    double notch = w.angle_delta.y() / 200.0;

    if(m_buttons & Qt::RightButton)
    {
        m_camera.speed = glm::clamp(m_camera.speed * glm::pow(1.25, notch), 1e-3, 1e3);
    }
    else
    {
        m_camera.distance = glm::clamp(m_camera.distance * glm::pow(0.85, notch), 1.0, 8e6);
    }
}

void AlpeniteRenderer::key_press(QKeyCombination key)
{
    if(bool* k = fly_key(m_keys, key.key()))
    {
        *k = true;
    }
}

void AlpeniteRenderer::key_release(QKeyCombination key)
{
    if (bool* k = fly_key(m_keys, key.key()))
    {
        *k = false;
    }
}

} // namespace webgpu_engine
