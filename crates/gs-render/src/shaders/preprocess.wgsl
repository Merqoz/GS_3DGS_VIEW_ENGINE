// Preprocess: one thread per entry of the draw list. The CPU has already
// picked which splats of which instances to draw (level of detail) and sorted
// them back to front, so this projects each 3D Gaussian to a 2D screen
// ellipse (EWA splatting, as in the 3DGS paper), evaluates view-dependent
// colour and writes the result for the draw pass, in draw order.
//
// Splat record (10 u32 words, see gs_core::record::SplatRecord):
//   0..2  position xyz (f32)
//   3     SH row in the asset's SH table (0xffffffff = none)
//   4     rotation w, x (f16x2)
//   5     rotation y, z (f16x2)
//   6     log scale x, y (f16x2)
//   7     log scale z, opacity (f16x2)
//   8     base colour r, g (f16x2)
//   9     base colour b, unused (f16x2)
//
// Draw entry (see gs_core::lod::DrawEntry): x = record index in its asset,
// y = instance (bits 0-19) | size boost code (20-27, scale x 2^(code / 32))
// | LOD level (28-31, finest = 0).

struct Instance {
    // asset -> world, relative to the anchor (globals.view_anchor)
    model: mat4x4<f32>,
    // its inverse: world (relative to the anchor) -> asset
    model_inv: mat4x4<f32>,
    // x = first record of the asset, y = first SH row, z = 1 if valid
    bases: vec4<u32>,
};

@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var<storage, read> splats0: array<u32>;
@group(0) @binding(2) var<storage, read> sh_rest: array<u32>;
@group(0) @binding(3) var<storage, read> instances: array<Instance>;
@group(0) @binding(4) var<storage, read> entries: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> projected: array<Projected>;
// Records are split over up to four pages so scenes larger than one storage
// binding (128 MB on some devices) still fit.
@group(0) @binding(6) var<storage, read> splats1: array<u32>;
@group(0) @binding(7) var<storage, read> splats2: array<u32>;
@group(0) @binding(8) var<storage, read> splats3: array<u32>;

const SPLAT_WORDS: u32 = 10u;
const NO_SH: u32 = 0xffffffffu;

// Loads the record at `index` within `page`; ok = false if out of range.
struct Record {
    w: array<u32, 10>,
    ok: bool,
};

fn load_record(page: u32, index: u32) -> Record {
    var r: Record;
    r.ok = false;
    let base = index * SPLAT_WORDS;
    switch (page) {
        case 0u: {
            if (base + SPLAT_WORDS <= arrayLength(&splats0)) {
                for (var k = 0u; k < SPLAT_WORDS; k = k + 1u) { r.w[k] = splats0[base + k]; }
                r.ok = true;
            }
        }
        case 1u: {
            if (base + SPLAT_WORDS <= arrayLength(&splats1)) {
                for (var k = 0u; k < SPLAT_WORDS; k = k + 1u) { r.w[k] = splats1[base + k]; }
                r.ok = true;
            }
        }
        case 2u: {
            if (base + SPLAT_WORDS <= arrayLength(&splats2)) {
                for (var k = 0u; k < SPLAT_WORDS; k = k + 1u) { r.w[k] = splats2[base + k]; }
                r.ok = true;
            }
        }
        default: {
            if (base + SPLAT_WORDS <= arrayLength(&splats3)) {
                for (var k = 0u; k < SPLAT_WORDS; k = k + 1u) { r.w[k] = splats3[base + k]; }
                r.ok = true;
            }
        }
    }
    return r;
}

const SH_C1: f32 = 0.4886025119029199;
const SH_C2_0: f32 = 1.0925484305920792;
const SH_C2_1: f32 = -1.0925484305920792;
const SH_C2_2: f32 = 0.31539156525252005;
const SH_C2_3: f32 = -1.0925484305920792;
const SH_C2_4: f32 = 0.5462742152960396;
const SH_C3_0: f32 = -0.5900435899266435;
const SH_C3_1: f32 = 2.890611442640554;
const SH_C3_2: f32 = -0.4570457994644658;
const SH_C3_3: f32 = 0.3731763325901154;
const SH_C3_4: f32 = -0.4570457994644658;
const SH_C3_5: f32 = 1.445305721320277;
const SH_C3_6: f32 = -0.5900435899266435;

// Debug colours for "colour by detail level" (finest first).
fn lod_color(slot: u32) -> vec3<f32> {
    switch (min(slot, 5u)) {
        case 0u: { return vec3<f32>(0.95, 0.25, 0.2); }
        case 1u: { return vec3<f32>(0.95, 0.65, 0.15); }
        case 2u: { return vec3<f32>(0.85, 0.9, 0.2); }
        case 3u: { return vec3<f32>(0.3, 0.85, 0.35); }
        case 4u: { return vec3<f32>(0.2, 0.6, 0.95); }
        default: { return vec3<f32>(0.65, 0.35, 0.95); }
    }
}

// Quaternion (w, x, y, z) to rotation matrix (columns).
fn quat_to_mat3(q: vec4<f32>) -> mat3x3<f32> {
    let w = q.x;
    let x = q.y;
    let y = q.z;
    let z = q.w;
    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)),
        vec3<f32>(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)),
        vec3<f32>(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)),
    );
}

// View-dependent colour offset from the non-DC coefficients.
// Layout per splat: coefficient-major, RGB interleaved, f16 pairs.
fn sh_rest_color(base: u32, degree: u32, dir: vec3<f32>) -> vec3<f32> {
    var v: array<f32, 46>;
    var values = 9u;
    if (degree == 2u) {
        values = 24u;
    } else if (degree >= 3u) {
        values = 45u;
    }
    let words = (values + 1u) / 2u;
    for (var w = 0u; w < words; w = w + 1u) {
        let p = unpack2x16float(sh_rest[base + w]);
        v[2u * w] = p.x;
        v[2u * w + 1u] = p.y;
    }
    let x = dir.x;
    let y = dir.y;
    let z = dir.z;
    var c = -SH_C1 * y * vec3<f32>(v[0], v[1], v[2])
        + SH_C1 * z * vec3<f32>(v[3], v[4], v[5])
        - SH_C1 * x * vec3<f32>(v[6], v[7], v[8]);
    if (degree >= 2u) {
        let xx = x * x;
        let yy = y * y;
        let zz = z * z;
        let xy = x * y;
        let yz = y * z;
        let xz = x * z;
        c = c + SH_C2_0 * xy * vec3<f32>(v[9], v[10], v[11])
            + SH_C2_1 * yz * vec3<f32>(v[12], v[13], v[14])
            + SH_C2_2 * (2.0 * zz - xx - yy) * vec3<f32>(v[15], v[16], v[17])
            + SH_C2_3 * xz * vec3<f32>(v[18], v[19], v[20])
            + SH_C2_4 * (xx - yy) * vec3<f32>(v[21], v[22], v[23]);
        if (degree >= 3u) {
            c = c + SH_C3_0 * y * (3.0 * xx - yy) * vec3<f32>(v[24], v[25], v[26])
                + SH_C3_1 * xy * z * vec3<f32>(v[27], v[28], v[29])
                + SH_C3_2 * y * (4.0 * zz - xx - yy) * vec3<f32>(v[30], v[31], v[32])
                + SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * vec3<f32>(v[33], v[34], v[35])
                + SH_C3_4 * x * (4.0 * zz - xx - yy) * vec3<f32>(v[36], v[37], v[38])
                + SH_C3_5 * z * (xx - yy) * vec3<f32>(v[39], v[40], v[41])
                + SH_C3_6 * x * (xx - 3.0 * yy) * vec3<f32>(v[42], v[43], v[44]);
        }
    }
    return c;
}

fn write_culled(i: u32) {
    projected[i] = Projected(vec4<f32>(0.0), vec4<u32>(0u));
}

@compute @workgroup_size(256)
fn preprocess(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let i = (wid.y * nwg.x + wid.x) * 256u + lid;
    if (i >= globals.counts.x) {
        return;
    }
    let flags = globals.counts.w;
    let entry = entries[i];
    let instance_index = entry.y & 0xfffffu;
    if (instance_index >= arrayLength(&instances)) {
        write_culled(i);
        return;
    }
    let inst = instances[instance_index];
    if (inst.bases.z == 0u) {
        write_culled(i);
        return;
    }
    let boost = exp2(f32((entry.y >> 20u) & 0xffu) / 32.0);
    let global = inst.bases.x + entry.x;
    let per_page = max(globals.pages.x, 1u);
    let rec = load_record(global / per_page, global % per_page);
    if (!rec.ok) {
        write_culled(i);
        return;
    }
    let w = rec.w;

    let scale_z_opacity = unpack2x16float(w[7]);
    let opacity = scale_z_opacity.y;
    // No fragment of this splat can pass the opacity cutoff.
    if (opacity < globals.style.x) {
        write_culled(i);
        return;
    }

    let pos = vec3<f32>(
        bitcast<f32>(w[0]),
        bitcast<f32>(w[1]),
        bitcast<f32>(w[2]),
    );
    let model_view = globals.view_anchor * inst.model;
    let t4 = model_view * vec4<f32>(pos, 1.0);
    let t = t4.xyz;
    let depth = -t.z;
    if (depth <= globals.misc.y) {
        write_culled(i);
        return;
    }
    let clip = globals.proj * t4;
    let ndc = clip.xyz / clip.w;

    // Covariance factor T = W * R * S, so that the view-space covariance is T * T^T.
    let q01 = unpack2x16float(w[4]);
    let q23 = unpack2x16float(w[5]);
    let rot = quat_to_mat3(normalize(vec4<f32>(q01.x, q01.y, q23.x, q23.y)));
    let scale_xy = unpack2x16float(w[6]);
    // Thinned (far, low-detail) splats are drawn larger to keep the coverage.
    var s = exp(vec3<f32>(scale_xy.x, scale_xy.y, scale_z_opacity.x)) * (globals.shape.x * boost);
    // Each one now stands for its neighbourhood, not for its own needle or
    // flake: the more thinned, the rounder (towards the geometric mean of the
    // two largest axes, which keeps the face-on area), so far copies read as
    // soft volumes instead of streaks. Fully round from 8x thinning.
    if (boost > 1.0) {
        let large = max(max(s.x, s.y), s.z);
        let middle = max(min(s.x, s.y), min(max(s.x, s.y), s.z));
        let round = clamp(log2(boost) / 3.0, 0.0, 1.0);
        s = mix(s, vec3<f32>(sqrt(large * middle)), round);
    }
    // De-spike: limit each axis to (max stretch x median axis) so needle-shaped
    // splats become disc-like; surface discs (max ~ median) are untouched.
    let max_stretch = globals.shape.y;
    if (max_stretch > 0.0) {
        let median = max(min(s.x, s.y), min(max(s.x, s.y), s.z));
        s = min(s, vec3<f32>(median * max_stretch));
    }
    let w3 = mat3x3<f32>(model_view[0].xyz, model_view[1].xyz, model_view[2].xyz);
    let wr = w3 * rot;
    let tm = mat3x3<f32>(wr[0] * s.x, wr[1] * s.y, wr[2] * s.z);

    // Jacobian of the perspective projection (camera looks down -Z, y up),
    // in pixels. Clamp x/z and y/z like the reference rasteriser so splats
    // just outside the frustum do not explode.
    let inv_z = 1.0 / depth;
    let tx = clamp(t.x, -globals.focal.z * depth, globals.focal.z * depth);
    let ty = clamp(t.y, -globals.focal.w * depth, globals.focal.w * depth);
    let j0 = vec3<f32>(globals.focal.x * inv_z, 0.0, globals.focal.x * tx * inv_z * inv_z);
    let j1 = vec3<f32>(0.0, globals.focal.y * inv_z, globals.focal.y * ty * inv_z * inv_z);
    let r0 = vec3<f32>(dot(j0, tm[0]), dot(j0, tm[1]), dot(j0, tm[2]));
    let r1 = vec3<f32>(dot(j1, tm[0]), dot(j1, tm[1]), dot(j1, tm[2]));

    // 2D covariance [[a, b], [b, c]] plus the 0.3 px low-pass filter.
    let a0 = dot(r0, r0);
    let bb = dot(r0, r1);
    let c0 = dot(r1, r1);
    let det_orig = a0 * c0 - bb * bb;
    let a = a0 + 0.3;
    let c = c0 + 0.3;
    let det = a * c - bb * bb;
    if (!(det > 0.0)) {
        write_culled(i);
        return;
    }
    var alpha = opacity;
    if (has_flag(flags, FLAG_AA_COMPENSATION)) {
        alpha = alpha * sqrt(max(det_orig / det, 0.0));
    }

    // Eigen-decomposition -> ellipse axes.
    let mid = 0.5 * (a + c);
    let radius = length(vec2<f32>(0.5 * (a - c), bb));
    let lambda1 = mid + radius;
    let lambda2 = max(mid - radius, 0.1);
    var dir1 = vec2<f32>(1.0, 0.0);
    if (abs(bb) > 1e-7 * (a + c)) {
        dir1 = normalize(vec2<f32>(bb, lambda1 - a));
    } else if (c > a) {
        dir1 = vec2<f32>(0.0, 1.0);
    }
    let dir2 = vec2<f32>(dir1.y, -dir1.x);
    // Quad half-extent: uv = +/-1 maps to 2*sqrt(2*lambda) px (~2.8 sigma).
    var r_major = 2.0 * sqrt(2.0 * lambda1);
    var r_minor = 2.0 * sqrt(2.0 * lambda2);
    let max_factor = globals.shape.w;
    if (max_factor > 0.0) {
        let limit = 2.0 * max_factor * min(1024.0, min(globals.viewport.x, globals.viewport.y));
        r_major = min(r_major, limit);
        r_minor = min(r_minor, limit);
    }

    // Off-screen cull (conservative, using the major radius).
    let r_ndc = r_major * 2.0 * globals.viewport.zw;
    if (abs(ndc.x) - r_ndc.x > 1.0 || abs(ndc.y) - r_ndc.y > 1.0) {
        write_culled(i);
        return;
    }
    var state = 1.0;
    // PlayCanvas minPixelSize = 2: tiny splats are dropped, not blended, which
    // keeps distant areas defined instead of mushy.
    if (has_flag(flags, FLAG_MIN_PIXEL_DISCARD) && r_major < 2.0) {
        state = 2.0;
    }

    // Colour: base (0.5 + C0 * dc) plus view-dependent SH, in asset space.
    let c01 = unpack2x16float(w[8]);
    let c2 = unpack2x16float(w[9]);
    var color = vec3<f32>(c01.x, c01.y, c2.x);
    let degree = globals.counts.y;
    let sh_row = w[3];
    if (degree > 0u && sh_row != NO_SH && has_flag(flags, FLAG_USE_SH)) {
        let camera_local = (inst.model_inv * vec4<f32>(globals.camera_anchor.xyz, 1.0)).xyz;
        let dir = normalize(pos - camera_local);
        color = color + sh_rest_color((inst.bases.y + sh_row) * globals.counts.z, degree, dir);
    }
    if (has_flag(flags, FLAG_LOD_COLORS)) {
        color = mix(color, lod_color(entry.y >> 28u), 0.75);
    }
    color = max(color, vec3<f32>(0.0));
    if (has_flag(flags, FLAG_LINEAR_OUTPUT)) {
        color = srgb_to_linear(color);
    }

    let to_ndc = 2.0 * globals.viewport.zw;
    let axis1 = dir1 * r_major * to_ndc;
    let axis2 = dir2 * r_minor * to_ndc;
    projected[i] = Projected(
        vec4<f32>(ndc.x, ndc.y, ndc.z, state),
        vec4<u32>(
            pack2x16float(axis1),
            pack2x16float(axis2),
            pack2x16float(color.rg),
            pack2x16float(vec2<f32>(color.b, alpha)),
        ),
    );
}
