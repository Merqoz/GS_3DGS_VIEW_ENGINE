// Shared declarations for preprocess.wgsl and draw.wgsl.
// Only vec4 / mat4 members in uniforms: vec3 alignment rules differ between
// drivers (this bit the Blender addon on Intel GPUs).

struct Globals {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    // width, height, 1/width, 1/height (physical pixels)
    viewport: vec4<f32>,
    // fx, fy (pixels), x/z clamp, y/z clamp
    focal: vec4<f32>,
    // splat scale, de-spike max stretch (0 = off), sharpness, max size factor (0 = off)
    shape: vec4<f32>,
    // opacity cutoff, unused, point size (px), point min opacity
    style: vec4<f32>,
    // solid scale, near plane, unused, unused
    misc: vec4<f32>,
    // draw-list entries, SH degree to evaluate, SH words per row, flags
    counts: vec4<u32>,
    // records per splat page, page count, unused, unused
    pages: vec4<u32>,
    // view with the instance anchor added back; instance transforms are
    // relative to the anchor (see Instance in preprocess.wgsl)
    view_anchor: mat4x4<f32>,
    // camera position relative to the anchor
    camera_anchor: vec4<f32>,
};

const FLAG_NORMALIZED_KERNEL: u32 = 1u;
const FLAG_MIN_PIXEL_DISCARD: u32 = 2u;
const FLAG_ALPHA_CLIP: u32 = 4u;
const FLAG_AA_COMPENSATION: u32 = 8u;
const FLAG_LINEAR_OUTPUT: u32 = 16u;
const FLAG_USE_SH: u32 = 32u;
const FLAG_LOD_COLORS: u32 = 64u;

// Result of the preprocess pass, one per splat (in file order).
struct Projected {
    // ndc x, ndc y, ndc z, state: 0 = culled, 1 = visible, 2 = visible but
    // smaller than the minimum splat size (drawn by the point modes only)
    center: vec4<f32>,
    // axis 1 (f16x2), axis 2 (f16x2), colour rg (f16x2), colour b + alpha (f16x2)
    // Axes are ndc offsets of the quad corners (unit-circle uv = +/-1).
    packed: vec4<u32>,
};

fn has_flag(flags: u32, f: u32) -> bool {
    return (flags & f) != 0u;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let x = max(c, vec3<f32>(0.0));
    let lo = x / 12.92;
    let hi = pow((x + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, x <= vec3<f32>(0.04045));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let x = max(c, vec3<f32>(0.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}
