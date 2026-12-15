// Draw pass: one instanced quad (triangle strip, 4 vertices) per entry of
// the draw list, which preprocess wrote in draw order.
//
// * Splats: back to front, premultiplied alpha blending.
// * Points / Solid: opaque with a depth buffer (order does not matter).

@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var<storage, read> projected: array<Projected>;

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

const EXP4: f32 = 0.018315638888734;              // exp(-4)
const INV_ONE_MINUS_EXP4: f32 = 1.018657360363774; // 1 / (1 - exp(-4))

fn corner(vi: u32) -> vec2<f32> {
    return vec2<f32>(f32(vi & 1u) * 2.0 - 1.0, f32((vi >> 1u) & 1u) * 2.0 - 1.0);
}

fn hidden() -> VsOut {
    var o: VsOut;
    o.position = vec4<f32>(2.0, 2.0, 2.0, 1.0); // outside the clip volume
    o.uv = vec2<f32>(0.0);
    o.color = vec4<f32>(0.0);
    return o;
}

fn unpack_color(p: Projected) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(p.packed.z), unpack2x16float(p.packed.w));
}

// ---------------------------------------------------------------- splats ---

@vertex
fn vs_splat(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let p = projected[ii];
    if (p.center.w != 1.0) {
        return hidden();
    }
    let color = unpack_color(p);
    // Faint splats fade below 1/255 before the quad edge: shrink the quad to
    // where alpha * exp(-4 u^2) >= 1/255 (as PlayCanvas does). The same pixels
    // are drawn at a fraction of the fill rate.
    let visible = 255.0 * color.a;
    if (visible <= 1.0) {
        return hidden();
    }
    let reach = min(1.0, 0.5 * sqrt(log(visible)));
    let uv = corner(vi) * reach;
    let a1 = unpack2x16float(p.packed.x);
    let a2 = unpack2x16float(p.packed.y);
    var o: VsOut;
    o.position = vec4<f32>(p.center.xy + uv.x * a1 + uv.y * a2, p.center.z, 1.0);
    o.uv = uv;
    o.color = color;
    return o;
}

@fragment
fn fs_splat(in: VsOut) -> @location(0) vec4<f32> {
    let flags = globals.counts.w;
    let u2 = dot(in.uv, in.uv) * globals.shape.z;
    if (u2 > 1.0) {
        discard;
    }
    var alpha: f32;
    if (has_flag(flags, FLAG_NORMALIZED_KERNEL)) {
        // PlayCanvas-exact normalised Gaussian: exactly zero at the quad edge.
        alpha = (exp(-4.0 * u2) - EXP4) * INV_ONE_MINUS_EXP4 * in.color.a;
    } else {
        alpha = exp(-4.0 * u2) * in.color.a;
    }
    if (has_flag(flags, FLAG_ALPHA_CLIP) && alpha < 1.0 / 255.0) {
        discard;
    }
    if (alpha < globals.style.x) {
        discard;
    }
    return vec4<f32>(in.color.rgb * alpha, alpha);
}

// ---------------------------------------------------------------- points ---

@vertex
fn vs_points(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let p = projected[ii];
    let color = unpack_color(p);
    if (p.center.w == 0.0 || color.a < globals.style.w) {
        return hidden();
    }
    let uv = corner(vi);
    var o: VsOut;
    // style.z = point diameter in pixels -> half size in ndc = size / viewport.
    o.position = vec4<f32>(p.center.xy + uv * globals.style.z * globals.viewport.zw, p.center.z, 1.0);
    o.uv = uv;
    o.color = color;
    return o;
}

@fragment
fn fs_points(in: VsOut) -> @location(0) vec4<f32> {
    // Round points, except tiny ones where the circle would lose every pixel.
    if (globals.style.z > 2.5 && dot(in.uv, in.uv) > 1.0) {
        discard;
    }
    return vec4<f32>(in.color.rgb, 1.0);
}

// ----------------------------------------------------------------- solid ---

@vertex
fn vs_solid(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let p = projected[ii];
    let color = unpack_color(p);
    if (p.center.w == 0.0 || color.a < globals.style.w) {
        return hidden();
    }
    let uv = corner(vi);
    let a1 = unpack2x16float(p.packed.x);
    let a2 = unpack2x16float(p.packed.y);
    // Opaque core of each splat (misc.x of the full extent), at least ~1 px
    // so distant surfaces stay closed.
    let half_px = 0.5 * globals.viewport.xy;
    let s1 = max(globals.misc.x, 1.0 / max(length(a1 * half_px), 1e-6));
    let s2 = max(globals.misc.x, 1.0 / max(length(a2 * half_px), 1e-6));
    var o: VsOut;
    o.position = vec4<f32>(p.center.xy + uv.x * a1 * s1 + uv.y * a2 * s2, p.center.z, 1.0);
    o.uv = uv;
    o.color = color;
    return o;
}

@fragment
fn fs_solid(in: VsOut) -> @location(0) vec4<f32> {
    if (dot(in.uv, in.uv) > 1.0) {
        discard;
    }
    return vec4<f32>(in.color.rgb, 1.0);
}
