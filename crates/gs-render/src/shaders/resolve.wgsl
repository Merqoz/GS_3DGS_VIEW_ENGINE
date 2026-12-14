// Copies the offscreen image to the window (or a capture texture), applying
// exposure and the right colour encoding for the destination format.
//
// The offscreen texture always holds display-encoded (sRGB) values:
//  * web-exact tones: splats were blended directly in display space;
//  * classic tones: blended in linear space through an sRGB view, which the
//    hardware stores encoded.

struct ResolveParams {
    // linear-light multiplier, 2^EV
    exposure: f32,
    // 1 if the destination format is *Srgb (hardware encodes on write)
    dst_srgb: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: ResolveParams;

struct FsIn {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> FsIn {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    var o: FsIn;
    o.position = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    o.uv = uv;
    return o;
}

@fragment
fn fs_resolve(in: FsIn) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(src));
    let texel = vec2<i32>(clamp(in.uv * dims, vec2<f32>(0.0), dims - vec2<f32>(1.0)));
    var c = textureLoad(src, texel, 0).rgb;
    if (params.exposure != 1.0) {
        c = linear_to_srgb(srgb_to_linear(c) * params.exposure);
    }
    if (params.dst_srgb != 0u) {
        return vec4<f32>(srgb_to_linear(c), 1.0);
    }
    return vec4<f32>(c, 1.0);
}
