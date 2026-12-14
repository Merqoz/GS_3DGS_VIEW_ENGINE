//! PLY reader for 3D Gaussian Splatting models and plain point clouds, plus a
//! writer for the standard 3DGS layout.
//!
//! Supported: `binary_little_endian`, `binary_big_endian` and `ascii`.
//! A file counts as a Gaussian model when the vertex element has
//! `scale_0..2`, `rot_0..3` and `opacity`; otherwise it is loaded as a point
//! cloud (positions plus `red/green/blue` or `f_dc_*` colour if present).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;

use crate::LoadError;
use crate::cloud::{CloudKind, SplatCloud};
use crate::sh::{self, SH_C0};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scalar {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Scalar {
    fn parse(s: &str) -> Option<Scalar> {
        Some(match s {
            "char" | "int8" => Scalar::I8,
            "uchar" | "uint8" => Scalar::U8,
            "short" | "int16" => Scalar::I16,
            "ushort" | "uint16" => Scalar::U16,
            "int" | "int32" => Scalar::I32,
            "uint" | "uint32" => Scalar::U32,
            "float" | "float32" => Scalar::F32,
            "double" | "float64" => Scalar::F64,
            _ => return None,
        })
    }

    fn size(self) -> usize {
        match self {
            Scalar::I8 | Scalar::U8 => 1,
            Scalar::I16 | Scalar::U16 => 2,
            Scalar::I32 | Scalar::U32 | Scalar::F32 => 4,
            Scalar::F64 => 8,
        }
    }

    /// Reads one value from the start of `b` as f32.
    #[inline]
    fn read(self, b: &[u8], big_endian: bool) -> f32 {
        macro_rules! num {
            ($t:ty, $n:expr) => {{
                let mut a = [0u8; $n];
                a.copy_from_slice(&b[..$n]);
                if big_endian {
                    <$t>::from_be_bytes(a)
                } else {
                    <$t>::from_le_bytes(a)
                }
            }};
        }
        match self {
            Scalar::I8 => b[0] as i8 as f32,
            Scalar::U8 => b[0] as f32,
            Scalar::I16 => num!(i16, 2) as f32,
            Scalar::U16 => num!(u16, 2) as f32,
            Scalar::I32 => num!(i32, 4) as f32,
            Scalar::U32 => num!(u32, 4) as f32,
            Scalar::F32 => num!(f32, 4),
            Scalar::F64 => num!(f64, 8) as f32,
        }
    }
}

#[derive(Clone, Debug)]
struct Property {
    name: String,
    ty: Scalar,
    /// `Some((count type, item type))` for list properties.
    list: Option<(Scalar, Scalar)>,
}

#[derive(Clone, Debug)]
struct Element {
    name: String,
    count: usize,
    props: Vec<Property>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Ascii,
    BinaryLe,
    BinaryBe,
}

#[derive(Debug)]
struct Header {
    format: Format,
    elements: Vec<Element>,
}

fn malformed(msg: impl Into<String>) -> LoadError {
    LoadError::Malformed(msg.into())
}

fn parse_header<R: BufRead>(r: &mut R) -> Result<Header, LoadError> {
    let mut line = String::new();
    let mut read_line = |line: &mut String| -> Result<bool, LoadError> {
        line.clear();
        Ok(r.read_line(line)? > 0)
    };

    if !read_line(&mut line)? || line.trim_end() != "ply" {
        return Err(LoadError::NotPly);
    }

    let mut format = None;
    let mut elements: Vec<Element> = Vec::new();
    loop {
        if !read_line(&mut line)? {
            return Err(malformed("header ended without 'end_header'"));
        }
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("format") => {
                format = Some(match parts.next() {
                    Some("ascii") => Format::Ascii,
                    Some("binary_little_endian") => Format::BinaryLe,
                    Some("binary_big_endian") => Format::BinaryBe,
                    other => return Err(malformed(format!("unknown PLY format {other:?}"))),
                });
            }
            Some("element") => {
                let name = parts
                    .next()
                    .ok_or_else(|| malformed("element without name"))?;
                let count = parts
                    .next()
                    .and_then(|c| c.parse::<usize>().ok())
                    .ok_or_else(|| malformed("element without count"))?;
                elements.push(Element {
                    name: name.to_string(),
                    count,
                    props: Vec::new(),
                });
            }
            Some("property") => {
                let el = elements
                    .last_mut()
                    .ok_or_else(|| malformed("property before any element"))?;
                let first = parts.next().ok_or_else(|| malformed("empty property"))?;
                let prop = if first == "list" {
                    let ct = parts.next().and_then(Scalar::parse);
                    let it = parts.next().and_then(Scalar::parse);
                    let name = parts.next();
                    match (ct, it, name) {
                        (Some(ct), Some(it), Some(name)) => Property {
                            name: name.to_string(),
                            ty: it,
                            list: Some((ct, it)),
                        },
                        _ => return Err(malformed("bad list property")),
                    }
                } else {
                    let ty = Scalar::parse(first)
                        .ok_or_else(|| malformed(format!("unknown property type '{first}'")))?;
                    let name = parts
                        .next()
                        .ok_or_else(|| malformed("property without name"))?;
                    Property {
                        name: name.to_string(),
                        ty,
                        list: None,
                    }
                };
                el.props.push(prop);
            }
            Some("end_header") => break,
            // comment, obj_info and blank lines
            _ => {}
        }
    }
    let format = format.ok_or_else(|| malformed("missing 'format' line"))?;
    Ok(Header { format, elements })
}

/// Which source columns feed which splat attribute.
struct Columns {
    xyz: [usize; 3],
    f_dc: Option<[usize; 3]>,
    rgb: Option<([usize; 3], bool)>, // (columns, values are 0..255 integers)
    alpha: Option<(usize, bool)>,
    opacity: Option<usize>,
    scale: Option<[usize; 3]>,
    rot: Option<[usize; 4]>,
    f_rest: Vec<usize>,
}

impl Columns {
    fn find(props: &[Property]) -> Result<Columns, LoadError> {
        let index: HashMap<&str, usize> = props
            .iter()
            .enumerate()
            .map(|(i, p)| (p.name.as_str(), i))
            .collect();
        let get = |n: &str| index.get(n).copied();
        let get3 = |a: &str, b: &str, c: &str| Some([get(a)?, get(b)?, get(c)?]);

        let xyz = get3("x", "y", "z")
            .ok_or_else(|| LoadError::Unsupported("PLY vertices have no x/y/z".into()))?;
        let rgb = get3("red", "green", "blue")
            .or_else(|| get3("r", "g", "b"))
            .or_else(|| get3("diffuse_red", "diffuse_green", "diffuse_blue"))
            .map(|cols| {
                let integer = !matches!(props[cols[0]].ty, Scalar::F32 | Scalar::F64);
                (cols, integer)
            });
        let alpha = get("alpha").map(|c| {
            let integer = !matches!(props[c].ty, Scalar::F32 | Scalar::F64);
            (c, integer)
        });
        let mut f_rest = Vec::new();
        while let Some(c) = get(&format!("f_rest_{}", f_rest.len())) {
            f_rest.push(c);
        }
        Ok(Columns {
            xyz,
            f_dc: get3("f_dc_0", "f_dc_1", "f_dc_2"),
            rgb,
            alpha,
            opacity: get("opacity"),
            scale: get3("scale_0", "scale_1", "scale_2"),
            rot: (|| Some([get("rot_0")?, get("rot_1")?, get("rot_2")?, get("rot_3")?]))(),
            f_rest,
        })
    }

    fn is_gaussian(&self) -> bool {
        self.scale.is_some() && self.rot.is_some() && self.opacity.is_some()
    }
}

/// Builds a [`SplatCloud`] row by row.
struct Builder {
    cols: Columns,
    kind: CloudKind,
    degree: u8,
    /// f_rest values per channel in the file.
    file_per_channel: usize,
    cloud: SplatCloud,
}

impl Builder {
    fn new(cols: Columns, count: usize) -> Builder {
        let kind = if cols.is_gaussian() {
            CloudKind::Gaussian
        } else {
            CloudKind::PointCloud
        };
        let file_per_channel = if kind == CloudKind::Gaussian {
            cols.f_rest.len() / 3
        } else {
            0
        };
        let degree = sh::degree_for_rest_coeffs(file_per_channel);
        let stride = sh::rest_coeffs(degree) * 3;
        let cloud = SplatCloud {
            kind,
            positions: Vec::with_capacity(count),
            log_scales: Vec::with_capacity(count),
            rotations: Vec::with_capacity(count),
            opacities: Vec::with_capacity(count),
            colors: Vec::with_capacity(count),
            sh_degree: degree,
            sh_rest: Vec::with_capacity(count * stride),
        };
        Builder {
            cols,
            kind,
            degree,
            file_per_channel,
            cloud,
        }
    }

    /// Adds one vertex; `v(column)` returns that column's value.
    #[inline]
    fn push(&mut self, v: impl Fn(usize) -> f32) {
        let c = &self.cols;
        let cloud = &mut self.cloud;
        cloud.positions.push(c.xyz.map(&v));

        let color = if let Some(dc) = c.f_dc {
            dc.map(|i| 0.5 + SH_C0 * v(i))
        } else if let Some((rgb, integer)) = c.rgb {
            rgb.map(|i| if integer { v(i) / 255.0 } else { v(i) })
        } else {
            [0.8, 0.8, 0.8]
        };
        cloud.colors.push(color);

        match self.kind {
            CloudKind::Gaussian => {
                let raw = v(c.opacity.unwrap_or(0));
                cloud.opacities.push(1.0 / (1.0 + (-raw).exp()));
                cloud.log_scales.push(c.scale.unwrap_or([0; 3]).map(&v));
                let q = c.rot.unwrap_or([0; 4]).map(&v);
                cloud.rotations.push(normalize_quat(q));
                // File layout is channel-major (all R, then G, then B);
                // ours is coefficient-major with interleaved RGB.
                let keep = sh::rest_coeffs(self.degree);
                for k in 0..keep {
                    for ch in 0..3 {
                        cloud
                            .sh_rest
                            .push(v(c.f_rest[ch * self.file_per_channel + k]));
                    }
                }
            }
            CloudKind::PointCloud => {
                let alpha = match c.alpha {
                    Some((i, true)) => v(i) / 255.0,
                    Some((i, false)) => v(i),
                    None => 1.0,
                };
                cloud.opacities.push(alpha.clamp(0.0, 1.0));
                cloud.rotations.push([1.0, 0.0, 0.0, 0.0]);
                cloud.log_scales.push([0.0; 3]); // filled in by `finish`
            }
        }
    }

    fn finish(mut self) -> Result<SplatCloud, LoadError> {
        if self.kind == CloudKind::PointCloud {
            // Give points a round footprint a bit larger than half their spacing
            // so surfaces close up in splat mode.
            let s = (self.cloud.estimate_spacing() * 0.6).ln();
            for ls in &mut self.cloud.log_scales {
                *ls = [s; 3];
            }
        }
        self.cloud.validate().map_err(malformed)?;
        Ok(self.cloud)
    }
}

fn normalize_quat(q: [f32; 4]) -> [f32; 4] {
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len > 1e-12 && len.is_finite() {
        q.map(|c| c / len)
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

/// Loads a PLY file from disk.
pub fn load_ply(path: &Path, progress: &dyn Fn(f32)) -> Result<SplatCloud, LoadError> {
    let file = File::open(path)?;
    read_ply(BufReader::with_capacity(1 << 20, file), progress)
}

/// Reads a PLY file from any buffered reader.
pub fn read_ply<R: BufRead>(mut r: R, progress: &dyn Fn(f32)) -> Result<SplatCloud, LoadError> {
    let header = parse_header(&mut r)?;

    if header.elements.iter().any(|e| e.name == "chunk")
        || header
            .elements
            .iter()
            .any(|e| e.props.iter().any(|p| p.name == "packed_position"))
    {
        return Err(LoadError::Unsupported(
            "this is a compressed PLY (SuperSplat / PlayCanvas). Export it as an \
             uncompressed .ply for now; compressed support is on the roadmap"
                .into(),
        ));
    }

    let vertex_idx = header
        .elements
        .iter()
        .position(|e| e.name == "vertex")
        .ok_or_else(|| LoadError::Unsupported("PLY has no 'vertex' element".into()))?;

    match header.format {
        Format::Ascii => read_ascii(r, &header, vertex_idx, progress),
        Format::BinaryLe | Format::BinaryBe => read_binary(
            r,
            &header,
            vertex_idx,
            header.format == Format::BinaryBe,
            progress,
        ),
    }
}

fn read_binary<R: Read>(
    mut r: R,
    header: &Header,
    vertex_idx: usize,
    big_endian: bool,
    progress: &dyn Fn(f32),
) -> Result<SplatCloud, LoadError> {
    // Skip any (fixed-size) elements stored before the vertices.
    for el in &header.elements[..vertex_idx] {
        if el.props.iter().any(|p| p.list.is_some()) {
            return Err(LoadError::Unsupported(format!(
                "element '{}' with list properties precedes the vertices",
                el.name
            )));
        }
        let bytes = el.count as u64 * el.props.iter().map(|p| p.ty.size() as u64).sum::<u64>();
        std::io::copy(&mut (&mut r).take(bytes), &mut std::io::sink())?;
    }

    let vertex = &header.elements[vertex_idx];
    if vertex.props.iter().any(|p| p.list.is_some()) {
        return Err(LoadError::Unsupported(
            "list properties on vertices are not supported".into(),
        ));
    }
    let mut offsets = Vec::with_capacity(vertex.props.len());
    let mut stride = 0usize;
    for p in &vertex.props {
        offsets.push(stride);
        stride += p.ty.size();
    }
    let types: Vec<Scalar> = vertex.props.iter().map(|p| p.ty).collect();
    let cols = Columns::find(&vertex.props)?;
    let mut builder = Builder::new(cols, vertex.count);

    const ROWS_PER_CHUNK: usize = 1 << 15;
    let mut buf = vec![0u8; ROWS_PER_CHUNK * stride];
    let mut done = 0usize;
    while done < vertex.count {
        let rows = (vertex.count - done).min(ROWS_PER_CHUNK);
        let chunk = &mut buf[..rows * stride];
        r.read_exact(chunk).map_err(|e| {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                malformed(format!(
                    "file ends after {done} of {} vertices",
                    vertex.count
                ))
            } else {
                LoadError::Io(e)
            }
        })?;
        for row in chunk.chunks_exact(stride) {
            builder.push(|c| types[c].read(&row[offsets[c]..], big_endian));
        }
        done += rows;
        progress(done as f32 / vertex.count.max(1) as f32);
    }
    builder.finish()
}

fn read_ascii<R: BufRead>(
    r: R,
    header: &Header,
    vertex_idx: usize,
    progress: &dyn Fn(f32),
) -> Result<SplatCloud, LoadError> {
    let mut lines = r.lines();
    // Each element instance is one line in ASCII PLY.
    for el in &header.elements[..vertex_idx] {
        for _ in 0..el.count {
            lines
                .next()
                .ok_or_else(|| malformed("file ends before the vertices"))??;
        }
    }
    let vertex = &header.elements[vertex_idx];
    let cols = Columns::find(&vertex.props)?;
    let mut builder = Builder::new(cols, vertex.count);
    let mut values = vec![0f32; vertex.props.len()];
    for i in 0..vertex.count {
        let line = lines
            .next()
            .ok_or_else(|| malformed(format!("file ends after {i} vertices")))??;
        let mut tokens = line.split_whitespace();
        for (slot, prop) in values.iter_mut().zip(&vertex.props) {
            let mut next = || -> Result<f32, LoadError> {
                tokens
                    .next()
                    .and_then(|t| t.parse::<f64>().ok())
                    .map(|v| v as f32)
                    .ok_or_else(|| malformed(format!("bad value on vertex line {}", i + 1)))
            };
            if prop.list.is_some() {
                let n = next()? as usize;
                for _ in 0..n {
                    next()?;
                }
                *slot = 0.0;
            } else {
                *slot = next()?;
            }
        }
        builder.push(|c| values[c]);
        if i % 65536 == 0 {
            progress(i as f32 / vertex.count.max(1) as f32);
        }
    }
    progress(1.0);
    builder.finish()
}

/// Writes a cloud in the standard 3DGS binary PLY layout (the same layout
/// the original training code, SuperSplat and most tools read and write).
pub fn write_ply<W: Write>(cloud: &SplatCloud, mut w: W) -> std::io::Result<()> {
    let per_channel = sh::rest_coeffs(cloud.sh_degree);
    let mut header = String::new();
    header.push_str("ply\nformat binary_little_endian 1.0\n");
    header.push_str(&format!("element vertex {}\n", cloud.len()));
    let mut names: Vec<String> = [
        "x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    names.extend((0..per_channel * 3).map(|i| format!("f_rest_{i}")));
    names.extend(
        [
            "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
        ]
        .iter()
        .map(|s| s.to_string()),
    );
    for n in &names {
        header.push_str(&format!("property float {n}\n"));
    }
    header.push_str("end_header\n");
    w.write_all(header.as_bytes())?;

    let mut row: Vec<f32> = Vec::with_capacity(names.len());
    let mut bytes: Vec<u8> = Vec::with_capacity(names.len() * 4);
    for i in 0..cloud.len() {
        row.clear();
        row.extend_from_slice(&cloud.positions[i]);
        row.extend_from_slice(&[0.0, 0.0, 0.0]);
        row.extend(cloud.colors[i].iter().map(|c| (c - 0.5) / SH_C0));
        let rest = cloud.sh_rest_of(i);
        for ch in 0..3 {
            for k in 0..per_channel {
                row.push(rest[3 * k + ch]);
            }
        }
        let a = cloud.opacities[i].clamp(1e-6, 1.0 - 1e-6);
        row.push((a / (1.0 - a)).ln());
        row.extend_from_slice(&cloud.log_scales[i]);
        row.extend_from_slice(&cloud.rotations[i]);
        bytes.clear();
        for v in &row {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&bytes)?;
    }
    w.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthetic;

    #[test]
    fn gaussian_round_trip_keeps_every_attribute() {
        let cloud = synthetic::demo_scene();
        assert!(cloud.sh_degree > 0);
        let mut bytes = Vec::new();
        write_ply(&cloud, &mut bytes).unwrap();
        let back = read_ply(&bytes[..], &|_| {}).unwrap();

        assert_eq!(back.kind, CloudKind::Gaussian);
        assert_eq!(back.len(), cloud.len());
        assert_eq!(back.sh_degree, cloud.sh_degree);
        for i in (0..cloud.len()).step_by(97) {
            assert_eq!(back.positions[i], cloud.positions[i]);
            assert_eq!(back.log_scales[i], cloud.log_scales[i]);
            for k in 0..4 {
                assert!((back.rotations[i][k] - cloud.rotations[i][k]).abs() < 1e-5);
            }
            assert!((back.opacities[i] - cloud.opacities[i]).abs() < 1e-4);
            for k in 0..3 {
                assert!((back.colors[i][k] - cloud.colors[i][k]).abs() < 1e-5);
            }
            assert_eq!(back.sh_rest_of(i), cloud.sh_rest_of(i));
        }
    }

    #[test]
    fn sh_channel_major_file_layout_is_transposed() {
        // One splat, degree 1: file stores R0 R1 R2 G0 G1 G2 B0 B1 B2.
        let text = "ply\nformat ascii 1.0\nelement vertex 1\n\
            property float x\nproperty float y\nproperty float z\n\
            property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n\
            property float f_rest_0\nproperty float f_rest_1\nproperty float f_rest_2\n\
            property float f_rest_3\nproperty float f_rest_4\nproperty float f_rest_5\n\
            property float f_rest_6\nproperty float f_rest_7\nproperty float f_rest_8\n\
            property float opacity\nproperty float scale_0\nproperty float scale_1\n\
            property float scale_2\nproperty float rot_0\nproperty float rot_1\n\
            property float rot_2\nproperty float rot_3\nend_header\n\
            1 2 3 0 0 0 10 11 12 20 21 22 30 31 32 0 -1 -2 -3 2 0 0 0\n";
        let c = read_ply(text.as_bytes(), &|_| {}).unwrap();
        assert_eq!(c.sh_degree, 1);
        assert_eq!(
            c.sh_rest,
            vec![10.0, 20.0, 30.0, 11.0, 21.0, 31.0, 12.0, 22.0, 32.0]
        );
        assert_eq!(c.rotations[0], [1.0, 0.0, 0.0, 0.0]);
        assert!((c.opacities[0] - 0.5).abs() < 1e-6);
        assert_eq!(c.log_scales[0], [-1.0, -2.0, -3.0]);
        assert!((c.colors[0][0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn plain_point_cloud_gets_colours_and_round_splats() {
        let text = "ply\nformat ascii 1.0\ncomment from a scanner\nelement vertex 4\n\
            property float x\nproperty float y\nproperty float z\n\
            property uchar red\nproperty uchar green\nproperty uchar blue\n\
            element face 0\nproperty list uchar int vertex_indices\nend_header\n\
            0 0 0 255 0 0\n1 0 0 0 255 0\n0 1 0 0 0 255\n1 1 0 255 255 255\n";
        let c = read_ply(text.as_bytes(), &|_| {}).unwrap();
        assert_eq!(c.kind, CloudKind::PointCloud);
        assert_eq!(c.len(), 4);
        assert_eq!(c.colors[0], [1.0, 0.0, 0.0]);
        assert_eq!(c.colors[3], [1.0, 1.0, 1.0]);
        assert_eq!(c.opacities, vec![1.0; 4]);
        let s = c.log_scales[0][0].exp();
        assert!(s > 0.0 && s < 1.0, "scale {s}");
        assert_eq!(c.sh_degree, 0);
    }

    #[test]
    fn big_endian_binary_point_cloud() {
        let mut data = b"ply\nformat binary_big_endian 1.0\nelement vertex 2\n\
            property double x\nproperty double y\nproperty double z\nend_header\n"
            .to_vec();
        for v in [1.0f64, 2.0, 3.0, -1.0, -2.0, -3.0] {
            data.extend_from_slice(&v.to_be_bytes());
        }
        let c = read_ply(&data[..], &|_| {}).unwrap();
        assert_eq!(c.positions, vec![[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]]);
    }

    #[test]
    fn truncated_file_is_reported() {
        let mut bytes = Vec::new();
        write_ply(&synthetic::demo_scene(), &mut bytes).unwrap();
        bytes.truncate(bytes.len() - 100);
        let err = read_ply(&bytes[..], &|_| {}).unwrap_err();
        assert!(matches!(err, LoadError::Malformed(_)), "{err}");
    }

    #[test]
    fn compressed_ply_gives_a_clear_message() {
        let text = "ply\nformat binary_little_endian 1.0\nelement chunk 1\n\
            property float min_x\nelement vertex 1\nproperty uint packed_position\nend_header\n";
        let err = read_ply(text.as_bytes(), &|_| {}).unwrap_err();
        assert!(err.to_string().contains("compressed"), "{err}");
    }
}
