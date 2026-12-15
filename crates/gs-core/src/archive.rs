//! File access for multi-file scenes (SOG): a zip archive (in memory or read
//! from disk on demand), or a folder on disk. Only what SOG bundles need:
//! stored and deflated entries, including zip64 archives.
//!
//! Sources are owned and thread-safe, so a streamed scene can keep one and
//! read more chunks later (see `crate::stream`).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use crate::LoadError;

/// A set of files addressed by relative paths with `/` separators.
pub trait FileSource: Send + Sync {
    fn read(&self, path: &str) -> Result<Vec<u8>, LoadError>;
}

/// Files in a folder.
pub struct DirSource {
    pub root: PathBuf,
}

impl FileSource for DirSource {
    fn read(&self, path: &str) -> Result<Vec<u8>, LoadError> {
        let p = self.root.join(path);
        std::fs::read(&p).map_err(|e| LoadError::Malformed(format!("{}: {e}", p.display())))
    }
}

#[derive(Clone, Copy, Debug)]
struct ZipEntry {
    method: u16,
    flags: u16,
    compressed: u64,
    uncompressed: u64,
    local_header: u64,
}

/// Where an archive's bytes live.
enum ZipData {
    Bytes(Arc<Vec<u8>>),
    /// Read from disk when needed (desktop), so a large archive is not held in memory.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    File(PathBuf),
}

impl ZipData {
    fn len(&self) -> Result<u64, LoadError> {
        match self {
            ZipData::Bytes(b) => Ok(b.len() as u64),
            ZipData::File(p) => Ok(std::fs::metadata(p)?.len()),
        }
    }

    fn read_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, LoadError> {
        match self {
            ZipData::Bytes(b) => b
                .get(offset as usize..offset as usize + len)
                .map(<[u8]>::to_vec)
                .ok_or_else(|| malformed("entry out of range")),
            ZipData::File(p) => {
                use std::io::{Read, Seek, SeekFrom};
                let mut f = std::fs::File::open(p)?;
                f.seek(SeekFrom::Start(offset))?;
                let mut buf = vec![0u8; len];
                f.read_exact(&mut buf)
                    .map_err(|_| malformed("entry out of range"))?;
                Ok(buf)
            }
        }
    }
}

/// A zip archive.
pub struct ZipSource {
    data: ZipData,
    entries: HashMap<String, ZipEntry>,
}

fn malformed(msg: &str) -> LoadError {
    LoadError::Malformed(format!("zip archive: {msg}"))
}

fn u16_at(d: &[u8], at: usize) -> Result<u16, LoadError> {
    d.get(at..at + 2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .ok_or_else(|| malformed("truncated"))
}

fn u32_at(d: &[u8], at: usize) -> Result<u32, LoadError> {
    d.get(at..at + 4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .ok_or_else(|| malformed("truncated"))
}

fn u64_at(d: &[u8], at: usize) -> Result<u64, LoadError> {
    Ok(u32_at(d, at)? as u64 | ((u32_at(d, at + 4)? as u64) << 32))
}

const EOCD: u32 = 0x0605_4b50;
const EOCD64_LOCATOR: u32 = 0x0706_4b50;
const EOCD64: u32 = 0x0606_4b50;
const CENTRAL: u32 = 0x0201_4b50;
const LOCAL: u32 = 0x0403_4b50;

impl ZipSource {
    /// True if the bytes start like a zip archive.
    pub fn looks_like_zip(data: &[u8]) -> bool {
        data.len() >= 4 && u32::from_le_bytes([data[0], data[1], data[2], data[3]]) == LOCAL
    }

    /// An archive held in memory.
    pub fn from_bytes(data: Arc<Vec<u8>>) -> Result<Self, LoadError> {
        Self::parse(ZipData::Bytes(data))
    }

    /// An archive on disk; entries are read when asked for.
    pub fn open(path: impl Into<PathBuf>) -> Result<Self, LoadError> {
        Self::parse(ZipData::File(path.into()))
    }

    fn parse(data: ZipData) -> Result<Self, LoadError> {
        // End of central directory: 22 bytes plus a comment of up to 64 KiB.
        let len = data.len()?;
        let tail_len = len.min(22 + 65_535) as usize;
        let tail_start = len - tail_len as u64;
        let tail = data.read_at(tail_start, tail_len)?;
        let eocd = (0..=tail.len().saturating_sub(22))
            .rev()
            .find(|&i| u32_at(&tail, i).ok() == Some(EOCD))
            .ok_or_else(|| malformed("no end-of-central-directory record"))?;
        let mut count = u16_at(&tail, eocd + 10)? as u64;
        let mut cd_size = u32_at(&tail, eocd + 12)? as u64;
        let mut cd_offset = u32_at(&tail, eocd + 16)? as u64;
        let eocd_abs = tail_start + eocd as u64;
        if (count == 0xffff || cd_size == 0xffff_ffff || cd_offset == 0xffff_ffff) && eocd_abs >= 20
        {
            let locator = data.read_at(eocd_abs - 20, 20)?;
            if u32_at(&locator, 0)? == EOCD64_LOCATOR {
                let at = u64_at(&locator, 8)?;
                let rec = data.read_at(at, 56)?;
                if u32_at(&rec, 0)? != EOCD64 {
                    return Err(malformed("bad zip64 end record"));
                }
                count = u64_at(&rec, 32)?;
                cd_size = u64_at(&rec, 40)?;
                cd_offset = u64_at(&rec, 48)?;
            }
        }
        if cd_offset.checked_add(cd_size).is_none_or(|e| e > len) {
            return Err(malformed("central directory out of range"));
        }
        let cd = data.read_at(cd_offset, cd_size as usize)?;
        let mut entries = HashMap::with_capacity(count.min(1 << 20) as usize);
        let mut at = 0usize;
        while at < cd.len() {
            if u32_at(&cd, at)? != CENTRAL {
                return Err(malformed("bad central directory entry"));
            }
            let flags = u16_at(&cd, at + 8)?;
            let method = u16_at(&cd, at + 10)?;
            let mut compressed = u32_at(&cd, at + 20)? as u64;
            let mut uncompressed = u32_at(&cd, at + 24)? as u64;
            let name_len = u16_at(&cd, at + 28)? as usize;
            let extra_len = u16_at(&cd, at + 30)? as usize;
            let comment_len = u16_at(&cd, at + 32)? as usize;
            let mut local_header = u32_at(&cd, at + 42)? as u64;
            let name_bytes = cd
                .get(at + 46..at + 46 + name_len)
                .ok_or_else(|| malformed("truncated name"))?;
            let name = String::from_utf8_lossy(name_bytes).replace('\\', "/");
            // Zip64 sizes and offset live in extra field 0x0001.
            let extra = cd
                .get(at + 46 + name_len..at + 46 + name_len + extra_len)
                .unwrap_or(&[]);
            let mut e = 0;
            while e + 4 <= extra.len() {
                let id = u16_at(extra, e)?;
                let size = u16_at(extra, e + 2)? as usize;
                if id == 0x0001 {
                    let mut f = e + 4;
                    if uncompressed == 0xffff_ffff {
                        uncompressed = u64_at(extra, f)?;
                        f += 8;
                    }
                    if compressed == 0xffff_ffff {
                        compressed = u64_at(extra, f)?;
                        f += 8;
                    }
                    if local_header == 0xffff_ffff {
                        local_header = u64_at(extra, f)?;
                    }
                }
                e += 4 + size;
            }
            if !name.ends_with('/') {
                entries.insert(
                    name,
                    ZipEntry {
                        method,
                        flags,
                        compressed,
                        uncompressed,
                        local_header,
                    },
                );
            }
            at += 46 + name_len + extra_len + comment_len;
        }
        Ok(Self { data, entries })
    }

    /// All file paths in the archive.
    pub fn paths(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(|s| s.as_str())
    }

    /// The shortest path whose file name is `name` (e.g. `lod-meta.json`).
    pub fn find(&self, name: &str) -> Option<String> {
        self.paths()
            .filter(|p| p.rsplit('/').next() == Some(name))
            .min_by_key(|p| (p.len(), p.to_string()))
            .map(str::to_string)
    }
}

impl FileSource for ZipSource {
    fn read(&self, path: &str) -> Result<Vec<u8>, LoadError> {
        let e = self
            .entries
            .get(path)
            .ok_or_else(|| LoadError::Malformed(format!("'{path}' is missing from the archive")))?;
        if e.flags & 1 != 0 {
            return Err(LoadError::Unsupported(format!(
                "'{path}' is encrypted in the archive"
            )));
        }
        let header = self.data.read_at(e.local_header, 30)?;
        if u32_at(&header, 0)? != LOCAL {
            return Err(malformed("bad local header"));
        }
        let start = e.local_header + 30 + u16_at(&header, 26)? as u64 + u16_at(&header, 28)? as u64;
        let raw = self.data.read_at(start, e.compressed as usize)?;
        match e.method {
            0 => Ok(raw),
            8 => miniz_oxide::inflate::decompress_to_vec_with_limit(
                &raw,
                e.uncompressed.max(1) as usize,
            )
            .map_err(|err| malformed(&format!("'{path}': {err}"))),
            m => Err(LoadError::Unsupported(format!(
                "'{path}' uses zip compression method {m} (only stored and deflate are supported)"
            ))),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Builds a small zip archive (stored or deflated entries) for tests.
    pub fn make_zip(files: &[(&str, &[u8], bool)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();
        for (name, data, deflate) in files {
            let body = if *deflate {
                miniz_oxide::deflate::compress_to_vec(data, 6)
            } else {
                data.to_vec()
            };
            let offset = out.len() as u32;
            let method: u16 = if *deflate { 8 } else { 0 };
            let header = |sig: u32, central: bool| {
                let mut h = Vec::new();
                h.extend_from_slice(&sig.to_le_bytes());
                if central {
                    h.extend_from_slice(&20u16.to_le_bytes());
                }
                h.extend_from_slice(&20u16.to_le_bytes());
                h.extend_from_slice(&0u16.to_le_bytes()); // flags
                h.extend_from_slice(&method.to_le_bytes());
                h.extend_from_slice(&[0; 4]); // time, date
                h.extend_from_slice(&0u32.to_le_bytes()); // crc (not checked)
                h.extend_from_slice(&(body.len() as u32).to_le_bytes());
                h.extend_from_slice(&(data.len() as u32).to_le_bytes());
                h.extend_from_slice(&(name.len() as u16).to_le_bytes());
                h.extend_from_slice(&0u16.to_le_bytes()); // extra
                if central {
                    h.extend_from_slice(&[0; 6]); // comment length, disk, internal attrs
                    h.extend_from_slice(&0u32.to_le_bytes()); // external attrs
                    h.extend_from_slice(&offset.to_le_bytes());
                }
                h.extend_from_slice(name.as_bytes());
                h
            };
            out.extend(header(LOCAL, false));
            out.extend_from_slice(&body);
            central.extend(header(CENTRAL, true));
        }
        let cd_offset = out.len() as u32;
        out.extend_from_slice(&central);
        out.extend_from_slice(&EOCD.to_le_bytes());
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&(files.len() as u16).to_le_bytes());
        out.extend_from_slice(&(files.len() as u16).to_le_bytes());
        out.extend_from_slice(&(central.len() as u32).to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn reads_stored_and_deflated_entries() {
        let big: Vec<u8> = (0..5000).map(|i| (i % 7) as u8).collect();
        let zip = make_zip(&[
            ("scene/lod-meta.json", b"{}", false),
            ("scene/0_0/meta.json", &big, true),
            ("meta.json", b"x", false),
        ]);
        assert!(ZipSource::looks_like_zip(&zip));
        let z = ZipSource::from_bytes(Arc::new(zip.clone())).unwrap();
        // The same archive read from disk.
        let dir = std::env::temp_dir().join(format!("gs-zip-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.zip");
        std::fs::write(&path, &zip).unwrap();
        let on_disk = ZipSource::open(&path).unwrap();
        assert_eq!(on_disk.read("scene/0_0/meta.json").unwrap(), big);
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(z.read("scene/lod-meta.json").unwrap(), b"{}");
        assert_eq!(z.read("scene/0_0/meta.json").unwrap(), big);
        assert_eq!(
            z.find("lod-meta.json").as_deref(),
            Some("scene/lod-meta.json")
        );
        assert_eq!(z.find("meta.json").as_deref(), Some("meta.json"));
        assert!(z.read("nope").is_err());
    }
}
