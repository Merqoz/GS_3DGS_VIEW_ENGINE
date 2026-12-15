//! File access for multi-file scenes (SOG): a zip archive held in memory, or
//! a folder on disk. Only what SOG bundles need: stored and deflated entries,
//! including zip64 archives.

use std::collections::HashMap;
use std::path::PathBuf;

use crate::LoadError;

/// A set of files addressed by relative paths with `/` separators.
pub trait FileSource: Sync {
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

/// A zip archive in memory.
pub struct ZipSource<'a> {
    data: &'a [u8],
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

impl<'a> ZipSource<'a> {
    /// True if the bytes start like a zip archive.
    pub fn looks_like_zip(data: &[u8]) -> bool {
        data.len() >= 4 && u32::from_le_bytes([data[0], data[1], data[2], data[3]]) == LOCAL
    }

    pub fn new(data: &'a [u8]) -> Result<Self, LoadError> {
        // End of central directory: 22 bytes plus a comment of up to 64 KiB.
        let lowest = data.len().saturating_sub(22 + 65_535);
        let eocd = (lowest..=data.len().saturating_sub(22))
            .rev()
            .find(|&i| u32_at(data, i).ok() == Some(EOCD))
            .ok_or_else(|| malformed("no end-of-central-directory record"))?;
        let mut count = u16_at(data, eocd + 10)? as u64;
        let mut cd_size = u32_at(data, eocd + 12)? as u64;
        let mut cd_offset = u32_at(data, eocd + 16)? as u64;
        if (count == 0xffff || cd_size == 0xffff_ffff || cd_offset == 0xffff_ffff)
            && eocd >= 20
            && u32_at(data, eocd - 20)? == EOCD64_LOCATOR
        {
            let at = u64_at(data, eocd - 20 + 8)? as usize;
            if u32_at(data, at)? != EOCD64 {
                return Err(malformed("bad zip64 end record"));
            }
            count = u64_at(data, at + 32)?;
            cd_size = u64_at(data, at + 40)?;
            cd_offset = u64_at(data, at + 48)?;
        }
        let end = cd_offset
            .checked_add(cd_size)
            .filter(|&e| e <= data.len() as u64)
            .ok_or_else(|| malformed("central directory out of range"))?;
        let mut entries = HashMap::with_capacity(count as usize);
        let mut at = cd_offset as usize;
        while (at as u64) < end {
            if u32_at(data, at)? != CENTRAL {
                return Err(malformed("bad central directory entry"));
            }
            let flags = u16_at(data, at + 8)?;
            let method = u16_at(data, at + 10)?;
            let mut compressed = u32_at(data, at + 20)? as u64;
            let mut uncompressed = u32_at(data, at + 24)? as u64;
            let name_len = u16_at(data, at + 28)? as usize;
            let extra_len = u16_at(data, at + 30)? as usize;
            let comment_len = u16_at(data, at + 32)? as usize;
            let mut local_header = u32_at(data, at + 42)? as u64;
            let name_bytes = data
                .get(at + 46..at + 46 + name_len)
                .ok_or_else(|| malformed("truncated name"))?;
            let name = String::from_utf8_lossy(name_bytes).replace('\\', "/");
            // Zip64 sizes and offset live in extra field 0x0001.
            let extra = data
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

impl FileSource for ZipSource<'_> {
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
        let lh = e.local_header as usize;
        if u32_at(self.data, lh)? != LOCAL {
            return Err(malformed("bad local header"));
        }
        let start =
            lh + 30 + u16_at(self.data, lh + 26)? as usize + u16_at(self.data, lh + 28)? as usize;
        let raw = self
            .data
            .get(start..start + e.compressed as usize)
            .ok_or_else(|| malformed("entry out of range"))?;
        match e.method {
            0 => Ok(raw.to_vec()),
            8 => {
                let out = miniz_oxide::inflate::decompress_to_vec_with_limit(
                    raw,
                    e.uncompressed.max(1) as usize,
                )
                .map_err(|err| malformed(&format!("'{path}': {err}")))?;
                Ok(out)
            }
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
        let z = ZipSource::new(&zip).unwrap();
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
