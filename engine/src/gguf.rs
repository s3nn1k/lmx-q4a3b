use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

const MAGIC: u32 = 0x4655_4747;
const MAX_STRING: u64 = 8 << 20;
const MAX_ARRAY: u64 = 16_000_000;
const MAX_KV: u64 = 100_000;
const MAX_TENSORS: u64 = 1_000_000;
const MAX_DIMS: u32 = 4;

#[derive(Clone, Debug)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match *self {
            Value::U8(v) => v as u64,
            Value::U16(v) => v as u64,
            Value::U32(v) => v as u64,
            Value::U64(v) => v,
            Value::I8(v) if v >= 0 => v as u64,
            Value::I16(v) if v >= 0 => v as u64,
            Value::I32(v) if v >= 0 => v as u64,
            Value::I64(v) if v >= 0 => v as u64,
            Value::Bool(b) => b as u64,
            _ => return None,
        })
    }
    pub fn as_i64(&self) -> Option<i64> {
        Some(match *self {
            Value::I8(v) => v as i64,
            Value::I16(v) => v as i64,
            Value::I32(v) => v as i64,
            Value::I64(v) => v,
            Value::U8(v) => v as i64,
            Value::U16(v) => v as i64,
            Value::U32(v) => v as i64,
            Value::U64(v) => i64::try_from(v).ok()?,
            _ => return None,
        })
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            _ => self.as_i64().map(|v| v as f64),
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        match self {
            Value::Arr(a) => Some(a),
            _ => None,
        }
    }
}

pub const TYPES: &[(u32, &str, u64, u64)] = &[
    (0, "F32", 1, 4),
    (1, "F16", 1, 2),
    (2, "Q4_0", 32, 18),
    (3, "Q4_1", 32, 20),
    (6, "Q5_0", 32, 22),
    (7, "Q5_1", 32, 24),
    (8, "Q8_0", 32, 34),
    (9, "Q8_1", 32, 36),
    (10, "Q2_K", 256, 84),
    (11, "Q3_K", 256, 110),
    (12, "Q4_K", 256, 144),
    (13, "Q5_K", 256, 176),
    (14, "Q6_K", 256, 210),
    (15, "Q8_K", 256, 292),
    (16, "IQ2_XXS", 256, 66),
    (17, "IQ2_XS", 256, 74),
    (18, "IQ3_XXS", 256, 98),
    (19, "IQ1_S", 256, 50),
    (20, "IQ4_NL", 32, 18),
    (21, "IQ3_S", 256, 110),
    (22, "IQ2_S", 256, 82),
    (23, "IQ4_XS", 256, 136),
    (24, "I8", 1, 1),
    (25, "I16", 1, 2),
    (26, "I32", 1, 4),
    (27, "I64", 1, 8),
    (28, "F64", 1, 8),
    (29, "IQ1_M", 256, 56),
    (30, "BF16", 1, 2),
    (39, "MXFP4", 32, 17),
];

pub fn type_info(id: u32) -> Option<(&'static str, u64, u64)> {
    TYPES.iter().find(|t| t.0 == id).map(|t| (t.1, t.2, t.3))
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
    pub n_elements: u64,
    pub n_bytes: u64,
}

impl TensorInfo {
    pub fn type_name(&self) -> &'static str {
        type_info(self.ggml_type).map(|t| t.0).unwrap_or("?")
    }
}

#[derive(Debug)]
pub struct Gguf {
    pub path: PathBuf,
    pub kv: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
    pub data_offset: u64,
    pub complete: bool,
}

struct Rd<R: Read> {
    r: R,
    pos: u64,
}

impl<R: Read> Rd<R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let mut b = [0u8; N];
        self.r.read_exact(&mut b).map_err(|e| format!("truncated GGUF header at byte {}: {e}", self.pos))?;
        self.pos += N as u64;
        Ok(b)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.bytes::<1>()?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.bytes()?))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.u64()?;
        if n > MAX_STRING {
            return Err(format!("string of {n} bytes exceeds limit at byte {}", self.pos));
        }
        let mut buf = vec![0u8; n as usize];
        self.r.read_exact(&mut buf).map_err(|e| format!("truncated string at byte {}: {e}", self.pos))?;
        self.pos += n;
        Ok(String::from_utf8(buf).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
    }
    fn value(&mut self, ty: u32, depth: u32) -> Result<Value, String> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.string()?),
            9 => {
                if depth > 2 {
                    return Err("nested arrays too deep".into());
                }
                let et = self.u32()?;
                let n = self.u64()?;
                if n > MAX_ARRAY {
                    return Err(format!("array of {n} elements exceeds limit"));
                }
                let mut v = Vec::with_capacity(n.min(1 << 20) as usize);
                for _ in 0..n {
                    v.push(self.value(et, depth + 1)?);
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            t => return Err(format!("unknown metadata value type {t}")),
        })
    }
}

impl Gguf {
    pub fn open(path: impl AsRef<Path>) -> Result<Gguf, String> {
        let path = path.as_ref().to_path_buf();
        let f = File::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let file_len = f.metadata().map_err(|e| e.to_string())?.len();
        let mut rd = Rd { r: BufReader::with_capacity(1 << 20, f), pos: 0 };

        if rd.u32()? != MAGIC {
            return Err(format!("{} is not a GGUF file", path.display()));
        }
        let version = rd.u32()?;
        if !(2..=3).contains(&version) {
            return Err(format!("unsupported GGUF version {version}"));
        }
        let n_tensors = rd.u64()?;
        let n_kv = rd.u64()?;
        if n_tensors > MAX_TENSORS || n_kv > MAX_KV {
            return Err(format!("implausible counts: {n_tensors} tensors, {n_kv} metadata entries"));
        }

        let mut kv = Vec::with_capacity(n_kv as usize);
        for _ in 0..n_kv {
            let key = rd.string()?;
            let ty = rd.u32()?;
            let val = rd.value(ty, 0)?;
            kv.push((key, val));
        }

        let alignment = kv
            .iter()
            .find(|(k, _)| k == "general.alignment")
            .and_then(|(_, v)| v.as_u64())
            .unwrap_or(32);
        if alignment == 0 || !alignment.is_power_of_two() || alignment > 1 << 20 {
            return Err(format!("invalid alignment {alignment}"));
        }

        let mut tensors = Vec::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = rd.string()?;
            if name.len() > 256 {
                return Err("tensor name too long".into());
            }
            let n_dims = rd.u32()?;
            if n_dims == 0 || n_dims > MAX_DIMS {
                return Err(format!("tensor {name}: {n_dims} dimensions"));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(rd.u64()?);
            }
            let ggml_type = rd.u32()?;
            let offset = rd.u64()?;
            let (tname, blk, bsz) = type_info(ggml_type).ok_or(format!("tensor {name}: unknown type {ggml_type}"))?;
            let n_elements = dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).ok_or(format!("tensor {name}: element count overflows"))?;
            if dims[0] % blk != 0 {
                return Err(format!("tensor {name}: row of {} not a multiple of {tname} block {blk}", dims[0]));
            }
            let n_bytes = (n_elements / blk).checked_mul(bsz).ok_or(format!("tensor {name}: size overflows"))?;
            if offset % alignment != 0 {
                return Err(format!("tensor {name}: misaligned offset {offset}"));
            }
            tensors.push(TensorInfo { name, dims, ggml_type, offset, n_elements, n_bytes });
        }

        let data_offset = rd.pos.checked_add(alignment - 1).ok_or("overflow")? / alignment * alignment;
        let mut complete = true;
        for t in &tensors {
            let end = data_offset.checked_add(t.offset).and_then(|o| o.checked_add(t.n_bytes)).ok_or(format!("tensor {}: offset overflows", t.name))?;
            if end > file_len {
                complete = false;
            }
        }
        let mut spans: Vec<(u64, u64, &str)> = tensors.iter().map(|t| (t.offset, t.offset + t.n_bytes, t.name.as_str())).collect();
        spans.sort_unstable();
        for w in spans.windows(2) {
            if w[1].0 < w[0].1 {
                return Err(format!("tensors {} and {} overlap", w[0].2, w[1].2));
            }
        }

        Ok(Gguf { path, kv, tensors, data_offset, complete })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.kv.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Value::as_str)
    }

    pub fn u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(Value::as_u64)
    }
}

pub struct Model {
    pub shards: Vec<Gguf>,
    pub missing: Vec<PathBuf>,
}

impl Model {
    pub fn open(path: impl AsRef<Path>) -> Result<Model, String> {
        let path = path.as_ref();
        let name = path.file_name().and_then(|n| n.to_str()).ok_or("bad path")?;
        let shard_paths: Vec<PathBuf> = match split_pattern(name) {
            Some((prefix, total, suffix)) => (1..=total).map(|i| path.with_file_name(format!("{prefix}{i:05}-of-{total:05}{suffix}"))).collect(),
            None => vec![path.to_path_buf()],
        };
        let mut shards = Vec::new();
        let mut missing = Vec::new();
        for p in shard_paths {
            let part = PathBuf::from(format!("{}.part", p.display()));
            if p.exists() {
                shards.push(Gguf::open(&p)?);
            } else if part.exists() {
                shards.push(Gguf::open(&part)?);
            } else {
                missing.push(p);
            }
        }
        if shards.is_empty() {
            return Err(format!("no shards of {} found", path.display()));
        }
        Ok(Model { shards, missing })
    }

    pub fn meta(&self) -> &Gguf {
        &self.shards[0]
    }

}

fn split_pattern(name: &str) -> Option<(String, u32, String)> {
    let idx = name.rfind("-of-")?;
    let (head, tail) = name.split_at(idx);
    let total: u32 = tail.get(4..9)?.parse().ok()?;
    let suffix = tail.get(9..)?.to_string();
    let prefix = head.get(..head.len().checked_sub(5)?)?.to_string();
    head.get(head.len() - 5..)?.parse::<u32>().ok()?;
    Some((prefix, total, suffix))
}
