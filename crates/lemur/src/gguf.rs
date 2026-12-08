//! GGUF: the header, the metadata, and where each tensor's bytes are. Pure arithmetic over a
//! byte slice — the slice is usually an mmap of the file, so nothing here reads it eagerly.

use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U64(v) => Some(v),
            Value::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F64(v) => Some(v),
            Value::U64(v) => Some(v as f64),
            Value::I64(v) => Some(v as f64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// ggml tensor types this runtime can read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    Q8_0,
}

impl DType {
    fn from_ggml(t: u32) -> Result<DType, String> {
        match t {
            0 => Ok(DType::F32),
            1 => Ok(DType::F16),
            8 => Ok(DType::Q8_0),
            30 => Ok(DType::BF16),
            other => Err(format!("ggml type {other} is not supported yet (F32, F16, BF16, Q8_0 are)")),
        }
    }
    /// (elements per block, bytes per block)
    pub fn block(self) -> (usize, usize) {
        match self {
            DType::F32 => (1, 4),
            DType::F16 | DType::BF16 => (1, 2),
            DType::Q8_0 => (32, 34),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: dims[0] is the contiguous (row) length.
    pub dims: Vec<u64>,
    pub dtype: DType,
    /// Absolute offset in the file.
    pub offset: usize,
    pub bytes: usize,
}

impl TensorInfo {
    pub fn elements(&self) -> u64 {
        self.dims.iter().product()
    }
}

#[derive(Debug)]
pub struct Gguf {
    pub version: u32,
    pub meta: HashMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    pub data_offset: usize,
}

impl Gguf {
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.meta.get(key)
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.buf.len());
        let end = end.ok_or_else(|| format!("truncated GGUF: wanted {n} bytes at offset {}", self.pos))?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, ty: u32) -> Result<Value, String> {
        Ok(match ty {
            0 => Value::U64(self.u8()? as u64),
            1 => Value::I64(self.u8()? as i8 as i64),
            2 => Value::U64(self.u16()? as u64),
            3 => Value::I64(self.u16()? as i16 as i64),
            4 => Value::U64(self.u32()? as u64),
            5 => Value::I64(self.u32()? as i32 as i64),
            6 => Value::F64(f32::from_bits(self.u32()?) as f64),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let ety = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    v.push(self.value(ety)?);
                }
                Value::Array(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            other => return Err(format!("unknown GGUF value type {other} at offset {}", self.pos)),
        })
    }
}

/// Parse the header, metadata and tensor table. Tensor data is located, not read.
pub fn parse(buf: &[u8]) -> Result<Gguf, String> {
    let mut r = Reader { buf, pos: 0 };
    if r.take(4)? != b"GGUF" {
        return Err("not a GGUF file (bad magic)".into());
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(format!("GGUF version {version} is not supported (2 and 3 are)"));
    }
    let n_tensors = r.u64()? as usize;
    let n_kv = r.u64()? as usize;
    let mut meta = HashMap::new();
    for _ in 0..n_kv {
        let k = r.string()?;
        let ty = r.u32()?;
        let v = r.value(ty)?;
        meta.insert(k, v);
    }
    let mut raw = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = r.string()?;
        let nd = r.u32()? as usize;
        let mut dims = Vec::with_capacity(nd);
        for _ in 0..nd {
            dims.push(r.u64()?);
        }
        let dtype = DType::from_ggml(r.u32()?).map_err(|e| format!("{name}: {e}"))?;
        let off = r.u64()? as usize;
        raw.push((name, dims, dtype, off));
    }
    let align = meta.get("general.alignment").and_then(Value::as_u64).unwrap_or(32) as usize;
    let data_offset = r.pos.div_ceil(align) * align;
    let mut tensors = Vec::with_capacity(n_tensors);
    for (name, dims, dtype, off) in raw {
        let n: u64 = dims.iter().product();
        let (be, bb) = dtype.block();
        if n as usize % be != 0 {
            return Err(format!("{name}: {n} elements is not a whole number of {be}-element blocks"));
        }
        let bytes = n as usize / be * bb;
        let offset = data_offset + off;
        if offset + bytes > buf.len() {
            return Err(format!("{name}: data runs past the end of the file"));
        }
        tensors.push(TensorInfo { name, dims, dtype, offset, bytes });
    }
    Ok(Gguf { version, meta, tensors, data_offset })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A hand-assembled GGUF: two metadata keys, one F32 tensor of 2x3.
    pub(crate) fn tiny_gguf() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes()); // tensors
        b.extend(2u64.to_le_bytes()); // kv
        let s = |b: &mut Vec<u8>, s: &str| {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
        };
        s(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        s(&mut b, "qwen3");
        s(&mut b, "qwen3.block_count");
        b.extend(4u32.to_le_bytes());
        b.extend(28u32.to_le_bytes());
        s(&mut b, "w");
        b.extend(2u32.to_le_bytes());
        b.extend(3u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(0u32.to_le_bytes()); // F32
        b.extend(0u64.to_le_bytes());
        while b.len() % 32 != 0 {
            b.push(0);
        }
        for i in 0..6 {
            b.extend((i as f32).to_le_bytes());
        }
        b
    }

    #[test]
    fn parses_metadata_and_locates_tensor_data() {
        let buf = tiny_gguf();
        let g = parse(&buf).unwrap();
        assert_eq!(g.version, 3);
        assert_eq!(g.get("general.architecture").and_then(Value::as_str), Some("qwen3"));
        assert_eq!(g.get("qwen3.block_count").and_then(Value::as_u64), Some(28));
        let t = g.tensor("w").unwrap();
        assert_eq!(t.dims, vec![3, 2]);
        assert_eq!(t.bytes, 24);
        assert_eq!(t.offset % 32, 0);
        let last = f32::from_le_bytes(buf[t.offset + 20..t.offset + 24].try_into().unwrap());
        assert_eq!(last, 5.0);
    }

    #[test]
    fn refuses_a_truncated_file_by_saying_so() {
        let buf = tiny_gguf();
        let err = parse(&buf[..buf.len() - 4]).unwrap_err();
        assert!(err.contains("past the end"), "{err}");
    }
}
