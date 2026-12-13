//! BS-14: one layer's f16 cache as a range of the card's address space whose memory is mapped a
//! segment at a time. Every reader takes the range as one `CudaSlice`, so a reader of the prompt
//! never knows; a segment whose tiles are all packed has its memory unmapped and given back, and
//! mapped again before a prompt reads it.

use cudarc::driver::sys;
use cudarc::driver::{CudaSlice, CudaStream};
use std::sync::Arc;

fn check(r: sys::CUresult, what: &str) -> Result<(), String> {
    if r == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(format!("GPU: {what}: {r:?}"))
    }
}

/// A reserved range of `bytes`, mapped by segments of `seg` bytes (the card's granularity).
pub struct KvRegion {
    stream: Arc<CudaStream>,
    base: sys::CUdeviceptr,
    bytes: usize,
    seg: usize,
    prop: sys::CUmemAllocationProp,
    /// Each segment's memory while it is mapped.
    handles: Vec<Option<sys::CUmemGenericAllocationHandle>>,
}

// SAFETY: the handles and the range are the driver's, used only through this owner, which the
// cache's mutex serialises.
unsafe impl Send for KvRegion {}

impl KvRegion {
    /// The card's segment size: every mapping is a whole number of these.
    pub fn granularity(stream: &Arc<CudaStream>) -> Result<usize, String> {
        let prop = Self::prop(stream)?;
        let mut g = 0usize;
        // SAFETY: prop names this card; g is written.
        check(unsafe { sys::cuMemGetAllocationGranularity(&mut g, &prop, sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM) }, "allocation granularity")?;
        Ok(g)
    }

    fn prop(stream: &Arc<CudaStream>) -> Result<sys::CUmemAllocationProp, String> {
        // SAFETY: a zeroed prop is the driver's documented default, every field set below or 0.
        let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.__bindgen_anon_1.id = stream.context().ordinal() as i32;
        Ok(prop)
    }

    /// Reserves room for `words` u16, every segment mapped and zeroed.
    pub fn new(stream: &Arc<CudaStream>, words: usize) -> Result<KvRegion, String> {
        let mut r = Self::reserve(stream, 2 * words)?;
        for s in 0..r.handles.len() {
            r.map(s)?;
        }
        Ok(r)
    }

    /// Reserves room for `bytes`, nothing mapped: each segment is mapped as it is first written.
    pub fn reserve(stream: &Arc<CudaStream>, bytes: usize) -> Result<KvRegion, String> {
        stream.context().bind_to_thread().map_err(|e| format!("GPU: bind the context: {e:?}"))?;
        let prop = Self::prop(stream)?;
        let seg = Self::granularity(stream)?;
        let bytes = bytes.max(1).div_ceil(seg) * seg;
        let mut base = 0;
        // SAFETY: base is written; the range is freed in Drop.
        check(unsafe { sys::cuMemAddressReserve(&mut base, bytes, seg, 0, 0) }, "reserve the cache's range")?;
        Ok(KvRegion { stream: stream.clone(), base, bytes, seg, prop, handles: vec![None; bytes / seg] })
    }

    /// The range as a slice of `n` values for the kernels. It must be given back with
    /// [`KvRegion::forget`] before the region drops, never dropped as a slice; a kernel may touch
    /// only its mapped segments.
    pub fn view<T: cudarc::driver::DeviceRepr>(&self, n: usize) -> CudaSlice<T> {
        assert!(n * std::mem::size_of::<T>() <= self.bytes);
        // SAFETY: the range holds `n` values of T, and the slice is leaked by `forget`, so cudarc
        // never frees it.
        unsafe { self.stream.upgrade_device_ptr(self.base, n) }
    }

    /// Gives back a slice `view` made, without freeing anything.
    pub fn forget<T>(view: CudaSlice<T>) {
        let _ = view.leak();
    }

    /// The bytes `map_bytes(from, to)` would map: the segments holding any of `from..to` not mapped yet.
    pub fn unmapped_bytes(&self, from: usize, to: usize) -> usize {
        (from / self.seg..to.div_ceil(self.seg)).filter(|&s| !self.is_mapped(s)).count() * self.seg
    }

    /// Maps every segment that holds any of the bytes `from..to`.
    pub fn map_bytes(&mut self, from: usize, to: usize) -> Result<(), String> {
        for s in from / self.seg..to.div_ceil(self.seg) {
            self.map(s)?;
        }
        Ok(())
    }

    /// Bytes in a segment.
    pub fn segment_bytes(&self) -> usize {
        self.seg
    }

    pub fn segments(&self) -> usize {
        self.handles.len()
    }

    pub fn is_mapped(&self, s: usize) -> bool {
        self.handles[s].is_some()
    }

    /// Maps memory behind segment `s`, zeroed; nothing if it is mapped.
    pub fn map(&mut self, s: usize) -> Result<(), String> {
        if self.handles[s].is_some() {
            return Ok(());
        }
        let at = self.base + (s * self.seg) as u64;
        let mut h = 0;
        // SAFETY: h is written; it is released when unmapped or in Drop.
        check(unsafe { sys::cuMemCreate(&mut h, self.seg, &self.prop, 0) }, "make a cache segment")?;
        // SAFETY: the segment lies inside the reserved range and is not mapped.
        if let Err(why) = check(unsafe { sys::cuMemMap(at, self.seg, 0, h, 0) }, "map a cache segment") {
            // SAFETY: h was made above and is mapped nowhere.
            unsafe { sys::cuMemRelease(h) };
            return Err(why);
        }
        self.handles[s] = Some(h);
        let access = sys::CUmemAccessDesc { location: self.prop.location, flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE };
        // SAFETY: the segment is mapped above.
        check(unsafe { sys::cuMemSetAccess(at, self.seg, &access, 1) }, "open a cache segment")?;
        // SAFETY: the segment is mapped and readable and writable; the stream orders the zeroing.
        check(unsafe { sys::cuMemsetD8Async(at, 0, self.seg, self.stream.cu_stream()) }, "zero a cache segment")
    }

    /// Unmaps segment `s` and gives its memory back, once the stream has finished with it.
    pub fn unmap(&mut self, s: usize) -> Result<(), String> {
        let Some(h) = self.handles[s].take() else { return Ok(()) };
        self.stream.synchronize().map_err(|e| format!("GPU: wait before unmapping: {e:?}"))?;
        let at = self.base + (s * self.seg) as u64;
        // SAFETY: the segment is mapped to h and nothing queued reads it any longer.
        check(unsafe { sys::cuMemUnmap(at, self.seg) }, "unmap a cache segment")?;
        // SAFETY: h is mapped nowhere now.
        check(unsafe { sys::cuMemRelease(h) }, "release a cache segment")
    }

    /// Bytes mapped now.
    pub fn mapped_bytes(&self) -> usize {
        self.handles.iter().filter(|h| h.is_some()).count() * self.seg
    }
}

impl Drop for KvRegion {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        for s in 0..self.handles.len() {
            if let Some(h) = self.handles[s].take() {
                // SAFETY: as in unmap; the stream is idle.
                unsafe {
                    sys::cuMemUnmap(self.base + (s * self.seg) as u64, self.seg);
                    sys::cuMemRelease(h);
                }
            }
        }
        // SAFETY: every segment is unmapped; the range was reserved in new.
        unsafe { sys::cuMemAddressFree(self.base, self.bytes) };
    }
}
