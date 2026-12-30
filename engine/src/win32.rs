#![allow(non_snake_case, non_camel_case_types, clippy::upper_case_acronyms)]

use std::ffi::c_void;

type BOOL = i32;
type HANDLE = *mut c_void;
type HMODULE = *mut c_void;

#[repr(C)]
struct MEMORYSTATUSEX {
    dwLength: u32,
    dwMemoryLoad: u32,
    ullTotalPhys: u64,
    ullAvailPhys: u64,
    ullTotalPageFile: u64,
    ullAvailPageFile: u64,
    ullTotalVirtual: u64,
    ullAvailVirtual: u64,
    ullAvailExtendedVirtual: u64,
}

#[repr(C)]
struct WIN32_MEMORY_RANGE_ENTRY {
    VirtualAddress: *mut c_void,
    NumberOfBytes: usize,
}

#[link(name = "kernel32")]
extern "system" {
    fn PrefetchVirtualMemory(hProcess: HANDLE, NumberOfEntries: usize, VirtualAddresses: *const WIN32_MEMORY_RANGE_ENTRY, Flags: u32) -> BOOL;
    fn VirtualUnlock(lpAddress: *mut c_void, dwSize: usize) -> BOOL;
    fn GetCurrentThread() -> HANDLE;
    fn SetThreadPriority(hThread: HANDLE, nPriority: i32) -> BOOL;
    fn GlobalMemoryStatusEx(lpBuffer: *mut MEMORYSTATUSEX) -> BOOL;
    fn GetLogicalProcessorInformationEx(RelationshipType: i32, Buffer: *mut u8, ReturnedLength: *mut u32) -> BOOL;
    fn LoadLibraryW(lpLibFileName: *const u16) -> HMODULE;
    fn GetProcAddress(hModule: HMODULE, lpProcName: *const u8) -> *mut c_void;
    fn GetCurrentProcess() -> HANDLE;
    fn CloseHandle(hObject: HANDLE) -> BOOL;
    fn CreateFileW(name: *const u16, access: u32, share: u32, sec: *mut c_void, disposition: u32, flags: u32, template: HANDLE) -> HANDLE;
    fn CreateFileMappingW(file: HANDLE, sec: *mut c_void, protect: u32, size_high: u32, size_low: u32, name: *const u16) -> HANDLE;
    fn MapViewOfFile(map: HANDLE, access: u32, off_high: u32, off_low: u32, bytes: usize) -> *mut c_void;
    fn UnmapViewOfFile(base: *const c_void) -> BOOL;
    fn GetFileSizeEx(file: HANDLE, size: *mut i64) -> BOOL;
}

pub struct MappedFile {
    base: *const u8,
    len: usize,
    file: HANDLE,
    map: HANDLE,
}

unsafe impl Send for MappedFile {}
unsafe impl Sync for MappedFile {}

impl MappedFile {
    pub fn open(path: &std::path::Path) -> Result<MappedFile, String> {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        const GENERIC_READ: u32 = 0x8000_0000;
        const FILE_SHARE_READ: u32 = 1;
        const FILE_SHARE_WRITE: u32 = 2;
        const OPEN_EXISTING: u32 = 3;
        const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
        const PAGE_READONLY: u32 = 2;
        const FILE_MAP_READ: u32 = 4;
        let invalid = -1isize as HANDLE;
        unsafe {
            let file = CreateFileW(wide.as_ptr(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, std::ptr::null_mut(), OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, std::ptr::null_mut());
            if file == invalid || file.is_null() {
                return Err(format!("cannot open {}", path.display()));
            }
            let mut size = 0i64;
            if GetFileSizeEx(file, &mut size) == 0 || size <= 0 {
                CloseHandle(file);
                return Err(format!("cannot size {}", path.display()));
            }
            let map = CreateFileMappingW(file, std::ptr::null_mut(), PAGE_READONLY, 0, 0, std::ptr::null());
            if map.is_null() {
                CloseHandle(file);
                return Err(format!("cannot map {}", path.display()));
            }
            let base = MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
            if base.is_null() {
                CloseHandle(map);
                CloseHandle(file);
                return Err(format!("cannot view {}", path.display()));
            }
            Ok(MappedFile { base: base as *const u8, len: size as usize, file, map })
        }
    }

    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.base, self.len) }
    }
}

impl Drop for MappedFile {
    fn drop(&mut self) {
        unsafe {
            UnmapViewOfFile(self.base as *const c_void);
            CloseHandle(self.map);
            CloseHandle(self.file);
        }
    }
}

pub fn prefetch(parts: &[&[u8]]) {
    let entries: Vec<WIN32_MEMORY_RANGE_ENTRY> = parts.iter().filter(|p| !p.is_empty()).map(|p| WIN32_MEMORY_RANGE_ENTRY { VirtualAddress: p.as_ptr() as *mut c_void, NumberOfBytes: p.len() }).collect();
    if !entries.is_empty() {
        unsafe { PrefetchVirtualMemory(GetCurrentProcess(), entries.len(), entries.as_ptr(), 0) };
    }
}

pub fn release(parts: &[&[u8]]) {
    for p in parts.iter().filter(|p| !p.is_empty()) {
        unsafe { VirtualUnlock(p.as_ptr() as *mut c_void, p.len()) };
    }
}

pub fn warm(parts: &[&[u8]]) -> u64 {
    prefetch(parts);
    let mut sum = 0u64;
    for p in parts {
        let mut o = 0;
        while o < p.len() {
            sum = sum.wrapping_add(unsafe { std::ptr::read_volatile(p.as_ptr().add(o)) } as u64);
            o += 4096;
        }
    }
    sum
}

pub fn random_access(_parts: &[&[u8]]) {}

pub struct PerfHold;

pub fn perf_hold() -> PerfHold {
    PerfHold
}

pub fn background_priority() {
    unsafe { SetThreadPriority(GetCurrentThread(), -2) };
}

pub struct MemStatus {
    pub total: u64,
    pub avail: u64,
}

pub fn memory_status() -> Option<MemStatus> {
    let mut m = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        dwMemoryLoad: 0,
        ullTotalPhys: 0,
        ullAvailPhys: 0,
        ullTotalPageFile: 0,
        ullAvailPageFile: 0,
        ullTotalVirtual: 0,
        ullAvailVirtual: 0,
        ullAvailExtendedVirtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) };
    (ok != 0).then_some(MemStatus { total: m.ullTotalPhys, avail: m.ullAvailPhys })
}

#[derive(Default, Clone)]
pub struct CpuTopology {
    pub perf_cores: u32,
}

const RELATION_PROCESSOR_CORE: u32 = 0;
const RELATION_ALL: i32 = 0xffff;

fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

pub fn cpu_topology() -> Option<CpuTopology> {
    let mut len: u32 = 0;
    unsafe { GetLogicalProcessorInformationEx(RELATION_ALL, std::ptr::null_mut(), &mut len) };
    if len == 0 || len > 4 * 1024 * 1024 {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    if unsafe { GetLogicalProcessorInformationEx(RELATION_ALL, buf.as_mut_ptr(), &mut len) } == 0 {
        return None;
    }
    buf.truncate(len as usize);
    let mut classes: Vec<u8> = Vec::new();
    let mut off = 0usize;
    while off + 8 <= buf.len() {
        let rel = rd_u32(&buf, off);
        let size = rd_u32(&buf, off + 4) as usize;
        if size < 8 || off + size > buf.len() {
            break;
        }
        let rec = &buf[off..off + size];
        if rel == RELATION_PROCESSOR_CORE && rec.len() >= 48 {
            classes.push(rec[9]);
        }
        off += size;
    }
    let max_class = classes.iter().copied().max().unwrap_or(0);
    Some(CpuTopology { perf_cores: classes.iter().filter(|&&c| c == max_class).count() as u32 })
}

pub fn unicode_category(c: char) -> i8 {
    use std::sync::OnceLock;
    type UCharType = unsafe extern "C" fn(i32) -> i8;
    static ICU: OnceLock<Option<UCharType>> = OnceLock::new();
    static BMP: OnceLock<Vec<i8>> = OnceLock::new();
    let f = *ICU.get_or_init(|| {
        let name: Vec<u16> = "icu.dll".encode_utf16().chain(Some(0)).collect();
        let h = unsafe { LoadLibraryW(name.as_ptr()) };
        if h.is_null() {
            return None;
        }
        let p = unsafe { GetProcAddress(h, b"u_charType\0".as_ptr()) };
        (!p.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, UCharType>(p) })
    });
    let Some(f) = f else {
        return if c.is_alphabetic() { 5 } else if c.is_numeric() { 9 } else { 0 };
    };
    let cp = c as u32;
    if cp < 0x10000 {
        let table = BMP.get_or_init(|| (0..0x10000i32).map(|i| unsafe { f(i) }).collect());
        table[cp as usize]
    } else {
        unsafe { f(cp as i32) }
    }
}

pub fn vulkan_get_instance_proc_addr() -> Option<*mut c_void> {
    let name: Vec<u16> = "vulkan-1.dll".encode_utf16().chain(Some(0)).collect();
    let h = unsafe { LoadLibraryW(name.as_ptr()) };
    if h.is_null() {
        return None;
    }
    let f = unsafe { GetProcAddress(h, b"vkGetInstanceProcAddr\0".as_ptr()) };
    (!f.is_null()).then_some(f)
}
