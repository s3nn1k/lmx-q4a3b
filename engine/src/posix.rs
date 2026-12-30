#![allow(non_camel_case_types)]

use std::ffi::c_void;
use std::os::raw::{c_char, c_int, c_long};

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    fn setpriority(which: c_int, who: u32, prio: c_int) -> c_int;
    fn sysconf(name: c_int) -> c_long;
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

#[cfg(target_os = "linux")]
extern "C" {
    fn syscall(num: c_long, ...) -> c_long;
}

#[cfg(target_os = "macos")]
extern "C" {
    fn sysctlbyname(name: *const c_char, old: *mut c_void, oldlen: *mut usize, new: *mut c_void, newlen: usize) -> c_int;
}

const PROT_READ: c_int = 1;
const MAP_PRIVATE: c_int = 2;
const MADV_RANDOM: c_int = 1;
const MADV_WILLNEED: c_int = 3;
const MADV_DONTNEED: c_int = 4;
const RTLD_NOW: c_int = 2;
#[cfg(target_os = "macos")]
const SC_PAGESIZE: c_int = 29;
#[cfg(not(target_os = "macos"))]
const SC_PAGESIZE: c_int = 30;

pub struct MappedFile {
    base: *const u8,
    len: usize,
    _file: std::fs::File,
}

unsafe impl Send for MappedFile {}
unsafe impl Sync for MappedFile {}

impl MappedFile {
    pub fn open(path: &std::path::Path) -> Result<MappedFile, String> {
        use std::os::unix::io::AsRawFd;
        let file = std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let len = file.metadata().map_err(|e| format!("cannot size {}: {e}", path.display()))?.len() as usize;
        if len == 0 {
            return Err(format!("{} is empty", path.display()));
        }
        let base = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if base.is_null() || base as isize == -1 {
            return Err(format!("cannot map {}", path.display()));
        }
        Ok(MappedFile { base: base as *const u8, len, _file: file })
    }

    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.base, self.len) }
    }
}

impl Drop for MappedFile {
    fn drop(&mut self) {
        unsafe { munmap(self.base as *mut c_void, self.len) };
    }
}

fn page() -> usize {
    let p = unsafe { sysconf(SC_PAGESIZE) };
    if p > 0 { p as usize } else { 4096 }
}

pub fn prefetch(parts: &[&[u8]]) {
    let pg = page();
    for p in parts.iter().filter(|p| !p.is_empty()) {
        let start = p.as_ptr() as usize & !(pg - 1);
        let end = p.as_ptr() as usize + p.len();
        unsafe { madvise(start as *mut c_void, end - start, MADV_WILLNEED) };
    }
}

pub fn release(parts: &[&[u8]]) {
    let pg = page();
    for p in parts.iter().filter(|p| !p.is_empty()) {
        let start = (p.as_ptr() as usize + pg - 1) & !(pg - 1);
        let end = (p.as_ptr() as usize + p.len()) & !(pg - 1);
        if end > start {
            unsafe { madvise(start as *mut c_void, end - start, MADV_DONTNEED) };
        }
    }
}

pub fn random_access(parts: &[&[u8]]) {
    let pg = page();
    for p in parts.iter().filter(|p| !p.is_empty()) {
        let start = p.as_ptr() as usize & !(pg - 1);
        let end = p.as_ptr() as usize + p.len();
        unsafe { madvise(start as *mut c_void, end - start, MADV_RANDOM) };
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

pub struct PerfHold(Option<std::process::Child>);

#[cfg(target_os = "linux")]
pub fn perf_hold() -> PerfHold {
    use std::process::{Command, Stdio};
    if std::env::var("LMX_NOPERF").is_ok() {
        return PerfHold(None);
    }
    let child = Command::new("powerprofilesctl")
        .args(["launch", "--profile", "performance", "--reason", "Generating a reply", "--appid", "LocalMaxxer", "cat"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok();
    PerfHold(child)
}

#[cfg(not(target_os = "linux"))]
pub fn perf_hold() -> PerfHold {
    PerfHold(None)
}

impl Drop for PerfHold {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            drop(c.stdin.take());
            std::thread::spawn(move || {
                let _ = c.wait();
            });
        }
    }
}

#[cfg(target_os = "linux")]
pub fn background_priority() {
    unsafe {
        setpriority(0, 0, 15);
        syscall(if cfg!(target_arch = "aarch64") { 30 } else { 251 }, 1 as c_int, 0 as c_int, ((2 << 13) | 7) as c_int);
    }
}

#[cfg(target_os = "macos")]
pub fn background_priority() {
    unsafe { setpriority(3, 0, 0x1000) };
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub fn background_priority() {}

#[cfg(target_os = "linux")]
fn proc_kb(file: &str, key: &str) -> Option<u64> {
    let s = std::fs::read_to_string(file).ok()?;
    let line = s.lines().find(|l| l.starts_with(key))?;
    line[key.len()..].trim().trim_end_matches("kB").trim().parse::<u64>().ok().map(|k| k * 1024)
}

pub struct MemStatus {
    pub total: u64,
    pub avail: u64,
}

#[cfg(target_os = "linux")]
pub fn memory_status() -> Option<MemStatus> {
    let total = proc_kb("/proc/meminfo", "MemTotal:")?;
    let avail = proc_kb("/proc/meminfo", "MemAvailable:").or_else(|| proc_kb("/proc/meminfo", "MemFree:"))?;
    let mapped = proc_kb("/proc/self/status", "RssFile:").unwrap_or(0);
    Some(MemStatus { total, avail: avail.saturating_sub(mapped) })
}

#[cfg(target_os = "macos")]
fn sysctl_u64(name: &str) -> Option<u64> {
    let key = std::ffi::CString::new(name).ok()?;
    let mut buf = [0u8; 8];
    let mut len = buf.len();
    if unsafe { sysctlbyname(key.as_ptr(), buf.as_mut_ptr() as *mut c_void, &mut len, std::ptr::null_mut(), 0) } != 0 {
        return None;
    }
    Some(match len {
        4 => u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as u64,
        8 => u64::from_le_bytes(buf),
        _ => return None,
    })
}

#[cfg(target_os = "macos")]
pub fn memory_status() -> Option<MemStatus> {
    let total = sysctl_u64("hw.memsize")?;
    let level = sysctl_u64("kern.memorystatus_level").unwrap_or(50).min(100);
    Some(MemStatus { total, avail: total / 100 * level })
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub fn memory_status() -> Option<MemStatus> {
    None
}

#[derive(Default, Clone)]
pub struct CpuTopology {
    pub perf_cores: u32,
}

#[cfg(target_os = "linux")]
fn cpu_list_len(s: &str) -> u32 {
    s.trim()
        .split(',')
        .filter(|p| !p.is_empty())
        .map(|p| match p.split_once('-') {
            Some((a, b)) => b.trim().parse::<u32>().unwrap_or(0).saturating_sub(a.trim().parse::<u32>().unwrap_or(0)) + 1,
            None => 1,
        })
        .sum()
}

#[cfg(target_os = "linux")]
pub fn cpu_topology() -> Option<CpuTopology> {
    use std::collections::HashSet;
    let rd = |p: String| std::fs::read_to_string(p).ok();
    let logical = std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(1);
    let mut cores = HashSet::new();
    for cpu in 0..logical.max(1) {
        let base = format!("/sys/devices/system/cpu/cpu{cpu}");
        let core = rd(format!("{base}/topology/core_id")).unwrap_or_default();
        let pkg = rd(format!("{base}/topology/physical_package_id")).unwrap_or_default();
        cores.insert(format!("{}:{}", pkg.trim(), core.trim()));
    }
    let physical = (cores.len() as u32).max(1);
    let atoms = rd("/sys/devices/cpu_atom/cpus".into()).map(|s| cpu_list_len(&s)).unwrap_or(0);
    let efficiency = atoms.min(physical);
    Some(CpuTopology { perf_cores: (physical - efficiency).max(1) })
}

#[cfg(target_os = "macos")]
pub fn cpu_topology() -> Option<CpuTopology> {
    let physical = sysctl_u64("hw.physicalcpu")? as u32;
    let perf = sysctl_u64("hw.perflevel0.physicalcpu").map(|v| v as u32).unwrap_or(physical);
    Some(CpuTopology { perf_cores: perf.min(physical).max(1) })
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub fn cpu_topology() -> Option<CpuTopology> {
    let n = std::thread::available_parallelism().map(|n| n.get() as u32).ok()?;
    Some(CpuTopology { perf_cores: n })
}

fn is_mark(cp: u32) -> bool {
    matches!(cp,
        0x0300..=0x036F | 0x0483..=0x0489 | 0x0591..=0x05BD | 0x05BF | 0x05C1..=0x05C2 | 0x05C4..=0x05C5 | 0x05C7
        | 0x0610..=0x061A | 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06DC | 0x06DF..=0x06E4 | 0x06E7..=0x06E8 | 0x06EA..=0x06ED
        | 0x0900..=0x0903 | 0x093A..=0x094F | 0x0951..=0x0957 | 0x0962..=0x0963 | 0x0981..=0x0983 | 0x09BC | 0x09BE..=0x09CD
        | 0x0A01..=0x0A03 | 0x0A3C..=0x0A51 | 0x0A81..=0x0A83 | 0x0ABC..=0x0ACD | 0x0B01..=0x0B03 | 0x0B3C..=0x0B57
        | 0x0B82 | 0x0BBE..=0x0BCD | 0x0C00..=0x0C04 | 0x0C3E..=0x0C56 | 0x0C81..=0x0C83 | 0x0CBC..=0x0CD6 | 0x0D00..=0x0D03
        | 0x0D3B..=0x0D4D | 0x0D57 | 0x0E31 | 0x0E34..=0x0E3A | 0x0E47..=0x0E4E | 0x0EB1 | 0x0EB4..=0x0EBC | 0x0EC8..=0x0ECD
        | 0x0F18..=0x0F19 | 0x0F35 | 0x0F37 | 0x0F39 | 0x0F71..=0x0F84 | 0x102B..=0x103E | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF
        | 0x20D0..=0x20FF | 0x302A..=0x302F | 0x3099..=0x309A | 0xFE00..=0xFE0F | 0xFE20..=0xFE2F)
}

pub fn unicode_category(c: char) -> i8 {
    let cp = c as u32;
    if is_mark(cp) {
        6
    } else if c.is_alphabetic() {
        if c.is_uppercase() { 1 } else if c.is_lowercase() { 2 } else { 5 }
    } else if c.is_numeric() {
        if c.is_ascii_digit() || c.to_digit(10).is_some() { 9 } else { 11 }
    } else if c.is_whitespace() {
        12
    } else {
        0
    }
}

pub fn vulkan_get_instance_proc_addr() -> Option<*mut c_void> {
    use std::os::unix::ffi::OsStrExt;
    #[cfg(target_os = "macos")]
    {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            for (k, v) in [("MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS", "0"), ("MVK_CONFIG_LOG_LEVEL", "1")] {
                if std::env::var_os(k).is_none() {
                    std::env::set_var(k, v);
                }
            }
        });
    }
    let names: &[&str] = if cfg!(target_os = "macos") { &["libvulkan.1.dylib", "libvulkan.dylib", "libMoltenVK.dylib"] } else { &["libvulkan.so.1", "libvulkan.so"] };
    let mut dirs: Vec<std::path::PathBuf> = Vec::new();
    if cfg!(target_os = "macos") {
        if let Some(d) = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())) {
            dirs.push(d);
        }
        dirs.push("/opt/homebrew/lib".into());
        dirs.push("/usr/local/lib".into());
    }
    let mut tries: Vec<Vec<u8>> = dirs.iter().flat_map(|d| names.iter().map(move |n| d.join(n).as_os_str().as_bytes().to_vec())).filter(|p| std::path::Path::new(std::ffi::OsStr::from_bytes(p)).exists()).collect();
    tries.extend(names.iter().map(|n| n.as_bytes().to_vec()));
    for mut n in tries {
        n.push(0);
        let h = unsafe { dlopen(n.as_ptr() as *const c_char, RTLD_NOW) };
        if h.is_null() {
            continue;
        }
        let f = unsafe { dlsym(h, b"vkGetInstanceProcAddr\0".as_ptr() as *const c_char) };
        if !f.is_null() {
            return Some(f);
        }
    }
    None
}
