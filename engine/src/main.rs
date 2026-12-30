mod api;
mod gguf;
mod gmodel;
mod gpu;
mod hw;
mod ipc;
mod iq1grid;
mod iqgrid;
mod json;
mod kernels;
mod model;
#[cfg(target_arch = "aarch64")]
mod neon;
mod pool;
mod quant;
mod runtime;
mod simd;
mod tokenizer;
mod tools;
mod turbo;
#[cfg(windows)]
#[path = "win32.rs"]
mod os;
#[cfg(not(windows))]
#[path = "posix.rs"]
mod os;

const VERSION: &str = env!("CARGO_PKG_VERSION");
const PROTOCOL: u32 = 1;

pub fn compute_threads() -> usize {
    if let Some(n) = std::env::var("LMX_THREADS").ok().and_then(|v| v.parse::<usize>().ok()) {
        return n.max(1);
    }
    let n = os::cpu_topology().map(|t| t.perf_cores as usize).unwrap_or(4).max(1);
    if std::env::var("LMX_ALLCORES").is_ok() {
        return n;
    }
    if n >= 6 {
        if cfg!(target_os = "linux") { n - 1 } else { n - 2 }
    } else if n >= 3 {
        n - 1
    } else {
        n
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("api") => {
            if let Err(e) = api::run(&args[1..]) {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        Some("--version") => println!("lmx-engine {VERSION} (protocol {PROTOCOL})"),
        Some(other) => {
            eprintln!("unknown command '{other}'. Use: api | --version");
            std::process::exit(2);
        }
        None => {
            eprintln!("usage: lmx-engine api <options> | --version");
            std::process::exit(2);
        }
    }
}
