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
mod os;
mod turbo;

const VERSION: &str = env!("CARGO_PKG_VERSION");

pub fn compute_threads() -> usize {
    os::cpu_topology().map(|t| t.perf_cores as usize).unwrap_or(4).max(1)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match api::parse_args(&args) {
        Ok(api::Command::Version) => println!("lmx {VERSION}"),
        Ok(api::Command::Serve(config)) => {
            if let Err(e) = api::run(&config) {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    }
}
