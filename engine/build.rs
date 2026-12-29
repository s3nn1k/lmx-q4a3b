use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let shaders = manifest.join("shaders");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let glslang = std::env::var("LMX_GLSLANG").map(PathBuf::from).unwrap_or_else(|_| manifest.join("..").join("toolchain").join("glslang-16.6.0").join("bin").join("glslang.exe"));
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=LMX_GLSLANG");
    let apple = std::env::var("CARGO_CFG_TARGET_OS").map(|v| v == "macos").unwrap_or(false);
    let mut list = String::new();
    let mut entries: Vec<PathBuf> = std::fs::read_dir(&shaders).map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.extension().map(|e| e == "comp").unwrap_or(false)).collect()).unwrap_or_default();
    entries.sort();
    let mut add = |src: &Path, name: &str| {
        let dst = out.join(format!("{name}.spv"));
        let own = shaders.join("apple").join(format!("{}.comp", src.file_stem().unwrap().to_string_lossy()));
        let src = if apple && own.exists() { own.as_path() } else { src };
        compile(&glslang, src, &shaders, &dst);
        list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", name.to_uppercase(), dst.display()));
    };
    for src in entries {
        let name = src.file_stem().unwrap().to_string_lossy().to_string();
        add(&src, &name);
    }
    std::fs::write(out.join("shaders.rs"), list).unwrap();
}

fn compile(glslang: &Path, src: &Path, shaders: &Path, dst: &Path) {
    let mut cmd = Command::new(glslang);
    cmd.args(["-V", "--target-env", "vulkan1.3"]);
    if src.parent() != Some(shaders) {
        cmd.arg(format!("-I{}", shaders.display()));
    }
    match cmd.arg("-o").arg(dst).arg(src).status() {
        Ok(s) if s.success() => {}
        Ok(s) => panic!("shader compile failed ({s}) for {}", src.display()),
        Err(e) => panic!("cannot run glslang at {}: {e}", glslang.display()),
    }
}
