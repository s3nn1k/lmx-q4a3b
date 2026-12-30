use crate::gguf;
use crate::gmodel::{GSession, GpuModel};
use crate::ipc;
use crate::json::Json;
use crate::model;
use crate::tokenizer::{self, ChatMessage, Effort, StreamDecoder};
use crate::tools;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub struct Engine {
    pub gpu: std::sync::Mutex<GpuState>,
    pub tok: tokenizer::Tokenizer,
    usage_path: PathBuf,
}

fn read_usage(path: &Path, n_layer: usize, n_expert: usize) -> Option<Vec<f32>> {
    let b = std::fs::read(path).ok()?;
    if b.len() != 8 + n_layer * n_expert * 4 || u32::from_le_bytes(b[0..4].try_into().ok()?) as usize != n_layer || u32::from_le_bytes(b[4..8].try_into().ok()?) as usize != n_expert {
        return None;
    }
    let v: Vec<f32> = b[8..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    v.iter().all(|x| x.is_finite() && *x >= 0.0).then_some(v)
}

fn write_usage(path: &Path, n_layer: usize, n_expert: usize, v: &[f32]) {
    let mut b = Vec::with_capacity(8 + v.len() * 4);
    b.extend_from_slice(&(n_layer as u32).to_le_bytes());
    b.extend_from_slice(&(n_expert as u32).to_le_bytes());
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    let tmp = path.with_extension("tmp");
    if std::fs::write(&tmp, &b).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

impl Engine {
    pub fn save_usage(&self) {
        let (nl, ne, v) = self.gpu.lock().unwrap_or_else(|e| e.into_inner()).model.usage();
        write_usage(&self.usage_path, nl, ne, &v);
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let (nl, ne, v) = self.gpu.get_mut().unwrap_or_else(|e| e.into_inner()).model.usage();
        write_usage(&self.usage_path, nl, ne, &v);
    }
}

pub static WARMING: AtomicBool = AtomicBool::new(false);

struct Warming;

impl Drop for Warming {
    fn drop(&mut self) {
        WARMING.store(false, Ordering::Relaxed);
    }
}

pub fn await_warm(cancel: &AtomicBool) {
    while WARMING.load(Ordering::Relaxed) && !cancel.load(Ordering::Relaxed) {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

struct WarmBar;

impl Drop for WarmBar {
    fn drop(&mut self) {
        crate::gmodel::warm_report_end();
    }
}

pub fn warm(engine: std::sync::Weak<Engine>) {
    let _on = Warming;
    let t0 = std::time::Instant::now();
    let mut total = 0;
    let bar = WarmBar;
    loop {
        let Some(e) = engine.upgrade() else { return };
        let mut gpu = e.gpu.lock().unwrap_or_else(|p| p.into_inner());
        if total == 0 {
            let (held, all) = gpu.model.cached_experts();
            crate::gmodel::warm_report_begin(all.saturating_sub(held));
        }
        let filled = gpu.model.warm_step(64).unwrap_or(0);
        total += filled;
        crate::gmodel::warm_report_at(total);
        if filled == 0 {
            drop(bar);
            gpu.model.start_warm(false);
            ipc::log("info", format!("gpu cache filled with {total} experts in {:.1}s", t0.elapsed().as_secs_f64()));
            return;
        }
        drop(gpu);
        drop(e);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

struct Fit {
    seen: [f32; 12],
    right: [f32; 12],
    n: f32,
    t: f32,
    nn: f32,
    nt: f32,
    steps: f32,
}

impl Fit {
    fn new() -> Fit {
        let mut right = [0f32; 12];
        for (i, r) in right.iter_mut().enumerate() {
            *r = 4.0 * ((i as f32 + 0.5) / 12.0).powf(0.6);
        }
        Fit { seen: [4.0; 12], right, n: 6.0, t: 0.08, nn: 0.0, nt: 0.0, steps: 0.0 }
    }

    fn chance(&self, p: f32) -> f32 {
        let b = ((p * 12.0) as usize).min(11);
        self.right[b] / self.seen[b]
    }

    fn learn(&mut self, sure: &[f32], tried: usize, acc: usize) {
        for (i, p) in sure.iter().enumerate().take(tried.min(acc + 1)) {
            let b = ((p * 12.0) as usize).min(11);
            self.seen[b] = self.seen[b] * 0.99 + 1.0;
            self.right[b] = self.right[b] * 0.99 + if i < acc { 1.0 } else { 0.0 };
        }
    }

    fn time(&mut self, n: usize, dt: f32) {
        self.steps += 1.0;
        let a = (1.0 / self.steps).max(0.05);
        let (dn, dd) = (n as f32 - self.n, dt - self.t);
        self.n += a * dn;
        self.t += a * dd;
        self.nn = (1.0 - a) * (self.nn + a * dn * dn);
        self.nt = (1.0 - a) * (self.nt + a * dn * dd);
    }

    fn cost(&self, n: usize) -> f32 {
        let b = ((self.nt + 0.08 * self.t) / (self.nn + 1.0)).clamp(0.02 * self.t, 0.15 * self.t);
        (self.t + b * (n as f32 - self.n)).max(0.2 * self.t)
    }

    fn many(&self, sure: &[f32], most: usize, spent: f32) -> usize {
        let (mut cum, mut words, mut best) = (1f32, 1f32, (0f32, 1usize));
        for (i, p) in sure.iter().enumerate().take(most.max(1)) {
            cum *= self.chance(*p);
            words += cum;
            let r = words / (spent + self.cost(i + 2));
            if r > best.0 {
                best = (r, i + 1);
            }
        }
        best.1
    }
}

pub struct GpuState {
    fit: Fit,
    pub model: GpuModel,
    live: Option<(GSession, Vec<u32>)>,
    snap: Option<(GSession, Vec<u32>)>,
    base: Option<(GSession, Vec<u32>)>,
    stop: Option<Arc<AtomicBool>>,
}

const STOPPED: &str = "stopped";

impl GpuState {
    fn stopped(&self) -> bool {
        self.stop.as_ref().map(|s| s.load(Ordering::Relaxed)).unwrap_or(false)
    }

    fn prepare(&mut self, ids: &[u32]) -> Result<usize, String> {
        let usable = |c: &[u32]| c.len() < ids.len() && ids.starts_with(c);
        if let Some((_, c)) = &self.live {
            if usable(c) {
                let n = c.len();
                self.keep(n, ids);
                return Ok(n);
            }
        }
        if let Some((s, c)) = self.snap.clone() {
            if usable(&c) {
                self.live = None;
                self.model.restore()?;
                let n = c.len();
                self.live = Some((s, c));
                self.keep(n, ids);
                return Ok(n);
            }
        }
        if let Some((s, c)) = self.base.clone() {
            if usable(&c) {
                self.live = None;
                self.model.restore_base()?;
                let n = c.len();
                self.live = Some((s, c));
                self.keep(n, ids);
                return Ok(n);
            }
        }
        self.live = None;
        self.snap = None;
        self.base = None;
        let s = self.model.session()?;
        self.live = Some((s, Vec::new()));
        Ok(0)
    }

    fn keep(&mut self, from: usize, ids: &[u32]) {
        let ok = |t: &[u32]| t.len() <= from || ids.starts_with(t);
        if self.snap.as_ref().map(|(_, t)| !ok(t)).unwrap_or(false) {
            self.snap = None;
        }
        if self.base.as_ref().map(|(_, t)| !ok(t)).unwrap_or(false) {
            self.base = None;
        }
    }

    fn has_base(&self, prefix: &[u32]) -> bool {
        self.base.as_ref().map(|(_, c)| c.as_slice() == prefix).unwrap_or(false)
    }

    fn mark_base(&mut self) -> Result<(), String> {
        self.model.snapshot_base()?;
        self.base = self.live.clone();
        Ok(())
    }

    fn again(&mut self) -> Result<(), String> {
        let c = self.live.take().map(|l| l.1).ok_or("no active session")?;
        let mut probe = c.clone();
        probe.push(0);
        let from = self.prepare(&probe)?;
        let chunk = self.model.prefill_chunk();
        self.model.careful = true;
        let r = c[from..].chunks(chunk).try_for_each(|ch| if self.stopped() { Err(STOPPED.to_string()) } else { self.feed_once(ch, false, 0).map(|_| ()) });
        self.model.careful = false;
        r
    }

    fn feed(&mut self, toks: &[u32], want: bool, swaps: usize) -> Result<Option<Vec<f32>>, String> {
        match self.feed_once(toks, want, swaps) {
            Err(e) if e == crate::gmodel::LATE => {
                self.again()?;
                self.feed_once(toks, want, swaps)
            }
            r => r,
        }
    }

    fn spec(&mut self, anchor: u32, k: usize, params: &GenParams, rng: &mut u64) -> Result<(Vec<u32>, u32), String> {
        match self.spec_once(anchor, k, params, rng) {
            Err(e) if e == crate::gmodel::LATE => {
                self.again()?;
                self.spec_once(anchor, k, params, rng)
            }
            r => r,
        }
    }

    fn feed_once(&mut self, toks: &[u32], want: bool, swaps: usize) -> Result<Option<Vec<f32>>, String> {
        let (s, c) = self.live.as_mut().ok_or("no active session")?;
        match self.model.forward_batch(s, toks, want) {
            Ok(r) => {
                c.extend_from_slice(toks);
                self.model.maintain_n(toks.len(), swaps)?;
                Ok(r)
            }
            Err(e) => {
                if e != crate::gmodel::LATE {
                    self.live = None;
                }
                Err(e)
            }
        }
    }

    fn spec_once(&mut self, anchor: u32, k: usize, params: &GenParams, rng: &mut u64) -> Result<(Vec<u32>, u32), String> {
        let (s, c) = self.live.as_mut().ok_or("no active session")?;
        let greedy = params.temp <= 0.0;
        let td = Instant::now();
        let (cands, hp) = self.model.draft_cands(anchor, s.pos)?;
        let spent = td.elapsed().as_secs_f64();
        let dr = self.model.drafter.as_ref().ok_or("no drafter")?;
        let (d, qs) = if greedy { (dr.walk(anchor, &cands, &hp, true), Vec::new()) } else { dr.walk_sample(anchor, &cands, &hp, params.temp, params.top_p, rng) };
        let sure = dr.sure(anchor, &cands, &hp, &d);
        let k = self.fit.many(&sure, k.min(d.len()), spent as f32);
        let mut toks = Vec::with_capacity(k + 1);
        toks.push(anchor);
        toks.extend_from_slice(&d[..k]);
        let before = s.clone();
        let (plain, easy) = (self.model.prot, self.model.easy);
        if easy < plain {
            self.model.prots = (0..8).map(|t| (if t < k && self.fit.chance(sure[t]) >= 0.92 { easy } else { plain } as u32) << (4 * t)).sum();
        }
        let tv = Instant::now();
        let r = self.model.verify(s, &toks);
        self.model.prots = self.model.prots_all(plain);
        let lg = match r {
            Ok(v) => v,
            Err(e) => {
                if e != crate::gmodel::LATE {
                    self.live = None;
                }
                return Err(e);
            }
        };
        let mut acc = 0;
        let next = loop {
            let row = lg.row(acc);
            if acc == k {
                break model::sample(row, params.temp, params.top_k, params.top_p, rng);
            }
            if greedy {
                let t = model::argmax(row);
                if t == d[acc] {
                    acc += 1;
                    continue;
                }
                break t;
            }
            let p = model::sample_dist(row, params.temp, params.top_k, params.top_p);
            let pd = p.iter().find(|x| x.0 == d[acc]).map(|x| x.1).unwrap_or(0.0);
            let qd = qs[acc].iter().find(|x| x.0 == d[acc]).map(|x| x.1).unwrap_or(1.0).max(1e-9);
            if model::uniform(rng) < (pd / qd).min(1.0) {
                acc += 1;
                continue;
            }
            let res: Vec<(u32, f32)> = p.iter().map(|&(t, pt)| (t, (pt - qs[acc].iter().find(|x| x.0 == t).map(|x| x.1).unwrap_or(0.0)).max(0.0))).collect();
            let z: f32 = res.iter().map(|r| r.1).sum();
            break if z > 1e-9 { model::draw(&res.iter().map(|&(t, v)| (t, v / z)).collect::<Vec<_>>(), rng) } else { model::draw(&p, rng) };
        };
        if acc < k {
            self.model.rollback_to(s, &before, &toks, acc)?;
        }
        c.extend_from_slice(&toks[..=acc]);
        self.model.maintain_n(acc + 1, 3)?;
        self.fit.learn(&sure, k, acc);
        self.fit.time(k + 1, tv.elapsed().as_secs_f32());
        Ok((d[..acc].to_vec(), next))
    }

    fn check(&mut self, anchor: u32, guess: &[u32], params: &GenParams, rng: &mut u64) -> Result<(Vec<u32>, u32), String> {
        let (s, c) = self.live.as_mut().ok_or("no active session")?;
        let mut toks = Vec::with_capacity(guess.len() + 1);
        toks.push(anchor);
        toks.extend_from_slice(guess);
        let before = s.clone();
        let lg = match self.model.forward_verify(s, &toks) {
            Ok(v) => v,
            Err(e) => {
                self.live = None;
                return Err(e);
            }
        };
        let vocab = lg.len() / toks.len();
        let mut acc = 0;
        let next = loop {
            let t = model::sample(&lg[acc * vocab..(acc + 1) * vocab], params.temp, params.top_k, params.top_p, rng);
            if acc == guess.len() || t != guess[acc] {
                break t;
            }
            acc += 1;
        };
        if acc < guess.len() {
            self.model.rollback_to(s, &before, &toks, acc)?;
        }
        c.extend_from_slice(&toks[..=acc]);
        self.model.maintain_n(acc + 1, 3)?;
        Ok((guess[..acc].to_vec(), next))
    }

    fn mark(&mut self) -> Result<(), String> {
        self.snap = None;
        self.model.snapshot()?;
        self.snap = self.live.clone();
        Ok(())
    }
}

pub const MODEL_ID: &str = "qwen4-35b-a3b";

pub fn models_dir() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_default();
    let exe_dir = std::env::current_exe().ok().and_then(|path| path.parent().map(Path::to_path_buf));
    choose_models_dir(&cwd, exe_dir.as_deref())
}

fn choose_models_dir(cwd: &Path, exe_dir: Option<&Path>) -> PathBuf {
    let cwd_models = cwd.join(".models");
    let mut candidates = vec![cwd_models.clone()];
    if let Some(dir) = exe_dir {
        if let Some(root) = dir.parent() {
            candidates.push(root.join(".models"));
        }
        if let Some(root) = dir.parent().and_then(Path::parent) {
            candidates.push(root.join(".models"));
        }
    }
    candidates.into_iter().find(|path| path.is_dir()).unwrap_or(cwd_models)
}

fn is_weights(name: &str) -> bool {
    name.ends_with(".gguf") && !name.starts_with("mtp-") && !name.starts_with("mmproj")
}

fn candidate_dirs(subdirs: &[String], prefer: Option<&str>) -> Vec<Option<String>> {
    let mut sorted = subdirs.to_vec();
    sorted.sort();
    sorted.dedup();
    let prefer = prefer.filter(|p| !p.is_empty() && !p.contains(['/', '\\', ':']) && p != &"..");
    let mut preferred = Vec::new();
    if let Some(p) = prefer {
        if sorted.iter().any(|s| s == p) {
            preferred.push(p.to_string());
        } else {
            let normalize = |s: &str| s.to_lowercase().replace('_', "-");
            let wanted = normalize(p);
            let suffix = format!("-{wanted}");
            if let Some(d) = sorted.iter().find(|s| {
                let name = normalize(s);
                name == wanted || name.ends_with(&suffix)
            }) {
                preferred.push(d.clone());
            }
        }
    }
    let mut dirs: Vec<Option<String>> = preferred.iter().cloned().map(Some).collect();
    dirs.push(None);
    for name in sorted {
        if !preferred.contains(&name) {
            dirs.push(Some(name));
        }
    }
    dirs
}

fn find_variant_in(root: &Path, prefer: Option<&str>) -> Option<PathBuf> {
    let subdirs: Vec<String> = std::fs::read_dir(root)
        .map(|rd| rd.flatten().filter(|e| e.path().is_dir()).map(|e| e.file_name().to_string_lossy().into_owned()).collect())
        .unwrap_or_default();
    for choice in candidate_dirs(&subdirs, prefer) {
        let dir = match choice {
            Some(name) => root.join(name),
            None => root.to_path_buf(),
        };
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        let mut files: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.file_name().and_then(|n| n.to_str()).map(is_weights).unwrap_or(false)).collect();
        files.sort();
        for f in files {
            let name = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.contains("-of-") && !name.contains("-00001-of-") {
                continue;
            }
            if let Ok(m) = gguf::Model::open(&f) {
                if m.missing.is_empty() && m.shards.iter().all(|s| s.complete) {
                    return Some(f);
                }
            }
        }
    }
    None
}

pub fn find_variant(id: &str, prefer: Option<&str>) -> Option<PathBuf> {
    find_variant_in(&models_dir().join(id), prefer)
}

pub fn drafter_dir(id: &str) -> Option<PathBuf> {
    let rd = std::fs::read_dir(models_dir().join(id)).ok()?;
    rd.flatten().map(|e| e.path()).find(|p| p.is_dir() && p.file_name().and_then(|n| n.to_str()).map(|n| n == "turbo").unwrap_or(false) && p.join("model.safetensors").is_file() && p.join("config.json").is_file())
}

pub fn load(context: usize) -> Result<Engine, String> {
    let id = MODEL_ID;
    let tdir = drafter_dir(id);
    let path = find_variant(id, Some("ud_iq2_xxs")).ok_or_else(|| format!("{id} is not downloaded in {}", models_dir().join(id).display()))?;
    ipc::log("info", format!("loading {}", path.display()));
    let usage_path = path.parent().map(|p| p.join("expert-usage.bin")).unwrap_or_else(|| PathBuf::from("expert-usage.bin"));
    let head = gguf::Gguf::open(&path)?;
    let tok = tokenizer::Tokenizer::from_gguf(&head)?;
    let model = Arc::new(model::Model::load(Path::new(&path))?);
    let probe = crate::hw::probe().map_err(|e| format!("GPU unavailable: {e}"))?;
    let (index, full) = probe.compute_gpu().map(|g| (g.index, g.usable_vram_bytes())).ok_or("no graphics card with Vulkan compute was found")?;
    let step: u64 = 384 << 20;
    let mut cut: u64 = 0;
    let gpu = loop {
        let budget = full.saturating_sub(cut);
        let retry = cut < 3 * step;
        match GpuModel::load(Arc::clone(&model), index, context, budget, tdir.is_some()) {
            Ok(mut g) => {
                ipc::log("info", format!("GPU: {:.2} GB in VRAM, {} expert cache slots, budget {:.2} GB, context {context}", g.g.vram_used as f64 / 1e9, g.cached_experts().1, budget as f64 / 1e9));
                if let Some(dir) = &tdir {
                    match g.attach_drafter(dir) {
                        Ok(()) => ipc::log("info", format!("turbo drafter loaded from {}", dir.display())),
                        Err(e) if retry && e.contains("allocat") => {
                            ipc::log("info", format!("turbo drafter did not fit ({e}), reloading with a smaller expert cache"));
                            drop(g);
                            cut += step;
                            continue;
                        }
                        Err(e) => ipc::log("info", format!("turbo drafter unavailable: {e}")),
                    }
                }
                if let Some(v) = read_usage(&usage_path, model.cfg.n_layer, model.cfg.n_expert) {
                    g.set_usage(&v);
                }
                break GpuState { fit: Fit::new(), model: g, live: None, snap: None, base: None, stop: None };
            }
            Err(e) if retry && e.contains("allocat") => {
                ipc::log("info", format!("GPU load did not fit ({e}), retrying with a smaller expert cache"));
                cut += step;
            }
            Err(e) => return Err(format!("GPU load failed: {e}")),
        }
    };
    Ok(Engine { gpu: std::sync::Mutex::new(gpu), tok, usage_path })
}

pub const PREFILL_SWAPS_PER_TOKEN: usize = 4;

#[derive(Clone)]
pub struct GenParams {
    pub effort: Effort,
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub max_tokens: usize,
    pub tool_schema: Option<String>,
}

impl GenParams {
    pub fn for_effort(effort: Effort, max_tokens: usize) -> GenParams {
        if effort == Effort::Off {
            GenParams { effort, temp: 0.7, top_k: 20, top_p: 0.8, max_tokens, tool_schema: None }
        } else {
            GenParams { effort, temp: 1.0, top_k: 20, top_p: 0.95, max_tokens, tool_schema: None }
        }
    }
}

fn run(gpu: &mut GpuState, ts: &[u32], want: bool, swaps: usize) -> Option<Vec<f32>> {
    gpu.feed(ts, want, swaps).unwrap_or_else(|e| {
        ipc::log("error", format!("GPU forward failed: {e}"));
        None
    })
}

struct Turn {
    calls: Vec<tokenizer::ToolCall>,
    n: usize,
    cancelled: bool,
    full: bool,
    prompt: usize,
    reused: usize,
    ttft_ms: f64,
    secs: f64,
}

fn seen_before(all: &[u32], most: usize) -> Vec<u32> {
    let n = all.len();
    for len in [4usize, 3, 2] {
        if n <= len {
            continue;
        }
        let tail = &all[n - len..];
        if let Some(j) = (0..n - len).rev().find(|&j| &all[j..j + len] == tail) {
            return all[j + len..(j + len + most).min(n)].to_vec();
        }
    }
    Vec::new()
}

fn too_long(n: usize, limit: usize) -> String {
    format!("This chat is {n} tokens long, which is more than the context length of {limit} tokens. Compact the chat, raise the context length, or start a new chat.")
}

fn seed(start: &Instant) -> u64 {
    (start.elapsed().as_nanos() as u64) ^ 0x9E37_79B9_7F4A_7C15 ^ (std::process::id() as u64) << 32
}

fn about_users(tok: &tokenizer::Tokenizer, ids: &[u32]) -> bool {
    let tail = tok.decode(&ids[ids.len().saturating_sub(1500)..]);
    let from = ["<｜User｜>", "<|im_start|>user\n", "<|user|>", "<|turn>user\n", "<|start|>user"].iter().filter_map(|m| tail.rfind(m).map(|i| i + m.len())).max().unwrap_or(0);
    let ask = tail[from..].rsplit("</tool_result>").next().unwrap_or("").to_lowercase();
    ask.split_whitespace().filter(|w| !w.contains(['/', '\\'])).any(|w| w.contains("user")) || ask.contains("用户")
}

fn weary(lg: &[f32], heard: &[bool]) -> Vec<f32> {
    lg.iter().enumerate().map(|(i, x)| if !heard.get(i).copied().unwrap_or(false) { *x } else if *x > 0.0 { x / 1.05 } else { x * 1.05 }).collect()
}

fn redo(id: &str) {
    ipc::send(&Json::obj().set("type", "tokens").set("id", id).set("text", "").set("count", 0usize).set("think", false).set("redo", true));
}

fn run_turn(engine: &Engine, id: &str, ids: &[u32], params: &GenParams, cancel: &Arc<AtomicBool>, base_len: usize) -> Result<Turn, String> {
    let mut leads = Vec::new();
    loop {
        match turn_once(engine, id, ids, params, cancel, base_len, &leads)? {
            Ok(t) => return Ok(t),
            Err(lead) => {
                redo(id);
                leads.push(lead);
            }
        }
    }
}

fn turn_once(engine: &Engine, id: &str, ids: &[u32], params: &GenParams, cancel: &Arc<AtomicBool>, base_len: usize, leads: &[u32]) -> Result<Result<Turn, u32>, String> {
    let own;
    let params = if engine.tok.lfm_tools {
        own = GenParams { temp: 0.2, top_k: 80, top_p: 1.0, ..params.clone() };
        &own
    } else {
        params
    };
    let tok = &engine.tok;
    let start = Instant::now();
    let mut gpu_guard = engine.gpu.lock().unwrap_or_else(|e| e.into_inner());
    let mut max_tokens = params.max_tokens;
    let limit = gpu_guard.model.max_t;
    if ids.len() + 16 > limit {
        return Err(too_long(ids.len(), limit));
    }
    max_tokens = max_tokens.min(limit - ids.len() - 8);
    let reused = gpu_guard.prepare(ids).unwrap_or_else(|e| {
        ipc::log("error", format!("GPU session failed: {e}"));
        0
    });
    ipc::send(&Json::obj().set("type", "gen_start").set("id", id).set("prompt_tokens", ids.len()).set("prefilled_tokens", reused));
    let mut logits = None;
    let mut cancelled = false;
    let chunk = gpu_guard.model.prefill_chunk();
    let end = ids.len() - 1;
    let split = if base_len > reused && base_len <= end && !gpu_guard.has_base(&ids[..base_len]) { base_len } else { reused };
    let hold = tok.reply_at(ids).filter(|h| *h > split && ids.len() - h <= chunk).unwrap_or(end);
    let near = reused > 0 && hold - reused <= 300;
    let save = |g: &mut GpuState| {
        if let Err(e) = g.mark() {
            ipc::log("error", format!("GPU snapshot failed: {e}"));
        }
    };
    if near {
        save(&mut gpu_guard);
    }
    let mut done = reused;
    let long = ids.len() - reused > 32;
    for (a, b) in [(reused, split), (split, hold)] {
        for ch in ids[a..b].chunks(chunk) {
            if long {
                ipc::send(&Json::obj().set("type", "gen_progress").set("id", id).set("read", done).set("total", ids.len()));
            }
            done += ch.len();
            if cancel.load(Ordering::Relaxed) {
                cancelled = true;
                break;
            }
            run(&mut gpu_guard, ch, false, PREFILL_SWAPS_PER_TOKEN * ch.len());
        }
        if a == reused && split > reused && !cancelled {
            if let Err(e) = gpu_guard.mark_base() {
                ipc::log("error", format!("GPU base snapshot failed: {e}"));
            }
        }
    }
    if !cancelled {
        if !near {
            save(&mut gpu_guard);
        }
        logits = run(&mut gpu_guard, &ids[hold..], true, 3);
    }
    let ttft_ms = start.elapsed().as_secs_f64() * 1000.0;
    let stops: Vec<u32> = ["<|im_end|>", "<|endoftext|>", "<|return|>", "<|call|>", "<|user|>", "<|observation|>", "<turn|>"].iter().filter_map(|t| tok.special(t)).chain(Some(tok.eos)).collect();
    let mut rng = seed(&start);
    let first = Instant::now();
    let mut out = Out::new(id, tok, params, ids);
    if !out.thinking {
        out.said.extend(out.think_end);
    }
    let has_df = gpu_guard.model.drafter.is_some();
    let (mut ema, mut cool) = (3.0f32, if has_df { 3usize } else { 0 });
    let mut rest = 8usize;
    let (mut rate_s, mut rate_p, mut tries) = (0f64, 0f64, 0usize);
    gpu_guard.model.writing = true;
    gpu_guard.stop = Some(Arc::clone(cancel));
    let mut bans: Vec<u32> = Vec::new();
    if out.quiet {
        bans.extend(out.think_start);
    }
    let early: Vec<u32> = bans.iter().chain(leads).copied().collect();
    let pick = |lg: &[f32], rng: &mut u64, first: bool| -> u32 {
        if first && !leads.is_empty() {
            return model::sample_but(lg, &early, params.temp, params.top_k, params.top_p, rng);
        }
        if bans.iter().all(|&b| b as usize >= lg.len()) {
            return model::sample(lg, params.temp, params.top_k, params.top_p, rng);
        }
        model::sample_but(lg, &bans, params.temp, params.top_k, params.top_p, rng)
    };
    let mut heard: Vec<bool> = Vec::new();
    if tok.lfm_tools {
        heard.resize(tok.vocab_size(), false);
        ids.iter().for_each(|t| heard[*t as usize] = true);
        logits = logits.map(|l| weary(&l, &heard));
    }
    let mut next = logits.as_ref().map(|lg| pick(lg, &mut rng, true));
    let watch = leads.len() < 3 && !about_users(tok, ids);
    let mut strayed = None;
    let mut written: Vec<u32> = Vec::new();
    if let (false, Some(tc)) = (written.is_empty(), out.call.as_ref().and(out.tc.0)) {
        written.push(tc);
        if !out.lfm {
            written.extend(tok.encode("\n<function=computer>\n<parameter=action>\n"));
            written.pop();
        }
    }
    'gen: while !cancelled && out.n < max_tokens {
        if watch && out.strays() {
            break;
        }
        let Some(t) = next else { break };
        if stops.contains(&t) {
            break;
        }
        out.push(t);
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        let left = max_tokens - out.n;
        if left == 0 {
            break;
        }
        if !written.is_empty() {
            written.push(t);
            let guess = if out.call.is_some() { seen_before(&written, left.min(7)) } else { Vec::new() };
            if guess.len() >= 2 {
                match gpu_guard.check(t, &guess, params, &mut rng) {
                    Ok((acc, nt)) => {
                        for &a in &acc {
                            if stops.contains(&a) {
                                break 'gen;
                            }
                            out.push(a);
                            written.push(a);
                        }
                        next = Some(nt);
                    }
                    Err(e) => {
                        ipc::log("error", format!("GPU forward failed: {e}"));
                        next = None;
                    }
                }
                continue;
            }
        }
        if has_df && cool == 0 {
            let k = left.min(7);
            let ts = Instant::now();
            match gpu_guard.spec(t, k, params, &mut rng) {
                Ok((acc, nt)) => {
                    let dt = ts.elapsed().as_secs_f64();
                    ema = 0.7 * ema + 0.3 * acc.len() as f32;
                    let r = (acc.len() + 1) as f64 / dt.max(1e-6);
                    rate_s = if tries == 0 { 0.5 * r + 0.6 * rate_p } else { 0.8 * rate_s + 0.2 * r };
                    tries += 1;
                    if tries >= 3 && rate_p > 0.0 && rate_s < rate_p {
                        cool = rest;
                        rest = (rest * 2).min(96);
                        tries = 0;
                    } else if tries >= 6 {
                        rest = 8;
                    }
                    for &a in &acc {
                        if stops.contains(&a) {
                            break 'gen;
                        }
                        out.push(a);
                        if !written.is_empty() {
                            written.push(a);
                        }
                    }
                    next = Some(nt);
                }
                Err(e) => {
                    ipc::log("error", format!("GPU forward failed: {e}"));
                    next = None;
                }
            }
            continue;
        }
        let ts = Instant::now();
        let mut lg = run(&mut gpu_guard, &[t], true, 3);
        if !heard.is_empty() {
            heard[t as usize] = true;
            lg = lg.map(|l| weary(&l, &heard));
        }
        let dt = ts.elapsed().as_secs_f64();
        rate_p = if rate_p == 0.0 { 1.0 / dt.max(1e-6) } else { 0.8 * rate_p + 0.2 / dt.max(1e-6) };
        next = lg.as_ref().map(|lg| pick(lg, &mut rng, out.raw.trim().is_empty()));
        if cool > 0 {
            cool -= 1;
            if cool == 0 {
                ema = ema.max(1.5);
            }
        }
    }
    cancelled |= cancel.load(Ordering::Relaxed);
    if watch && !cancelled && out.strays() {
        strayed = out.lead();
    }
    gpu_guard.model.writing = false;
    gpu_guard.stop = None;
    drop(gpu_guard);
    if let Some(lead) = strayed {
        return Ok(Err(lead));
    }
    engine.save_usage();
    out.flush();
    if tok.style == tokenizer::ChatStyle::Qwen4 && !out.thinking && out.call.is_none() {
        tok.remember(&out.reasoning, &out.raw, &out.calls, &out.said);
    }
    if let Some(buf) = out.call.take() {
        if out.lfm {
            out.calls.extend(parse_lfm_calls(&buf));
        } else if let Some(c) = parse_call(&buf) {
            out.calls.push(c);
        }
    }
    let n = out.n;
    Ok(Ok(Turn { calls: out.calls, n, cancelled, full: !cancelled && n >= max_tokens && max_tokens < params.max_tokens, prompt: ids.len(), reused, ttft_ms, secs: first.elapsed().as_secs_f64() }))
}

fn parts(tok: &tokenizer::Tokenizer, messages: &[ChatMessage], tools: Option<&str>, wrote: usize) -> Json {
    let size = |s: &str| if s.is_empty() { 0 } else { tok.encode(s).len() };
    let (mut system, mut calls, mut chat) = (0, 0, wrote);
    for m in messages {
        let n = size(&m.content) + size(&m.reasoning);
        match m.role.as_str() {
            "system" => system += n,
            "tool" => calls += n,
            _ => chat += n,
        }
        calls += m.tool_calls.iter().map(|c| size(&c.name) + c.args.iter().map(|a| size(&a.0) + size(&a.1)).sum::<usize>()).sum::<usize>();
    }
    Json::obj().set("system", system).set("tools", tools.map(size).unwrap_or(0)).set("calls", calls).set("chat", chat)
}

fn calls_json(calls: &[tokenizer::ToolCall]) -> Json {
    Json::Arr(
        calls
            .iter()
            .map(|call| {
                let args = call.args.iter().map(|(key, value)| Json::Arr(vec![Json::from(key.as_str()), Json::from(value.as_str())])).collect();
                Json::obj().set("name", call.name.as_str()).set("args", Json::Arr(args))
            })
            .collect(),
    )
}

fn done_json(t: &Turn, total_n: usize, secs: f64, ttft: f64) -> Json {
    Json::obj()
        .set("tokens", total_n)
        .set("context_full", t.full)
        .set("context_used", t.prompt + t.n)
        .set("ttft_ms", ttft)
        .set("tok_s", if total_n > 1 { (total_n - 1) as f64 / secs.max(1e-9) } else { 0.0 })
        .set("prompt_tokens", t.prompt)
        .set("prefilled_tokens", t.reused)
}

fn plain_note(engine: &Engine, effort: Effort, plain: bool) -> String {
    if effort == Effort::Off && engine.tok.style != tokenizer::ChatStyle::Qwen4 {
        format!("{} {}", tools::DIRECT, if plain { tools::PLAIN } else { "" }).trim_end().to_string()
    } else {
        tools::PLAIN.to_string()
    }
}

fn plain_base(engine: &Engine, effort: Effort) -> Vec<u32> {
    tokenizer::chat_prompt_full(&engine.tok, &[ChatMessage::new("system", &plain_note(engine, effort, true))], effort, None, false).unwrap_or_default()
}

pub fn generate(engine: Arc<Engine>, id: String, mut messages: Vec<ChatMessage>, params: GenParams, cancel: Arc<AtomicBool>) {
    let noted = params.effort == Effort::Off && engine.tok.style != tokenizer::ChatStyle::Qwen4;
    if noted {
        messages.insert(0, ChatMessage::new("system", &plain_note(&engine, params.effort, false)));
    }
    messages.insert(noted as usize, ChatMessage::new("system", tools::STYLE));
    let tools = params.tool_schema.as_deref().filter(|_| tokenizer::supports_tools(&engine.tok));
    let ids = match tokenizer::chat_prompt_with(&engine.tok, &messages, params.effort, tools) {
        Ok(ids) => ids,
        Err(e) => {
            ipc::send(&Json::obj().set("type", "error").set("id", &id).set("message", e));
            return;
        }
    };
    let base = if noted { plain_base(&engine, params.effort) } else { Vec::new() };
    let base_len = if ids.starts_with(&base) { base.len() } else { 0 };
    match run_turn(&engine, &id, &ids, &params, &cancel, base_len) {
        Ok(t) => {
            ipc::send(&Json::obj().set("type", "done").set("id", &id).set("cancelled", t.cancelled).set("calls", calls_json(&t.calls)).set("stats", done_json(&t, t.n, t.secs, t.ttft_ms).set("parts", parts(&engine.tok, &messages, tools, t.n))));
            if std::env::var("LMX_STATS").is_ok() {
                let mut gpu = engine.gpu.lock().unwrap_or_else(|e| e.into_inner());
                let line = gpu.model.take_stats(t.n);
                ipc::log("info", format!("stats: {line}"));
            }
        }
        Err(e) => ipc::send(&Json::obj().set("type", "error").set("id", &id).set("message", e)),
    }
}

struct Out<'a> {
    id: &'a str,
    tok: &'a tokenizer::Tokenizer,
    dec: StreamDecoder,
    pending: String,
    pending_n: usize,
    n: usize,
    thinking: bool,
    think_end: Option<u32>,
    think_start: Option<u32>,
    skip_line: bool,
    call_sent: usize,
    told: usize,
    harmony: Option<[u32; 4]>,
    hmode: u8,
    hchan: String,
    last_flush: Instant,
    raw: String,
    reasoning: String,
    think_n: usize,
    quiet: bool,
    mute: bool,
    spots: Vec<(usize, usize)>,
    said: Vec<u32>,
    call: Option<String>,
    calls: Vec<tokenizer::ToolCall>,
    tc: (Option<u32>, Option<u32>),
    lfm: bool,
}

impl<'a> Out<'a> {
    fn new(id: &'a str, tok: &'a tokenizer::Tokenizer, params: &GenParams, ids: &[u32]) -> Out<'a> {
        let marks = tok.think_marks();
        Out {
            id,
            tok,
            dec: StreamDecoder::default(),
            pending: String::new(),
            pending_n: 0,
            n: 0,
            thinking: tok.opens_think(ids),
            think_end: marks.map(|m| m.1),
            think_start: marks.map(|m| m.0),
            skip_line: false,
            call_sent: 0,
            told: 0,
            harmony: if tok.style == tokenizer::ChatStyle::Harmony { ["<|channel|>", "<|message|>", "<|end|>", "<|start|>"].iter().map(|s| tok.special(s)).collect::<Option<Vec<u32>>>().map(|v| [v[0], v[1], v[2], v[3]]) } else { None },
            hmode: if ids.last().copied() == tok.special("<|message|>") { 0 } else { 1 },
            hchan: String::new(),
            last_flush: Instant::now(),
            raw: String::new(),
            reasoning: String::new(),
            think_n: 0,
            quiet: params.effort == Effort::Off,
            mute: false,
            spots: Vec::new(),
            said: Vec::new(),
            call: None,
            calls: Vec::new(),
            tc: if tok.lfm_tools { (tok.special("<|tool_call_start|>"), tok.special("<|tool_call_end|>")) } else { (tok.special("<tool_call>"), tok.special("</tool_call>")) },
            lfm: tok.lfm_tools,
        }
    }

    fn lead(&self) -> Option<u32> {
        self.said.iter().copied().find(|t| Some(*t) != self.think_start && Some(*t) != self.think_end && !self.tok.decode(&[*t]).trim().is_empty())
    }

    fn strays(&self) -> bool {
        if self.n > 72 || self.call.is_some() || self.thinking {
            return false;
        }
        let s = self.raw.trim_start().to_lowercase().replace('’', "'");
        if !self.quiet {
            return false;
        }
        if ["let me break this down", "let me think", "let me consider", "let me recall", "first, i should", "first, i need", "i should clarify", "i need to figure"].iter().any(|p| s.contains(p)) {
            return true;
        }
        let s = s.lines().next().unwrap_or("").trim_start_matches(['*', '#', ' ', '1', '.']);
        ["the user is ", "the user wants", "the user ask", "the user's ", "the user just", "the user has", "the user need", "the user would", "this user ", "用户"].iter().any(|p| s.contains(p)) || ["thinking process", "okay, i need to", "okay, let me", "okay, so i", "we need to answer", "we are asked", "let me think", "analyze the request"].iter().any(|p| s.starts_with(p))
    }

    fn hush(&mut self) -> bool {
        let on = self.quiet && self.thinking;
        if on {
            self.pending.clear();
            self.pending_n = 0;
        }
        on
    }

    fn was_thinking(&mut self) {
        let text = std::mem::take(&mut self.raw);
        self.pending.clear();
        self.pending_n = 0;
        if text.trim().is_empty() {
            return;
        }
        redo(self.id);
        if !self.quiet {
            self.reasoning.push_str(&text);
            ipc::send(&Json::obj().set("type", "tokens").set("id", self.id).set("text", text).set("count", 0usize).set("think", true).set("think_done", true));
        }
        self.last_flush = Instant::now();
    }

    fn think_over(&mut self) {
        if self.hush() {
            self.thinking = false;
            return;
        }
        ipc::send(&Json::obj().set("type", "tokens").set("id", self.id).set("text", std::mem::take(&mut self.pending)).set("count", self.pending_n + 1).set("think", true).set("think_done", true));
        self.pending_n = 0;
        self.thinking = false;
        self.last_flush = Instant::now();
    }

    fn push(&mut self, t: u32) {
        self.n += 1;
        self.said.push(t);
        if self.tc.0.is_some() && Some(t) == self.tc.0 {
            self.flush();
            self.call = Some(String::new());
            self.call_sent = 0;
            self.told = self.n;
            self.last_flush = Instant::now();
            ipc::send(&Json::obj().set("type", "tool_prep").set("id", self.id).set("state", "start").set("count", 1usize));
            return;
        }
        if let Some(buf) = self.call.as_mut() {
            if Some(t) == self.tc.1 {
                let s = std::mem::take(buf);
                self.call = None;
                if self.lfm {
                    self.calls.extend(parse_lfm_calls(&s));
                } else if let Some(c) = parse_call(&s) {
                    self.calls.push(c);
                }
                ipc::send(&Json::obj().set("type", "tool_prep").set("id", self.id).set("state", "end").set("count", self.n - self.told));
                return;
            }
            buf.push_str(&self.dec.push(self.tok, t));
            if self.last_flush.elapsed().as_millis() >= 50 {
                let name = if self.lfm {
                    let b = buf.trim_start().trim_start_matches('[').trim_start();
                    b.find('(').map(|e| b[..e].trim().to_string()).filter(|n| !n.is_empty())
                } else {
                    buf.find("<function=").and_then(|i| buf[i + 10..].find('>').map(|e| buf[i + 10..i + 10 + e].to_string()))
                };
                let mut from = self.call_sent.min(buf.len());
                while !buf.is_char_boundary(from) {
                    from -= 1;
                }
                let delta = buf[from..].to_string();
                self.call_sent = buf.len();
                self.last_flush = Instant::now();
                ipc::send(&Json::obj().set("type", "tool_prep").set("id", self.id).set("state", "progress").set("chars", buf.len()).set("name", name).set("delta", delta).set("count", self.n - self.told));
                self.told = self.n;
            }
            return;
        }
        if let Some([chan, msg, end, start]) = self.harmony {
            if t == chan {
                self.hmode = 2;
                self.hchan.clear();
                return;
            }
            if t == msg {
                self.hmode = 0;
                let analysis = self.hchan.trim().starts_with("analysis");
                if analysis != self.thinking {
                    self.flush();
                }
                self.thinking = analysis;
                return;
            }
            if t == end {
                if self.hush() {
                    self.thinking = false;
                } else if self.thinking {
                    ipc::send(&Json::obj().set("type", "tokens").set("id", self.id).set("text", std::mem::take(&mut self.pending)).set("count", self.pending_n + 1).set("think", true).set("think_done", true));
                    self.pending_n = 0;
                    self.thinking = false;
                    self.last_flush = Instant::now();
                } else {
                    self.flush();
                }
                self.hmode = 1;
                return;
            }
            if t == start {
                self.hmode = 1;
                return;
            }
            if self.hmode == 2 {
                let piece = self.dec.push(self.tok, t);
                self.hchan.push_str(&piece);
                return;
            }
            if self.hmode == 1 {
                let _ = self.dec.push(self.tok, t);
                return;
            }
        }
        if !self.thinking && Some(t) == self.think_start && self.think_end.is_some() && self.raw.trim().is_empty() {
            self.thinking = true;
            self.skip_line = self.tok.style == tokenizer::ChatStyle::Gemma;
            return;
        }
        if self.skip_line {
            let piece = self.dec.push(self.tok, t);
            if piece.contains('\n') {
                self.skip_line = false;
            }
            return;
        }
        if self.thinking && Some(t) == self.think_end {
            self.think_over();
            return;
        }
        if !self.thinking && Some(t) == self.think_end && self.think_end.is_some() && !self.raw.contains("think>") && !self.raw.contains('`') {
            self.was_thinking();
            return;
        }
        let piece = self.dec.push(self.tok, t);
        if self.thinking {
            self.reasoning.push_str(&piece);
            self.think_n += 1;
        } else {
            self.spots.push((self.said.len() - 1, self.raw.len()));
            self.raw.push_str(&piece);
        }
        self.pending.push_str(&piece);
        self.pending_n += 1;
        if self.last_flush.elapsed().as_millis() >= 16 || self.n == 1 {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if self.mute {
            self.pending.clear();
            self.pending_n = 0;
        }
        if self.pending_n > 0 && !self.hush() {
            ipc::send(&Json::obj().set("type", "tokens").set("id", self.id).set("text", std::mem::take(&mut self.pending)).set("count", self.pending_n).set("think", self.thinking));
            self.pending_n = 0;
            self.last_flush = Instant::now();
        }
    }
}
pub fn parse_messages(msg: &Json) -> Vec<ChatMessage> {
    if let Some(arr) = msg.get("messages").and_then(|m| m.as_arr()) {
        let out: Vec<ChatMessage> = arr
            .iter()
            .filter_map(|m| {
                let role = m.str_of("role")?;
                if !matches!(role, "user" | "assistant" | "system" | "tool") {
                    return None;
                }
                let mut cm = ChatMessage::new(role, m.str_of("content").unwrap_or(""));
                cm.reasoning = m.str_of("reasoning").unwrap_or("").to_string();
                if let Some(calls) = m.get("tool_calls") {
                    json_calls(calls, &mut cm.tool_calls);
                }
                Some(cm)
            })
            .collect();
        if !out.is_empty() {
            return out;
        }
    }
    vec![ChatMessage::new("user", msg.str_of("prompt").unwrap_or(""))]
}

fn json_arg(v: &Json) -> Option<String> {
    match v {
        Json::Null => None,
        Json::Str(s) => Some(s.clone()),
        Json::Bool(b) => Some(b.to_string()),
        Json::Num(n) if n.fract() == 0.0 && n.abs() < 1e15 => Some(format!("{}", *n as i64)),
        other => Some(other.to_string()),
    }
}

fn json_calls(j: &Json, out: &mut Vec<tokenizer::ToolCall>) {
    match j {
        Json::Arr(items) => items.iter().for_each(|i| json_calls(i, out)),
        Json::Obj(_) => {
            let f = j.get("function").filter(|f| matches!(f, Json::Obj(_))).unwrap_or(j);
            let Some(name) = f.str_of("name") else { return };
            let mut args = Vec::new();
            let a = f.get("arguments").or_else(|| f.get("parameters")).or_else(|| f.get("args"));
            let parsed = match a {
                Some(Json::Str(s)) => crate::json::parse(s).ok(),
                Some(other) => Some(other.clone()),
                None => None,
            };
            if let Some(Json::Obj(kv)) = parsed {
                for (k, v) in kv {
                    if let Some(s) = json_arg(&v) {
                        args.push((k, s));
                    }
                }
            }
            out.push(tokenizer::ToolCall { name: name.to_string(), args });
        }
        _ => {}
    }
}

struct Py<'a> {
    b: &'a [u8],
    i: usize,
}

impl Py<'_> {
    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }
    fn ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.i += 1;
        }
    }
    fn ident(&mut self) -> String {
        let s = self.i;
        while matches!(self.peek(), Some(c) if c.is_ascii_alphanumeric() || c == b'_' || c == b'.' || c == b'-') {
            self.i += 1;
        }
        String::from_utf8_lossy(&self.b[s..self.i]).into_owned()
    }
    fn string(&mut self) -> Option<String> {
        let q = self.peek()?;
        let triple = self.b.get(self.i..self.i + 3) == Some(&[q, q, q][..]);
        self.i += if triple { 3 } else { 1 };
        let mut out: Vec<u8> = Vec::new();
        loop {
            let c = self.peek()?;
            if c == q && (!triple || self.b.get(self.i..self.i + 3) == Some(&[q, q, q][..])) {
                self.i += if triple { 3 } else { 1 };
                return Some(String::from_utf8_lossy(&out).into_owned());
            }
            if c == b'\\' {
                self.i += 1;
                let e = self.peek()?;
                self.i += 1;
                match e {
                    b'n' => out.push(b'\n'),
                    b't' => out.push(b'\t'),
                    b'r' => out.push(b'\r'),
                    b'0' => out.push(0),
                    b'\\' | b'\'' | b'"' => out.push(e),
                    b'\n' => {}
                    b'u' | b'x' => {
                        let n = if e == b'u' { 4 } else { 2 };
                        let hex = self.b.get(self.i..self.i + n).and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u32::from_str_radix(h, 16).ok());
                        match hex.and_then(char::from_u32) {
                            Some(ch) => {
                                self.i += n;
                                let mut buf = [0u8; 4];
                                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                            }
                            None => out.extend_from_slice(&[b'\\', e]),
                        }
                    }
                    other => out.extend_from_slice(&[b'\\', other]),
                }
                continue;
            }
            out.push(c);
            self.i += 1;
        }
    }
    fn bracket(&mut self) -> Option<String> {
        let s = self.i;
        let mut depth = 0i32;
        while let Some(c) = self.peek() {
            match c {
                b'\'' | b'"' => {
                    self.string()?;
                    continue;
                }
                b'[' | b'{' | b'(' => depth += 1,
                b']' | b'}' | b')' => {
                    depth -= 1;
                    if depth == 0 {
                        self.i += 1;
                        break;
                    }
                }
                _ => {}
            }
            self.i += 1;
        }
        let raw = String::from_utf8_lossy(&self.b[s..self.i]).into_owned();
        let fixed = raw.replace('\'', "\"").replace("True", "true").replace("False", "false").replace("None", "null");
        Some(crate::json::parse(&fixed).map(|j| j.to_string()).unwrap_or(raw))
    }
    fn value(&mut self) -> Option<Option<String>> {
        let c = self.peek()?;
        if c == b'\'' || c == b'"' {
            return self.string().map(Some);
        }
        if matches!(c, b'r' | b'R' | b'f' | b'F' | b'b' | b'B') && matches!(self.b.get(self.i + 1), Some(b'\'' | b'"')) {
            self.i += 1;
            return self.string().map(Some);
        }
        if c == b'[' || c == b'{' {
            return self.bracket().map(Some);
        }
        let s = self.i;
        while matches!(self.peek(), Some(c) if !matches!(c, b',' | b')' | b']')) {
            self.i += 1;
        }
        let w = String::from_utf8_lossy(&self.b[s..self.i]).trim().to_string();
        Some(match w.as_str() {
            "None" | "null" => None,
            "True" | "true" => Some("true".into()),
            "False" | "false" => Some("false".into()),
            _ => Some(w),
        })
    }
}

pub fn parse_lfm_calls(s: &str) -> Vec<tokenizer::ToolCall> {
    let t = s.trim();
    let mut out = Vec::new();
    let body = t.trim_start_matches('[').trim_start();
    if body.starts_with('{') {
        if let Ok(j) = crate::json::parse(t) {
            json_calls(&j, &mut out);
            return out;
        }
    }
    let mut p = Py { b: t.as_bytes(), i: 0 };
    p.ws();
    if p.peek() == Some(b'[') {
        p.i += 1;
    }
    loop {
        p.ws();
        match p.peek() {
            None | Some(b']') => break,
            Some(b',') => {
                p.i += 1;
                continue;
            }
            _ => {}
        }
        let name = p.ident();
        p.ws();
        if name.is_empty() || p.peek() != Some(b'(') {
            break;
        }
        p.i += 1;
        let mut args: Vec<(String, String)> = Vec::new();
        let mut pos = 0usize;
        let mut closed = false;
        loop {
            p.ws();
            match p.peek() {
                None => break,
                Some(b')') => {
                    p.i += 1;
                    closed = true;
                    break;
                }
                Some(b',') => {
                    p.i += 1;
                    continue;
                }
                _ => {}
            }
            let save = p.i;
            let key = p.ident();
            p.ws();
            let key = if !key.is_empty() && p.peek() == Some(b'=') {
                p.i += 1;
                p.ws();
                key
            } else {
                p.i = save;
                let k = tools::positional(&name, pos).unwrap_or("value").to_string();
                pos += 1;
                k
            };
            let before = p.i;
            match p.value() {
                Some(Some(v)) => args.push((key, v)),
                Some(None) => {}
                None => break,
            }
            if p.i == before {
                p.i += 1;
            }
        }
        out.push(tokenizer::ToolCall { name, args });
        if !closed {
            break;
        }
    }
    out
}

fn loose_args(body: &str) -> Vec<(String, String)> {
    let known = |k: &str| !k.is_empty() && k.len() <= 24 && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    if let Some(Json::Obj(o)) = body.find('{').and_then(|a| body.rfind('}').filter(|b| *b > a).and_then(|b| crate::json::parse(&body[a..=b]).ok())) {
        let v: Vec<(String, String)> = o.iter().filter(|(k, _)| known(k)).map(|(k, v)| (k.to_string(), v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string()))).collect();
        if !v.is_empty() {
            return v;
        }
    }
    let mut out: Vec<(String, String)> = Vec::new();
    let mut rest = body;
    while let Some(a) = rest.find('<') {
        let r = &rest[a + 1..];
        let Some(e) = r.find('>') else { break };
        let tag = &r[..e];
        let after = &r[e + 1..];
        let named = tag.find("name=").map(|p| tag[p + 5..].trim_start_matches(['"', '\'']).split(['"', '\'', ' ', '>']).next().unwrap_or("")).or_else(|| tag.split_once('=').map(|x| x.1.trim_matches(['"', '\'', ' '])));
        let bare = tag.trim();
        let key = named.unwrap_or(bare);
        let end = if named.is_some() { ["</parameter", "<parameter "].iter().filter_map(|m| after.find(m)).min().or_else(|| after.rfind("</")) } else { after.find(&format!("</{bare}>")) };
        match end.filter(|_| !tag.starts_with('/') && known(key) && !tag.contains("invoke") && !tag.contains("function")) {
            Some(end) => {
                out.push((key.to_string(), after[..end].to_string()));
                rest = &after[end..];
            }
            None => rest = after,
        }
    }
    out
}

pub fn parse_call(s: &str) -> Option<tokenizer::ToolCall> {
    let f = s.find("<function=")?;
    let rest = &s[f + 10..];
    let e = rest.find('>')?;
    let name = rest[..e].trim().to_string();
    let mut body = &rest[e + 1..];
    let mut args = Vec::new();
    while let Some(p) = body.find("<parameter=") {
        let r = &body[p + 11..];
        let Some(e) = r.find('>') else { break };
        let key = r[..e].trim().to_string();
        let r2 = &r[e + 1..];
        let end = r2.find("</parameter>").or_else(|| r2.find("<parameter=")).or_else(|| r2.find("</function>")).unwrap_or(r2.len());
        let mut v = &r2[..end];
        if let Some(x) = v.strip_prefix("\r\n").or_else(|| v.strip_prefix('\n')) {
            v = x;
        }
        if let Some(x) = v.strip_suffix("\r\n").or_else(|| v.strip_suffix('\n')) {
            v = x;
        }
        args.push((key, v.to_string()));
        body = &r2[end..];
    }
    if args.is_empty() {
        args = loose_args(rest[e + 1..].split("</function>").next().unwrap_or(""));
    }
    (!name.is_empty()).then_some(tokenizer::ToolCall { name, args })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|item| item.to_string()).collect()
    }

    #[test]
    fn candidate_dirs_match_requested_variant_suffix() {
        let dirs = candidate_dirs(&names(&["ggml-org-Q4_K_M", "turbo", "unsloth-UD-IQ2_XXS"]), Some("ud_iq2_xxs"));
        assert_eq!(
            dirs,
            vec![
                Some("unsloth-UD-IQ2_XXS".to_string()),
                None,
                Some("ggml-org-Q4_K_M".to_string()),
                Some("turbo".to_string()),
            ]
        );
    }

    #[test]
    fn candidate_dirs_default_to_root_then_sorted_subdirs() {
        let dirs = candidate_dirs(&names(&["unsloth-UD-IQ2_XXS", "turbo", "turbo"]), None);
        assert_eq!(dirs, vec![None, Some("turbo".to_string()), Some("unsloth-UD-IQ2_XXS".to_string())]);
        assert_eq!(candidate_dirs(&names(&["unsloth-UD-IQ2_XXS", "turbo"]), Some("")), dirs);
    }

    #[test]
    fn candidate_dirs_prefer_exact_directory_name_first() {
        let dirs = candidate_dirs(&names(&["aaa-turbo", "turbo"]), Some("turbo"));
        assert_eq!(dirs, vec![Some("turbo".to_string()), None, Some("aaa-turbo".to_string())]);
    }

    #[test]
    fn candidate_dirs_reject_unsafe_prefer_even_if_directory_exists() {
        let dirs = candidate_dirs(&names(&["a:b", "turbo"]), Some("a:b"));
        assert_eq!(dirs, vec![None, Some("a:b".to_string()), Some("turbo".to_string())]);
    }

    #[test]
    fn candidate_dirs_ignore_prefer_with_path_separator_or_parent() {
        let subdirs = names(&["turbo", "unsloth-UD-IQ2_XXS"]);
        let default = candidate_dirs(&subdirs, None);
        assert_eq!(candidate_dirs(&subdirs, Some("../qwen4-35b-a3b")), default);
        assert_eq!(candidate_dirs(&subdirs, Some("unsloth/UD-IQ2_XXS")), default);
        assert_eq!(candidate_dirs(&subdirs, Some("..")), default);
    }

    fn temp_models_root(label: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("lmx-models-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        root
    }

    #[test]
    fn choose_models_dir_prefers_cwd_then_exe_parents_then_fallback() {
        let root = temp_models_root("choose");
        let cwd = root.join("project");
        let bin = root.join("bin");
        let release = root.join("target").join("release");
        std::fs::create_dir_all(&cwd).unwrap();
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::create_dir_all(&release).unwrap();

        assert_eq!(choose_models_dir(&cwd, Some(&bin)), cwd.join(".models"));

        std::fs::create_dir_all(cwd.join(".models")).unwrap();
        std::fs::create_dir_all(root.join(".models")).unwrap();
        assert_eq!(choose_models_dir(&cwd, Some(&bin)), cwd.join(".models"));

        std::fs::remove_dir_all(cwd.join(".models")).unwrap();
        assert_eq!(choose_models_dir(&cwd, Some(&bin)), root.join(".models"));

        std::fs::remove_dir_all(root.join(".models")).unwrap();
        assert_eq!(choose_models_dir(&cwd, Some(&release)), cwd.join(".models"));

        std::fs::create_dir_all(root.join(".models")).unwrap();
        assert_eq!(choose_models_dir(&cwd, Some(&release)), root.join(".models"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn find_variant_returns_none_for_missing_or_empty_model() {
        let missing = std::env::temp_dir().join(format!("lmx-missing-model-{}", std::process::id()));
        assert_eq!(find_variant_in(&missing, None), None);
        let empty = std::env::temp_dir().join(format!("lmx-empty-model-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&empty);
        std::fs::create_dir_all(&empty).unwrap();
        assert_eq!(find_variant_in(&empty, None), None);
        std::fs::remove_dir_all(&empty).unwrap();
    }
}
