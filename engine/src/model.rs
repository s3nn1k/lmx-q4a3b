use crate::gguf;
use crate::kernels;
use crate::pool;
use crate::quant;
struct OutPtr(*mut f32);
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

impl OutPtr {
    unsafe fn write(&self, k: usize, v: f32) {
        *self.0.add(k) = v;
    }
}
use crate::os::MappedFile;
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Copy)]
pub struct W {
    ptr: *const u8,
    pub ty: u32,
    pub cols: usize,
    pub rows: usize,
    row_bytes: usize,
    grp: usize,
    gstride: usize,
}

unsafe impl Send for W {}
unsafe impl Sync for W {}

impl W {
    fn phys(&self, r: usize) -> usize {
        if self.grp == 0 { r } else { (r / self.grp) * self.gstride + r % self.grp }
    }

    fn row(&self, r: usize) -> &[u8] {
        assert!(r < self.rows, "row {r} out of {}", self.rows);
        unsafe { std::slice::from_raw_parts(self.ptr.add(self.phys(r) * self.row_bytes), self.row_bytes) }
    }

    pub fn rows_slice(&self, r0: usize, n: usize) -> &[u8] {
        assert!(r0 + n <= self.rows && (self.grp == 0 || (r0 % self.grp) + n <= self.grp));
        unsafe { std::slice::from_raw_parts(self.ptr.add(self.phys(r0) * self.row_bytes), n * self.row_bytes) }
    }

    fn row_into(&self, r: usize, out: &mut [f32]) {
        quant::dequantize(self.ty, self.row(r), self.cols, out).expect("dequantize");
    }

    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.rows * self.row_bytes) }
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub fn to_vec(&self) -> Vec<f32> {
        let mut v = vec![0f32; self.rows * self.cols];
        for r in 0..self.rows {
            self.row_into(r, &mut v[r * self.cols..(r + 1) * self.cols]);
        }
        v
    }
}

pub const SUPPORTED: &[&str] = &["qwen4exp", "qwen35moe", "qwen3moe", "lfm2moe", "gpt-oss", "gemma4"];

pub struct Config {
    pub n_layer: usize,
    pub hidden: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub rope_dims: usize,
    pub eps: f32,
    pub n_expert: usize,
    pub n_used: usize,
    pub expert_ff: usize,
    pub hc: usize,
    pub hc_rank: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub ssm_dim: usize,
    pub conv_k: usize,
    pub full_attn: Vec<bool>,
    pub ple_layer: Option<usize>,
    pub ple_heads: usize,
    pub ple_dim: usize,
    pub ple_mult: [u64; 3],
    pub ple_off: Vec<u64>,
    pub ple_mod: Vec<u64>,
    pub ple_eos: u32,
    pub vocab: usize,
    pub gate_silu: bool,
    pub kv_heads: Vec<usize>,
    pub shortconv: Vec<bool>,
    pub leading_dense: usize,
    pub sigmoid_gate: bool,
    pub norm_topk: bool,
    pub expert_scale: f32,
    pub swa: Vec<bool>,
    pub window: usize,
    pub rope_freqs: Vec<f64>,
    pub rope_scale: f32,
    pub oai: bool,
    pub mla: Option<(usize, usize, usize)>,
    pub gemma: bool,
    pub head_dims: Vec<usize>,
    pub rope_freqs_swa: Vec<f64>,
    pub softcap: f32,
    pub embed_scale: f32,
}

pub struct Model {
    _maps: Vec<MappedFile>,
    _owned: Vec<Vec<u8>>,
    pub cfg: Config,
    t: HashMap<String, W>,
    exp_bias: Vec<Option<Vec<f32>>>,
    router_bias: Vec<Option<Vec<f32>>>,
    exp_scale: Vec<Option<Vec<f32>>>,
}

fn meta_u(g: &gguf::Gguf, arch: &str, key: &str) -> Result<usize, String> {
    g.u64(&format!("{arch}.{key}")).map(|v| v as usize).ok_or(format!("metadata {arch}.{key} missing"))
}

fn meta_arr_u64(g: &gguf::Gguf, key: &str) -> Vec<u64> {
    g.get(key).and_then(|v| v.as_arr()).map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default()
}

impl Model {
    pub fn load(path: &Path) -> Result<Model, String> {
        let gm = gguf::Model::open(path)?;
        if !gm.missing.is_empty() || gm.shards.iter().any(|s| !s.complete) {
            return Err("model files are not fully downloaded yet".into());
        }
        let meta = gm.meta();
        let arch = meta.str("general.architecture").ok_or("architecture missing")?.to_string();
        if !SUPPORTED.contains(&arch.as_str()) {
            return Err(format!("architecture '{arch}' is not supported yet"));
        }
        let plain = arch != "qwen4exp";
        let mut maps = Vec::new();
        let mut t = HashMap::new();
        for s in &gm.shards {
            let map = MappedFile::open(&s.path)?;
            for ti in &s.tensors {
                if !quant::supported(ti.ggml_type) {
                    return Err(format!("tensor {} uses unsupported type {}", ti.name, ti.type_name()));
                }
                let (_, blk, bsz) = gguf::type_info(ti.ggml_type).unwrap();
                let cols = ti.dims[0] as usize;
                let rows = (ti.n_elements / ti.dims[0]) as usize;
                let row_bytes = (ti.dims[0] / blk * bsz) as usize;
                let start = (s.data_offset + ti.offset) as usize;
                let ptr = unsafe { map.bytes().as_ptr().add(start) };
                t.insert(ti.name.clone(), W { ptr, ty: ti.ggml_type, cols, rows, row_bytes, grp: 0, gstride: 0 });
            }
            maps.push(map);
        }
        for name in ["per_layer_token_embd.weight", "token_embd.weight"] {
            if let Some(w) = t.get(name) {
                crate::os::random_access(&[w.bytes()]);
            }
        }
        let mut owned: Vec<Vec<u8>> = Vec::new();
        if plain {
            let n_layer = meta.get(&format!("{arch}.block_count")).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            for l in 0..n_layer {
                for (parts, fused) in [(["attn_qkv", "attn_gate"], "attn_qkv_gate"), (["ssm_beta", "ssm_alpha"], "ssm_beta_alpha")] {
                    let names: Vec<String> = parts.iter().map(|p| format!("blk.{l}.{p}.weight")).collect();
                    let (Some(a), Some(b)) = (t.get(&names[0]).copied(), t.get(&names[1]).copied()) else { continue };
                    if a.ty != b.ty || a.cols != b.cols {
                        return Err(format!("layer {l}: {} and {} have different formats", names[0], names[1]));
                    }
                    let mut buf = Vec::with_capacity(a.bytes().len() + b.bytes().len());
                    buf.extend_from_slice(a.bytes());
                    buf.extend_from_slice(b.bytes());
                    let ptr = buf.as_ptr();
                    owned.push(buf);
                    t.insert(format!("blk.{l}.{fused}.weight"), W { ptr, ty: a.ty, cols: a.cols, rows: a.rows + b.rows, row_bytes: a.row_bytes, grp: 0, gstride: 0 });
                    for nm in &names {
                        t.remove(nm);
                    }
                }
            }
        }
        let a = arch.as_str();
        let n_blocks = meta_u(meta, a, "block_count")?.saturating_sub(meta_u(meta, a, "nextn_predict_layers").unwrap_or(0));
        let extra: Vec<String> = t.keys().filter(|k| k.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|n| n.parse::<usize>().ok()).map(|n| n >= n_blocks).unwrap_or(false)).cloned().collect();
        for k in extra {
            t.remove(&k);
        }
        let eff = meta_u(meta, a, "expert_feed_forward_length").unwrap_or(0);
        for l in 0..n_blocks {
            if let Some(gu) = t.remove(&format!("blk.{l}.ffn_gate_up_exps.weight")) {
                if eff == 0 || gu.rows % (2 * eff) != 0 {
                    return Err("fused expert tensor has an unexpected shape".into());
                }
                let half = gu.rows / 2;
                t.insert(format!("blk.{l}.ffn_gate_exps.weight"), W { rows: half, grp: eff, gstride: 2 * eff, ..gu });
                t.insert(format!("blk.{l}.ffn_up_exps.weight"), W { ptr: unsafe { gu.ptr.add(eff * gu.row_bytes) }, rows: half, grp: eff, gstride: 2 * eff, ..gu });
            }
        }
        let kv_arr = meta_arr_u64(meta, &format!("{a}.attention.head_count_kv"));
        let kv_heads: Vec<usize> = if kv_arr.len() >= n_blocks { kv_arr.iter().take(n_blocks).map(|v| *v as usize).collect() } else { vec![meta_u(meta, a, "attention.head_count_kv")?; n_blocks] };
        let n_head = meta_u(meta, a, "attention.head_count")?;
        let hidden = meta_u(meta, a, "embedding_length")?;
        let head_dim = meta_u(meta, a, "attention.key_length").unwrap_or(hidden / n_head.max(1));
        let shortconv: Vec<bool> = (0..n_blocks).map(|l| t.contains_key(&format!("blk.{l}.shortconv.conv.weight"))).collect();
        let gating = meta_u(meta, a, "expert_gating_func").unwrap_or(1);
        let exp_bias: Vec<Option<Vec<f32>>> = (0..n_blocks).map(|l| t.get(&format!("blk.{l}.exp_probs_b.bias")).map(|w| w.to_vec())).collect();
        let router_bias: Vec<Option<Vec<f32>>> = (0..n_blocks).map(|l| t.get(&format!("blk.{l}.ffn_gate_inp.bias")).map(|w| w.to_vec())).collect();
        let window = meta_u(meta, a, "attention.sliding_window").unwrap_or(0);
        let pattern: Vec<bool> = meta.get(&format!("{a}.attention.sliding_window_pattern")).and_then(|v| v.as_arr()).map(|arr| arr.iter().map(|v| v.as_u64() == Some(1)).collect()).unwrap_or_default();
        let swa: Vec<bool> = (0..n_blocks).map(|l| if pattern.len() >= n_blocks { pattern[l] } else { window > 0 && a == "gpt-oss" && l % 2 == 0 }).collect();
        let head_dims: Vec<usize> = (0..n_blocks).map(|l| t.get(&format!("blk.{l}.attn_q_norm.weight")).filter(|_| a == "gemma4").map(|w| w.cols * w.rows).unwrap_or(head_dim)).collect();
        let exp_scale: Vec<Option<Vec<f32>>> = (0..n_blocks).map(|l| t.get(&format!("blk.{l}.ffn_down_exps.scale")).map(|w| w.to_vec())).collect();
        let swa_base = meta.get(&format!("{a}.rope.freq_base_swa")).and_then(|v| v.as_f64()).unwrap_or(10000.0);
        let swa_rd = meta_u(meta, a, "rope.dimension_count_swa").unwrap_or(0);
        let rope_freqs_swa: Vec<f64> = (0..swa_rd / 2).map(|i| swa_base.powf(-2.0 * i as f64 / swa_rd as f64)).collect();
        let rope_base = meta.get(&format!("{a}.rope.freq_base")).and_then(|v| v.as_f64()).unwrap_or(1e7);
        let rd = meta_u(meta, a, "rope.dimension_count").unwrap_or(head_dim);
        let mut rope_freqs: Vec<f64> = (0..rd / 2).map(|i| rope_base.powf(-2.0 * i as f64 / rd as f64)).collect();
        let mut rope_scale = 1.0f32;
        if meta.str(&format!("{a}.rope.scaling.type")) == Some("yarn") {
            let fget = |k: &str, d: f64| meta.get(&format!("{a}.rope.scaling.{k}")).and_then(|v| v.as_f64()).unwrap_or(d);
            let factor = fget("factor", 1.0);
            let orig = fget("original_context_length", 4096.0);
            let (bf, bs) = (fget("yarn_beta_fast", 32.0), fget("yarn_beta_slow", 1.0));
            if factor > 1.0 {
                let corr = |rot: f64| (rd as f64 * (orig / (rot * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * rope_base.ln());
                let low = corr(bf).max(0.0);
                let mut high = corr(bs).min(rd as f64 - 1.0);
                if (high - low).abs() < 1e-9 {
                    high += 0.001;
                }
                for (i, fr) in rope_freqs.iter_mut().enumerate() {
                    let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
                    let extrap = 1.0 - ramp;
                    *fr = *fr / factor * (1.0 - extrap) + *fr * extrap;
                }
                rope_scale = (0.1 * factor.ln() + 1.0) as f32;
            }
        }
        if let Some(ff) = t.get("rope_freqs.weight") {
            for (fr, f) in rope_freqs.iter_mut().zip(ff.to_vec()) {
                if f != 0.0 {
                    *fr /= f as f64;
                }
            }
        }
        let bf16_round = |v: f32| f32::from_bits((v.to_bits() + 0x7FFF + ((v.to_bits() >> 16) & 1)) & 0xFFFF_0000);
        let recurrent: Vec<bool> = match meta.get(&format!("{a}.attention.recurrent_layers")).and_then(|v| v.as_arr()) {
            Some(arr) => arr.iter().map(|v| v.as_u64() == Some(1)).collect(),
            None if plain => (0..n_blocks).map(|l| shortconv[l] || kv_heads[l] == 0).collect(),
            None => return Err("recurrent_layers missing".into()),
        };
        let ple_layers = meta_arr_u64(meta, &format!("{a}.ple.layers"));
        let mult = meta_arr_u64(meta, &format!("{a}.ple.layer_multipliers"));
        let opt = |key: &str, d: usize| -> Result<usize, String> { if plain { Ok(meta_u(meta, a, key).unwrap_or(d)) } else { meta_u(meta, a, key) } };
        let ngram = opt("ple.ngram_size", 1)?;
        let per = opt("ple.heads_per_ngram", 0)?;
        let cfg = Config {
            n_layer: n_blocks,
            hidden,
            n_head,
            n_kv: kv_heads.iter().copied().max().unwrap_or(0),
            head_dim,
            rope_dims: opt("rope.dimension_count", head_dim)?,
            eps: meta.get(&format!("{a}.attention.layer_norm_rms_epsilon")).and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32,
            n_expert: meta_u(meta, a, "expert_count")?,
            n_used: meta_u(meta, a, "expert_used_count")?,
            expert_ff: meta_u(meta, a, "expert_feed_forward_length")?,
            hc: opt("hyper_connection.count", 1)?,
            hc_rank: opt("hyper_connection.low_rank", 0)?,
            k_heads: opt("ssm.group_count", 0)?,
            v_heads: opt("ssm.time_step_rank", 0)?,
            ssm_dim: opt("ssm.state_size", 0)?,
            conv_k: opt("ssm.conv_kernel", 0)?,
            full_attn: recurrent.iter().map(|r| !r).collect(),
            ple_layer: ple_layers.first().map(|v| *v as usize),
            ple_heads: per * (ngram - 1),
            ple_dim: opt("embedding_length_per_layer_input", 0)?,
            ple_mult: [mult.first().copied().unwrap_or(0), mult.get(1).copied().unwrap_or(0), mult.get(2).copied().unwrap_or(0)],
            ple_off: meta_arr_u64(meta, &format!("{a}.ple.head_offsets")),
            ple_mod: meta_arr_u64(meta, &format!("{a}.ple.head_vocab_sizes")),
            ple_eos: opt("ple.eos_token_id", 0)? as u32,
            vocab: t.get("output.weight").or_else(|| t.get("token_embd.weight")).map(|w: &W| w.rows).unwrap_or(0),
            gate_silu: plain && std::env::var("LMX_GATE_SIGMOID").is_err(),
            kv_heads,
            shortconv,
            leading_dense: meta_u(meta, a, "leading_dense_block_count").unwrap_or(0),
            sigmoid_gate: gating == 2,
            norm_topk: meta.get(&format!("{a}.expert_weights_norm")).and_then(|v| v.as_u64()).map(|v| v != 0).unwrap_or(true),
            expert_scale: meta.get(&format!("{a}.expert_weights_scale")).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
            swa,
            window,
            rope_freqs,
            rope_scale,
            oai: a == "gpt-oss",
            mla: if t.contains_key("blk.0.attn_kv_a_mqa.weight") {
                let kvr = meta_u(meta, a, "attention.kv_lora_rank")?;
                let vd = meta_u(meta, a, "attention.value_length_mla").unwrap_or(128);
                let kl = meta_u(meta, a, "attention.key_length_mla").unwrap_or(192);
                Some((kvr, kl.saturating_sub(rd), vd))
            } else {
                None
            },
            gemma: a == "gemma4",
            head_dims,
            rope_freqs_swa,
            softcap: meta.get(&format!("{a}.final_logit_softcapping")).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
            embed_scale: if a == "gemma4" { bf16_round((hidden as f32).sqrt()) } else { 1.0 },
        };
        Ok(Model { _maps: maps, _owned: owned, cfg, t, exp_bias, router_bias, exp_scale })
    }

    fn w(&self, name: &str) -> &W {
        self.t.get(name).unwrap_or_else(|| panic!("missing tensor {name}"))
    }

    pub fn weights(&self) -> impl Iterator<Item = (&String, &W)> {
        self.t.iter()
    }

    pub fn release_mapped(&self, w: &W) {
        let b = w.bytes();
        let (s, e) = (b.as_ptr() as usize, b.as_ptr() as usize + b.len());
        let mapped = self._maps.iter().any(|m| {
            let mb = m.bytes();
            let ms = mb.as_ptr() as usize;
            s >= ms && e <= ms + mb.len()
        });
        if mapped {
            crate::os::release(&[b]);
        }
    }

    pub fn embed(&self, tok: u32) -> Vec<f32> {
        let mut e = vec![0f32; self.cfg.hidden];
        self.w("token_embd.weight").row_into(tok as usize, &mut e);
        if self.cfg.embed_scale != 1.0 {
            e.iter_mut().for_each(|v| *v *= self.cfg.embed_scale);
        }
        e
    }

    pub fn prefetch_embed(&self, toks: &[u32]) {
        if cfg!(windows) || toks.len() < 2 {
            return;
        }
        let w = self.w("token_embd.weight");
        let parts: Vec<&[u8]> = toks.iter().filter(|&&t| (t as usize) < w.rows).map(|&t| w.row(t as usize)).collect();
        crate::os::prefetch(&parts);
    }

    pub fn softcap(&self, logits: &mut [f32]) {
        let c = self.cfg.softcap;
        if c > 0.0 {
            logits.iter_mut().for_each(|v| *v = c * (*v / c).tanh());
        }
    }

    pub fn ple_embed_batch(&self, toks: &[u32], h1: u32, h2: u32) -> Vec<f32> {
        let c = &self.cfg;
        let eos = c.ple_eos as u64;
        let mut keys = Vec::with_capacity(toks.len());
        let (mut p1, mut p2) = (h1, h2);
        for &tok in toks {
            let t1 = p1 as u64;
            let t2 = if t1 == eos { eos } else { p2 as u64 };
            let xb = (tok as u64).wrapping_mul(c.ple_mult[0]) ^ t1.wrapping_mul(c.ple_mult[1]);
            let xt = xb ^ t2.wrapping_mul(c.ple_mult[2]);
            keys.push((xb, xt));
            p2 = p1;
            p1 = tok;
        }
        let table = self.w("per_layer_token_embd.weight");
        let dim = c.ple_dim;
        let nh = c.ple_heads;
        let per = nh * dim;
        let mut e = vec![0f32; toks.len() * per];
        let ptr = OutPtr(e.as_mut_ptr());
        let rows: Vec<usize> = (0..toks.len() * nh)
            .map(|task| {
                let (t, g) = (task / nh, task % nh);
                let xv = if g < nh / 2 { keys[t].0 } else { keys[t].1 };
                ((xv % c.ple_mod[g]) + c.ple_off[g]) as usize
            })
            .collect();
        if !cfg!(windows) {
            let parts: Vec<&[u8]> = rows.iter().map(|&r| table.row(r)).collect();
            crate::os::prefetch(&parts);
        }
        pool::get().run(toks.len() * nh, |task| {
            let (t, g) = (task / nh, task % nh);
            let mut tmp = vec![0f32; dim];
            table.row_into(rows[task], &mut tmp);
            for (i, v) in tmp.into_iter().enumerate() {
                unsafe { ptr.write(t * per + g * dim + i, v) };
            }
        });
        e
    }

    pub fn route_biased(&self, l: usize, logits: &[f32], lam: f32, prot: usize, resident: impl Fn(usize) -> bool) -> (Vec<usize>, Vec<f32>) {
        let c = &self.cfg;
        let biased: Vec<f32>;
        let logits = match self.router_bias.get(l).and_then(|b| b.as_ref()) {
            Some(rb) => {
                biased = logits.iter().zip(rb).map(|(a, b)| a + b).collect();
                &biased[..]
            }
            None => logits,
        };
        let p: Vec<f32> = if c.sigmoid_gate {
            logits.iter().map(|x| sigmoid(*x)).collect()
        } else {
            let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            logits.iter().map(|x| (x - mx).exp()).collect()
        };
        let bias = self.exp_bias.get(l).and_then(|b| b.as_ref());
        let score: Vec<f32> = match bias {
            Some(b) => p.iter().zip(b).map(|(a, b)| a + b).collect(),
            None if c.sigmoid_gate => p.clone(),
            None => logits.to_vec(),
        };
        let mx = score.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mn = score.iter().cloned().fold(f32::INFINITY, f32::min);
        let mut idx: Vec<usize> = (0..p.len()).collect();
        idx.sort_by(|a, b| score[*b].total_cmp(&score[*a]).then(a.cmp(b)));
        let b = lam * (mx - mn);
        let keep = prot.min(c.n_used);
        if b > 0.0 && keep < c.n_used {
            let s = |e: usize| if resident(e) { score[e] + b } else { score[e] };
            idx[keep..].sort_by(|x, y| s(*y).total_cmp(&s(*x)).then(x.cmp(y)));
        }
        idx.truncate(c.n_used);
        let sel: f32 = idx.iter().map(|&i| p[i]).sum();
        let norm = if c.norm_topk || !c.sigmoid_gate { sel.max(1e-20) } else { 1.0 };
        let es = self.exp_scale.get(l).and_then(|v| v.as_ref());
        let weights = idx.iter().map(|&i| p[i] / norm * c.expert_scale * es.map(|s| s[i]).unwrap_or(1.0)).collect();
        (idx, weights)
    }


    pub fn expert_types(&self, l: usize) -> [u32; 3] {
        [self.wl(l, "ffn_gate_exps.weight").ty, self.wl(l, "ffn_up_exps.weight").ty, self.wl(l, "ffn_down_exps.weight").ty]
    }

    pub fn expert_bytes(&self, l: usize, e: usize) -> [&[u8]; 3] {
        let ff = self.cfg.expert_ff;
        let hid = self.cfg.hidden;
        let g = self.wl(l, "ffn_gate_exps.weight");
        let u = self.wl(l, "ffn_up_exps.weight");
        let d = self.wl(l, "ffn_down_exps.weight");
        [g.rows_slice(e * ff, ff), u.rows_slice(e * ff, ff), d.rows_slice(e * hid, hid)]
    }

    pub fn experts_weighted(&self, l: usize, m: &[f32], idx: &[usize], weights: &[f32]) -> Vec<f32> {
        let c = &self.cfg;
        let gate_w = self.wl(l, "ffn_gate_exps.weight");
        let up_w = self.wl(l, "ffn_up_exps.weight");
        let down_w = self.wl(l, "ffn_down_exps.weight");
        let ff = c.expert_ff;
        let hid = c.hidden;
        let ne = idx.len();
        if ne == 0 {
            return vec![0f32; hid];
        }
        let pool = pool::get();
        let qm = if kernels::needs_q8(gate_w.ty) && !kernels::k_path(gate_w.ty, hid) { Some(kernels::quantize(m)) } else { None };
        let qk = if kernels::k_path(gate_w.ty, hid) && kernels::k_path(up_w.ty, hid) { Some(kernels::quantize_k(m)) } else { None };
        let eb: Vec<Option<[Vec<f32>; 3]>> = idx.iter().map(|&e| self.bias3(l, e)).collect();
        let mut mid = vec![0f32; ne * ff];
        let chunk1 = 32usize;
        let per1 = ff.div_ceil(chunk1);
        let mid_ptr = OutPtr(mid.as_mut_ptr());
        pool.run(ne * per1, |t| {
            let k = t / per1;
            let e = idx[k];
            let start = (t % per1) * chunk1;
            let end = (start + chunk1).min(ff);
            let mut scratch = Vec::new();
            for r in start..end {
                let (g, u) = match qk.as_ref() {
                    Some(q) => (kernels::dot_k(gate_w.ty, gate_w.row(e * ff + r), q), kernels::dot_k(up_w.ty, up_w.row(e * ff + r), q)),
                    None => (kernels::dot_row(gate_w.ty, gate_w.row(e * ff + r), m, qm.as_ref(), &mut scratch), kernels::dot_row(up_w.ty, up_w.row(e * ff + r), m, qm.as_ref(), &mut scratch)),
                };
                let (g, u) = match &eb[k] {
                    Some(b) => (g + b[0][r], u + b[1][r]),
                    None => (g, u),
                };
                unsafe { mid_ptr.write(k * ff + r, self.act(g, u)) };
            }
        });
        let dk = kernels::k_path(down_w.ty, ff);
        let qmid: Vec<Option<kernels::Q8Act>> = (0..ne).map(|k| if kernels::needs_q8(down_w.ty) && !dk { Some(kernels::quantize(&mid[k * ff..(k + 1) * ff])) } else { None }).collect();
        let qmidk: Vec<Option<kernels::Q8K>> = (0..ne).map(|k| if dk { Some(kernels::quantize_k(&mid[k * ff..(k + 1) * ff])) } else { None }).collect();
        let mut outs = vec![0f32; ne * hid];
        let chunk2 = 64usize;
        let per2 = hid.div_ceil(chunk2);
        let out_ptr = OutPtr(outs.as_mut_ptr());
        pool.run(ne * per2, |t| {
            let k = t / per2;
            let e = idx[k];
            let start = (t % per2) * chunk2;
            let end = (start + chunk2).min(hid);
            let x = &mid[k * ff..(k + 1) * ff];
            let mut scratch = Vec::new();
            for r in start..end {
                let v = match qmidk[k].as_ref() {
                    Some(q) => kernels::dot_k(down_w.ty, down_w.row(e * hid + r), q),
                    None => kernels::dot_row(down_w.ty, down_w.row(e * hid + r), x, qmid[k].as_ref(), &mut scratch),
                };
                let v = v + eb[k].as_ref().map(|b| b[2][r]).unwrap_or(0.0);
                unsafe { out_ptr.write(k * hid + r, v) };
            }
        });
        let mut y = vec![0f32; hid];
        for k in 0..ne {
            let w = weights[k];
            for i in 0..hid {
                y[i] += w * outs[k * hid + i];
            }
        }
        y
    }

    pub fn experts_batch(&self, l: usize, ms: &[f32], n_tok: usize, groups: &[(usize, Vec<(usize, f32)>)]) -> Vec<f32> {
        let c = &self.cfg;
        let (ff, hid) = (c.expert_ff, c.hidden);
        let mut y = vec![0f32; n_tok * hid];
        if groups.is_empty() {
            return y;
        }
        let gate_w = self.wl(l, "ffn_gate_exps.weight");
        let up_w = self.wl(l, "ffn_up_exps.weight");
        let down_w = self.wl(l, "ffn_down_exps.weight");
        let pool = pool::get();
        let mut used = vec![false; n_tok];
        for (_, list) in groups {
            for &(t, _) in list {
                used[t] = true;
            }
        }
        let kp = kernels::k_path(gate_w.ty, hid) && kernels::k_path(up_w.ty, hid);
        let qx: Vec<Option<kernels::Q8Act>> = (0..n_tok).map(|t| if used[t] && !kp && kernels::needs_q8(gate_w.ty) { Some(kernels::quantize(&ms[t * hid..(t + 1) * hid])) } else { None }).collect();
        let qxk: Vec<Option<kernels::Q8K>> = (0..n_tok).map(|t| if used[t] && kp { Some(kernels::quantize_k(&ms[t * hid..(t + 1) * hid])) } else { None }).collect();
        let mut offs = Vec::with_capacity(groups.len());
        let mut np = 0usize;
        for (_, list) in groups {
            offs.push(np);
            np += list.len();
        }
        let eb: Vec<Option<[Vec<f32>; 3]>> = groups.iter().map(|(e, _)| self.bias3(l, *e)).collect();
        let mut mid = vec![0f32; np * ff];
        let chunk1 = 32usize;
        let per1 = ff.div_ceil(chunk1);
        let mid_ptr = OutPtr(mid.as_mut_ptr());
        pool.run(groups.len() * per1, |task| {
            let gi = task / per1;
            let (e, list) = &groups[gi];
            let start = (task % per1) * chunk1;
            let end = (start + chunk1).min(ff);
            let mut scratch = Vec::new();
            let xs: Vec<&[f32]> = list.iter().map(|&(t, _)| &ms[t * hid..(t + 1) * hid]).collect();
            let qs: Vec<Option<&kernels::Q8Act>> = list.iter().map(|&(t, _)| qx[t].as_ref()).collect();
            let qks: Vec<&kernels::Q8K> = if kp { list.iter().map(|&(t, _)| qxk[t].as_ref().unwrap()).collect() } else { Vec::new() };
            let mut gv = vec![0f32; list.len()];
            let mut uv = vec![0f32; list.len()];
            for r in start..end {
                if kp {
                    kernels::dot_k_multi(gate_w.ty, gate_w.row(e * ff + r), &qks, &mut gv);
                    kernels::dot_k_multi(up_w.ty, up_w.row(e * ff + r), &qks, &mut uv);
                } else {
                    kernels::dot_rows_multi(gate_w.ty, gate_w.row(e * ff + r), &xs, &qs, &mut gv, &mut scratch);
                    kernels::dot_rows_multi(up_w.ty, up_w.row(e * ff + r), &xs, &qs, &mut uv, &mut scratch);
                }
                let (bg, bu) = eb[gi].as_ref().map(|b| (b[0][r], b[1][r])).unwrap_or((0.0, 0.0));
                for pi in 0..list.len() {
                    unsafe { mid_ptr.write((offs[gi] + pi) * ff + r, self.act(gv[pi] + bg, uv[pi] + bu)) };
                }
            }
        });
        let dkp = kernels::k_path(down_w.ty, ff);
        let qmid: Vec<Option<kernels::Q8Act>> = (0..np).map(|p| if !dkp && kernels::needs_q8(down_w.ty) { Some(kernels::quantize(&mid[p * ff..(p + 1) * ff])) } else { None }).collect();
        let qmidk: Vec<Option<kernels::Q8K>> = (0..np).map(|p| if dkp { Some(kernels::quantize_k(&mid[p * ff..(p + 1) * ff])) } else { None }).collect();
        let chunk2 = 128usize;
        let per2 = hid.div_ceil(chunk2);
        let mut outs = vec![0f32; np * hid];
        let out_ptr = OutPtr(outs.as_mut_ptr());
        pool.run(groups.len() * per2, |task| {
            let gi = task / per2;
            let (e, list) = &groups[gi];
            let start = (task % per2) * chunk2;
            let end = (start + chunk2).min(hid);
            let mut scratch = Vec::new();
            let xs: Vec<&[f32]> = (0..list.len()).map(|pi| &mid[(offs[gi] + pi) * ff..(offs[gi] + pi + 1) * ff]).collect();
            let qs: Vec<Option<&kernels::Q8Act>> = (0..list.len()).map(|pi| qmid[offs[gi] + pi].as_ref()).collect();
            let qks: Vec<&kernels::Q8K> = if dkp { (0..list.len()).map(|pi| qmidk[offs[gi] + pi].as_ref().unwrap()).collect() } else { Vec::new() };
            let mut dv = vec![0f32; list.len()];
            for r in start..end {
                if dkp {
                    kernels::dot_k_multi(down_w.ty, down_w.row(e * hid + r), &qks, &mut dv);
                } else {
                    kernels::dot_rows_multi(down_w.ty, down_w.row(e * hid + r), &xs, &qs, &mut dv, &mut scratch);
                }
                let bd = eb[gi].as_ref().map(|b| b[2][r]).unwrap_or(0.0);
                for pi in 0..list.len() {
                    unsafe { out_ptr.write((offs[gi] + pi) * hid + r, dv[pi] + bd) };
                }
            }
        });
        for (gi, (_, list)) in groups.iter().enumerate() {
            for (pi, &(t, w)) in list.iter().enumerate() {
                let src = &outs[(offs[gi] + pi) * hid..(offs[gi] + pi + 1) * hid];
                for (d, s) in y[t * hid..(t + 1) * hid].iter_mut().zip(src) {
                    *d += w * s;
                }
            }
        }
        y
    }
    fn wl(&self, l: usize, name: &str) -> &W {
        self.w(&format!("blk.{l}.{name}"))
    }

    pub fn act(&self, g: f32, u: f32) -> f32 {
        if self.cfg.gemma {
            let x3 = g * g * g;
            return 0.5 * g * (1.0 + (0.797_884_6 * (g + 0.044_715 * x3)).tanh()) * u;
        }
        if self.cfg.oai {
            let g = g.min(7.0);
            let u = u.clamp(-7.0, 7.0);
            g * sigmoid(1.702 * g) * (u + 1.0)
        } else {
            silu(g) * u
        }
    }

    pub fn bias3(&self, l: usize, e: usize) -> Option<[Vec<f32>; 3]> {
        Some([self.exp_bias_row(l, "ffn_gate_exps.bias", e)?, self.exp_bias_row(l, "ffn_up_exps.bias", e)?, self.exp_bias_row(l, "ffn_down_exps.bias", e)?])
    }

    fn exp_bias_row(&self, l: usize, name: &str, e: usize) -> Option<Vec<f32>> {
        self.t.get(&format!("blk.{l}.{name}")).map(|w| {
            let mut v = vec![0f32; w.cols];
            w.row_into(e, &mut v);
            v
        })
    }

}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best as u32
}

pub fn sample(logits: &[f32], temp: f32, top_k: usize, top_p: f32, rng: &mut u64) -> u32 {
    if temp <= 0.0 {
        return argmax(logits);
    }
    draw(&sample_dist(logits, temp, top_k, top_p), rng)
}

pub fn top_of(v: &[f32], k: usize) -> Vec<(u32, f32)> {
    let k = k.clamp(1, v.len());
    let room = (4 * k).max(64);
    let order = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(room);
    let mut cut = f32::NEG_INFINITY;
    for (b, ch) in v.chunks(32).enumerate() {
        let mut mx = f32::NEG_INFINITY;
        for &x in ch {
            mx = if x > mx { x } else { mx };
        }
        if mx <= cut {
            continue;
        }
        for (i, &x) in ch.iter().enumerate() {
            if x > cut {
                top.push(((b * 32 + i) as u32, x));
                if top.len() == room {
                    top.select_nth_unstable_by(k - 1, order);
                    top.truncate(k);
                    cut = top[k - 1].1;
                }
            }
        }
    }
    top.sort_unstable_by(order);
    top.truncate(k);
    if top.is_empty() {
        top.push((0, v[0]));
    }
    top
}

pub fn sample_but(logits: &[f32], bans: &[u32], temp: f32, top_k: usize, top_p: f32, rng: &mut u64) -> u32 {
    let want = if temp <= 0.0 { 1 } else { top_k.max(1) };
    let mut top = top_of(logits, want + bans.len());
    top.retain(|t| !bans.contains(&t.0));
    top.truncate(want);
    if temp <= 0.0 || top.len() < 2 {
        return top.first().map(|t| t.0).unwrap_or_else(|| argmax(logits));
    }
    draw(&spread(&top, temp, top_p), rng)
}

fn spread(top: &[(u32, f32)], temp: f32, top_p: f32) -> Vec<(u32, f32)> {
    let mx = top[0].1;
    let mut probs: Vec<f32> = top.iter().map(|t| ((t.1 - mx) / temp).exp()).collect();
    let total: f32 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= total);
    let mut cum = 0f32;
    let mut keep = probs.len();
    for (k, p) in probs.iter().enumerate() {
        cum += p;
        if cum >= top_p {
            keep = k + 1;
            break;
        }
    }
    let total: f32 = probs[..keep].iter().sum();
    (0..keep).map(|k| (top[k].0, probs[k] / total)).collect()
}

pub fn sample_dist(logits: &[f32], temp: f32, top_k: usize, top_p: f32) -> Vec<(u32, f32)> {
    if temp <= 0.0 {
        return vec![(argmax(logits), 1.0)];
    }
    spread(&top_of(logits, top_k), temp, top_p)
}

pub fn uniform(rng: &mut u64) -> f32 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    (*rng >> 11) as f32 / (1u64 << 53) as f32
}

pub fn draw(dist: &[(u32, f32)], rng: &mut u64) -> u32 {
    let r = uniform(rng);
    let mut acc = 0f32;
    for &(t, p) in dist {
        acc += p;
        if r <= acc {
            return t;
        }
    }
    dist.last().map(|d| d.0).unwrap_or(0)
}
