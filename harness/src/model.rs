//! Inference for the n2b transformer. Mirrors `n2b/model/model.py` exactly:
//! pre-norm (parameter-free RMS norm), rotary positions, normalised queries/keys with a learned
//! per-head scale, ReLU-squared MLP, tied embeddings, and a depth *schedule* that may reuse blocks.
//!
//! Weights are stored as small integers with a scale per row and expanded to f32 once at load.
//! Decoding keeps a key/value cache per depth step: the context is encoded in one pass in which
//! every context token sees the whole context; generated tokens are then added one at a time.

use std::path::Path;

struct Block {
    qkv: Vec<f32>,  // 3d x d
    proj: Vec<f32>, // d x d
    fc: Vec<f32>,   // h x d
    out: Vec<f32>,  // d x h
    qk_scale: Vec<f32>,
    h: usize,
}

pub struct Model {
    pub d: usize,
    n_head: usize,
    pub vocab: usize,
    pub max_len: usize,
    schedule: Vec<usize>,
    prefix: bool,
    emb: Vec<f32>, // vocab x d
    blocks: Vec<Block>,
    loop_emb: Option<Vec<f32>>,  // depth x d
    loop_gain: Option<Vec<f32>>, // depth x 2
    inv_freq: Vec<f32>,
}

/// Per depth step: rotated keys and values of every token seen so far, row per token.
pub struct Cache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    pub len: usize,
    pub last_hidden: Vec<f32>,
}

/// y (rows x n_out) = x (rows x n_in) * W^T, W stored row-major as n_out x n_in.
fn linear(x: &[f32], rows: usize, w: &[f32], n_out: usize, n_in: usize, y: &mut [f32]) {
    debug_assert_eq!(x.len(), rows * n_in);
    debug_assert_eq!(w.len(), n_out * n_in);
    unsafe {
        matrixmultiply::sgemm(
            rows, n_in, n_out, 1.0, x.as_ptr(), n_in as isize, 1,
            w.as_ptr(), 1, n_in as isize, // W^T: element (i_in, j_out) lives at w[j_out * n_in + i_in]
            0.0, y.as_mut_ptr(), n_out as isize, 1,
        );
    }
}

fn rms_rows(x: &[f32], d: usize, out: &mut [f32]) {
    for (src, dst) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        let ms = src.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let inv = 1.0 / (ms + f32::EPSILON).sqrt();
        for (o, v) in dst.iter_mut().zip(src) {
            *o = v * inv;
        }
    }
}

impl Model {
    pub fn load(path: &Path) -> Result<Model, String> {
        let raw = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if raw.len() < 8 || &raw[..4] != b"N2B1" {
            return Err("not an n2b model file".into());
        }
        let hlen = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
        let header: serde_json::Value = serde_json::from_slice(&raw[8..8 + hlen]).map_err(|e| e.to_string())?;
        let data = &raw[8 + hlen..];
        let cfg = &header["cfg"];
        let d = cfg["d"].as_u64().ok_or("d")? as usize;
        let n_head = cfg["n_head"].as_u64().ok_or("n_head")? as usize;
        let schedule: Vec<usize> = cfg["schedule"].as_array().ok_or("schedule")?.iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let mut tensors = std::collections::HashMap::new();
        for t in header["tensors"].as_array().ok_or("tensors")? {
            let name = t["name"].as_str().unwrap().to_string();
            let shape: Vec<usize> = t["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
            let off = t["offset"].as_u64().unwrap() as usize;
            let n: usize = shape.iter().product::<usize>().max(1);
            let dtype = t["dtype"].as_str().unwrap();
            let f32_at = |o: usize| f32::from_le_bytes(data[o..o + 4].try_into().unwrap());
            let vals: Vec<f32> = match dtype {
                "f32" => (0..n).map(|i| f32_at(off + 4 * i)).collect(),
                "i8" | "i4" => {
                    let (rows, cols) = (shape[0], shape[1]);
                    let body = off + 4 * rows;
                    let mut out = Vec::with_capacity(n);
                    for r in 0..rows {
                        let s = f32_at(off + 4 * r);
                        for c in 0..cols {
                            let i = r * cols + c;
                            let q = if dtype == "i8" {
                                data[body + i] as i8 as f32
                            } else {
                                let b = data[body + i / 2];
                                (if i % 2 == 0 { b & 15 } else { b >> 4 }) as f32 - 8.0
                            };
                            out.push(q * s);
                        }
                    }
                    out
                }
                other => return Err(format!("unknown dtype {other}")),
            };
            tensors.insert(name, vals);
        }
        let mut take = |name: &str| tensors.remove(name).ok_or(format!("missing tensor {name}"));
        let emb = take("emb.weight")?;
        let vocab = emb.len() / d;
        let n_unique = schedule.iter().max().map_or(0, |m| m + 1);
        let mut blocks = Vec::new();
        for i in 0..n_unique {
            let fc = take(&format!("blocks.{i}.fc.weight"))?;
            let h = fc.len() / d;
            blocks.push(Block {
                qkv: take(&format!("blocks.{i}.qkv.weight"))?,
                proj: take(&format!("blocks.{i}.proj.weight"))?,
                out: take(&format!("blocks.{i}.out.weight"))?,
                qk_scale: take(&format!("blocks.{i}.qk_scale"))?,
                fc,
                h,
            });
        }
        let hd = d / n_head;
        let inv_freq = (0..hd / 2).map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / hd as f32)).collect();
        Ok(Model {
            d,
            n_head,
            vocab,
            max_len: cfg["max_len"].as_u64().unwrap_or(512) as usize,
            prefix: cfg["attn"].as_str() == Some("prefix"),
            loop_emb: tensors.remove("loop_emb"),
            loop_gain: tensors.remove("loop_gain"),
            schedule,
            emb,
            blocks,
            inv_freq,
        })
    }

    /// Normalise each head's vector, rotate by position, optionally scale (queries only).
    fn prep(&self, x: &mut [f32], pos0: usize, scale: Option<&[f32]>) {
        let (d, hd) = (self.d, self.d / self.n_head);
        for (t, row) in x.chunks_exact_mut(d).enumerate() {
            let pos = (pos0 + t) as f32;
            for (h, head) in row.chunks_exact_mut(hd).enumerate() {
                let n = head.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                let s = scale.map_or(1.0, |s| s[h]) / n;
                for i in 0..hd / 2 {
                    let (sin, cos) = (pos * self.inv_freq[i]).sin_cos();
                    let (a, b) = (head[2 * i], head[2 * i + 1]);
                    head[2 * i] = (a * cos - b * sin) * s;
                    head[2 * i + 1] = (a * sin + b * cos) * s;
                }
            }
        }
    }

    /// Run `rows` new tokens (already embedded in `x`) through all depth steps, extending the cache.
    /// `see_all`: each new token attends to every new token (context pass); otherwise only to earlier ones.
    fn run(&self, x: &mut Vec<f32>, rows: usize, cache: &mut Cache, see_all: bool) {
        let (d, nh) = (self.d, self.n_head);
        let hd = d / nh;
        let pos0 = cache.len;
        let mut normed = vec![0f32; rows * d];
        let mut qkv = vec![0f32; rows * 3 * d];
        let mut att = vec![0f32; rows * d];
        let mut tmp = vec![0f32; rows * d];
        for (step, &bi) in self.schedule.iter().enumerate() {
            let b = &self.blocks[bi];
            if let Some(le) = &self.loop_emb {
                for row in x.chunks_exact_mut(d) {
                    for (v, e) in row.iter_mut().zip(&le[step * d..(step + 1) * d]) {
                        *v += e;
                    }
                }
            }
            let gain = self.loop_gain.as_ref().map_or((1.0, 1.0), |g| (g[step * 2], g[step * 2 + 1]));
            rms_rows(x, d, &mut normed);
            linear(&normed, rows, &b.qkv, 3 * d, d, &mut qkv);
            let mut q = vec![0f32; rows * d];
            let mut k = vec![0f32; rows * d];
            for t in 0..rows {
                q[t * d..(t + 1) * d].copy_from_slice(&qkv[t * 3 * d..t * 3 * d + d]);
                k[t * d..(t + 1) * d].copy_from_slice(&qkv[t * 3 * d + d..t * 3 * d + 2 * d]);
                cache.v[step].extend_from_slice(&qkv[t * 3 * d + 2 * d..(t + 1) * 3 * d]);
            }
            self.prep(&mut q, pos0, Some(&b.qk_scale));
            self.prep(&mut k, pos0, None);
            cache.k[step].extend_from_slice(&k);
            let (ck, cv) = (&cache.k[step], &cache.v[step]);
            att.iter_mut().for_each(|v| *v = 0.0);
            let mut w = vec![0f32; pos0 + rows];
            for t in 0..rows {
                let visible = if see_all { pos0 + rows } else { pos0 + t + 1 };
                for h in 0..nh {
                    let qv = &q[t * d + h * hd..t * d + (h + 1) * hd];
                    let mut mx = f32::NEG_INFINITY;
                    for j in 0..visible {
                        let kv = &ck[j * d + h * hd..j * d + (h + 1) * hd];
                        let s: f32 = qv.iter().zip(kv).map(|(a, b)| a * b).sum();
                        w[j] = s;
                        mx = mx.max(s);
                    }
                    let mut z = 0.0;
                    for wj in w[..visible].iter_mut() {
                        *wj = (*wj - mx).exp();
                        z += *wj;
                    }
                    let o = &mut att[t * d + h * hd..t * d + (h + 1) * hd];
                    for j in 0..visible {
                        let p = w[j] / z;
                        let vv = &cv[j * d + h * hd..j * d + (h + 1) * hd];
                        for (oo, v) in o.iter_mut().zip(vv) {
                            *oo += p * v;
                        }
                    }
                }
            }
            linear(&att, rows, &b.proj, d, d, &mut tmp);
            for (xv, a) in x.iter_mut().zip(&tmp) {
                *xv += a * gain.0;
            }
            rms_rows(x, d, &mut normed);
            let mut hid = vec![0f32; rows * b.h];
            linear(&normed, rows, &b.fc, b.h, d, &mut hid);
            for v in hid.iter_mut() {
                let r = v.max(0.0);
                *v = r * r;
            }
            linear(&hid, rows, &b.out, d, b.h, &mut tmp);
            for (xv, m) in x.iter_mut().zip(&tmp) {
                *xv += m * gain.1;
            }
        }
        cache.len += rows;
        let mut last = vec![0f32; d];
        rms_rows(&x[(rows - 1) * d..], d, &mut last);
        cache.last_hidden = last;
    }

    fn embed(&self, ids: &[u32]) -> Vec<f32> {
        let d = self.d;
        let mut raw = Vec::with_capacity(ids.len() * d);
        for &i in ids {
            raw.extend_from_slice(&self.emb[i as usize * d..(i as usize + 1) * d]);
        }
        let mut x = vec![0f32; raw.len()];
        rms_rows(&raw, d, &mut x);
        x
    }

    /// Encode a context from scratch. In prefix mode every context token sees the whole context.
    pub fn encode(&self, ctx: &[u32]) -> Cache {
        let n = self.schedule.len();
        let mut cache = Cache { k: vec![Vec::new(); n], v: vec![Vec::new(); n], len: 0, last_hidden: Vec::new() };
        let mut x = self.embed(ctx);
        if self.prefix {
            self.run(&mut x, ctx.len(), &mut cache, true);
        } else {
            self.run(&mut x, ctx.len(), &mut cache, false);
        }
        cache
    }

    pub fn logits(&self, cache: &Cache) -> Vec<f32> {
        let mut out = vec![0f32; self.vocab];
        linear(&cache.last_hidden, 1, &self.emb, self.vocab, self.d, &mut out);
        out
    }

    /// Greedy continuation of `ctx` until `end_id` (included) or `max_new` tokens.
    pub fn generate(&self, ctx: &[u32], end_id: u32, max_new: usize) -> Vec<u32> {
        let mut cache = self.encode(ctx);
        let mut out = Vec::new();
        for _ in 0..max_new {
            if cache.len >= self.max_len {
                break;
            }
            let logits = self.logits(&cache);
            let next = logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32;
            out.push(next);
            if next == end_id {
                break;
            }
            let mut x = self.embed(&[next]);
            self.run(&mut x, 1, &mut cache, false);
        }
        out
    }
}
