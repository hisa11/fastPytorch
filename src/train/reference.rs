//! CPU reference of the model's loss in f64, for checking the GPU forward and the
//! autograd gradients (central finite differences of this reference).

use super::model::Cfg;

fn rms(x: &[f64], g: &[f64], eps: f64) -> Vec<f64> {
    let d = g.len();
    let mut y = vec![0.0; x.len()];
    for (xr, yr) in x.chunks(d).zip(y.chunks_mut(d)) {
        let ms = xr.iter().map(|v| v * v).sum::<f64>() / d as f64;
        let r = 1.0 / (ms + eps).sqrt();
        for i in 0..d {
            yr[i] = xr[i] * r * g[i];
        }
    }
    y
}

/// x (n x k) w^T (w: o x k)
fn linear(x: &[f64], w: &[f64], k: usize) -> Vec<f64> {
    let n = x.len() / k;
    let o = w.len() / k;
    let mut y = vec![0.0; n * o];
    for i in 0..n {
        for j in 0..o {
            y[i * o + j] = (0..k).map(|t| x[i * k + t] * w[j * k + t]).sum();
        }
    }
    y
}

fn rope(x: &mut [f64], nh: usize, hd: usize, s: usize, base: f64) {
    let w = nh * hd;
    for (r, row) in x.chunks_mut(w).enumerate() {
        let pos = (r % s) as f64;
        for h in 0..nh {
            for i in 0..hd / 2 {
                let ang = pos * base.powf(-2.0 * i as f64 / hd as f64);
                let (sn, cs) = ang.sin_cos();
                let (a, b) = (row[h * hd + 2 * i], row[h * hd + 2 * i + 1]);
                row[h * hd + 2 * i] = a * cs - b * sn;
                row[h * hd + 2 * i + 1] = a * sn + b * cs;
            }
        }
    }
}

/// Mean next-token loss of b windows of s + 1 tokens; params in `Model` order.
pub fn loss(c: &Cfg, p: &[Vec<f64>], win: &[u32], b: usize, s: usize) -> f64 {
    let (d, h, hkv, hd) = (c.d, c.n_head, c.n_kv, c.hd);
    let (nq, nkv, f) = (h * hd, hkv * hd, c.ffn);
    let eps = c.eps as f64;
    let n = b * s;
    let mut ids = Vec::new();
    let mut tgt = Vec::new();
    for w in win.chunks(s + 1) {
        ids.extend_from_slice(&w[..s]);
        tgt.extend_from_slice(&w[1..]);
    }
    let emb = &p[0];
    let mut x: Vec<f64> = ids.iter().flat_map(|&t| emb[t as usize * d..(t as usize + 1) * d].to_vec()).collect();
    for l in 0..c.n_layer {
        let q0 = 1 + l * 8;
        let hn = rms(&x, &p[q0], eps);
        let mut q = linear(&hn, &p[q0 + 1], d);
        let mut k = linear(&hn, &p[q0 + 2], d);
        let v = linear(&hn, &p[q0 + 3], d);
        rope(&mut q, h, hd, s, c.rope_base as f64);
        rope(&mut k, hkv, hd, s, c.rope_base as f64);
        let mut a = vec![0.0; n * nq];
        let scale = 1.0 / (hd as f64).sqrt();
        for bi in 0..b {
            for hh in 0..h {
                let g = hh / (h / hkv);
                for i in 0..s {
                    let qi = &q[(bi * s + i) * nq + hh * hd..][..hd];
                    let sc: Vec<f64> =
                        (0..=i).map(|j| scale * (0..hd).map(|t| qi[t] * k[(bi * s + j) * nkv + g * hd + t]).sum::<f64>()).collect();
                    let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                    let e: Vec<f64> = sc.iter().map(|v| (v - mx).exp()).collect();
                    let tot: f64 = e.iter().sum();
                    for t in 0..hd {
                        a[(bi * s + i) * nq + hh * hd + t] = (0..=i).map(|j| e[j] / tot * v[(bi * s + j) * nkv + g * hd + t]).sum();
                    }
                }
            }
        }
        let o = linear(&a, &p[q0 + 4], nq);
        for i in 0..x.len() {
            x[i] += o[i];
        }
        let hn = rms(&x, &p[q0 + 5], eps);
        let gu = linear(&hn, &p[q0 + 6], d);
        let mut act = vec![0.0; n * f];
        for r in 0..n {
            for j in 0..f {
                // W_gu rows are (gate, up) pairs, as in `Tape::ffn`
                let (g, u) = (gu[r * 2 * f + 2 * j], gu[r * 2 * f + 2 * j + 1]);
                act[r * f + j] = g / (1.0 + (-g).exp()) * u;
            }
        }
        let o = linear(&act, &p[q0 + 7], f);
        for i in 0..x.len() {
            x[i] += o[i];
        }
    }
    let xn = rms(&x, p.last().unwrap(), eps);
    let lg = linear(&xn, emb, d);
    let v = c.vocab;
    let mut tot = 0.0;
    for r in 0..n {
        let row = &lg[r * v..(r + 1) * v];
        let mx = row.iter().cloned().fold(f64::MIN, f64::max);
        let lse = mx + row.iter().map(|x| (x - mx).exp()).sum::<f64>().ln();
        tot += lse - row[tgt[r] as usize];
    }
    tot / n as f64
}
