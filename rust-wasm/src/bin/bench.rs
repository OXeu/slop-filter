//! Native Rust CPU benchmark & numerical parity runner against Python int8 golden vectors.

use std::env;
use std::fs;
use std::time::Instant;

use slop_filter_wasm::model::TinyTransformerModel;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: bench <path-to-sfm> <path-to-tsv> [iters=200]");
        std::process::exit(1);
    }
    let sfm_path = &args[1];
    let tsv_path = &args[2];
    let iters: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(200);

    let sfm_bytes = fs::read(sfm_path).expect("failed to read .sfm file");
    let t_init = Instant::now();
    let model = TinyTransformerModel::from_sfm_bytes(&sfm_bytes).expect("failed to parse .sfm");
    let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;

    println!(
        "Loaded SFM ({} bytes = {:.2} KB) in {:.3} ms | B={} E={} D={} L={} H={} FF={}",
        sfm_bytes.len(),
        sfm_bytes.len() as f64 / 1024.0,
        init_ms,
        model.hash_buckets,
        model.embed_dim,
        model.d_model,
        model.n_layers,
        model.n_heads,
        model.d_ff
    );

    let content = fs::read_to_string(tsv_path).expect("failed to read parity TSV");
    let mut cases: Vec<(String, String, [f32; 3])> = Vec::new();
    for line in content.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() != 5 {
            continue;
        }
        let name = parts[0].to_string();
        let exp_a: f32 = parts[1].parse().unwrap();
        let exp_b: f32 = parts[2].parse().unwrap();
        let exp_c: f32 = parts[3].parse().unwrap();
        // Unescape \n and \t
        let text = parts[4].replace("\\n", "\n").replace("\\t", "\t");
        cases.push((name, text, [exp_a, exp_b, exp_c]));
    }

    // 1. Parity check
    let mut max_diff = 0.0f32;
    for (name, text, exp) in &cases {
        let (a, b, c, tlen) = model.score_text(text);
        let da = (a - exp[0]).abs();
        let db = (b - exp[1]).abs();
        let dc = (c - exp[2]).abs();
        let dmax = da.max(db).max(dc);
        if dmax > max_diff {
            max_diff = dmax;
        }
        println!(
            "  PARITY {:28} | tok={:3} | rust=({:.5},{:.5},{:.5}) py=({:.5},{:.5},{:.5}) | diff={:.2e}",
            name, tlen, a, b, c, exp[0], exp[1], exp[2], dmax
        );
    }
    println!("MAX PARITY ABS DIFF (Rust Native vs Python INT8): {:.3e}", max_diff);

    // 2. Warmup + Latency Benchmark
    for (_, text, _) in &cases {
        let _ = model.score_text(text);
    }
    let mut latencies_ms: Vec<f64> = Vec::with_capacity(iters * cases.len());
    let total_t0 = Instant::now();
    for _ in 0..iters {
        for (_, text, _) in &cases {
            let t0 = Instant::now();
            let _ = model.score_text(text);
            latencies_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
    }
    let total_ms = total_t0.elapsed().as_secs_f64() * 1000.0;
    latencies_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = latencies_ms.len();
    let mean_ms = total_ms / (n as f64);
    let p50 = latencies_ms[n / 2];
    let p95 = latencies_ms[(n * 95) / 100];
    let p99 = latencies_ms[(n * 99) / 100];

    println!(
        "NATIVE RUST CPU LATENCY ({} runs across {} diverse posts): mean={:.3} ms | p50={:.3} ms | p95={:.3} ms | p99={:.3} ms",
        n,
        cases.len(),
        mean_ms,
        p50,
        p95,
        p99
    );
}
