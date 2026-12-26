//! Native Rust parity & latency benchmark against `dist/model.sfm` and `dist/parity_cases.tsv`.

use std::env;
use std::fs;
use std::time::Instant;

use slop_filter_wasm::model::StudentModel;

fn unescape_tsv(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let sfm_path = args.get(1).map(String::as_str).unwrap_or("../dist/model.sfm");
    let tsv_path = args.get(2).map(String::as_str).unwrap_or("../dist/parity_cases.tsv");

    let sfm_bytes = fs::read(sfm_path).expect("failed to read .sfm model");
    let model = StudentModel::from_sfm_bytes(&sfm_bytes).expect("failed to parse SFM");
    let tsv = fs::read_to_string(tsv_path).expect("failed to read parity_cases.tsv");

    let mut max_diff = 0.0f32;
    let mut total_ms = 0.0f64;
    let mut count = 0usize;

    for line in tsv.lines() {
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.splitn(4, '\t').collect();
        assert_eq!(parts.len(), 4, "malformed TSV line");
        let name = parts[0];
        let exp_tok: usize = parts[1].parse().expect("invalid token count");
        let exp_scores: Vec<f32> = parts[2]
            .split(',')
            .map(|v| v.parse::<f32>().expect("invalid score float"))
            .collect();
        let text = unescape_tsv(parts[3]);

        let t0 = Instant::now();
        let (scores, tok_len) = model.score_text(&text);
        total_ms += t0.elapsed().as_secs_f64() * 1000.0;
        count += 1;

        assert_eq!(
            tok_len, exp_tok,
            "token count mismatch on {name}: rust={tok_len} py={exp_tok}"
        );
        assert_eq!(scores.len(), exp_scores.len(), "dim count mismatch");
        let mut case_max = 0.0f32;
        for (a, b) in scores.iter().zip(exp_scores.iter()) {
            let d = (a - b).abs();
            if d > case_max {
                case_max = d;
            }
        }
        if case_max > max_diff {
            max_diff = case_max;
        }
        if case_max > 5e-4 {
            eprintln!("PARITY FAIL on {name}: max_diff={case_max:.6e}");
            std::process::exit(1);
        }
    }

    println!(
        "Rust native parity PASS: {count} cases | max_abs_diff={max_diff:.3e} | mean={:.2}ms",
        total_ms / count.max(1) as f64
    );
}
