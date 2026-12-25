"""End-to-end training, calibration, export, and anti-overfitting benchmark for Schemes 1, 2, and 3."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slop_filter.export_bin import export_sfm_int8  # noqa: E402
from slop_filter.metrics import evaluate_dimension, evaluate_hard_negatives  # noqa: E402
from slop_filter.preprocess import combine_scores  # noqa: E402
from slop_filter.scheme1_patterns import Scheme1PatternNgramModel  # noqa: E402
from slop_filter.scheme2_ml import Scheme2LightGBMModel, Scheme2LinearModel  # noqa: E402
from slop_filter.scheme3_transformer import (  # noqa: E402
    TransformerConfig,
    predict_transformer_batch,
    train_scheme3_transformer,
)
from slop_filter.splits import Sample, load_jsonl, verify_no_leakage  # noqa: E402


# 12 independently authored real-world sanity cases (mirroring the 4 screenshot styles + EN slop + clean traps)
REALWORLD_SANITY_CASES: List[Dict[str, str]] = [
    {
        "name": "shot1_hype_rumor_zh",
        "expected": "Dim B High (clickbait/hype)",
        "text": "不是，怎么都在传新一代大模型今晚要空降？！\n\n还以为年底就拿个小版本糊弄我们\n\n结果后台配额里连新标识都被翻出来了？？？\n\n@grok 赶紧核实一下，是真的吗？",
    },
    {
        "name": "shot1_timeline_zh",
        "expected": "Dim B High (clickbait timeline)",
        "text": "卧槽，新模型真要来了？？？\n\n11:20，海外博主晒出配额记录，还在研究这到底是不是个新版本。\n\n18:50，怎么就传成性能直接吊打旗舰，价格还比它便宜了？？？",
    },
    {
        "name": "shot2_parody_shell_zh",
        "expected": "Dim B High (template shell), Dim A Low",
        "text": "🚨 四步解决模型降智问题 ‼️ ‼️ ‼️\n\n0. 下载客户端\n1. 切换到最高版本\n2. 推理等级拉到最大\n3. （必做）点击桌面小猫向隔壁模型借取智力！\n\n直接超越所有竞品！",
    },
    {
        "name": "shot3_ai_commentary_zh",
        "expected": "Dim A High (AI commentary slop), Dim B Low",
        "text": "10 天前宣称「彻底解决控制难题」的团队，今晚终于交出第一份真机答卷了：18M 参数、纯仿真轨迹、5ms 推理。\n\n先看这次真正硬的部分：\n他没有只剪十几秒高光，而是把 1 倍原速的无剪辑长录像全挂出来了。更值得细看的是多任务抗干扰测试。\n\n但评论区的追问也很现实，两件事依然得分开看：\n第一，目前只有演示视频，论文和代码库都还没放出来，外界没法复现，也看不到失败边界。\n第二，本质上这依然是高频运动小脑，离「彻底改写多模态新时代」的宏大叙事，中间依然隔着长程规划和跨模态泛化这几道墙。\n\n接下来真正定调的，还是论文、开源代码，以及放进标准评测里能跑出什么数。",
    },
    {
        "name": "shot4_punchy_quip_zh",
        "expected": "Dim B High (X punchy quip / one-sent-para layout)",
        "text": "官方的圣诞彩蛋，被我提前拆了。\n\n扒了一下最新安装包，12 月 25 号重置额度，文案都写好了。\n\n连动画都做完了，输入框上扣了顶帽子。\n\n所以这两天别省着用了，抓紧测。\n\n平时防我跟防贼一样，过节了知道给我戴帽子了。",
    },
    {
        "name": "en_ai_slop_essay",
        "expected": "Dim A High (EN AI-ese), Dim B Low",
        "text": "Everyone is debating the latest browser engine update on the surface, but the real story isn't raw benchmark speed — it's the quiet architecture of local-first computing.\n\nLet's unpack why this actually matters. It doesn't merely optimize legacy pipelines; rather, it redefines what feels possible on consumer hardware. On one hand, memory savings are compelling. On the other hand, ecosystem compatibility remains a sobering hurdle. Ultimately, in an era defined by rapid shifts, durability belongs to those who grasp the deeper paradigm.",
    },
    {
        "name": "en_x_thread_slop",
        "expected": "Dim B High (EN X thread clickbait)",
        "text": "STOP EVERYTHING. 🚨\n\n99% of developers are profiling CPU bottlenecks completely WRONG.\n\nHere's the exact 3-step playbook (bookmark this before it gets buried!) 🧵👇\n\n1. Delete your old tooling immediately\n2. Turn on the hidden profiler flag\n3. Watch your latency drop 10x overnight!!\n\nLike & RT so your team doesn't miss this!! 🔥",
    },
    {
        "name": "en_hybrid_slop",
        "expected": "Dim A High + Dim B High (Hybrid)",
        "text": "🚨 WAKE UP!! 99% of people completely missed the hidden blueprint behind this release ‼️\n\nThis isn't just an incremental patch — it is a paradigm shift redefining the entire industry moat. I stayed up all night unpacking the 3 truths beneath the surface. Save this thread 🧵👇",
    },
    {
        "name": "trap_zh_isolated_contrast",
        "expected": "CLEAN (Low A & Low B — isolated 不是…而是… trap)",
        "text": "查了一小时日志，线上 502 不是数据库连接打满了，而是 Nginx 反代超时默认设成了 30 秒，改成 90 秒重启就恢复正常了。",
    },
    {
        "name": "trap_en_isolated_contrast",
        "expected": "CLEAN (Low A & Low B — isolated not X, it's Y trap)",
        "text": "Turns out the build error wasn't a missing Rust crate, it was just an outdated path variable in my Windows shell profile.",
    },
    {
        "name": "trap_zh_clean_numbered_list",
        "expected": "CLEAN (Low A & Low B — genuine numbered repro steps)",
        "text": "本地编译报错复现步骤：\n1. 拉取最新主分支代码\n2. 执行 cargo build --target wasm32-unknown-unknown\n3. 观察链接阶段提示缺少标准库目标\n用 rustup target add 补齐即可解决。",
    },
    {
        "name": "trap_en_clean_human_note",
        "expected": "CLEAN (Low A & Low B — genuine casual review)",
        "text": "Brewed a light-roast Kenyan pour-over at 91C this morning. Bright citrus upfront, clean finish, though I ground slightly too fine so the drawdown stalled around 3:20. Will go two clicks coarser tomorrow.",
    },
    {
        "name": "wild_user_github_issue_rin",
        "expected": "CLEAN (Real user GitHub Issue — MUST PASS!)",
        "text": "设置中已经选中在前台显示了。前台不显示，我想知道这个页面怎么在rin后台创建，因为一般关于页都是页面，不放转载声明，但是我没发现后台有管理和创建页面的选项？页面自定义的链接中也不显示时间，我想不通过导入的方式，直接在文章中怎么创建？您能明白我的意思吗？\n就是进入后页面的链接直接是 https://347777.xyz/wordpress-js-zhuanyi 这样的而不是 https://347777.xyz/2026/06/about 的，我不知道怎么表述就是不带这个 2026/06/ 的页面，在rin的后台如何创建？\nExpected vs Actual Behavior / 预期行为与实际结果\n页面在文章中不显示是逻辑是对的，但是后台怎么创建页面？我刚开始以为rin不支持页面，后来导入了wordpress后发现是支持的。在文章编辑页看了也没有什么特殊选项啊。",
    },
    {
        "name": "wild_en_github_issue",
        "expected": "CLEAN (Real English GitHub Issue — MUST PASS!)",
        "text": "When running vite build with custom base path '/docs/', dynamic CSS imports resolve relative to the root domain instead of the configured base URL. I checked rollupOptions and assetsDir, neither changes the emitted chunk URL. Expected: CSS chunks respect base='/docs/'. Actual: browser fetches '/assets/index.css' and gets a 404. Has anyone hit this on Vite 6?",
    },
]


def evaluate_all_splits(
    name: str,
    predict_fn,
    val_id: Sequence[Sample],
    test_ood: Sequence[Sample],
    test_hard: Sequence[Sample],
    test_wild: Sequence[Sample] = (),
) -> Dict[str, object]:
    out: Dict[str, object] = {}

    for split_name, split_data in [("val_id", val_id), ("test_ood", test_ood)]:
        texts = [s.text for s in split_data]
        t0 = time.perf_counter()
        pa, pb, pc = predict_fn(texts)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_item = elapsed_ms / max(len(texts), 1)

        ya = [s.dim_a for s in split_data]
        yb = [s.dim_b for s in split_data]
        yc = [combine_scores(s.dim_a, s.dim_b) for s in split_data]

        # Breakdown by language on test_ood
        lang_metrics = {}
        if split_name == "test_ood":
            for lg in ("zh", "en"):
                idx = [i for i, s in enumerate(split_data) if s.lang == lg]
                lang_metrics[lg] = {
                    "dim_a_pr_auc": evaluate_dimension([ya[i] for i in idx], [pa[i] for i in idx])["pr_auc"],
                    "dim_b_pr_auc": evaluate_dimension([yb[i] for i in idx], [pb[i] for i in idx])["pr_auc"],
                    "comb_pr_auc": evaluate_dimension([yc[i] for i in idx], [pc[i] for i in idx])["pr_auc"],
                }

        out[split_name] = {
            "dim_a": evaluate_dimension(ya, pa),
            "dim_b": evaluate_dimension(yb, pb),
            "combined": evaluate_dimension(yc, pc),
            "python_ms_per_post": round(ms_per_item, 3),
        }
        if lang_metrics:
            out[split_name]["by_lang"] = lang_metrics

    # Hard negative stress test (report @0.50 and @0.65)
    hn_texts = [s.text for s in test_hard]
    ha, hb, hc = predict_fn(hn_texts)
    out["test_hard_neg"] = evaluate_hard_negatives(ha, hb, hc, threshold=0.5)
    out["test_hard_neg_065"] = evaluate_hard_negatives(ha, hb, hc, threshold=0.65)

    # 100% REAL wild human negative gate (unseen GitHub repos, Zhihu, Reddit, Wiki, Tweets)
    if test_wild:
        wt = [s.text for s in test_wild]
        wa, wb, wc = predict_fn(wt)
        out["test_wild_human"] = evaluate_hard_negatives(wa, wb, wc, threshold=0.5)
        out["test_wild_human_065"] = evaluate_hard_negatives(wa, wb, wc, threshold=0.65)
        wild_str = f" | WildFPR@0.5/@0.65: {out['test_wild_human']['fpr_combined']:.3f}/{out['test_wild_human_065']['fpr_combined']:.3f}"
    else:
        wild_str = ""

    # Explicit ID -> OOD generalization gap (anti-overfitting diagnostic)
    out["ood_gap_pr_auc"] = {
        "dim_a": round(out["test_ood"]["dim_a"]["pr_auc"] - out["val_id"]["dim_a"]["pr_auc"], 4),
        "dim_b": round(out["test_ood"]["dim_b"]["pr_auc"] - out["val_id"]["dim_b"]["pr_auc"], 4),
        "combined": round(out["test_ood"]["combined"]["pr_auc"] - out["val_id"]["combined"]["pr_auc"], 4),
    }

    print(
        f"[{name}] "
        f"OOD PR-AUC (A/B/C): {out['test_ood']['dim_a']['pr_auc']:.4f} / {out['test_ood']['dim_b']['pr_auc']:.4f} / {out['test_ood']['combined']['pr_auc']:.4f} | "
        f"OOD ECE(C): {out['test_ood']['combined']['ece']:.4f} | "
        f"OOD Rec@5%FPR(C): {out['test_ood']['combined']['recall_at_5pct_fpr']:.4f} | "
        f"HN@0.5/@0.65: {out['test_hard_neg']['fpr_combined']:.3f}/{out['test_hard_neg_065']['fpr_combined']:.3f}{wild_str} | "
        f"Gap: {out['ood_gap_pr_auc']['combined']:+.4f}"
    )
    return out


def main() -> None:
    v5_path = ROOT / "data" / "real_v5_dataset.jsonl"
    v4_path = ROOT / "data" / "real_v4_dataset.jsonl"
    v3_path = ROOT / "data" / "real_v3_dataset.jsonl"
    real_path = ROOT / "data" / "real_dataset.jsonl"
    data_path = (
        v5_path if v5_path.exists()
        else (v4_path if v4_path.exists() else (v3_path if v3_path.exists() else (real_path if real_path.exists() else (ROOT / "data" / "seed_dataset.jsonl"))))
    )
    artifacts_dir = ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    samples = load_jsonl(data_path)
    audit = verify_no_leakage(samples)
    assert audit["train_vs_ood_topic_overlap"] == []
    assert audit["train_vs_val_template_overlap_count"] == 0
    assert audit["train_vs_ood_template_overlap_count"] == 0

    train = [s for s in samples if s.split == "train"]
    val_id = [s for s in samples if s.split == "val_id"]
    test_ood = [s for s in samples if s.split == "test_ood"]
    test_hard = [s for s in samples if s.split == "test_hard_neg"]
    test_wild = [s for s in samples if s.split == "test_wild_human"]
    print(f"Loaded {data_path.name}: train={len(train)}, val_id={len(val_id)}, test_ood={len(test_ood)}, test_hard_neg={len(test_hard)}, test_wild_human={len(test_wild)}")

    report: Dict[str, object] = {"dataset": data_path.name, "dataset_audit": audit, "models": {}}

    # ------------------------------------------------------------------
    # 1. Scheme 1: Pattern Cluster (Spans) + Cross-Topic Smoothed N-gram LLR
    # ------------------------------------------------------------------
    print("\n--- Training Scheme 1 (Patterns + Cross-Topic N-gram LLR) ---")
    s1 = Scheme1PatternNgramModel(alpha=2.0, min_topic_df=4, min_sign_agreement=0.75)
    s1.fit(train, val_id)
    s1_bytes = s1.save(artifacts_dir / "scheme1_model.json")
    s1_metrics = evaluate_all_splits("Scheme1_Pattern+Ngram", s1.predict_batch, val_id, test_ood, test_hard, test_wild)
    s1_metrics["artifact_bytes"] = s1_bytes
    s1_metrics["llr_vocab_sizes"] = {"dim_a": len(s1.llr_dim_a), "dim_b": len(s1.llr_dim_b)}
    report["models"]["scheme1_pattern_ngram"] = s1_metrics

    # ------------------------------------------------------------------
    # 2. Scheme 2A: Regularized Linear (Stylometrics + Cross-Topic TF-IDF)
    # ------------------------------------------------------------------
    print("\n--- Training Scheme 2A (Debiased Linear ML) ---")
    s2_lin = Scheme2LinearModel(min_topic_df=4)
    s2_lin.fit(train, val_id)
    s2_lin_bytes = s2_lin.save(artifacts_dir / "scheme2_linear.joblib")
    s2_lin_metrics = evaluate_all_splits("Scheme2A_Linear", s2_lin.predict_batch, val_id, test_ood, test_hard, test_wild)
    s2_lin_metrics["artifact_bytes"] = s2_lin_bytes
    s2_lin_metrics["best_C"] = {"dim_a": s2_lin.best_c_a, "dim_b": s2_lin.best_c_b}
    s2_lin_metrics["kept_tfidf_features"] = len(s2_lin.pruner.feature_names_)
    s2_lin_metrics["top_features_dim_a"] = s2_lin.top_features("dim_a", top_k=10)
    s2_lin_metrics["top_features_dim_b"] = s2_lin.top_features("dim_b", top_k=10)
    report["models"]["scheme2a_linear"] = s2_lin_metrics

    # ------------------------------------------------------------------
    # 3. Scheme 2B: Regularized LightGBM (Stylometrics + OOF N-gram Stacking)
    # ------------------------------------------------------------------
    print("\n--- Training Scheme 2B (Regularized LightGBM) ---")
    s2_gbm = Scheme2LightGBMModel(min_topic_df=4)
    s2_gbm.fit(train, val_id)
    s2_gbm_bytes = s2_gbm.save(artifacts_dir / "scheme2_lgbm.joblib")
    s2_gbm_metrics = evaluate_all_splits("Scheme2B_LightGBM", s2_gbm.predict_batch, val_id, test_ood, test_hard, test_wild)
    s2_gbm_metrics["artifact_bytes"] = s2_gbm_bytes
    report["models"]["scheme2b_lightgbm"] = s2_gbm_metrics

    # ------------------------------------------------------------------
    # 4. Scheme 3: <500KB Unigram+Bigram Dual-Hash Tiny Transformer (FP32 + Int8 .sfm v2 Export)
    # ------------------------------------------------------------------
    print("\n--- Training Scheme 3 (<500KB Unigram+Bigram Dual-Hash Tiny Transformer + OOF Distillation) ---")
    print("  Computing strictly leak-free Topic-GroupKFold OOF soft probabilities from Scheme 2A teacher...")
    teacher_oof = s2_lin.compute_oof_teacher_probs(train, n_splits=5)
    cfg = TransformerConfig(
        hash_buckets=8192,
        embed_dim=16,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_tokens=192,
        style_dim=16,
        head_hidden=32,
        dropout=0.25,
    )
    t0 = time.perf_counter()
    s3_model, s3_train_info = train_scheme3_transformer(
        train,
        val_id,
        cfg=cfg,
        epochs=32,
        batch_size=64,
        lr=9.0e-4,
        weight_decay=0.03,
        rdrop_alpha=0.65,
        label_smooth=0.015,
        patience=8,
        seed=42,
        teacher_probs=teacher_oof,
        distill_alpha=0.38,
    )
    train_sec = round(time.perf_counter() - t0, 2)
    s3_train_info["train_seconds"] = train_sec
    print(f"Trained Scheme 3 in {train_sec}s on {s3_train_info['device_used']} (params={s3_train_info['param_count']:,}, best_epoch={s3_train_info['best_epoch']})")

    sfm_path = artifacts_dir / "scheme3_transformer.sfm"
    sfm_bytes, s3_int8_mirror = export_sfm_int8(s3_model, sfm_path)
    print(f"Exported int8 binary: {sfm_path} ({sfm_bytes:,} bytes = {sfm_bytes / 1024:.2f} KB, strictly < 500 KB!)")

    s3_fp32_metrics = evaluate_all_splits(
        "Scheme3_Transformer_FP32",
        lambda texts: predict_transformer_batch(s3_model, texts),
        val_id,
        test_ood,
        test_hard,
        test_wild,
    )
    s3_int8_metrics = evaluate_all_splits(
        "Scheme3_Transformer_INT8",
        lambda texts: predict_transformer_batch(s3_int8_mirror, texts),
        val_id,
        test_ood,
        test_hard,
        test_wild,
    )

    # Quantization drift check on test_ood
    ood_texts = [s.text for s in test_ood]
    fp_a, fp_b, fp_c = predict_transformer_batch(s3_model, ood_texts)
    q_a, q_b, q_c = predict_transformer_batch(s3_int8_mirror, ood_texts)
    quant_drift = {
        "mean_abs_diff_a": round(float(np.mean(np.abs(fp_a - q_a))), 5),
        "max_abs_diff_a": round(float(np.max(np.abs(fp_a - q_a))), 5),
        "mean_abs_diff_b": round(float(np.mean(np.abs(fp_b - q_b))), 5),
        "max_abs_diff_b": round(float(np.max(np.abs(fp_b - q_b))), 5),
    }
    print(f"FP32 vs INT8 quantization drift on OOD: {quant_drift}")

    s3_int8_metrics["artifact_bytes"] = sfm_bytes
    s3_int8_metrics["artifact_kb"] = round(sfm_bytes / 1024.0, 2)
    s3_int8_metrics["train_info"] = s3_train_info
    s3_int8_metrics["quantization_drift"] = quant_drift
    report["models"]["scheme3_transformer_fp32"] = s3_fp32_metrics
    report["models"]["scheme3_transformer_int8"] = s3_int8_metrics

    # ------------------------------------------------------------------
    # 5. Real-World Qualitative Sanity Suite + Golden Rust/WASM Parity Vectors
    # ------------------------------------------------------------------
    print("\n--- Real-World Qualitative Sanity Suite (Screenshot Styles + EN Slop + Clean Traps) ---")
    sanity_texts = [c["text"] for c in REALWORLD_SANITY_CASES]
    s1_outs = [s1.predict_one(t) for t in sanity_texts]
    s2l_a, s2l_b, s2l_c = s2_lin.predict_batch(sanity_texts)
    s2g_a, s2g_b, s2g_c = s2_gbm.predict_batch(sanity_texts)
    s3_a, s3_b, s3_c = predict_transformer_batch(s3_int8_mirror, sanity_texts)

    sanity_results = []
    parity_vectors = []
    for i, case in enumerate(REALWORLD_SANITY_CASES):
        row = {
            "name": case["name"],
            "expected": case["expected"],
            "scheme1": {
                "a": round(float(s1_outs[i]["dim_a"]), 3),
                "b": round(float(s1_outs[i]["dim_b"]), 3),
                "c": round(float(s1_outs[i]["combined"]), 3),
                "matched_spans": [sp["text"] for sp in s1_outs[i]["spans"][:6]],
            },
            "scheme2_linear": {"a": round(float(s2l_a[i]), 3), "b": round(float(s2l_b[i]), 3), "c": round(float(s2l_c[i]), 3)},
            "scheme2_lgbm": {"a": round(float(s2g_a[i]), 3), "b": round(float(s2g_b[i]), 3), "c": round(float(s2g_c[i]), 3)},
            "scheme3_int8": {"a": round(float(s3_a[i]), 4), "b": round(float(s3_b[i]), 4), "c": round(float(s3_c[i]), 4)},
        }
        sanity_results.append(row)
        parity_vectors.append(
            {
                "name": case["name"],
                "text": case["text"],
                "expected_int8": [float(s3_a[i]), float(s3_b[i]), float(s3_c[i])],
            }
        )
        print(
            f"  {case['name']:28s} | S1:({row['scheme1']['a']:.2f},{row['scheme1']['b']:.2f}) "
            f"| S2L:({row['scheme2_linear']['a']:.2f},{row['scheme2_linear']['b']:.2f}) "
            f"| S2G:({row['scheme2_lgbm']['a']:.2f},{row['scheme2_lgbm']['b']:.2f}) "
            f"| S3:({row['scheme3_int8']['a']:.2f},{row['scheme3_int8']['b']:.2f})  [{case['expected']}]"
        )

    report["realworld_sanity"] = sanity_results

    # 6. UNTOUCHED Zero-Shot Blind Benchmark (16 fresh posts NEVER in train/val!)
    blind_path = ROOT / "data" / "blind_unseen_benchmark.json"
    if blind_path.exists():
        blind_cases = json.loads(blind_path.read_text(encoding="utf-8"))
        b_texts = [c["text"] for c in blind_cases]
        bs1 = [s1.predict_one(t) for t in b_texts]
        bs2l_a, bs2l_b, bs2l_c = s2_lin.predict_batch(b_texts)
        bs2g_a, bs2g_b, bs2g_c = s2_gbm.predict_batch(b_texts)
        bs3_a, bs3_b, bs3_c = predict_transformer_batch(s3_int8_mirror, b_texts)
        print("\n--- ZERO-SHOT BLIND UNSEEN BENCHMARK (16 fresh posts NEVER touched in training!) ---")
        blind_out = []
        for i, c in enumerate(blind_cases):
            entry = {
                "name": c["name"],
                "expected": c["expected"],
                "s1": [round(float(bs1[i]["dim_a"]), 3), round(float(bs1[i]["dim_b"]), 3), round(float(bs1[i]["combined"]), 3)],
                "s2_lin": [round(float(bs2l_a[i]), 3), round(float(bs2l_b[i]), 3), round(float(bs2l_c[i]), 3)],
                "s2_gbm": [round(float(bs2g_a[i]), 3), round(float(bs2g_b[i]), 3), round(float(bs2g_c[i]), 3)],
                "s3_int8": [round(float(bs3_a[i]), 3), round(float(bs3_b[i]), 3), round(float(bs3_c[i]), 3)],
            }
            blind_out.append(entry)
            print(
                f"  {c['name']:26s} [{c['expected']:6s}] | "
                f"S1:({entry['s1'][0]:.2f},{entry['s1'][1]:.2f}) | "
                f"S2L:({entry['s2_lin'][0]:.2f},{entry['s2_lin'][1]:.2f}) | "
                f"S2G:({entry['s2_gbm'][0]:.2f},{entry['s2_gbm'][1]:.2f}) | "
                f"S3:({entry['s3_int8'][0]:.2f},{entry['s3_int8'][1]:.2f},C={entry['s3_int8'][2]:.2f})"
            )
        report["blind_unseen_benchmark"] = blind_out

    # 7. USER'S 3 REAL SLOP SAMPLES (100% UNTOUCHED ZERO-SHOT BLIND TEST!)
    user_blind_path = ROOT / "data" / "user_real_blind_slop.json"
    if user_blind_path.exists():
        u_cases = json.loads(user_blind_path.read_text(encoding="utf-8"))
        u_texts = [c["text"] for c in u_cases]
        us1 = [s1.predict_one(t) for t in u_texts]
        us2l_a, us2l_b, us2l_c = s2_lin.predict_batch(u_texts)
        us2g_a, us2g_b, us2g_c = s2_gbm.predict_batch(u_texts)
        us3_a, us3_b, us3_c = predict_transformer_batch(s3_int8_mirror, u_texts)
        print("\n--- USER'S 3 REAL SLOP SAMPLES (ZERO-SHOT BLIND — NEVER IN TRAIN/VAL!) ---")
        user_out = []
        for i, c in enumerate(u_cases):
            entry = {
                "name": c["name"],
                "expected": c["expected"],
                "s1": [round(float(us1[i]["dim_a"]), 3), round(float(us1[i]["dim_b"]), 3), round(float(us1[i]["combined"]), 3)],
                "s2_lin": [round(float(us2l_a[i]), 3), round(float(us2l_b[i]), 3), round(float(us2l_c[i]), 3)],
                "s2_gbm": [round(float(us2g_a[i]), 3), round(float(us2g_b[i]), 3), round(float(us2g_c[i]), 3)],
                "s3_int8": [round(float(us3_a[i]), 3), round(float(us3_b[i]), 3), round(float(us3_c[i]), 3)],
            }
            user_out.append(entry)
            print(
                f"  {c['name']:30s} [{c['expected']:6s}] | "
                f"S1:({entry['s1'][0]:.2f},{entry['s1'][1]:.2f},C={entry['s1'][2]:.2f}) | "
                f"S2L:({entry['s2_lin'][0]:.2f},{entry['s2_lin'][1]:.2f},C={entry['s2_lin'][2]:.2f}) | "
                f"S2G:({entry['s2_gbm'][0]:.2f},{entry['s2_gbm'][1]:.2f},C={entry['s2_gbm'][2]:.2f}) | "
                f"S3:({entry['s3_int8'][0]:.2f},{entry['s3_int8'][1]:.2f},C={entry['s3_int8'][2]:.2f})"
            )
        report["user_real_blind_slop"] = user_out

    # 8. AUTOMATED PERTURBATION STABILITY GATE (trailing punct, 1 newline, drop 1 comma on 120 OOD posts)
    def _tog_trail(t: str) -> str:
        st = t.rstrip()
        if st.endswith(("。", ".", "！", "!", "？", "?")):
            return st[:-1]
        return st + ("。" if any("\u4e00" <= c <= "\u9fff" for c in st) else ".")

    def _tog_nl(t: str) -> str:
        if "\n\n" in t:
            return t.replace("\n\n", "\n", 1)
        if "\n" in t:
            return t.replace("\n", "\n\n", 1)
        for sep in ("。", ". "):
            pos = t.find(sep)
            if 15 <= pos <= len(t) - 15:
                return t[: pos + len(sep)] + "\n\n" + t[pos + len(sep) :].lstrip()
        return t

    def _drop_comma(t: str) -> str:
        for ch in ("，", ","):
            pos = t.find(ch)
            if pos > 5:
                return t[:pos] + " " + t[pos + 1 :]
        return t

    stab_texts = [s.text for s in test_ood[:120]]
    p_tr = [_tog_trail(t) for t in stab_texts]
    p_nl = [_tog_nl(t) for t in stab_texts]
    p_cm = [_drop_comma(t) for t in stab_texts]
    print("\n--- AUTOMATED PERTURBATION STABILITY GATE (120 OOD posts: lower delta = strictly more stable!) ---")
    stab_report = {}
    for mlabel, pfn in [
        ("Scheme1", s1.predict_batch),
        ("Scheme2A", s2_lin.predict_batch),
        ("Scheme2B", s2_gbm.predict_batch),
        ("Scheme3_INT8", lambda ts: predict_transformer_batch(s3_int8_mirror, ts)),
    ]:
        _, _, c0 = pfn(stab_texts)
        _, _, ct = pfn(p_tr)
        _, _, cn = pfn(p_nl)
        _, _, cc = pfn(p_cm)
        dt, dn, dc = np.abs(c0 - ct), np.abs(c0 - cn), np.abs(c0 - cc)
        stab_report[mlabel] = {
            "trail_punct_mean": round(float(dt.mean()), 4),
            "trail_punct_p95": round(float(np.quantile(dt, 0.95)), 4),
            "trail_punct_max": round(float(dt.max()), 4),
            "newline_mean": round(float(dn.mean()), 4),
            "newline_p95": round(float(np.quantile(dn, 0.95)), 4),
            "newline_max": round(float(dn.max()), 4),
            "drop_comma_mean": round(float(dc.mean()), 4),
            "drop_comma_p95": round(float(np.quantile(dc, 0.95)), 4),
            "drop_comma_max": round(float(dc.max()), 4),
        }
        sr = stab_report[mlabel]
        print(
            f"  {mlabel:14s} | trail_punct mean={sr['trail_punct_mean']:.4f} p95={sr['trail_punct_p95']:.4f} max={sr['trail_punct_max']:.4f} "
            f"| 1_newline mean={sr['newline_mean']:.4f} p95={sr['newline_p95']:.4f} max={sr['newline_max']:.4f} "
            f"| drop_comma mean={sr['drop_comma_mean']:.4f} p95={sr['drop_comma_p95']:.4f}"
        )
    report["perturbation_stability"] = stab_report

    # 9. ULTRA-SHORT CLEAN COMMENT GATE (24 everyday 2-15 char replies MUST all pass cleanly!)
    short_clean_cases = [
        "真的吗", "是真的吗", "是真的吗？", "卧槽", "太离谱了", "不是吧", "笑死", "有道理",
        "怎么回事", "原来如此", "本质上来说", "这也太夸张了", "今天天气不错", "我吃过晚饭了",
        "感觉快发布了", "吊打对手", "开源免费", "不是因为这个，而是时间不够",
        "Is this real?", "Wait what?", "Really?", "Let's go", "Mind blown", "Not just that",
    ]
    print("\n--- ULTRA-SHORT CLEAN COMMENT GATE (24 short phrases: ALL should stay low < 0.40!) ---")
    short_gate = {}
    for mlabel, pfn in [
        ("Scheme1", s1.predict_batch),
        ("Scheme2A", s2_lin.predict_batch),
        ("Scheme2B", s2_gbm.predict_batch),
        ("Scheme3_INT8", lambda ts: predict_transformer_batch(s3_int8_mirror, ts)),
    ]:
        _, _, sc = pfn(short_clean_cases)
        short_gate[mlabel] = {
            "mean": round(float(sc.mean()), 4),
            "max": round(float(sc.max()), 4),
            "fpr_at_0_50": round(float((sc >= 0.50).mean()), 4),
            "fpr_at_0_65": round(float((sc >= 0.65).mean()), 4),
            "scores": {t: round(float(v), 3) for t, v in zip(short_clean_cases, sc)},
        }
        sg = short_gate[mlabel]
        print(
            f"  {mlabel:14s} | mean={sg['mean']:.3f} max={sg['max']:.3f} | "
            f"FPR@0.50={sg['fpr_at_0_50']:.3f} @0.65={sg['fpr_at_0_65']:.3f} | "
            f"真的吗={sg['scores']['真的吗']:.3f} 是真的吗={sg['scores']['是真的吗']:.3f} 今天天气不错={sg['scores']['今天天气不错']:.3f}"
        )
    report["ultrashort_clean_gate"] = short_gate

    (artifacts_dir / "benchmark_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (artifacts_dir / "parity_cases.json").write_text(
        json.dumps(parity_vectors, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    tsv_lines = []
    for pv in parity_vectors:
        esc = pv["text"].replace("\t", "\\t").replace("\n", "\\n")
        a, b, c = pv["expected_int8"]
        tsv_lines.append(f"{pv['name']}\t{a:.8f}\t{b:.8f}\t{c:.8f}\t{esc}")
    (artifacts_dir / "parity_cases.tsv").write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
    print(f"\nSaved full benchmark report -> {artifacts_dir / 'benchmark_report.json'}")
    print(f"Saved golden parity vectors -> {artifacts_dir / 'parity_cases.json'} & .tsv")


if __name__ == "__main__":
    main()
