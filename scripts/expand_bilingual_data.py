#!/usr/bin/env python3
"""Step 1: Generate diverse bilingual & parallel ZH<->EN social posts for Train-only expansion.

- Reads OpenAI-compatible credentials ONLY via `load_llm_config()` (never reads DEEPSEEK_API_KEY,
  never prints BASE_URL or MODEL_API_KEY).
- Strictly blocks ANY >= 12-char normalized substring overlap with `benchmarks/*.json` and ANY
  exact/prefix80/mid50 overlap with `work/annotated.jsonl` val/ood splits.
- Fully resumable: appends accepted records to `--output` (default `work/expanded_raw.jsonl`).
- After generation, run `scripts/annotate.py --input work/expanded_raw.jsonl --consensus-models 0,2`
  to obtain cross-family consensus labels before merging strictly into `train`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slop_filter.annotate import UsageTracker, _extract_json_object
from slop_filter.config import ConfigError, LLMConfig, load_llm_config
from slop_filter.corpus import _dedup_keys
from slop_filter.preprocess import normalize_text
from slop_filter.taxonomy import DIM_NAMES

GEN_SYSTEM_PROMPT = (
    "You are a synthetic corpus generator creating realistic, varied, natural-sounding "
    "social-media posts, forum notes, short reviews, news briefs, and technical updates in "
    "English and Chinese. Every item must feel written by a different real person or account: "
    "vary length (from 1 short sentence to 3 short paragraphs), tone, formatting (plain text, "
    "occasional line breaks, realistic punctuation), and domain topics. Never repeat openings, "
    "never include meta-commentary, never use placeholder brackets like [Brand], and never "
    "refer to annotation rubrics or categories. Output strictly valid JSON only."
)

# Sub-topic seeds to prevent mode collapse across batches
TOPICS_EN = (
    "web hosting & DNS", "mobile apps & iOS/Android", "AI coding tools", "browser extensions",
    "cloud storage & backups", "indie SaaS", "mechanical keyboards", "home coffee & espresso",
    "headphones & audio gear", "travel & flights", "remote work & careers", "personal finance",
    "fitness & running", "language learning", "databases & Postgres", "Linux & dotfiles",
    "photography & cameras", "gaming & Steam", "smart home & IoT", "newsletters & reading",
    "design systems & CSS", "data science & Python", "online courses", "domain names & blogs",
    "crypto wallets & security", "productivity & notes", "cybersecurity & VPNs", "open-source tools",
    "electric bikes & EVs", "cooking & meal prep", "books & essays", "freelancing & consulting",
)

TOPICS_ZH = (
    "云服务与域名", "iOS/安卓效率应用", "AI 编程助手", "浏览器插件", "网盘与备份",
    "独立开发与 SaaS", "机械键盘与外设", "手冲咖啡与餐饮", "耳机与数码评测", "机票酒店出行",
    "远程办公与求职", "记账与个人理财", "跑步与健身", "英语学习与读书", "数据库与后端排错",
    "Linux 与命令行", "摄影与修图", "Steam 游戏", "智能家居", "知识付费与训练营",
    "前端与 CSS 布局", "Python 与数据分析", "副业与私域", "个人博客与建站", "密码安全与隐私",
    "笔记软件与知识管理", "网络安全与代理", "开源项目观察", "电车与通勤", "做饭与家居好物",
)

LENGTH_HINTS = (
    "mostly 1-2 short punchy sentences (15-40 words / 25-70 chars)",
    "mixed short and medium posts (2-5 sentences, 35-100 words / 60-180 chars)",
    "casual medium posts with occasional line breaks (40-130 words / 70-220 chars)",
    "realistic varied lengths including a few concise single-liners and a few 2-paragraph notes",
)

BUCKET_SPECS: List[Dict[str, Any]] = [
    {
        "name": "en_subtle_promo",
        "lang": "en",
        "count": 550,
        "batch": 10,
        "kind": "single",
        "instruction": (
            "Write realistic ENGLISH subtle promotional / soft-ad / phishing-adjacent posts disguised "
            "as casual user tips, discoveries, or helpful notes. Examples of angles (invent completely "
            "fresh brand/domain names, NEVER reuse examples): lookalike or suspiciously cheap domain "
            "registrations offering major paid AI/cloud plans for pennies; 'anyone else notice X is "
            "practically handing out free pro seats'; subtle referral-link/invite-code plugs tucked at "
            "the end of a neutral-sounding paragraph; fake 'unbiased' comparisons quietly funneling to "
            "one sketchy perk/coupon/giveaway URL; limited-seat beta access or discount drops written "
            "WITHOUT loud spam keywords (avoid 'BUY NOW', 'DM ME', 'CLICK HERE', 'ALL CAPS', excessive "
            "emojis or exclamation marks — keep it deadpan, understated, and conversational!)."
        ),
    },
    {
        "name": "en_soft_sell",
        "lang": "en",
        "count": 450,
        "batch": 10,
        "kind": "single",
        "instruction": (
            "Write realistic ENGLISH course, cohort, newsletter, indie SaaS, template-pack, or affiliate "
            "soft-sell posts. Use realistic founder/creator marketing tones: 'I spent 3 months building...', "
            "'after switching my whole stack to...', 'my newsletter broke down the 5 mistakes...', "
            "'grab the starter kit in my bio', subtle sponsor reads inside a thread, product launch "
            "announcements pitching paid tiers, paid community invites. Mix deadpan professional tone "
            "and casual creator tone; avoid repeating the same opening phrase."
        ),
    },
    {
        "name": "en_ai_slop",
        "lang": "en",
        "count": 450,
        "batch": 10,
        "kind": "single",
        "instruction": (
            "Write realistic ENGLISH hollow, trope-heavy, inflated AI-slop posts: grandiose metaphors, "
            "'it's not about X, it's about Y' contrasts, fake profundity, overly polished rhythmic "
            "platitudes, generic wrap-ups ('in the end, the real unlock is...', 'quiet mastery begins "
            "when...'), bloated reflective paragraphs saying very little concrete information. Vary topics "
            "across work, creativity, tech, habits, relationships, and leadership."
        ),
    },
    {
        "name": "en_clickbait_hype",
        "lang": "en",
        "count": 400,
        "batch": 10,
        "kind": "single",
        "instruction": (
            "Write realistic ENGLISH clickbait, hype, outrage-bait, fearmongering, or unverified-rumor "
            "posts. Include subtle hype (without needing ALL CAPS), anxiety hooks ('teams still doing X "
            "manually are going to be irrelevant'), dramatic teasers, sensationalized takes, engagement "
            "bait ('nobody is ready for this shift', 'hot take that will get me blocked'), and breathless "
            "exaggerations about mundane updates."
        ),
    },
    {
        "name": "en_skit_digest",
        "lang": "en",
        "count": 350,
        "batch": 10,
        "kind": "single",
        "instruction": (
            "Write realistic ENGLISH LinkedIn-style bro-etry (one short sentence per line/paragraph), "
            "fictionalized dialogue skits (boss/interviewer/junior dev twists), and breathless reposted "
            "tool/changelog roundup digests listing features or updates with shallow commentary and no "
            "first-hand testing or engineering depth."
        ),
    },
    {
        "name": "zh_subtle_promo",
        "lang": "zh",
        "count": 350,
        "batch": 10,
        "kind": "single",
        "instruction": (
            "撰写自然真实的中文「隐蔽软广 / 钓鱼优惠 / 福利引流 / 暗广种草」帖文。"
            "重点模拟没有明显违禁词、没有感叹号轰炸、语气看似平淡热心的软推广："
            "例如假装偶遇的低价会员/教育邮箱/海外域名薅羊毛入口、看似客观对比实则暗推某冷门平台、"
            "借分享配置或避坑为名把读者导向个人简介/主页链接/神秘渠道、克制的返佣推荐、小众付费社群/课程软植入。"
            "杜绝千篇一律的模板词（不要每条都写“宝子”“姐妹”“冲”“闭眼入”），请用普通网民/科技博主的平实口吻。"
        ),
    },
    {
        "name": "zh_noise_mixed",
        "lang": "zh",
        "count": 350,
        "batch": 10,
        "kind": "single",
        "instruction": (
            "撰写自然真实的中文低信号噪点混合帖文（均衡涵盖以下 4 类）："
            "1) 空洞抒情/强行拔高的 AI 注水腔；"
            "2) 克制但贩卖焦虑或夸张带节奏的标题党/未证实小道消息；"
            "3) 一句一段的职场/面试反转段子剧场；"
            "4) 拼盘搬运式的新功能/开源项目速报摘要（缺乏一手实测）。"
            "注意变换句式与长度，避免重复开头。"
        ),
    },
    {
        "name": "en_clean_hard_neg",
        "lang": "en",
        "count": 400,
        "batch": 10,
        "kind": "single",
        "instruction": (
            "Write realistic ENGLISH CLEAN, legitimate, high-signal OR ordinary human posts that serve "
            "as HARD NEGATIVES against false positives. Include: candid critical product/software reviews "
            "naming real brands and exact prices with concrete pros/cons and NO affiliate/promo intent; "
            "terse factual release notes and changelog bullets; academic/paper summary titles; concrete "
            "debugging notes with error codes/commands/configs; casual everyday human posts that happen "
            "to use a couple emojis or a numbered list; honest recommendations saying 'I tried X and Y, "
            "here is what broke for me'; neutral mentions of 'free tier', 'discount', or 'AI' in purely "
            "informational or critical contexts (e.g., warning people about scams!)."
        ),
    },
    {
        "name": "zh_clean_hard_neg",
        "lang": "zh",
        "count": 300,
        "batch": 10,
        "kind": "single",
        "instruction": (
            "撰写自然真实的中文「干净硬负样本」帖文（防止误杀正常内容）："
            "涵盖带具体优缺点和价格、但毫无导流推广意图的真实消费吐槽/客观评测；"
            "官方克制的版本更新日志或故障复盘；带有命令行/配置项/报错信息的工程排错笔记；"
            "条理清晰但信息扎实、不空洞不升华的技术科普（哪怕文笔工整）；"
            "带有少量 emoji 或数字列表的普通日常分享；"
            "以及理性提醒他人避雷低价钓鱼链接/薅羊毛骗局的科普帖。"
        ),
    },
]

# 600 parallel ZH<->EN pairs = 1,200 posts (75 pairs per dimension)
PARALLEL_DIM_INSTRUCTIONS: Dict[str, str] = {
    "ai_slop": (
        "hollow, inflated, trope-heavy AI-slop style (grandiose metaphors, 'not X but Y' reframes, "
        "fake profundity, empty wrap-ups with almost zero concrete facts)"
    ),
    "promo_ad": (
        "promotional soft ads, affiliate/referral plugs, subtle discount/free-tier/domain-offer bait, "
        "course/newsletter/SaaS pitches, or private-group lead-gen (mix understated deadpan ads and overt pitches)"
    ),
    "clickbait_hype": (
        "clickbait, exaggerated hype, anxiety-inducing warnings, engagement bait, or breathless "
        "unverified rumors about tech, work, finance, or everyday topics"
    ),
    "skit_digest": (
        "one-sentence-per-line bro-etry stories, fictionalized workplace/interview dialogue skits, "
        "or shallow reposted feature/tool roundup digests without original testing"
    ),
    "tech_dev": (
        "concrete software engineering, debugging logs, config tuning, benchmarks, SQL/Rust/Python/JS "
        "notes, or incident postmortems (clear, grounded, factual)"
    ),
    "knowledge_qa": (
        "rigorous conceptual explanations, science/economics/systems Q&A, concise tutorials, "
        "or methodology breakdowns with genuine information density"
    ),
    "factual_news": (
        "restrained, matter-of-fact news briefs, official announcements, transit/policy updates, "
        "or neutral release summaries with zero hype"
    ),
    "human_social": (
        "ordinary everyday observations, mild complaints, candid non-sponsored consumer reviews "
        "(pros & cons with prices), hobbies, food, commuting, or casual opinions"
    ),
}


def _compact_norm(s: str) -> str:
    s = normalize_text(s).lower()
    return re.sub(r"[\s\W_]+", "", s, flags=re.UNICODE)


def _load_benchmark_ngrams(ngram_len: int = 12) -> Set[str]:
    """Collect all normalized >=12-char n-grams across benchmarks to prevent ANY leakage."""
    grams: Set[str] = set()
    bench_dir = ROOT / "benchmarks"
    text_keys = {"text", "text_a", "text_b", "a", "b", "clean", "noisy", "post", "content", "input"}

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in text_keys and isinstance(v, str):
                    cn = _compact_norm(v)
                    if len(cn) >= ngram_len:
                        for i in range(len(cn) - ngram_len + 1):
                            grams.add(cn[i : i + ngram_len])
                else:
                    walk(v)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    for p in sorted(bench_dir.glob("*.json")):
        if p.is_file():
            walk(json.loads(p.read_text(encoding="utf-8")))
    return grams


def _has_benchmark_overlap(text: str, bench_grams: Set[str], ngram_len: int = 12) -> bool:
    cn = _compact_norm(text)
    if len(cn) < ngram_len:
        return False
    for i in range(len(cn) - ngram_len + 1):
        if cn[i : i + ngram_len] in bench_grams:
            return True
    return False


def _load_existing_dedup_sets(annotated_path: Path) -> Tuple[Set[str], Set[str], Set[str]]:
    """Return `(eval_exact_prefix_mid, train_exact, train_mid)` from existing annotated.jsonl."""
    eval_keys: Set[str] = set()
    train_exact: Set[str] = set()
    train_mid: Set[str] = set()
    if not annotated_path.is_file():
        return eval_keys, train_exact, train_mid
    with annotated_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ex, pf, mid = _dedup_keys(str(obj.get("text", "")))
            if obj.get("split") in ("val", "ood"):
                eval_keys.add(ex)
                eval_keys.add(pf)
                eval_keys.add(mid)
            else:
                train_exact.add(ex)
                train_mid.add(mid)
    return eval_keys, train_exact, train_mid


class GenClient:
    """Minimal OpenAI-compatible JSON generator with safe logging & token tracking."""

    def __init__(self, cfg: LLMConfig, temperature: float = 0.85, max_tokens: int = 3072) -> None:
        self.cfg = cfg
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._rf_disabled: Set[str] = set()
        self._lock = threading.Lock()
        self.usage = UsageTracker()

    def _post(self, body: Dict[str, Any]) -> Dict[str, Any]:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.cfg.chat_completions_url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.cfg.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=max(self.cfg.timeout, 120.0)) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat_json(self, user_prompt: str, model: str) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": GEN_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        with self._lock:
            use_rf = model not in self._rf_disabled
        if use_rf:
            body["response_format"] = {"type": "json_object"}

        try:
            resp = self._post(body)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
            if use_rf and exc.code in (400, 404, 422) and "response_format" in err_body.lower():
                with self._lock:
                    self._rf_disabled.add(model)
                body.pop("response_format", None)
                resp = self._post(body)
            else:
                raise RuntimeError(f"HTTP {exc.code}: {err_body}") from exc

        self.usage.add(resp.get("usage"))
        choices = resp.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("Empty choices in response")
        content = choices[0].get("message", {}).get("content", "")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Empty assistant message content")
        return _extract_json_object(content)


def _clean_generated_text(text: str) -> str:
    s = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s


def _make_id(bucket: str, lang: str, text: str) -> str:
    h = hashlib.sha1(f"{bucket}|{lang}|{text}".encode("utf-8")).hexdigest()[:16]
    return f"exp_{bucket}_{h}"


def _build_single_prompt(spec: Dict[str, Any], n: int, rng: random.Random) -> str:
    topics_pool = TOPICS_ZH if spec["lang"] == "zh" else TOPICS_EN
    chosen_topics = rng.sample(topics_pool, k=min(5, len(topics_pool)))
    length_hint = rng.choice(LENGTH_HINTS)
    return (
        f"Generate EXACTLY {n} distinct, realistic posts.\n"
        f"Task: {spec['instruction']}\n"
        f"Spread topics across: {', '.join(chosen_topics)} (or similar everyday domains).\n"
        f"Length mix: {length_hint}.\n"
        f"Return strictly a JSON object: "
        f'{{"items":[{{"text":"..."}}, ...]}} with {n} items. No markdown fences or commentary.'
    )


def _build_pair_prompt(dim_name: str, n_pairs: int, rng: random.Random) -> str:
    chosen_topics = rng.sample(TOPICS_EN, k=min(5, len(TOPICS_EN)))
    length_hint = rng.choice(LENGTH_HINTS)
    desc = PARALLEL_DIM_INSTRUCTIONS[dim_name]
    return (
        f"Generate EXACTLY {n_pairs} distinct parallel bilingual (Chinese <-> English) post pairs.\n"
        f"Target style/content for BOTH sides of each pair: {desc}.\n"
        f"Each pair must express the SAME meaning, intent, tone, and approximate intensity naturally "
        f"in idiomatic English (`en`) AND idiomatic Simplified Chinese (`zh`) — NOT stiff word-for-word "
        f"translationese, and make each of the {n_pairs} pairs cover a different scenario.\n"
        f"Suggested domains: {', '.join(chosen_topics)}.\n"
        f"Length mix: {length_hint}.\n"
        f'Return strictly JSON: {{"pairs":[{{"en":"...","zh":"..."}}, ...]}} with {n_pairs} pairs. '
        f"No markdown fences or commentary."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate bilingual & parallel expansion pool.")
    parser.add_argument("--output", type=Path, default=ROOT / "work" / "expanded_raw.jsonl")
    parser.add_argument("--annotated", type=Path, default=ROOT / "work" / "annotated.jsonl")
    parser.add_argument("--gen-models", type=str, default="0,2", help="Comma-separated healthy model selectors.")
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--pairs-per-dim", type=int, default=75, help="Parallel ZH<->EN pairs per dimension (default 75 -> 600 pairs = 1200 posts).")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale factor for bucket sizes (e.g. 0.02 for quick test).")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    try:
        cfg = load_llm_config()
    except ConfigError as exc:
        print(f"Configuration error:\n{exc}", file=sys.stderr)
        sys.exit(2)

    models = [cfg.resolve_model(s.strip()) for s in args.gen_models.split(",") if s.strip()]
    if not models:
        print("Error: --gen-models must specify at least 1 model.", file=sys.stderr)
        sys.exit(2)

    rng = random.Random(args.seed)
    bench_grams = _load_benchmark_ngrams(12)
    eval_keys, train_exact, train_mid = _load_existing_dedup_sets(args.annotated)
    print(
        f"Anti-leakage loaded: benchmark_12grams={len(bench_grams)} "
        f"eval_keys={len(eval_keys)} train_exact={len(train_exact)} "
        f"models={len(models)} config={cfg.safe_summary()}",
        flush=True,
    )

    # Load existing output for resumability
    seen_exact: Set[str] = set(train_exact)
    seen_mid: Set[str] = set(train_mid)
    existing_counts: Dict[str, int] = {}
    if args.output.is_file():
        with args.output.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                src = str(obj.get("bucket", obj.get("source", "")))
                existing_counts[src] = existing_counts.get(src, 0) + 1
                ex, _pf, mid = _dedup_keys(str(obj.get("text", "")))
                seen_exact.add(ex)
                seen_mid.add(mid)
    print(f"Existing generated rows: {sum(existing_counts.values())} across {len(existing_counts)} buckets", flush=True)

    # Build jobs
    jobs: List[Dict[str, Any]] = []
    target_total = 0
    for spec in BUCKET_SPECS:
        target = max(1, int(round(spec["count"] * args.scale)))
        target_total += target
        done = existing_counts.get(spec["name"], 0)
        rem = max(0, target - done)
        bs = int(spec["batch"])
        # Slight oversample (+1 batch when rem >= bs) to cover dedup/leak rejections? Better exact batches; rerun fills if short.
        n_batches = (rem + bs - 1) // bs if rem > 0 else 0
        for b in range(n_batches):
            cur_n = min(bs, rem - b * bs)
            if cur_n <= 0:
                break
            jobs.append(
                {
                    "kind": "single",
                    "bucket": spec["name"],
                    "lang": spec["lang"],
                    "n": cur_n,
                    "prompt": _build_single_prompt(spec, cur_n, random.Random(rng.randint(0, 1 << 30))),
                }
            )

    pairs_per_dim = max(1, int(round(args.pairs_per_dim * args.scale)))
    pair_batch = 5
    for dim_name in DIM_NAMES:
        bucket = f"pair_{dim_name}"
        target_posts = pairs_per_dim * 2
        target_total += target_posts
        done_posts = existing_counts.get(bucket, 0)
        rem_pairs = max(0, (target_posts - done_posts + 1) // 2)
        n_batches = (rem_pairs + pair_batch - 1) // pair_batch if rem_pairs > 0 else 0
        for b in range(n_batches):
            cur_np = min(pair_batch, rem_pairs - b * pair_batch)
            if cur_np <= 0:
                break
            jobs.append(
                {
                    "kind": "pair",
                    "bucket": bucket,
                    "dim": dim_name,
                    "n": cur_np,
                    "prompt": _build_pair_prompt(dim_name, cur_np, random.Random(rng.randint(0, 1 << 30))),
                }
            )

    print(f"Plan: target_total={target_total} pending_jobs={len(jobs)}", flush=True)
    if args.dry_run or not jobs:
        return

    rng.shuffle(jobs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    client = GenClient(cfg, temperature=0.85, max_tokens=3072)
    lock = threading.Lock()
    stats = {"accepted": 0, "rej_short": 0, "rej_bench": 0, "rej_eval": 0, "rej_dup": 0, "job_fail": 0}
    t0 = time.monotonic()

    def try_accept(text_raw: str, bucket: str, lang: str, extra: Dict[str, Any], out_f) -> bool:
        text = _clean_generated_text(text_raw)
        if len(text) < 18 or len(text) > 2000:
            with lock:
                stats["rej_short"] += 1
            return False
        if _has_benchmark_overlap(text, bench_grams, 12):
            with lock:
                stats["rej_bench"] += 1
            return False
        ex, pf, mid = _dedup_keys(text)
        with lock:
            if ex in eval_keys or pf in eval_keys or mid in eval_keys:
                stats["rej_eval"] += 1
                return False
            if ex in seen_exact or mid in seen_mid:
                stats["rej_dup"] += 1
                return False
            seen_exact.add(ex)
            seen_mid.add(mid)
            rec = {
                "id": _make_id(bucket, lang, text),
                "text": text,
                "lang": lang,
                "source": f"exp_{bucket}",
                "bucket": bucket,
                "split": "train",
                **extra,
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            stats["accepted"] += 1
            return True

    def run_job(j_idx: int, job: Dict[str, Any], out_f) -> int:
        order = [models[(j_idx + k) % len(models)] for k in range(len(models))]
        last_err = ""
        obj: Optional[Dict[str, Any]] = None
        for attempt in range(3):
            model = order[attempt % len(order)]
            try:
                obj = client.chat_json(job["prompt"], model=model)
                break
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                time.sleep(min(2.0 ** attempt, 6.0))
        if obj is None:
            with lock:
                stats["job_fail"] += 1
            print(f"  [warn] job {j_idx} ({job['bucket']}) failed: {last_err}", flush=True)
            return 0

        acc = 0
        if job["kind"] == "single":
            raw_items = obj.get("items")
            if isinstance(raw_items, list):
                for it in raw_items:
                    txt = it.get("text") if isinstance(it, dict) else (it if isinstance(it, str) else "")
                    if isinstance(txt, str) and txt.strip():
                        if try_accept(txt, job["bucket"], job["lang"], {}, out_f):
                            acc += 1
        else:
            raw_pairs = obj.get("pairs")
            if isinstance(raw_pairs, list):
                for p_i, p in enumerate(raw_pairs):
                    if not isinstance(p, dict):
                        continue
                    en = str(p.get("en") or "").strip()
                    zh = str(p.get("zh") or "").strip()
                    if not en or not zh:
                        continue
                    pair_id = hashlib.sha1(f"{job['bucket']}|{en[:60]}|{zh[:40]}".encode("utf-8")).hexdigest()[:12]
                    if _has_benchmark_overlap(en, bench_grams, 12) or _has_benchmark_overlap(zh, bench_grams, 12):
                        with lock:
                            stats["rej_bench"] += 2
                        continue
                    ex_e, pf_e, mid_e = _dedup_keys(en)
                    ex_z, pf_z, mid_z = _dedup_keys(zh)
                    if (
                        ex_e in eval_keys or pf_e in eval_keys or mid_e in eval_keys
                        or ex_z in eval_keys or pf_z in eval_keys or mid_z in eval_keys
                    ):
                        with lock:
                            stats["rej_eval"] += 2
                        continue
                    extra = {"pair_id": f"{job['bucket']}_{pair_id}", "pair_dim": job["dim"]}
                    if try_accept(en, job["bucket"], "en", extra, out_f):
                        acc += 1
                    if try_accept(zh, job["bucket"], "zh", extra, out_f):
                        acc += 1
        return acc

    with (
        args.output.open("a", encoding="utf-8") as out_f,
        ThreadPoolExecutor(max_workers=args.concurrency) as pool,
    ):
        futures = [pool.submit(run_job, idx, job, out_f) for idx, job in enumerate(jobs)]
        for done_n, fut in enumerate(as_completed(futures), 1):
            fut.result()
            if done_n % max(1, len(jobs) // 20) == 0 or done_n == len(jobs):
                us = client.usage.snapshot()
                dt = max(time.monotonic() - t0, 1e-3)
                print(
                    f"  [{done_n}/{len(jobs)}] acc={stats['accepted']} "
                    f"rej(short={stats['rej_short']},bench={stats['rej_bench']},eval={stats['rej_eval']},dup={stats['rej_dup']}) "
                    f"fail={stats['job_fail']} rate={stats['accepted']/dt:.1f}/s "
                    f"tok={us['total_tokens']} cache={float(us['cache_hit_rate'])*100:.1f}%",
                    flush=True,
                )

    final_usage = client.usage.snapshot()
    summary = {
        "output": str(args.output),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "stats": stats,
        "usage": final_usage,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
