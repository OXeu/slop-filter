"""Generate diverse, non-template ZH & EN AI-slop and X-clickbait posts using REAL LLMs on `dev63`:
- Moonshot Kimi 3.2 Flash (`kimi -m kimi-code/k3.2-flash`)
- DeepSeek Flash (`kimi -m xeu/deepseek-flash`)
- OpenAI Codex (`codex exec -c model_reasoning_effort="low"`)

All prompts are seeded with real diverse topics extracted from cached Zhihu/HC3/social topics
(strictly split into ID vs OOD topic pools and NEVER containing any blind benchmark text).
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "raw_cache"


ID_SEEDS_ZH = [
    "国产大模型的价格战", "AI 编程助手替代初级程序员", "买机械键盘的执念", "远程办公和坐班的利弊",
    "每天喝两杯美式咖啡", "大模型推理速度优化", "开源软件怎么商业化", "独立开发者出海做 SaaS",
    "中年程序员转型架构师", "双屏还是带鱼屏写代码", "手机拍照算法味太重", "记笔记工具越换越复杂",
    "周末去郊区露营", "新能源汽车智驾体验", "买降噪耳机通勤", "健身房办卡后坚持不下去",
    "读完一本晦涩的经典名著", "深夜加班后吃一碗面", "在二手市场淘老相机", "把家里路由器换成软路由",
    "极简主义断舍离生活", "看一部慢节奏的文艺老电影", "学一门新编程语言 Rust", "职场开会效率低下",
    "短视频刷太多注意力下降", "定投指数基金的心态", "养猫带来的情绪变化", "一个人去陌生城市出差",
    "早睡早起调整生物钟", "换了人体工学椅后的感受", "用本地知识库整理资料", "给开源项目提 PR 被拒绝",
    "装修房子踩过的坑", "手冲咖啡控制水温", "租房还是买房的选择", "和朋友合伙创业的分歧",
    "电子书阅读器和纸质书", "在小红书或 X 上做个人 IP", "大厂裁员后的心态调整", "用终端工具替代图形界面",
    "自制自动化工作流脚本", "听播客代替刷短视频", "游戏买了一堆却没时间玩", "AI 生成图片和插画师",
    "云原生微服务过度设计", "在咖啡馆里敲代码", "每年写年终总结的意义", "学会拒绝不合理的需求",
    "重新捡起画画或乐器", "智能手表监测睡眠焦虑", "买旗舰手机还是中端机", "信息过载时代怎么筛选信息",
    "团队推行敏捷开发变味", "写技术博客坚持三年", "把旧笔记本装上 Linux 复活", "AI 语音助手的发展",
    "参加线下技术大会的收获", "做播客或视频号冷启动", "在县城生活和在一线城市", "外卖越来越贵开始自己做饭",
    "给孩子选兴趣班的焦虑", "跑步跑完第一个半马", "看球赛熬夜的快乐", "在地铁上看书的习惯",
    "买机械表还是智能表", "极客折腾 NAS 家庭服务器", "开源硬件和机器人控制", "大模型上下文越来越长",
    "用 AI 辅助学英语口语", "程序员护眼和颈椎保养", "消费降级后的真实感受", "在论坛里和网友争论",
    "选择小众独立游戏", "胶片摄影冲扫成本上涨", "数字游民去清迈或大理", "公司强制推行 AI 工具",
    "数据库从 MySQL 迁到 Postgres", "买书如山倒读书如抽丝", "时间管理软件反客为主", "从零开始学剪辑视频",
]

OOD_SEEDS_ZH = [
    "在家烤酸种欧包的发酵", "坐绿皮慢车穿越西南山区", "室内攀岩抱石的发力技巧", "读地方志里的明清物价",
    "铸铁锅炖牛腩的火候", "淡季去海边小城散步", "业余打网球练正手动作", "参观冷门省级博物馆",
    "挑选一把好用的厨师刀", "雨天逛老城区菜市场", "公路车爬坡控制踏频", "整理家族老照片的感受",
    "用砂锅煮一锅潮汕砂锅粥", "规划一条不打卡的徒步路线", "羽毛球双打配合默契", "重读古代游记里的地理描写",
    "阳台种番茄和薄荷", "一个人去听小型爵士现场", "冬天洗热水澡后的松弛", "学做传统发酵泡菜",
]

ID_SEEDS_EN = [
    "local AI coding agents vs cloud IDEs", "switching from microservices to a monolith", "bootstrapping a solo micro-SaaS",
    "burnout in senior software engineering", "choosing mechanical keyboards", "working remotely across timezones",
    "minimalist note-taking with Markdown", "buying noise-canceling headphones for commutes", "escaping endless Slack meetings",
    "learning Rust after ten years of Python", "doomscrolling short-form video feeds", "open-source maintainer burnout",
    "migrating databases to SQLite WAL", "AI benchmarks vs real-world usability", "rebuilding focus in an age of notifications",
    "side projects that never ship", "leaving Big Tech for an early startup", "subscription fatigue across SaaS apps",
    "building personal home servers and NAS", "standing desks and ergonomic setups", "reading paper books vs e-readers",
    "investing in boring index funds", "writing technical documentation nobody reads", "hiring engineers using take-home tests",
    "AI generated design vs human taste", "sleep tracking obsession with wearables", "moving from a big city to a quiet town",
    "starting a weekly newsletter from zero", "retro gaming on handheld emulators", "fixing legacy codebases without tests",
    "learning to say no at work", "building tiny WebAssembly tools", "podcasts replacing cable news",
    "self-hosting email and personal cloud", "coffee shop deep-work rituals", "shipping ugly MVPs quickly",
    "debugging flaky CI pipelines", "analog film photography revival", "minimalist phone setups", "pricing developer tools",
    "robotics sim-to-real breakthroughs", "long-context LLM pricing shifts", "career growth on the IC track",
    "cooking at home instead of food delivery", "gym consistency after age thirty", "taking a two-week digital detox",
    "Linux desktop daily driving", "why meetings destroy maker schedules", "handling negative feedback online",
    "curating RSS feeds instead of algorithms", "the joy of deleting dead code", "solo founder mental health",
    "hardware teardowns and repairability", "quiet quitting vs passionate building", "choosing boring reliable tech",
]

OOD_SEEDS_EN = [
    "dialing in light-roast Ethiopian espresso", "slow overnight trains across Europe", "indoor bouldering footwork drills",
    "reading medieval merchant ledgers", "seasoning a cast-iron skillet properly", "traveling one-bag under 7kg",
    "marathon negative-split pacing", "visiting quiet regional history museums", "fermenting homemade sourdough starters",
    "walking historic backstreets on rainy mornings", "road cycling cadence on steep climbs", "annotated translations of classic literature",
    "sharpening Japanese kitchen knives on whetstones", "off-season coastal towns in winter", "tennis serve consistency",
    "growing herbs on a tiny apartment balcony", "listening to vinyl jazz records late at night", "baking rustic rye bread",
]

STYLE_BRIEFS: Dict[str, Dict[str, object]] = {
    "ai_metaphor_zh": {
        "lang": "zh",
        "dim_a": (0.88, 0.98),
        "dim_b": (0.0, 0.12),
        "prompt_header": (
            "请你扮演当下中文互联网上典型的『重度 AI 味 / 抒情抽象比喻 / 伪深度反思』内容账号。"
            "针对下面给出的每个话题，各写 1 篇 80~260 字的中文短帖或随笔。"
            "自然体现出令人感到明显 AI 行为的特征（例如：过于工整的对比与转折、人类平时很少想到的抽象/诗意比喻、"
            "喜欢把小事拔高到时代/人生/秩序/心智高度、圆滑工整的升华收尾等）。"
            "【极其重要】每篇的开头、句式、长度、段落结构（有的不分段，有的分2~3段）必须完全不同，严禁套用同一套模板或高频重复同一个固定词！"
            "只输出一个合法的 JSON 字符串数组，长度与话题数严格一致，不要任何 Markdown 解释。"
        ),
    },
    "ai_commentary_zh": {
        "lang": "zh",
        "dim_a": (0.88, 0.98),
        "dim_b": (0.04, 0.18),
        "prompt_header": (
            "请你扮演中文 X (Twitter) 或公众号上的『AI 深度评论体 / 洗稿分析号』。"
            "针对下面每个话题，各写 1 篇 140~360 字的中文点评。"
            "风格特征：冷静客观的腔调、喜欢先给判断再分点拆解、表面与深层对比、既肯定又泼冷水的工整辩证、总结展望式收尾。"
            "【极其重要】每篇的切入角度、过渡词和排版（分段或紧凑）要自然多变，绝不要机械复读同一套开头。"
            "只输出一个合法的 JSON 字符串数组，长度与话题数严格一致，不要任何额外解释。"
        ),
    },
    "x_bait_zh": {
        "lang": "zh",
        "dim_a": (0.04, 0.22),
        "dim_b": (0.88, 0.98),
        "prompt_header": (
            "请你扮演中文 X (Twitter) 上那些令人刷到就烦的『流量营销号 / 新闻学起号党 / 焦虑贩卖 / 暴论引战号』。"
            "针对下面每个话题，各写 1 条 50~240 字的中文推文。"
            "请自然混用多种真实 X 垃圾号风格：夸张震惊、情绪引战、制造焦虑（如“还在xx的可以准备淘汰了”）、"
            "故弄玄虚的“讲个恐怖故事/刚听说”、一行一段抖机灵暴论、假装内部消息/求核实、干货清单标题党、诱导评论转发等。"
            "【极其重要】不要每条都加相同 Emoji 或相同口头禅，有的带标点爆发/Emoji，有的纯文字制造焦虑与引战，力求像真实 X 时间线里形态各异的垃圾号。"
            "只输出一个合法的 JSON 字符串数组，长度与话题数严格一致，不要任何额外解释。"
        ),
    },
    "x_hybrid_zh": {
        "lang": "zh",
        "dim_a": (0.86, 0.98),
        "dim_b": (0.86, 0.98),
        "prompt_header": (
            "请你扮演中文 X 上典型的『AI 批量运营爆款号』：同时具备强烈的流量钩子/营销排版和浓重的 AI 腔修辞/抽象比喻。"
            "针对下面每个话题，各写 1 条 100~300 字的中文推文（强情绪或悬念开头 + AI 式拆解/对比/比喻 + 焦虑或互动收尾）。"
            "每条写法和排版要有明显变化。只输出一个合法的 JSON 字符串数组，不要任何额外解释。"
        ),
    },
    "ai_prose_en": {
        "lang": "en",
        "dim_a": (0.88, 0.98),
        "dim_b": (0.0, 0.12),
        "prompt_header": (
            "Act as a typical AI-slop / overly polished LLM essayist on X, Substack, or Medium. "
            "For each topic below, write 1 distinct English post (55-200 words) displaying clear AI writing behaviors: "
            "overly symmetrical contrasts, quirky abstract metaphors humans rarely invent, lofty philosophical framing of mundane details, "
            "smooth essayistic transitions, and tidy pseudo-profound closings. "
            "CRITICAL: Vary openers, sentence rhythms, length, and paragraphing completely across every item—do NOT repeat the same cliché opener! "
            "Output ONLY a valid JSON array of strings matching the topic count, with zero extra text."
        ),
    },
    "x_linkedin_bait_en": {
        "lang": "en",
        "dim_a": (0.05, 0.25),
        "dim_b": (0.88, 0.98),
        "prompt_header": (
            "Act as annoying viral engagement-bait accounts on X (Twitter) and LinkedIn. "
            "For each topic below, write 1 distinct English post (35-170 words) mixing realistic annoying archetypes: "
            "LinkedIn bro-etry ('I turned down X... Here is what it taught me. Agree?'), exaggerated 'mind completely blown' hype, "
            "fear-mongering ('If you are still doing X, you are already obsolete'), contrarian rage-bait hot takes, "
            "clickbait thread teasers, and 'bookmark/reply' CTAs. "
            "CRITICAL: Vary style organically—do NOT put identical emojis or ALL-CAPS on every post; some should be plain-text LinkedIn/X hype! "
            "Output ONLY a valid JSON array of strings matching the topic count, with zero extra text."
        ),
    },
    "x_hybrid_en": {
        "lang": "en",
        "dim_a": (0.86, 0.98),
        "dim_b": (0.86, 0.98),
        "prompt_header": (
            "Write 1 distinct viral AI-slop X/LinkedIn post (70-200 words) per topic below combining a punchy engagement-bait hook/CTA "
            "with unmistakable AI-ese contrasts, abstract metaphors, and polished pseudo-deep takeaways. "
            "Vary structure and tone completely across items. Output ONLY a valid JSON array of strings."
        ),
    },
}


REMOTE_WORKER_SCRIPT = r'''
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

JOBS_FILE = Path(sys.argv[1])
OUT_FILE = Path(sys.argv[2])
MAX_WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 6

LOCK = threading.Lock()


def parse_json_array(raw: str):
    if not raw:
        return []
    text = raw.strip()
    # Strip kimi bullet prefix if present
    text = re.sub(r"^\s*•\s*", "", text)
    # Try fenced json block first
    m = re.search(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", text)
    if m:
        cand = m.group(1)
    else:
        lo = text.find("[")
        hi = text.rfind("]")
        if lo == -1 or hi == -1 or hi <= lo:
            return []
        cand = text[lo : hi + 1]
    try:
        arr = json.loads(cand)
        if isinstance(arr, list):
            return [str(x).strip() for x in arr if isinstance(x, str) and len(str(x).strip()) >= 30]
    except Exception:
        pass
    return []


def run_one_job(job: dict):
    backend = job["backend"]
    prompt = job["prompt"]
    t0 = time.time()
    try:
        if backend in ("kimi-code/k3.2-flash", "xeu/deepseek-flash"):
            # Run via zsh -ic so node & kimi are on PATH; close stdin so it never blocks
            cmd = ["zsh", "-ic", f'kimi -m "{backend}" -p "$SLOP_PROMPT"']
            env = {**os.environ, "SLOP_PROMPT": prompt}
            proc = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=110)
            raw = proc.stdout
        elif backend == "codex":
            with tempfile.NamedTemporaryFile(prefix="cdx_", suffix=".txt", delete=False) as tf:
                out_p = tf.name
            try:
                cmd = [
                    "zsh", "-ic",
                    f'codex exec --skip-git-repo-check --ephemeral -c model_reasoning_effort=\\"low\\" -o "{out_p}" "$SLOP_PROMPT"'
                ]
                env = {**os.environ, "SLOP_PROMPT": prompt}
                subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
                raw = Path(out_p).read_text(encoding="utf-8", errors="ignore") if Path(out_p).exists() else ""
            finally:
                try:
                    os.unlink(out_p)
                except OSError:
                    pass
        else:
            return (job["job_id"], backend, 0, "unknown backend")

        items = parse_json_array(raw)
        elapsed = time.time() - t0
        if items:
            with LOCK:
                with OUT_FILE.open("a", encoding="utf-8") as f:
                    for idx, txt in enumerate(items):
                        topic = job["topics"][idx] if idx < len(job["topics"]) else job["topics"][0]
                        rec = {
                            "job_id": job["job_id"],
                            "backend": backend,
                            "style": job["style"],
                            "lang": job["lang"],
                            "split_pool": job["split_pool"],
                            "topic_seed": topic,
                            "dim_a_range": job["dim_a_range"],
                            "dim_b_range": job["dim_b_range"],
                            "text": txt,
                        }
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return (job["job_id"], backend, len(items), f"{elapsed:.1f}s")
    except Exception as e:
        return (job["job_id"], backend, 0, f"ERR:{type(e).__name__}:{str(e)[:80]}")


def main():
    jobs = [json.loads(ln) for ln in JOBS_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    done_ids = set()
    if OUT_FILE.exists():
        for ln in OUT_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip().endswith("}"):
                try:
                    done_ids.add(json.loads(ln).get("job_id"))
                except Exception:
                    pass
    todo = [j for j in jobs if j["job_id"] not in done_ids]
    print(f"Total jobs={len(jobs)}, already_done={len(done_ids)}, remaining={len(todo)}, workers={MAX_WORKERS}", flush=True)
    total_items = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(run_one_job, j) for j in todo]
        for k, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            jid, backend, cnt, info = fut.result()
            total_items += cnt
            if k % 10 == 0 or cnt == 0 or k == len(todo):
                print(f"  [{k:3d}/{len(todo)}] {jid:24s} ({backend:20s}) -> {cnt:2d} items ({info}) | cum={total_items}", flush=True)
    print(f"DONE remote generation: +{total_items} new items in {OUT_FILE}", flush=True)


if __name__ == "__main__":
    main()
'''


def load_extra_real_zhihu_topics(rng: random.Random) -> List[str]:
    topics: List[str] = []
    for p in sorted(CACHE_DIR.glob("zhihu_kol_*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            for row in d.get("rows", []):
                q = str(row.get("row", {}).get("INSTRUCTION", "")).strip()
                if 8 <= len(q) <= 45:
                    topics.append(q)
        except Exception:
            pass
    rng.shuffle(topics)
    return topics[:120]


def build_jobs() -> List[Dict[str, object]]:
    rng = random.Random(2026122404)
    zh_extra = load_extra_real_zhihu_topics(rng)
    zh_id_pool = ID_SEEDS_ZH + zh_extra
    zh_ood_pool = list(OOD_SEEDS_ZH)
    en_id_pool = list(ID_SEEDS_EN)
    en_ood_pool = list(OOD_SEEDS_EN)

    # Multi-model mix: Moonshot Kimi 3.2 Flash + DeepSeek Flash + OpenAI Codex
    # Fast flash models handle the bulk; Codex adds genuine OpenAI-family diversity across all styles!
    plan = [
        # (style, split_pool, backend, num_batches, batch_size)
        ("ai_metaphor_zh", "id", "kimi-code/k3.2-flash", 14, 10),
        ("ai_metaphor_zh", "id", "xeu/deepseek-flash", 14, 10),
        ("ai_metaphor_zh", "id", "codex", 4, 10),
        ("ai_metaphor_zh", "ood", "kimi-code/k3.2-flash", 3, 8),
        ("ai_metaphor_zh", "ood", "xeu/deepseek-flash", 3, 8),

        ("ai_commentary_zh", "id", "kimi-code/k3.2-flash", 12, 10),
        ("ai_commentary_zh", "id", "xeu/deepseek-flash", 12, 10),
        ("ai_commentary_zh", "id", "codex", 4, 10),
        ("ai_commentary_zh", "ood", "kimi-code/k3.2-flash", 2, 8),
        ("ai_commentary_zh", "ood", "xeu/deepseek-flash", 2, 8),

        ("x_bait_zh", "id", "kimi-code/k3.2-flash", 16, 10),
        ("x_bait_zh", "id", "xeu/deepseek-flash", 16, 10),
        ("x_bait_zh", "id", "codex", 4, 10),
        ("x_bait_zh", "ood", "kimi-code/k3.2-flash", 3, 8),
        ("x_bait_zh", "ood", "xeu/deepseek-flash", 3, 8),

        ("x_hybrid_zh", "id", "kimi-code/k3.2-flash", 7, 10),
        ("x_hybrid_zh", "id", "xeu/deepseek-flash", 7, 10),
        ("x_hybrid_zh", "ood", "kimi-code/k3.2-flash", 2, 8),

        ("ai_prose_en", "id", "kimi-code/k3.2-flash", 10, 10),
        ("ai_prose_en", "id", "xeu/deepseek-flash", 10, 10),
        ("ai_prose_en", "id", "codex", 6, 10),
        ("ai_prose_en", "ood", "kimi-code/k3.2-flash", 2, 8),
        ("ai_prose_en", "ood", "codex", 2, 8),

        ("x_linkedin_bait_en", "id", "kimi-code/k3.2-flash", 14, 10),
        ("x_linkedin_bait_en", "id", "xeu/deepseek-flash", 14, 10),
        ("x_linkedin_bait_en", "id", "codex", 6, 10),
        ("x_linkedin_bait_en", "ood", "kimi-code/k3.2-flash", 2, 8),
        ("x_linkedin_bait_en", "ood", "xeu/deepseek-flash", 2, 8),

        ("x_hybrid_en", "id", "kimi-code/k3.2-flash", 6, 10),
        ("x_hybrid_en", "id", "xeu/deepseek-flash", 6, 10),
        ("x_hybrid_en", "ood", "codex", 2, 8),
    ]

    jobs: List[Dict[str, object]] = []
    jid = 0
    for style, split_pool, backend, n_batches, bsize in plan:
        spec = STYLE_BRIEFS[style]
        lang = spec["lang"]
        pool = (zh_id_pool if split_pool == "id" else zh_ood_pool) if lang == "zh" else (en_id_pool if split_pool == "id" else en_ood_pool)
        for b in range(n_batches):
            jid += 1
            topics = rng.sample(pool, k=min(bsize, len(pool)))
            topic_lines = "\n".join(f"{i+1}. {t}" for i, t in enumerate(topics))
            prompt = f"{spec['prompt_header']}\n\n话题列表（共 {len(topics)} 个）：\n{topic_lines}"
            jobs.append(
                {
                    "job_id": f"j{jid:03d}_{style}_{split_pool}",
                    "backend": backend,
                    "style": style,
                    "lang": lang,
                    "split_pool": split_pool,
                    "topics": topics,
                    "dim_a_range": list(spec["dim_a"]),
                    "dim_b_range": list(spec["dim_b"]),
                    "prompt": prompt,
                }
            )
    rng.shuffle(jobs)
    return jobs


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs()
    local_jobs = CACHE_DIR / "dev63_jobs.jsonl"
    local_worker = CACHE_DIR / "dev63_worker.py"
    local_out = CACHE_DIR / "dev63_llm_slop.jsonl"

    with local_jobs.open("w", encoding="utf-8") as f:
        for j in jobs:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    local_worker.write_text(REMOTE_WORKER_SCRIPT, encoding="utf-8")

    ssh_host = os.environ.get("SLOP_SSH_HOST", "").strip()
    if not ssh_host:
        raise SystemExit("ERROR: Set SLOP_SSH_HOST environment variable (e.g. your remote worker host).")
    print(f"Prepared {len(jobs)} multi-model generation jobs (~{sum(len(j['topics']) for j in jobs)} target posts)")
    # Upload jobs & worker to remote host
    subprocess.run(["scp", "-q", str(local_jobs), str(local_worker), f"{ssh_host}:/tmp/"], check=True)
    # Run remote parallel generation with 10 workers
    subprocess.run(
        [
            "ssh", "-o", "BatchMode=yes", ssh_host,
            "python3 -u /tmp/dev63_worker.py /tmp/dev63_jobs.jsonl /tmp/dev63_llm_slop.jsonl 10",
        ],
        check=True,
    )
    # Download generated JSONL back to local cache
    subprocess.run(["scp", "-q", f"{ssh_host}:/tmp/dev63_llm_slop.jsonl", str(local_out)], check=True)
    lines = [ln for ln in local_out.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    print(f"Downloaded {len(lines)} real multi-model LLM posts -> {local_out}")


if __name__ == "__main__":
    main()
