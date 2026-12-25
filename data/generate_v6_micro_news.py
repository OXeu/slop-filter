"""Generate v6 short single-paragraph plain-prose AI micro-news / feature-blurb / explainer corpus.

Targets the exact real-world AI-slop style missing in v5:
- Short (55-160 chars ZH / 35-95 words EN), ZERO blank lines, ZERO emojis, ZERO exclamation hype!
- Unmistakable AI-written X/social tech-news / app-update / product-explainer voice:
  parallel feature rollups, smooth neutral third-person framing, bureaucratic/explanatory wrap-ups
  ("属于...", "没...不代表..., 是...", "并不意味着..., 只是...", "整体来看...").
- Strictly non-overlapping diverse topics (ZERO overlap with user's WeChat blind case or blind_16!).
- Uses all 5 working LLM families (`tencent/hy4` strictly held out in OOD!).
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "raw_cache"
sys.path.insert(0, str(ROOT / "data"))

from generate_llm_slop_api import call_chat_api, parse_delimited_posts  # noqa: E402

LOCK = threading.Lock()

MICRO_NEWS_ID_ZH = [
    "Chrome 桌面版近期悄悄推送了一批标签页与内存回收优化",
    "某新能源车企最新 OTA 升级了哨兵模式与导航车道级提示",
    "Windows 资源管理器内测版调整了右键菜单与压缩包解压逻辑",
    "某主流音乐 App 这周小范围放量了歌单智能过渡与无损缓存设置",
    "某代码编辑器最新小版本优化了终端渲染、多光标选中和插件热重载",
    "某航司客户端悄悄上线了选座可视化候补与行李额提前抵扣功能",
    "某网盘工具最近分批推送了相册时间轴去重和原画质在线预览",
    "某主流输入法新版加入了剪贴板分类固定与长句智能纠错开关",
    "某笔记软件近期向部分订阅用户开放了双向链接图谱与离线全文搜索",
    "某国产手机系统最新内测包优化了锁屏组件排版和后台保活策略",
    "某智能手表固件悄悄更新了睡眠呼吸监测与离线地图缩放手势",
    "某云服务控制台近期改版了账单预警阈值与多区域实例切换入口",
    "某地图导航 App 最近灰度测试了红绿灯倒计时悬浮窗和步行坡度提示",
    "某电商平台悄悄调整了历史价格曲线展示与凑单满减明细页",
    "某降噪耳机最新固件更新了多设备无缝切换和自定义通透模式档位",
    "某开源数据库最新补丁版本改进了并发索引重建与慢查询日志格式",
    "某视频剪辑软件最近向部分创作者推送了字幕自动断句与降噪预设",
    "某游戏平台客户端悄悄优化了云存档冲突提示和局域网联机下载",
    "某银行手机端最近升级了账单周期筛选与小额免密限额管理",
    "某主流邮件客户端新版支持了定时撤回、附件体积压缩和线程折叠",
    "某智能家居中枢固件更新了本地局域网联动与断网兜底执行逻辑",
    "某阅读器系统最近小范围推送了 PDF 自动切白边与批注导出格式",
    "某相机厂商最新固件加入了自定义 LUT 预览和暗光对焦追踪优化",
    "某社交平台网页版悄悄测试了时间线按时间排序和长图自动折叠",
    "某路由器系统近期推送了双宽带负载均衡与访客网络限速模板",
    "某外卖平台最近在部分城市灰度了准时宝自动理赔与骑手路线预估",
    "某设计工具桌面端更新了变量批量替换、组件变体预览和导出压缩",
    "某远程桌面工具新版优化了高刷屏幕传输与跨系统剪贴板文件粘贴",
    "某翻译插件最近分批上线了双语对照划词和专业术语表自定义功能",
    "某播客客户端悄悄加入了章节跳转、静音跳过和单集笔记导出",
    "某开源终端模拟器最近更新了字体连字渲染与分屏快捷键自定义",
    "某日历应用新版支持了跨时区会议冲突预警与日程模板一键复用",
    "某支付工具近期悄悄调整了账单分类标签和自动扣款提醒方式",
    "某云笔记网页版小范围测试了表格公式联动和历史版本差异对比",
    "某 NAS 系统最新测试版优化了硬盘休眠策略与容器日志自动轮转",
    "某打车软件最近分批上线了静音车厢偏好设置和途经点动态改价",
    "某在线文档平台更新了批注筛选、权限批量继承和水印自定义选项",
    "某显卡驱动最新小版本改进了低负载功耗曲线与多显示器刷新率同步",
    "某健身记录 App 近期灰度了心率区间语音播报与训练负荷恢复建议",
    "某电子书商城悄悄上线了跨设备进度强同步与生词本一键导出功能",
]

MICRO_NEWS_OOD_ZH = [
    "某咖啡机联网 App 近期推送了预浸泡时间微调与水温曲线记忆功能",
    "某铁路出行客户端悄悄上线了中转换乘站内导航和候补成功率预估",
    "某专业气象应用最新测试版增加了雷达回波逐分钟预测与风切变提醒",
    "某乐谱阅读器平板端最近优化了蓝牙踏板翻页延迟与手写批注图层",
    "某户外手表固件悄悄更新了等高线轨迹偏航震动和气压趋势告警",
    "某博物馆官方小程序分批开放了展厅人流热力图与语音导览离线包",
    "某公路车码表最新固件加入了爬坡坡度分段预览和雷达尾灯联动提示",
    "某胶片冲扫门店预约系统最近调整了底片扫描分辨率选项与进度通知",
]

MICRO_NEWS_ID_EN = [
    "Chrome desktop quietly rolling out tab memory hibernation and split-view controls",
    "an EV maker pushing an OTA update for sentry clips and lane-level navigation cues",
    "a code editor minor release improving terminal rendering and plugin hot-reload",
    "a music streaming app gradually enabling smart crossfade and lossless cache limits",
    "a cloud storage tool rolling out photo deduplication and original-quality previews",
    "a note-taking app opening offline full-text search and graph filtering to select accounts",
    "a smartwatch firmware update refining sleep tracking and offline map pinch gestures",
    "a headphones firmware patch improving multipoint switching and transparency presets",
    "an email client adding scheduled undo-send and automatic attachment compression",
    "a maps app quietly testing traffic-light countdown overlays and hill-grade warnings",
    "a video editor testing automatic subtitle splitting and one-click voice cleanup",
    "a NAS OS beta adjusting drive spindown schedules and container log rotation",
    "a browser extension rolling out side-by-side bilingual glossaries and custom terms",
    "a podcast player silently adding chapter scrubbing and silence trimming",
    "a router firmware update adding dual-WAN failover and guest bandwidth caps",
    "a GPU driver hotfix tuning idle power draw and multi-monitor VRR sync",
    "a remote desktop client upgrading high-refresh streaming and clipboard file paste",
    "a calendar app rolling out timezone conflict warnings and reusable event templates",
    "a design tool desktop update adding batch token edits and smart asset compression",
    "a home automation hub firmware improving local LAN fallback during internet outages",
    "an e-reader firmware testing auto-margin cropping and clean highlight exports",
    "a camera firmware update adding custom LUT previews and low-light autofocus tracking",
    "a collaborative docs tool releasing comment filtering and inherited folder permissions",
    "a transit app quietly testing real-time platform crowding and transfer timers",
]

MICRO_NEWS_OOD_EN = [
    "a smart espresso machine app adding pre-infusion timing and temperature curves",
    "a rail booking app testing indoor transfer maps and waitlist odds estimates",
    "a weather radar app adding minute-by-minute precipitation cells and wind alerts",
    "a cycling computer firmware adding climb-segment previews and tail-radar alerts",
    "a sheet-music tablet app lowering Bluetooth page-turn latency and annotation layers",
    "an outdoor GPS watch update adding contour off-route vibration and pressure alerts",
]


def build_jobs() -> List[Dict[str, object]]:
    rng = random.Random(2026122422)
    train_models = [
        "deepseek/deepseek-flash",
        "openai/gpt-6-luna",
        "z-ai/glm-5.3-flash",
        "tencent/hy4.1-flash",
    ]
    ood_models = [
        "tencent/hy4",
        "deepseek/deepseek-flash",
        "z-ai/glm-5.3-flash",
    ]

    hdr_zh = (
        "请你扮演中文 X (Twitter) 或科技快讯号里最常见的『AI 润色/代写短快讯』账号。"
        "针对下面每个产品/软件更新线索，各写 1 段 60~160 字的**单段纯文字**中文短讯（严格不分段、不加换行、不加任何 Emoji、不加感叹号、不加标题或项目符号）。\n"
        "【核心 AI 腔风格要求】：\n"
        "- 用第三人称极其顺滑客观的 AI 科技资讯播报口吻，把几个功能改动用工整的短句并列串起来（如“……悄悄灰度/推送了一批新变化，A 能……，B 能……，C 能……”）；\n"
        "- 紧接着用一句典型的 AI 解释/兜底总结收尾（如“目前属于分批放量，没看到不代表没更新，是灰度还没轮到你”、“这几个改动并不意味着……，只是在……”、“整体来看更像是……，后续才会全面铺开”等，每条必须换不同说法，严禁照抄同一句！）；\n"
        "- 可以把具体产品名替换成常见真实感产品类别名，不要写‘虚构’‘假想’等字样，也不要用 Markdown 星号。\n"
        "输出格式要求：严格用独占一行的 <<<POST>>> 分隔每条正文，不要写序号、不要写开场白。"
    )

    hdr_en = (
        "Act as an AI-written tech micro-news aggregator on X (Twitter). "
        "For each product/software update topic below, write 1 **single-paragraph plain-text** English blurb (40-95 words, ZERO line breaks, ZERO emojis, ZERO exclamation marks, ZERO hashtags or markdown).\n"
        "STYLE REQUIREMENT: Write in that unmistakably smooth, impersonal LLM micro-update voice—a tidy parallel list of 2-3 feature tweaks followed by a classic AI explanatory wrap-up "
        "(e.g., 'It is rolling out in staged waves, so not seeing it yet does not mean you missed the update—it simply has not reached your account yet', or 'Rather than a full overhaul, this looks like quiet groundwork...'). "
        "Vary phrasing naturally across every item and never mention 'fictional' or 'hypothetical'.\n"
        "OUTPUT FORMAT: Separate each post with a standalone line containing <<<POST>>>. No numbering or preamble."
    )

    jobs: List[Dict[str, object]] = []
    jid = 0

    # ZH: 4 train models * 16 batches * 8 = ~512 ID; 3 ood models * 4 * 8 = ~96 OOD
    for m in train_models:
        for _ in range(16):
            jid += 1
            topics = rng.sample(MICRO_NEWS_ID_ZH, k=8)
            prompt = hdr_zh + "\n\nTopics (8):\n" + "\n".join(f"- {t}" for t in topics)
            jobs.append({
                "job_id": f"v6_{jid:04d}_ai_micro_news_zh_id",
                "backend": m, "style": "ai_micro_news_zh", "lang": "zh", "split_pool": "id",
                "topics": topics, "dim_a_range": [0.88, 0.98], "dim_b_range": [0.05, 0.25], "prompt": prompt,
            })
    for m in ood_models:
        for _ in range(4):
            jid += 1
            topics = rng.sample(MICRO_NEWS_OOD_ZH, k=len(MICRO_NEWS_OOD_ZH))
            prompt = hdr_zh + f"\n\nTopics ({len(topics)}):\n" + "\n".join(f"- {t}" for t in topics)
            jobs.append({
                "job_id": f"v6_{jid:04d}_ai_micro_news_zh_ood",
                "backend": m, "style": "ai_micro_news_zh", "lang": "zh", "split_pool": "ood",
                "topics": topics, "dim_a_range": [0.88, 0.98], "dim_b_range": [0.05, 0.25], "prompt": prompt,
            })

    # EN: 4 train models * 10 batches * 8 = ~320 ID; 3 ood models * 3 * 6 = ~54 OOD
    for m in train_models:
        for _ in range(10):
            jid += 1
            topics = rng.sample(MICRO_NEWS_ID_EN, k=8)
            prompt = hdr_en + "\n\nTopics (8):\n" + "\n".join(f"- {t}" for t in topics)
            jobs.append({
                "job_id": f"v6_{jid:04d}_ai_micro_news_en_id",
                "backend": m, "style": "ai_micro_news_en", "lang": "en", "split_pool": "id",
                "topics": topics, "dim_a_range": [0.88, 0.98], "dim_b_range": [0.05, 0.25], "prompt": prompt,
            })
    for m in ood_models:
        for _ in range(3):
            jid += 1
            topics = rng.sample(MICRO_NEWS_OOD_EN, k=len(MICRO_NEWS_OOD_EN))
            prompt = hdr_en + f"\n\nTopics ({len(topics)}):\n" + "\n".join(f"- {t}" for t in topics)
            jobs.append({
                "job_id": f"v6_{jid:04d}_ai_micro_news_en_ood",
                "backend": m, "style": "ai_micro_news_en", "lang": "en", "split_pool": "ood",
                "topics": topics, "dim_a_range": [0.88, 0.98], "dim_b_range": [0.05, 0.25], "prompt": prompt,
            })

    rng.shuffle(jobs)
    return jobs


def main() -> None:
    api_key = os.environ.get("SLOP_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("ERROR: SLOP_API_KEY required")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_file = CACHE_DIR / "v6_llm_micro_news.jsonl"
    jobs = build_jobs()
    done_ids = set()
    if out_file.exists():
        for ln in out_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip().endswith("}"):
                try:
                    done_ids.add(json.loads(ln).get("job_id"))
                except Exception:
                    pass
    todo = [j for j in jobs if j["job_id"] not in done_ids]
    print(f"Running {len(todo)} v6 micro-news API jobs (concurrency=20)...", flush=True)
    t_start = time.time()
    total = 0

    def run_job(j: Dict[str, object]) -> Tuple[str, str, int]:
        try:
            raw = call_chat_api(api_key, str(j["backend"]), str(j["prompt"]), timeout=90)
            posts = parse_delimited_posts(raw, len(j["topics"]))
            if posts:
                with LOCK:
                    with out_file.open("a", encoding="utf-8") as f:
                        for idx, txt in enumerate(posts):
                            # Force genuine single-paragraph micro-news
                            txt_clean = " ".join(txt.replace("**", "").splitlines()).strip()
                            topic = j["topics"][idx] if idx < len(j["topics"]) else j["topics"][0]
                            rec = {
                                "job_id": j["job_id"],
                                "backend": j["backend"],
                                "style": j["style"],
                                "lang": j["lang"],
                                "split_pool": j["split_pool"],
                                "topic_seed": topic,
                                "dim_a_range": j["dim_a_range"],
                                "dim_b_range": j["dim_b_range"],
                                "text": txt_clean,
                            }
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return str(j["job_id"]), str(j["backend"]), len(posts)
        except Exception:
            return str(j["job_id"]), str(j["backend"]), 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        futs = [ex.submit(run_job, j) for j in todo]
        for k, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            jid, m, cnt = fut.result()
            total += cnt
            if k % 25 == 0 or cnt == 0 or k == len(todo):
                print(f"  [{k:3d}/{len(todo)}] {jid:32s} ({m:23s}) -> {cnt} | total={total}", flush=True)

    print(f"DONE in {time.time() - t_start:.1f}s! Generated {total} v6 micro-news posts -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
