"""Generate v5 targeted multi-model expansion corpus (`data/raw_cache/v5_llm_slop_extra.jsonl`).

Covers the real-world X/social slop archetypes that were missing or drowned out in v4:
1. `ai_tech_digest_zh` / `ai_tech_digest_en`: AI-rewritten X open-source / paper / tech-aggregator
   digest posts (concrete specs/metrics/licenses, unmistakable AI 资讯号 cadence!).
2. `x_rumor_hype_zh`: X tech/product/release rumor, update-chasing & suspense-building hype posts
   (no rigid emoji/timestamp templates).
3. `x_viral_story_zh` / `x_viral_story_en`: X/LinkedIn one-sentence-per-blank-line viral skits,
   recycled workplace/life twist jokes, and smug punchline-quip threads.
4. `ai_metaphor_zh_v5`: Subtle short-to-medium Chinese AI-ese / abstract-metaphor posts.

Uses all 5 working LLM families (`deepseek/deepseek-flash`, `openai/gpt-6-luna`,
`z-ai/glm-5.3-flash`, `tencent/hy4.1-flash`, with `tencent/hy4` strictly held out for OOD!).
Reads API key ONLY from `SLOP_API_KEY` environment variable (never stored on disk).
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import re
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

# Rich, strictly separated ID vs OOD topic pools (ZERO overlap with blind tests or user's 3 examples!)
TECH_DIGEST_ID_ZH = [
    "轻量级 SQLite 向量检索插件", "Rust 写的终端多标签文件管理器", "纯本地离线语音转字幕工具",
    "浏览器端 WebGPU 图像超分库", "极简自托管 RSS 聚合阅读器", "零依赖 Go 语言日志压缩引擎",
    "超小参数中文表格 OCR 识别器", "自动把长视频切分成章节的命令行工具", "本地运行的网页快照归档系统",
    "开源低延迟局域网投屏协议", "极速 Python 依赖解析与虚拟环境工具", "单文件静态博客生成器",
    "自动去重整理照片库的 CLI 工具", "开源嵌入式实时音频降噪模型", "把 Markdown 转成可交互幻灯片的工具",
    "轻量级 Docker 容器监控面板", "跨平台剪贴板历史同步守护进程", "零配置本地 HTTPS 反向代理工具",
    "开源机械臂低成本逆运动学求解库", "支持断点续传的分布式大文件同步器", "纯 CSS 实现的高性能数据表格组件",
    "超紧凑中文字体子集化打包器", "自动化 API 契约模糊测试框架", "本地局域网点对点加密传输工具",
    "开源医学影像分割轻量化网络", "低内存占用的时序数据库内核", "命令行实时 SQL 查询 CSV/Parquet 工具",
    "开源无人机视觉惯性里程计模块", "一键将旧网页转成电子书 EPUB 的脚本", "高压缩比无损屏幕录像编码器",
    "零依赖 C 语言 JSON 流式解析器", "本地隐私优先的个人财务记账应用", "轻量级 WebAssembly 沙箱运行时",
    "开源多语种实时歌词时间戳对齐模型", "自动化 Git 提交记录生成变更日志工具", "超快速静态代码安全漏洞扫描器",
    "轻量级浏览器广告与追踪器过滤内核", "支持离线同步的开源待办清单引擎", "把旧安卓手机变成监控摄像头的开源方案",
    "开源激光雷达点云实时去噪算法", "极简跨平台 SSH 配置文件管理器", "低延迟 MIDI 软音源合成引擎",
    "开源建筑 CAD 图纸矢量化解析工具", "高吞吐量单机消息队列轻量实现", "本地离线代码语义搜索索引器",
    "自动检测图片色差与排版对齐的测试库", "开源太阳能逆变器数据采集网关", "超轻量级正则表达式字节码引擎",
    "浏览器内直接运行 FFmpeg 剪辑的封装库", "开源手写数学公式转 LaTeX 小模型", "轻量级 Linux 系统快照回滚管理工具",
    "开源电子墨水屏刷新驱动优化项目", "自动化数据库 Schema 迁移对比工具", "零配置内网穿透轻量转发服务",
    "开源卫星遥感云层自动剔除模型", "极速多语言代码语法高亮渲染库", "本地运行的播客音频去口水音工具",
    "开源 3D 打印切片路径优化引擎", "轻量级图数据库嵌入式 C++ 库", "自动化网页无障碍可读性检测 CLI",
    "开源工业传感器异常检测超小模型", "纯键盘驱动的跨平台窗口平铺管理器", "超快二进制文件差分补丁生成器",
    "开源智能家居本地语音唤醒词引擎",
]

TECH_DIGEST_OOD_ZH = [
    "开源古籍竖排繁简异体字校对小模型", "轻量级天文星图观测规划工具", "开源气象雷达回波短临预测小网络",
    "本地运行的乐谱自动翻页识别工具", "开源咖啡烘焙曲线传感器记录固件", "轻量级水下声呐目标滤波算法库",
    "开源土壤湿度物联网低功耗协议栈", "本地运行的植物叶片病害识别微模型", "开源手语动作关键点轻量化提取器",
    "轻量级铁路时刻表路径规划引擎", "开源盲文点字自动排版转换工具", "本地运行的鸟鸣声纹物种分类器",
]

TECH_DIGEST_ID_EN = [
    "a tiny local speech-to-text engine in C++", "a Rust CLI for instant Parquet SQL querying",
    "a browser-native WebGPU image upscaler", "a zero-dependency Go reverse proxy with auto-TLS",
    "an ultra-compact table extraction vision model", "a single-binary self-hosted RSS reader",
    "a fast font subsetting tool for CJK web typography", "an embedded audio denoiser running on microcontrollers",
    "a local-first photo deduplication CLI", "a lightweight WASM plugin sandbox runtime",
    "a streaming JSON parser written in Zig", "an open-source offline podcast chapter splitter",
    "a sub-5MB handwritten math-to-LaTeX model", "a minimal terminal multiplexer with built-in sessions",
    "a low-latency LAN screen-sharing protocol", "a static site generator compiling 10k pages in 80ms",
    "an open-source drone visual odometry module", "a local privacy-first personal finance ledger",
    "a fast static security linter for shell scripts", "a zero-config P2P encrypted file transfer CLI",
    "an open-source e-ink refresh controller driver", "a lightweight embedded time-series database",
    "a keyboard-driven cross-platform tiling window manager", "a high-ratio lossless screen recorder codec",
    "a tiny industrial anomaly detection model", "an automated schema diff & migration CLI",
    "a local code semantic search indexer", "an open-source 3D printer path optimizer",
    "a browser-side FFmpeg audio cleanup toolkit", "a fast binary delta patch generator",
    "a lightweight container telemetry dashboard", "an open-source offline wake-word detector",
    "a fast multi-language syntax highlighter library", "a tiny satellite cloud-masking vision model",
    "a zero-dependency markdown-to-slides compiler", "a CLI tool turning web articles into clean EPUBs",
    "a minimal cross-platform clipboard sync daemon", "an open-source CAD floorplan vectorizer",
    "a single-node high-throughput embedded queue", "an automated web accessibility audit CLI",
]

TECH_DIGEST_OOD_EN = [
    "a tiny bird-call spectrogram classifier for Raspberry Pi", "an open-source astronomical star-chart planner",
    "a lightweight sheet-music page-turner detector", "an open-source coffee roaster thermocouple logger",
    "a compact plant leaf disease detector for edge devices", "an open-source Braille layout converter CLI",
    "a lightweight sonar noise filtering library", "a local historical manuscript OCR alignment tool",
]

RUMOR_HYPE_ID_ZH = [
    "某开源推理框架连续三天狂推预发布版本", "国产新旗舰芯片工程机跑分突然现身数据库",
    "某大厂代码仓库深夜合并了神秘新架构分支", "新款掌机供应链被曝已开始大批量备货",
    "主流前端框架核心团队突然重构了底层编译器", "某车企测试车在高原连续出现神秘伪装版",
    "云服务商控制台配额页面意外泄露新代号", "某热门独立游戏 Steam 后台连续更新十几次",
    "知名相机厂商注册了三个从未见过的机型编号", "某开源操作系统内核突然合入全新调度器",
    "某头部 AI 实验室官方 API 文档悄悄多出新参数", "海外极客拆包桌面客户端发现未上线付费档位",
    "某显卡驱动测试版里惊现未发布型号设备 ID", "某主流数据库引擎连夜重命名核心存储接口",
    "国产浏览器内核团队突然全员切换新仓库开发", "某大厂发布会前夕官方商城多款老产品全线缺货",
    "某开源机器人控制库一天内关闭四十个历史 Issue", "知名耳机品牌认证网站突然冒出二代旗舰入网信息",
    "某代码编辑器每日构建版悄悄加入了全新多智能体协议", "某海外科技巨头官方博客预告下周有重大架构分享",
    "某开源多媒体库突然宣布放弃旧版兼容全面重构", "某手机厂商高管凌晨发了一张意味深长的暗光样张",
    "某芯片代工厂季度财报透露神秘客户包下整条新产线", "某向量数据库团队突然把收费企业版代码转成开源",
    "某大厂开发者后台一夜之间把旧模型默认限额翻倍", "某开源本地部署工具连夜适配了未公开的新权重格式",
    "某知名输入法测试版突然移除了沿用十年的旧引擎", "某热门编程语言 RFC 仓库突然高票通过史诗级提案",
    "某笔记本品牌海外官网意外上架未发布 OLED 机型页面", "某大模型评测榜单维护者发推暗示今晚有黑马登顶",
    "某开源自动化工具一周连发五个 RC 候选版", "某流媒体平台客户端更新日志里惊现神秘硬件支持",
    "某知名机械键盘厂提前停产爆款模具引发猜测", "某大厂招聘官网突然放出上百个全新硬件团队岗位",
    "某开源编译器突然把默认后端切换到全新架构", "某科技博主晒出神秘内部邀请函日期就在下周二",
    "某云厂商价格页半夜闪现一个便宜一半的新计费档位", "某老牌游戏工作室官网突然黑屏倒计时",
    "某开源框架作者连发三条欲言又止的动态", "某手机系统内测包被挖出全新桌面模式代码",
]

RUMOR_HYPE_OOD_ZH = [
    "某老牌咖啡机厂商突然清空旗舰系列库存", "某铁路局时刻表系统深夜上线多条神秘跨省标杆车",
    "某著名网球拍品牌选手测试黑拍频繁现身公开赛", "某户外登山装备厂注册全新超轻防水面料专利",
    "某老字号厨具品牌预告下月重启停产二十年的经典模具", "某博物馆官网突然放出特展预约倒计时引发抢票猜想",
    "某顶级公路车套件厂商在职业赛场悄悄装上无线测试件", "某独立唱片厂牌深夜清空主页只留下一串神秘日期",
]

VIRAL_STORY_ID_ZH = [
    "老板让程序员给考勤系统加个弹性判定", "HR 面试时大谈公司扁平化管理文化",
    "产品经理坚持要做一个用户永远不会点的弹窗", "租房退房时房东拿放大镜检查墙面灰尘",
    "甲方要求预算砍半但效果要做出苹果发布会的感觉", "公司花大钱请外部顾问做了份三十页降本增效报告",
    "领导在周五下班前五分钟拉全员开对齐会", "同事把三句话能说清的事写成了十二页复盘 PPT",
    "外包团队交上来的代码把报错弹窗直接注释掉了", "物业在群里通知升级门禁后业主自己进不去小区",
    "网购客服坚持说发错颜色属于随机盲盒升级款", "相亲对象坐下五分钟就开始盘算婚后房产归属",
    "健身房私教推销课时时的离谱话术反转", "公司团建号称自愿报名结果不去的要写书面说明",
    "老板宣布全员实行狼性文化结果自己先休了两周假", "咖啡店店员把普通冰美式包装成手冲大师特调",
    "银行大堂经理推荐理财产品时的微妙对话", "部门评优表面搞匿名投票背地里早就定好名单",
    "剪头发时理发师对稍微修一点的独特理解", "同事天天在群里晒加班截图其实都在工位摸鱼",
    "公司推行无纸化办公后报销流程反而多了五个签字", "租车行还车时工作人员对细微划痕的魔幻定损",
    "亲戚来家里做客非要免费顺走珍藏手办", "大厂黑话翻译成大白话后的尴尬现场",
    "买二手电脑时卖家把女生自用定义成网吧退役机", "小区门口打印店老板对加急费的精准拿捏",
    "部门新来的空降总监第一天就要求重构核心稳定系统", "公司茶水间贴满节约用纸标语却天天发几十页通知",
    "修车店师傅看了一眼仪表盘就开始报天价大修清单", "同事离职交接文档只写了短短一行祝你好运",
    "商场促销号称全场五折结果先涨价三倍再打折", "公司规定迟到一分钟扣五十加班三小时算奉献",
    "领导夸你年轻有冲劲所以把最难啃的锅全甩给你", "网红餐厅排队两小时端上来一盘预制菜",
    "客服机器人转人工需要通过十八道哲学问答", "公司年终评绩效时老板发明了全新考核维度",
    "朋友借钱时痛快承诺下周还到期后开始跟你谈人生", "同事群里发红包拼手气每次都是老板抢走最大包",
    "装修工长保证零增项结果水电刚开槽就加价两万", "软件升级后把免费基础功能藏进尊享会员里",
]

VIRAL_STORY_OOD_ZH = [
    "烘焙课老师教做欧包结果全靠提前藏好的成品调包", "绿皮火车上大爷硬要拿上铺换我的下铺",
    "菜市场摊主在电子秤底下垫抹布的经典博弈", "攀岩馆新手刚买全套装备就在一号墙卡住",
    "老城区博物馆讲解员和网红打卡团的荒诞对话", "雨天打车司机在路口原地不动等你自己取消订单",
    "网球场约球遇上自带全套裁判规则的业余大爷", "海边淡季民宿老板对海景房三个字的硬核解释",
]

VIRAL_STORY_ID_EN = [
    "a manager asking an engineer to add an 'override' toggle to a supposedly fair system",
    "a recruiter boasting about 'unlimited PTO' while rejecting a 3-day vacation request",
    "a startup founder cutting the QA team to ship faster and blaming customers for bugs",
    "a landlord inspecting a spotless apartment with a flashlight to keep the deposit",
    "a consultant charging $50k to recommend what the junior dev already wrote in Slack",
    "a CEO preaching 'we are a family' right before an awkward all-hands restructuring",
    "a client demanding an enterprise redesign on a $200 weekend budget",
    "an enterprise software vendor hiding basic CSV export behind a 'Contact Sales' paywall",
    "a Friday 4:55pm 'quick sync' meeting that turns into a two-hour scope creep",
    "an airline gate agent announcing a 'complimentary upgrade' that is actually a downgrade",
    "a coffee shop barista explaining why an iced black coffee costs $9 with 'artisanal ice'",
    "a corporate 'anonymous' employee survey that asks for your exact team and hire date",
    "a gym membership cancellation process requiring a notarized carrier pigeon",
    "a tech interviewer asking a 15-year veteran to invert a binary tree on a whiteboard",
    "an HR director praising 'work-life balance' in an email sent at 11:45pm Sunday",
    "a customer support chatbot looping endlessly while claiming 'your call is important'",
    "a car dealership adding $4,000 in mandatory nitrogen-filled tires and floor mats",
    "a project manager asking if nine engineers can deliver a baby in one month",
    "an influencer restaurant charging $38 for three bites served on a roof shingle",
    "a coworker writing a 12-paragraph postmortem about a typo they could have fixed in 5 seconds",
    "a hotel charging $25 a day for Wi-Fi while the motel across the street gives gigabit free",
    "a bank teller explaining a 'convenience fee' for paying your bill online",
    "a SaaS tool announcing an 'exciting new pricing tier' that triples everyone's invoice",
    "a manager praising 'radical candor' until someone honestly critiques their pet project",
]

VIRAL_STORY_OOD_EN = [
    "a sourdough bakery charging $18 for a burnt loaf called 'charcoal heritage crust'",
    "a train conductor enforcing a bizarre seat reservation rule in an empty carriage",
    "a climbing gym veteran giving unsolicited beta before slipping on the first hold",
    "a museum audio guide explaining a blank white wall for twelve straight minutes",
    "a seaside hotel marketing a distant rooftop glimpse of water as 'panoramic oceanfront'",
    "a tennis partner inventing new line-call physics whenever they lose a tiebreak",
]

AI_METAPHOR_V5_ID_ZH = [
    "把老旧台式机清灰换硅脂", "重新整理浏览器几百个收藏夹", "雨夜在便利店买一碗关东煮",
    "给机械键盘换一套静音轴", "把手机通知权限全部关掉一周", "用旧笔记本搭一个家庭媒体库",
    "在阳台看一场突如其来的雷阵雨", "把穿了五年的跑鞋换成新鞋", "清晨六点去公园慢跑五公里",
    "把微信里几十个工作群全部折叠", "给书桌换上一盏显色度高的台灯", "学会用命令行批量重命名文件",
    "一个人去电影院看工作日早场", "把家里杂物装进收纳箱贴好标签", "第一次尝试自己手磨咖啡豆",
    "把工作桌面清理到只剩一个窗口", "周末关掉电脑纯粹翻完一本纸质书", "下班后绕远路沿着河边走回家",
    "把用了三年的旧代码彻底删掉重写", "学会在群聊争论时默默划走", "把手机壁纸换成纯色深灰",
    "在深夜听一张十年前的老专辑", "给家里的绿植换盆修剪枯叶", "决定不再每天刷热搜榜",
]

AI_METAPHOR_V5_OOD_ZH = [
    "用铸铁锅慢慢炖一锅番茄牛腩", "在淡季小城老街上毫无目的地闲逛", "手写一封不需要立刻寄出的长信",
    "用磨刀石把钝了半年的菜刀重新开刃", "在雨天的老菜市场买一把带露水的青菜", "晚上整理祖辈留下的黑白旧相册",
]


V5_SPECS: Dict[str, Dict[str, object]] = {
    "ai_tech_digest_zh": {
        "lang": "zh",
        "dim_a": (0.88, 0.98),
        "dim_b": (0.28, 0.56),
        "id_pool": TECH_DIGEST_ID_ZH,
        "ood_pool": TECH_DIGEST_OOD_ZH,
        "id_per_m": 15,   # 4 models * 15 * 8 = 480 ID
        "ood_per_m": 4,   # 3 models * 4 * 8 = 96 OOD
        "prompt_header": (
            "请你扮演中文 X (Twitter) 上那种典型的『AI 润色/代写的开源项目 & 科技资讯搬运号』。"
            "针对下面每个技术/开源方向，各虚构一个真实感很强的项目名和具体性能数字/指标/开源协议，写 1 条 90~260 字的中文推荐帖。"
            "【核心风格要求】：内容看起来全是硬核干货和数据，但写作腔调必须带有极其浓重的『AI 科技资讯号味』——例如：\n"
            "1. 第一行用吸睛的对比/反差句做标题（如“X MB 的小工具，把……，速度/精度吊打/碾压……的对手”或类似 AI 资讯号总结开头，但不要每条都重复完全一样的字眼！）；\n"
            "2. 中间用“项目名：一句话通俗场景 + 三连顿号列举 + 分号前后工整数据对比”或极其丝滑无个人情绪的第三方产品卡片口吻介绍原理与跑分；\n"
            "3. 结尾用标志性的 AI 短句密集卖点铺陈（如“CPU/本地就能跑，能接 XXX。MIT/Apache-2.0 开源，模型在 GitHub/Hugging Face，浏览器里能直接试”这类工整短逗号切分）。\n"
            "【极其重要】每条的句式、开头、段落结构（2~3段或紧凑排版）要自然多变，绝对不要出现‘不是…而是…’鸡汤，也不要机械套用同一个词；重点是那种一眼看穿的『AI 整理搬运开源工具的腔调』！"
        ),
    },
    "ai_tech_digest_en": {
        "lang": "en",
        "dim_a": (0.88, 0.98),
        "dim_b": (0.28, 0.56),
        "id_pool": TECH_DIGEST_ID_EN,
        "ood_pool": TECH_DIGEST_OOD_EN,
        "id_per_m": 10,   # 4 * 10 * 8 = 320 ID
        "ood_per_m": 3,   # 3 * 3 * 8 = 72 OOD
        "prompt_header": (
            "Act as a typical AI-written tech/open-source aggregator bot account on X (Twitter). "
            "For each topic below, invent a realistic project name, concrete metrics/benchmarks/sizes, and license, and write 1 English X post (55-150 words). "
            "STYLE REQUIREMENT: The post should look packed with concrete technical facts and numbers, yet ooze unmistakable AI-bot tech-digest cadence: "
            "a punchy contrast hook headline ('A 2MB tool that ... outperforming a 900MB rival'), a sleek third-person colon summary with tidy semicolon metric comparisons, "
            "and a staccato feature-dump closing ('Runs on CPU. Plugs into X. Apache-2.0 open source, weights on Hugging Face, live demo in browser.'). "
            "CRITICAL: Vary openings, punctuation, and layout naturally across posts—do NOT copy identical boilerplate words or add philosophical clichés."
        ),
    },
    "x_rumor_hype_zh": {
        "lang": "zh",
        "dim_a": (0.08, 0.24),
        "dim_b": (0.90, 0.99),
        "id_pool": RUMOR_HYPE_ID_ZH,
        "ood_pool": RUMOR_HYPE_OOD_ZH,
        "id_per_m": 15,   # 4 * 15 * 8 = 480 ID
        "ood_per_m": 4,   # 3 * 4 * 8 = 96 OOD
        "prompt_header": (
            "请你扮演中文 X (Twitter) 上那些令人刷到就烦的『科技/数码/行业传闻悬念号 & 节奏大师营销号』。"
            "针对下面每个事件线索，各写 1 条 90~280 字的中文推文（分 3~5 个自然段）。\n"
            "【核心风格要求】：\n"
            "- 强烈的口语化震惊/预感起手（如“卧槽，这次的更新节奏让我有了一种熟悉的预感”、“不对劲，怎么突然开始密集发版了”、“离谱，刚扒出来一个细思极恐的细节”等，每条必须换不同起手！）；\n"
            "- 中间强行串联历史规律制造悬念（如“上一次如此密集还是…果不其然随后就…这次更夸张，偏偏重构了…”）；\n"
            "- 用连续反问句（？？？ / ？！）或挑唆式发问吊足胃口，最后用故弄玄虚的暗示收尾（如“感觉那位久违的主角快登场了”、“大的真的要来了”、“懂的都懂，坐等下周好戏”）。\n"
            "【极其重要】不要依赖 Emoji 或固定时间点，纯靠文字里的情绪起手、悬念推导、夸张对比和吊胃口收尾，让每条写法形态各异但一看就是典型的 X 传闻引流号！"
        ),
    },
    "x_viral_story_zh": {
        "lang": "zh",
        "dim_a": (0.06, 0.22),
        "dim_b": (0.88, 0.98),
        "id_pool": VIRAL_STORY_ID_ZH,
        "ood_pool": VIRAL_STORY_OOD_ZH,
        "id_per_m": 14,   # 4 * 14 * 8 = 448 ID
        "ood_per_m": 4,   # 3 * 4 * 8 = 96 OOD
        "prompt_header": (
            "请你扮演中文 X (Twitter) 或微博上那些专门搬运/编造『一行一句职场段子 / 荒诞对话反转 / 抖机灵流量帖』的营销号。"
            "针对下面每个职场或生活场景，各写 1 条 80~240 字的中文流量段子帖。\n"
            "【核心风格要求】：\n"
            "- 采用 X 流量号最标志性的『一行一句话 + 空行分段（4~8 个极短段落）』节奏；\n"
            "- 前两句快速立住人设与荒诞要求，中间穿插几句简短对话或神转折观察，最后一句用冷幽默反转、讽刺金句或“听完我沉默了/原来小丑是我自己”式的包袱收尾；\n"
            "- 有的用引号对话体（“……”“……”），有的用第一人称拆解吐槽体（如“扒了一下……所以……平时防我跟防贼一样，现在……”）。\n"
            "【极其重要】每条的题材、句式、段数和收尾包袱必须各不相同，严禁重复相同台词，严禁写成抒情鸡汤！"
        ),
    },
    "x_viral_story_en": {
        "lang": "en",
        "dim_a": (0.06, 0.22),
        "dim_b": (0.88, 0.98),
        "id_pool": VIRAL_STORY_ID_EN,
        "ood_pool": VIRAL_STORY_OOD_EN,
        "id_per_m": 10,   # 4 * 10 * 8 = 320 ID
        "ood_per_m": 3,   # 3 * 3 * 8 = 72 OOD
        "prompt_header": (
            "Act as viral X (Twitter) / LinkedIn engagement-farming skit & punchline accounts. "
            "For each workplace or everyday scenario below, write 1 English viral micro-story / dialogue skit (45-160 words). "
            "STYLE REQUIREMENT: Use classic X/LinkedIn one-sentence-per-blank-line cadence (5 to 9 short paragraphs separated by blank lines), "
            "a quick setup, crisp back-and-forth quoted dialogue or absurd escalation, and a punchy sarcastic twist or smug mic-drop closing line. "
            "CRITICAL: Vary phrasing, dialogue rhythm, and punchlines completely across every post—no repeated clichés or hashtags."
        ),
    },
    "ai_metaphor_zh_v5": {
        "lang": "zh",
        "dim_a": (0.90, 0.99),
        "dim_b": (0.02, 0.14),
        "id_pool": AI_METAPHOR_V5_ID_ZH,
        "ood_pool": AI_METAPHOR_V5_OOD_ZH,
        "id_per_m": 8,    # 4 * 8 * 8 = 256 ID
        "ood_per_m": 2,   # 3 * 2 * 8 = 48 OOD
        "prompt_header": (
            "请你扮演中文社媒上典型的『轻文艺重度 AI 味随笔/评测帖』。"
            "针对下面每个日常小事，各写 1 段 70~180 字的紧凑中文短帖（不分段或只分 2 段）。"
            "要求把极其普通的小事写得充满精致而别扭的 AI 味：工整的对照转折、人类很少想到的抽象/诗意比喻（如把器物比作秩序、边界、呼吸、容器、锚点、温度等）、"
            "过度克制顺滑的结尾升华。每条必须使用完全不同的比喻意象和开头句式，绝不机械复读固定词。"
        ),
    },
}


def build_jobs() -> List[Dict[str, object]]:
    rng = random.Random(2026122409)
    train_models = [
        "deepseek/deepseek-flash",
        "openai/gpt-6-luna",
        "z-ai/glm-5.3-flash",
        "tencent/hy4.1-flash",
    ]
    ood_models = [
        "tencent/hy4",
        "deepseek/deepseek-flash",
        "openai/gpt-6-luna",
    ]

    jobs: List[Dict[str, object]] = []
    jid = 0
    for style, spec in V5_SPECS.items():
        lang = str(spec["lang"])
        fmt_rule = (
            "输出格式要求：严格用独占一行的 <<<POST>>> 分隔每条正文，直接输出正文内容，"
            "不要写序号、不要写话题标题、不要写任何开场白或解释。"
            if lang == "zh"
            else "OUTPUT FORMAT: Separate each post with a standalone line containing <<<POST>>>. "
            "Output ONLY raw post texts—no numbering, no topic headers, no preamble."
        )

        id_pool = list(spec["id_pool"])
        ood_pool = list(spec["ood_pool"])

        for m in train_models:
            for _ in range(int(spec["id_per_m"])):
                jid += 1
                topics = rng.sample(id_pool, k=min(8, len(id_pool)))
                t_lines = "\n".join(f"- {t}" for t in topics)
                prompt = f"{spec['prompt_header']}\n{fmt_rule}\n\nTopics ({len(topics)}):\n{t_lines}"
                jobs.append(
                    {
                        "job_id": f"v5_{jid:04d}_{style}_id",
                        "backend": m,
                        "style": style,
                        "lang": lang,
                        "split_pool": "id",
                        "topics": topics,
                        "dim_a_range": list(spec["dim_a"]),
                        "dim_b_range": list(spec["dim_b"]),
                        "prompt": prompt,
                    }
                )

        for m in ood_models:
            for _ in range(int(spec["ood_per_m"])):
                jid += 1
                k = min(8, len(ood_pool))
                topics = rng.sample(ood_pool, k=k)
                t_lines = "\n".join(f"- {t}" for t in topics)
                prompt = f"{spec['prompt_header']}\n{fmt_rule}\n\nTopics ({len(topics)}):\n{t_lines}"
                jobs.append(
                    {
                        "job_id": f"v5_{jid:04d}_{style}_ood",
                        "backend": m,
                        "style": style,
                        "lang": lang,
                        "split_pool": "ood",
                        "topics": topics,
                        "dim_a_range": list(spec["dim_a"]),
                        "dim_b_range": list(spec["dim_b"]),
                        "prompt": prompt,
                    }
                )

    rng.shuffle(jobs)
    return jobs


def main() -> None:
    api_key = os.environ.get("SLOP_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("ERROR: SLOP_API_KEY environment variable is required.")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_file = CACHE_DIR / "v5_llm_slop_extra.jsonl"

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
    print(f"Running {len(todo)} v5 expansion API batch jobs (already_done={len(done_ids)}, concurrency=20)...", flush=True)

    t_start = time.time()
    total_items = 0
    by_style: Dict[str, int] = {}
    by_model: Dict[str, int] = {}

    def run_job(j: Dict[str, object]) -> Tuple[str, str, str, int, str]:
        t0 = time.time()
        try:
            raw = call_chat_api(api_key, str(j["backend"]), str(j["prompt"]), timeout=95)
            posts = parse_delimited_posts(raw, len(j["topics"]))
            if posts:
                with LOCK:
                    with out_file.open("a", encoding="utf-8") as f:
                        for idx, txt in enumerate(posts):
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
                                "text": txt,
                            }
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return str(j["job_id"]), str(j["backend"]), str(j["style"]), len(posts), f"{time.time() - t0:.1f}s"
        except Exception as e:
            return str(j["job_id"]), str(j["backend"]), str(j["style"]), 0, f"ERR:{str(e)[:60]}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        futs = [ex.submit(run_job, j) for j in todo]
        for k, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            jid, m, st, cnt, info = fut.result()
            total_items += cnt
            by_style[st] = by_style.get(st, 0) + cnt
            by_model[m] = by_model.get(m, 0) + cnt
            if k % 30 == 0 or cnt == 0 or k == len(todo):
                print(
                    f"  [{k:3d}/{len(todo)}] {jid:30s} ({m:23s}) -> {cnt:2d} posts ({info}) | total={total_items}",
                    flush=True,
                )

    print(f"DONE in {time.time() - t_start:.1f}s! Generated {total_items} v5 multi-model posts -> {out_file}", flush=True)
    print(f"By style: {json.dumps(by_style, indent=2)}", flush=True)
    print(f"By model: {json.dumps(by_model, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
