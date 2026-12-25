"""Reproducible bilingual (ZH/EN) anti-overfitting dataset builder.

Key anti-overfitting guarantees built directly into the data:
1. 12 topics split strictly into 8 In-Domain (train/val_id) and 4 Unseen OOD (test_ood).
2. Disjoint phrasing/template families across train, val_id, and test_ood (0 overlap).
3. Counterfactual balance: every topic has matched Clean, Hard-Negative, AI-Rhetoric,
   Clickbait-Template, Hybrid-Slop, and Borderline samples in BOTH Chinese and English.
4. Dedicated adversarial `test_hard_neg` suite (isolated "不是…而是…", "It's not X, it's Y",
   genuine numbered repro/recipe steps, long thoughtful human reviews, multi-line casual notes).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slop_filter.splits import load_jsonl, verify_no_leakage  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Rich Topic Fact Banks (8 ID topics + 4 completely unseen OOD topics)
# ---------------------------------------------------------------------------

TopicData = Dict[str, List[str]]

ID_TOPICS_ZH: Dict[str, TopicData] = {
    "ai_models": {
        "subj": ["新一代推理模型", "开源语音模型", "轻量端侧大模型", "代码智能体框架", "多模态检索系统", "长上下文模型", "蒸馏小模型"],
        "alt": ["老版本主力模型", "闭源商用接口", "传统微调方案", "旧款对话助手", "重型云端推理"],
        "detail": ["上下文拉到 256K 且延迟降了 30%", "在真实代码库修复任务里通过率高了 8%", "量化到 4bit 后 16G 显存就能跑", "推理配额记录里出现了新标识符", "工具调用成功率比上月稳了不少", "官方把首字延迟压进了 400ms"],
        "caveat": ["还没放出可复现的评测脚本", "复杂多文件重构时依然容易跑偏", "长对话里偶尔会忘记前置约束", "定价细则和并发上限还没公布", "开源权重协议限制了商业分发"],
        "meta_noun": ["算力范式", "认知杠杆", "人机协作边界", "工程确定性", "注意力税", "底层逻辑"],
        "action": ["重写提示词模板", "切到新模型跑日常单测", "把推理档位拉满", "核对后台配额日志"],
        "handle": ["@techbot", "@modelwatch", "@devradar", "@aidebug"],
    },
    "robotics_hardware": {
        "subj": ["双臂灵巧手策略", "纯仿真零样本控制", "新款桌面级显卡", "低成本激光雷达", "开源四足底盘", "固态电池模组"],
        "alt": ["传统遥操作数据采集", "上代旗舰芯片", "昂贵工业机械臂", "纯视觉里程计"],
        "detail": ["5ms 高频控制直接上真机拧魔方", "只用了 800 条仿真轨迹没做真机微调", "一镜到底 20 分钟连续抓取无剪辑", "满载功耗压在 180W 且散热很安静", "拆机看到供电相数比上代缩水了两相", "官方把驱动固件延迟修到了 2ms"],
        "caveat": ["定量成功率和失败案例还没开源", "换到反光桌面或陌生物体就容易掉", "量产良率和供货周期仍是未知数", "连续跑半小时电机温升偏高", "目前只有演示视频没有代码仓库"],
        "meta_noun": ["物理世界接口", "具身智能拐点", "运动小脑与长程规划", "硬件护城河", "工业革命前夜"],
        "action": ["看完整无剪辑长录像", "检查散热鳍片和供电", "先跑通仿真环境再买硬件", "对照公开 benchmark 表格"],
        "handle": ["@robonews", "@hwcheck", "@siliconlab", "@mechbot"],
    },
    "startup_career": {
        "subj": ["一人独立开发模式", "远程异步协作团队", "小团队 SaaS 定价", "大厂中层架构师转型", "开源项目商业化", "出海工具产品"],
        "alt": ["传统烧钱扩编路线", "早九晚九坐班制", "低价免费增值策略", "外包定制项目"],
        "detail": ["三个人靠订阅做到月营收 4 万美元", "砍掉周会后需求交付周期短了一半", "把年付折扣收紧后流失率反而降了", "上线两周自然搜索带来 600 个试用", "把文档补齐后工单数量直接少了一大半", "核心维护者宣布转向双协议授权"],
        "caveat": ["获客成本在第二季度涨了不少", "大客户合规审计流程拖慢了回款", "单人扛客服和运维很快就会透支", "细分市场天花板其实非常明显", "免费用户转付费的比例不到 2%"],
        "meta_noun": ["组织熵增", "杠杆率与反脆弱", "个人IP复利", "商业闭环", "长期主义护城河"],
        "action": ["先卖给十个真实付费客户", "把退款流程做成自助", "写清楚定价页边界", "每周复盘真实留存数据"],
        "handle": ["@indiepulse", "@founderbot", "@saaswatch"],
    },
    "finance_crypto": {
        "subj": ["美债长端收益率", "宽基指数定投策略", "稳定币跨境结算", "高股息红利组合", "日元套息交易", "黄金现货 ETF 流入"],
        "alt": ["高杠杆合约追涨", "单一题材重仓博弈", "传统电汇清算通道", "现金活期躺平"],
        "detail": ["连续六周出现机构资金净流入", "手续费比传统跨境汇款低了将近七成", "季度财报现金流覆盖率维持在 2.4 倍", "隔夜拆借利率微调后波动率明显抬升", "过去三年最大回撤控制在 11% 以内", "昨晚链上大额地址转出了 4 万枚代币"],
        "caveat": ["流动性收紧时相关性会瞬间趋近于 1", "监管细则落地前合规成本不好估算", "短期情绪拥挤导致估值已经不便宜", "汇率对冲费用吃掉了不少票息收益", "历史回测无法代表极端黑天鹅年份"],
        "meta_noun": ["流动性周期", "资产定价锚", "逆向赔率", "宏观叙事与现实温差", "周期律"],
        "action": ["先看资产负债表和现金流", "控制单笔仓位上限", "核对官方公告原文", "留足一年生活备用金"],
        "handle": ["@macrobot", "@tapealert", "@fincheck"],
    },
    "productivity_tools": {
        "subj": ["本地优先双链笔记", "纯键盘启动器工作流", "极简待办清单系统", "RSS 信息流聚合器", "Markdown 知识库", "自动化脚本看板"],
        "alt": ["重型云端协作套件", "算法推荐信息流", "几十个标签页乱堆", "复杂多维表格"],
        "detail": ["全部文档存成纯文本文件不怕跑路", "用三个快捷键把日常收集耗时降到 5 秒", "离线打开十万字笔记库只需要 200ms", "把订阅源精简到 25 个后每天省出半小时", "昨晚更新把同步冲突率压到了几乎为零", "导入导出完全开放没有格式锁定"],
        "caveat": ["移动端编辑器手感还是略显生硬", "折腾插件的时间经常比真正写字还长", "多人实时批注协作依然不如在线文档", "检索中文长词时偶尔会漏掉结果", "换设备同步还得自己配 WebDAV"],
        "meta_noun": ["认知外脑", "注意力主权", "信息熵减", "数字极简主义", "第二大脑闭环"],
        "action": ["每周清空一次收件箱", "先用原生功能别急着装插件", "给文件夹做减法", "把笔记导出做定期备份"],
        "handle": ["@toolwatch", "@pkmbot", "@flowcheck"],
    },
    "software_eng": {
        "subj": ["Rust 异步运行时", "SQLite 本地嵌入式架构", "增量编译缓存系统", "零拷贝日志管道", "静态类型配置校验", "轻量容器编排方案"],
        "alt": ["重型微服务全家桶", "无索引全表扫描", "动态脚本运行时拼接", "多层消息队列转发"],
        "detail": ["单机 WAL 模式轻松扛住每秒 2 万次读", "把序列化换成二进制格式后内存省了 60%", "增量构建从 4 分钟压到了 18 秒", "去掉三层抽象封装后 P99 延迟掉了一半", "排查半天发现是连接池超时设成了 2 秒", "新版本修复了高并发下的内存碎片问题"],
        "caveat": ["写并发密集场景还是会遇到锁竞争", "团队新人上手借用检查器需要两周适应", "跨区域主从复制依然得自己兜底", "边界错误码文档写得不够细", "老旧依赖库升级会导致接口破坏"],
        "meta_noun": ["系统复杂度守恒", "工程品味", "抽象泄漏边界", "架构演进惯性", "确定性工程"],
        "action": ["先跑 profiler 看热点再优化", "写一个最小复现测试", "把监控指标和报警先接上", "给关键路径加基准回归"],
        "handle": ["@sysbot", "@rustwatch", "@dbcheck"],
    },
    "media_culture": {
        "subj": ["独立像素叙事游戏", "长篇慢节奏悬疑剧", "实景胶片摄影复潮", "开源本地播客客户端", "老动画 4K 修复版", "小剧场现场脱口秀"],
        "alt": ["工业流水线爽剧", "三分钟解说短视频", "高饱和滤镜模板大片", "换皮氪金手游"],
        "detail": ["通关流程 12 小时没有任何强制日常任务", "美术全靠手工逐帧绘制细节非常耐看", "编剧把前三集埋的伏笔在结尾全收回来了", "胶片冲扫成本今年又涨了 15%", "原声带用真实室内乐录制动态范围很舒服", "口碑发酵两周后排片率反而逆势涨了"],
        "caveat": ["前两小时节奏偏慢很容易劝退急性子", "手柄按键映射不能自定义有点别扭", "宣发预算太低导致线下几乎没人知道", "后半段支线稍微有点赶工痕迹", "字幕翻译有几处双关语丢失了味道"],
        "meta_noun": ["审美耐心", "注意力通胀", "内容工业化悖论", "叙事密度", "文化消费降级"],
        "action": ["关掉弹幕完整看一集", "先试玩免费序章再决定", "别看剧透直接进场", "把亮度调准再看暗场"],
        "handle": ["@filmbot", "@indieplay", "@cultcheck"],
    },
    "science_health": {
        "subj": ["昼夜节律光照干预", "二区有氧耐力训练", "力量训练渐进超负荷", "膳食纤维与肠道菌群", "午后短暂小睡策略", "低咖啡因替代习惯"],
        "alt": ["极端断碳节食法", "盲目高强度间歇", "网红补剂大杂烩", "熬夜后靠浓茶硬扛"],
        "detail": ["连续四周早起晒 15 分钟自然光入睡快了不少", "把心率稳在 135 左右跑 40 分钟恢复很快", "双盲对照样本量 420 人结果统计显著", "睡前两小时停用强蓝光屏幕深睡比例升了 12%", "记录三个月训练日志后卧推稳步涨了 10 公斤", "把晚餐提前一小时胃部反酸明显少了"],
        "caveat": ["个体基因和作息差异导致效果因人而异", "目前随访周期只有八周缺乏长期数据", "多数动物实验结论不能直接套到人身上", "没有控制饮食总热量时单看指标容易误判", "高龄或有基础病的人群必须先问医生"],
        "meta_noun": ["生物钟红利", "代谢韧性", "精力复利曲线", "身体底层系统", "健康长期主义"],
        "action": ["先坚持记录两周睡眠时间", "从每周三次中等强度开始", "看原始论文的样本量和对照组", "定期体检别盲信网红食谱"],
        "handle": ["@scicheck", "@medbot", "@labwatch"],
    },
}

OOD_TOPICS_ZH: Dict[str, TopicData] = {
    "culinary_coffee": {
        "subj": ["浅烘手冲埃塞豆", "铸铁锅低温慢炖", "老面自然发酵欧包", "家用半自动意式机", "炭火直烤和牛", "传统古法酿造酱油"],
        "alt": ["速溶冻干黑咖啡", "料理包微波复热", "化学泡打粉快发面包", "全自动胶囊机"],
        "detail": ["把水温降到 89 度后花香和酸质干净了很多", "冷藏发酵 18 小时烤出来气孔分布特别均匀", "18 克粉萃出 36 克液用时 27 秒油脂很绵密", "锅底用中小火逼出焦糖化反应鲜味立刻出来了", "改用粗粒海盐调味后肉汁锁得更好", "换了一把平刀磨豆机细粉率肉眼可见少了"],
        "caveat": ["豆子养豆期不够前三天喝起来还是偏涩", "家用烤箱温差太大必须另外放个炉内温度计", "铸铁锅清洗完不擦干抹油很快就会生锈", "食材新鲜度跟不上时手法再花哨也救不回来", "湿度高的梅雨季面团含水量得往下调 5%"],
        "meta_noun": ["风味边界", "时间的调味哲学", "味觉秩序", "厨房里的慢变量", "饮食审美重构"],
        "action": ["先买个精准电子秤称粉水比", "把烤箱提前预热足二十分钟", "记录每次研磨刻度与萃取时间", "少放调味料尝尝食材本味"],
        "handle": ["@brewbot", "@kitchennote", "@foodradar"],
    },
    "urban_travel": {
        "subj": ["绿皮慢车跨省线路", "老城区步行尺度的街巷", "轻装单背包自由行", "非遗古建测绘徒步", "城际轨道通勤网络", "淡季海岛小住一周"],
        "alt": ["特种兵式一天八景点", "网红打卡滤镜一条街", "大巴购物跟团游", "节假日扎堆热门景区"],
        "detail": ["早上七点逛菜市场比去商业古镇有意思多了", "整个行李压在 6.5 公斤上下换乘火车完全不累", "沿着河岸走了 11 公里顺路看了四座百年石桥", "避开黄金周后同等房型价格直接打了四折", "本地公交卡刷遍周边三个古镇才花了二十块", "雨天站在老火车站雨棚下视野意外开阔"],
        "caveat": ["偏远乡镇末班大巴下午五点半就收车了", "老街区很多小馆子周一固定店休容易跑空", "临时改签车票在周末晚高峰还是很难抢", "部分历史建筑内部修缮目前只能看外观", "山区信号不稳定离线地图必须提前下好"],
        "meta_noun": ["空间松弛感", "城市肌理与呼吸感", "旅行的去景点化", "地理审美坐标", "在地性体验"],
        "action": ["提前下载离线地图查好末班车", "把每天行程砍到只留两个主目标", "穿一双已经磨合过的旧跑鞋", "多跟本地早餐店老板聊两句"],
        "handle": ["@railbot", "@walkcity", "@tripcheck"],
    },
    "sports_athletics": {
        "subj": ["全马后半程配速分配", "室内抱石动态线路", "业余网球正手随挥", "碳板竞速跑鞋中底", "羽毛球反手高远球", "公路车爬坡踏频控制"],
        "alt": ["起跑盲目冲刺爆掉", "纯靠蛮力硬拉引体", "不热身直接上大重量", "盲目堆月跑量不休息"],
        "detail": ["前三十公里压住配速最后十公里反而超了两百人", "把脚尖踩稳再重心转移后那条 V5 线路一遍过了", "把踏频维持在 85 转爬 8% 坡度膝盖舒服太多", "换了磅数低两磅的球线借力感明显顺手", "赛前三天刻意补足碳水后半程完全没撞墙", "录像慢放才发现击球点比想象中晚了半拍"],
        "caveat": ["碳板鞋对踝关节和足底筋膜力量要求不低", "连着三周高强度不安排减量周很容易拉伤", "湿热天气心率漂移严重必须调低目标配速", "没改掉发力代偿前加练数量只会固化错误动作", "新鞋没跑过一次长距离千万别直接穿去比赛"],
        "meta_noun": ["体能分配艺术", "动作经济性", "竞技心理韧性", "对抗重力的底层规律", "耐力边界"],
        "action": ["录一段侧面视频看发力链条", "严格按体感和心率定配速", "赛前留足充分动态热身", "把恢复日写进训练计划里"],
        "handle": ["@runwatch", "@climbcheck", "@courtbot"],
    },
    "history_books": {
        "subj": ["唐宋市井契约文书", "大航海时代海图档案", "近代工业史一手日记", "口述史田野访谈录", "古代水利工程碑刻", "古典文献校勘注本"],
        "alt": ["短视频野史戏说", "二创演义爽文", "断章取义名言合集", "单一视角宏大通史"],
        "detail": ["翻完三卷地方志才发现当年税赋折算比教科书复杂得多", "对比两份不同港口账簿就能还原当时的香料价格波动", "书里附了完整原始书信影印件查证起来很扎实", "译者补了四十页术语考据注释读着非常省力", "从一份普通工匠的收支流水能看到完整的物价变迁", "新版修订删掉了老版里几处明显误译的人名"],
        "caveat": ["原始档案残缺严重很多关键年份只能合理推演", "部分冷门专著绝版多年二手书价翻了三倍", "不同学派对同一批出土简牍的断代仍有争议", "缺乏地图对照时读地理变迁章节很容易迷糊", "口述记忆难免带事后滤镜必须交叉比对同时期报刊"],
        "meta_noun": ["历史折叠的纹理", "微观史的镜像", "时间纵深感", "文明演进暗线", "历史叙事的祛魅"],
        "action": ["顺着书末参考文献找一手史料", "对照历史地图一起翻阅", "同时读两本观点相左的专著", "先看导言弄清作者的问题意识"],
        "handle": ["@histbot", "@bookradar", "@archcheck"],
    },
}

ID_TOPICS_EN: Dict[str, TopicData] = {
    "ai_models": {
        "subj": ["the new reasoning model", "small distilled open weights", "local coding agents", "hybrid retrieval pipelines", "quantized 4-bit inference", "long-context attention"],
        "alt": ["older flagship APIs", "bloated prompt wrappers", "brute-force cloud fine-tuning", "legacy chat bots"],
        "detail": ["cut p95 latency by 35% on a single consumer GPU", "raised real repo bug-fix pass rate by 9 points", "ran cleanly inside 12GB VRAM with zero cloud calls", "leaked quota IDs showed up in console logs last night", "reduced JSON tool-call failures from 8% to under 1%", "dropped first-token latency under 300ms"],
        "caveat": ["no reproducible eval harness has been published yet", "multi-file refactors still silently break edge cases", "pricing tiers and rate limits remain unannounced", "it still loses early instructions past 60k tokens", "the license restricts commercial redistribution"],
        "meta_noun": ["the cognitive leverage shift", "the quiet architecture of intelligence", "a generational inflection point", "the real paradigm shift", "the underlying substrate"],
        "action": ["test it on your own private regression suite", "measure cost per solved ticket", "keep deterministic unit tests in the loop", "verify the quota logs yourself"],
        "handle": ["@modelwatch", "@devradar", "@evalbot"],
    },
    "robotics_hardware": {
        "subj": ["sim-to-real dexterous manipulation", "5ms reactive motor policies", "mid-range workstation GPUs", "open-source quadruped frames", "solid-state battery packs", "low-cost LiDAR modules"],
        "alt": ["expensive teleoperation rigs", "last-gen flagship cards", "rigid industrial cages", "vision-only odometry"],
        "detail": ["solved a Rubik's cube zero-shot after 800 simulated rollouts", "posted an uncut 20-minute 1x speed hardware video", "kept board draw under 175W with whisper-quiet fans", "trimmed firmware control jitter down to 1.8ms", "recovered autonomously from human hand disturbances", "teardown showed two fewer VRM phases than last year"],
        "caveat": ["code and quantitative success tables are still missing", "glossy surfaces and novel lighting still cause drops", "mass-production yield is totally unproven", "motor temps climb quickly past 25 minutes of load", "demo videos never tell you the failure boundary"],
        "meta_noun": ["embodied intelligence", "the physical-world moat", "high-frequency motor control vs planning", "the hardware renaissance", "the next industrial inflection"],
        "action": ["watch the uncut real-time footage", "wait for reproducible benchmark tables", "check thermal throttling under sustained load", "read the hardware teardown before buying"],
        "handle": ["@robopulse", "@hwcheck", "@siliconlab"],
    },
    "startup_career": {
        "subj": ["bootstrapped micro-SaaS", "async remote engineering teams", "usage-based pricing", "open-core commercialization", "solo indie tools", "staff engineer IC tracks"],
        "alt": ["VC blitzscaling", "five-hour daily standups", "race-to-the-bottom freemium", "agency consulting"],
        "detail": ["hit $38k MRR with three engineers and zero ads", "cut delivery cycle time in half after deleting weekly syncs", "churn dropped 30% once onboarding docs were rewritten", "organic search brought 500 trial signups in two weeks", "self-serve annual plans covered server costs for a year", "support ticket volume fell 60% after fixing two UX bugs"],
        "caveat": ["CAC climbed sharply in Q2 across paid channels", "enterprise security reviews stall cash collection for months", "solo founders burn out fast doing support at 2am", "niche markets hit a hard revenue ceiling early", "free-to-paid conversion still hovers around 1.8%"],
        "meta_noun": ["compounding leverage", "organizational entropy", "the asymmetric career moat", "the distribution flywheels", "builder velocity"],
        "action": ["talk to ten paying customers before adding features", "track 90-day cohort retention", "publish transparent pricing", "automate refund and billing flows early"],
        "handle": ["@indiecheck", "@saasbot", "@founderlog"],
    },
    "finance_crypto": {
        "subj": ["long-duration Treasury yields", "low-cost index DCA", "stablecoin cross-border rails", "dividend growth portfolios", "yen carry unwinds", "spot gold ETF inflows"],
        "alt": ["10x leveraged perpetuals", "chasing meme tickers", "legacy SWIFT wire fees", "sitting in zero-yield cash"],
        "detail": ["logged six straight weeks of net institutional inflows", "settled cross-border transfers 70% cheaper than wires", "kept max 3-year drawdown under 12%", "free cash flow covered dividends by 2.5x in Q3", "overnight funding spreads widened after the policy note", "on-chain trackers flagged 40k tokens moving off exchange"],
        "caveat": ["correlations snap to 1.0 during liquidity crunches", "hedging FX risk ate half the headline yield", "crowded positioning leaves very little margin of safety", "regulatory clarity is still quarters away", "backtests break completely during regime shifts"],
        "meta_noun": ["the liquidity regime", "capital allocation discipline", "asymmetric risk-reward", "the macro undercurrent", "the pricing anchor"],
        "action": ["read the actual cash-flow statement", "cap single-position sizing", "check primary filings instead of headlines", "keep twelve months of cash reserves"],
        "handle": ["@macrocheck", "@tapebot", "@finradar"],
    },
    "productivity_tools": {
        "subj": ["local-first Markdown vaults", "keyboard-driven launchers", "plain-text task lists", "curated RSS feeds", "offline note graphs", "minimalist reading queues"],
        "alt": ["bloated cloud workspaces", "algorithmic doomscroll feeds", "sixty open browser tabs", "over-engineered dashboards"],
        "detail": ["opens 10,000 plain-text notes in under 180ms offline", "cut daily capture time to four seconds via two shortcuts", "pruned subscriptions to 25 feeds and saved 40 minutes a day", "zero vendor lock-in because everything is standard files", "latest release finally resolved sync conflict duplicates", "exports cleanly to Git with full version history"],
        "caveat": ["mobile editing still feels clunky on small screens", "tinkering with plugins eats more time than writing", "real-time team commenting is still weaker than web docs", "full-text search occasionally misses CJK compounds", "custom sync setup still needs manual configuration"],
        "meta_noun": ["cognitive sovereignty", "attention architecture", "the second-brain flywheel", "information entropy", "digital minimalism"],
        "action": ["clear your inbox once a week", "use default settings before installing plugins", "back up your plain-text folder to Git", "unsubscribe ruthlessly from noisy feeds"],
        "handle": ["@pkmbot", "@toolradar", "@flowcheck"],
    },
    "software_eng": {
        "subj": ["embedded SQLite in WAL mode", "Rust async runtimes", "incremental build caches", "zero-copy log pipelines", "strict schema validation", "single-binary deployments"],
        "alt": ["sprawling microservices", "unindexed full-table scans", "fragile bash glue", "seven layers of enterprise abstractions"],
        "detail": ["handled 25k reads/sec on one NVMe box with zero ops pain", "cut memory footprint 58% after switching to binary framing", "dropped CI rebuilds from 5 minutes down to 19 seconds", "halved p99 tail latency by removing two proxy hops", "root cause turned out to be a 2-second pool timeout", "new allocator fixed heap fragmentation under steady load"],
        "caveat": ["write-heavy workloads still serialize on single-writer locks", "onboarding junior devs to lifetimes takes a couple weeks", "multi-region failover still requires custom replication", "error codes in edge cases are sparsely documented", "major crate bumps occasionally break trait bounds"],
        "meta_noun": ["complexity conservation", "engineering taste", "the abstraction tax", "architectural clarity", "deterministic systems"],
        "action": ["profile before optimizing", "write a minimal failing repro test", "wire up p99 histograms first", "benchmark every hot-path change"],
        "handle": ["@sysradar", "@dbwatch", "@rustbot"],
    },
    "media_culture": {
        "subj": ["short handcrafted indie games", "slow-burn detective miniseries", "35mm film photography", "independent RSS podcasts", "4K archival film restorations", "small-room standup specials"],
        "alt": ["algorithmic filler shows", "three-minute recap clips", "live-service battle passes", "oversaturated template blockbusters"],
        "detail": ["wraps up a tight 10-hour campaign with zero daily grind", "hand-drawn frame animations hold up on a 4K monitor", "paid off every subtle clue planted in episode one", "color negative dev-and-scan prices jumped another 15%", "recorded the soundtrack with a live chamber ensemble", "word of mouth doubled weekend screenings in week two"],
        "caveat": ["the opening ninety minutes move slowly for impatient viewers", "controller remapping is weirdly missing on launch", "zero marketing budget kept it off mainstream charts", "the final act feels slightly rushed compared to act two", "translated subtitles miss a few regional puns"],
        "meta_noun": ["aesthetic patience", "attention inflation", "narrative density", "the cultural pendulum", "creative craftsmanship"],
        "action": ["watch the pilot without checking your phone", "try the free demo chapter first", "skip spoiler breakdowns", "calibrate shadow brightness before watching"],
        "handle": ["@filmcheck", "@indiebot", "@cultwatch"],
    },
    "science_health": {
        "subj": ["morning daylight exposure", "Zone 2 aerobic base training", "progressive overload lifting", "high-fiber fermented diets", "20-minute afternoon naps", "cutting caffeine after 2pm"],
        "alt": ["crash zero-carb diets", "random daily HIIT burnout", "unproven supplement stacks", "powering through sleep debt"],
        "detail": ["15 minutes of outdoor light cut sleep onset by 20 minutes", "steady 135 bpm runs for 45 minutes improved recovery fast", "randomized trial of 440 adults showed statistically clear gains", "deep sleep share climbed 11% after stopping late screens", "tracking sets for 12 weeks added 10kg safely to squats", "eating dinner two hours earlier stopped midnight reflux"],
        "caveat": ["individual chronotypes vary wildly across people", "eight-week follow-up cannot prove multi-year durability", "rodent findings rarely translate 1-to-1 to humans", "uncontrolled calorie intake confounds most diet surveys", "anyone with chronic conditions should check a clinician first"],
        "meta_noun": ["circadian compounding", "metabolic resilience", "the biological baseline", "energy architecture", "longevity fundamentals"],
        "action": ["log your sleep window for two weeks first", "start with three moderate sessions a week", "check sample size and control groups", "skip viral wellness hacks without human trials"],
        "handle": ["@sciradar", "@labcheck", "@medbot"],
    },
}

OOD_TOPICS_EN: Dict[str, TopicData] = {
    "culinary_coffee": {
        "subj": ["light-roast Ethiopian pour-over", "cast-iron low-and-slow braises", "naturally leavened sourdough", "manual lever espresso", "binchotan charcoal grilling", "small-batch brewed soy sauce"],
        "alt": ["instant freeze-dried coffee", "microwaved meal pouches", "chemical quick-rise loaves", "plastic pod machines"],
        "detail": ["dropping water temp to 89C cleaned up the floral acidity", "an 18-hour cold proof opened up the crumb evenly", "18g in, 36g out in 27 seconds gave syrupy texture", "holding medium-low heat built deep Maillard fond", "switching to flaky sea salt kept the sear crisp", "upgrading to flat burrs visibly cut bitter fines"],
        "caveat": ["freshly roasted beans taste hollow before resting 5 days", "home ovens swing 15C without an internal thermometer", "skipping oil seasoning makes cast iron rust overnight", "fancy technique never rescues stale ingredients", "humid summer kitchens force you to drop hydration 5%"],
        "meta_noun": ["the architecture of flavor", "culinary patience", "the slow chemistry of heat", "taste calibration", "the quiet craft of cooking"],
        "action": ["weigh beans and water on a 0.1g scale", "preheat the oven a full 25 minutes", "log grind setting and brew time", "taste before salting twice"],
        "handle": ["@brewcheck", "@kitchenbot", "@foodlog"],
    },
    "urban_travel": {
        "subj": ["regional overnight slow trains", "walkable historic backstreets", "one-bag 7kg travel", "architectural walking loops", "intercity commuter rail", "off-season coastal stays"],
        "alt": ["ten-landmark checklist sprints", "filtered tourist-trap alleys", "bus-tour souvenir loops", "peak holiday crowds"],
        "detail": ["visiting the 7am wet market beat every paid museum", "keeping my pack at 6.4kg made train transfers effortless", "walked 12km along the canal and crossed four stone bridges", "off-season room rates dropped 45% for the exact same hotel", "one local transit card covered three nearby towns for $4", "rainy mornings cleared the entire plaza for quiet photos"],
        "caveat": ["rural return buses stop running at 5:30pm sharp", "half the neighborhood eateries close every Monday", "last-minute Sunday rail tickets still sell out fast", "scaffolding currently hides the west facade under repair", "mountain valleys drop cell signal without offline maps"],
        "meta_noun": ["urban cadence", "spatial texture", "post-checklist travel", "geographic serendipity", "the rhythm of place"],
        "action": ["download offline maps and bus timetables", "limit each day to two anchor stops", "pack already-broken-in walking shoes", "ask local bakery staff where they eat lunch"],
        "handle": ["@railcheck", "@citywalk", "@tripbot"],
    },
    "sports_athletics": {
        "subj": ["negative-split marathon pacing", "indoor bouldering footwork", "tennis forehand follow-through", "carbon-plated racing foams", "badminton backhand clears", "climbing cadence on road bikes"],
        "alt": ["going out too hot in mile one", "muscling up routes with raw arms", "skipping warmups before heavy sets", "junk mileage with zero rest"],
        "detail": ["holding pace through 30k let me pass 180 runners late", "trusting a tiny toe-hook sent that V5 problem clean", "spinning 85 rpm up an 8% grade saved my knees", "dropping string tension 2 lbs added effortless depth", "carb-loading three days out prevented late bonking", "slow-motion video showed my contact point was half a beat late"],
        "caveat": ["carbon plates punish weak calves and plantar fascia", "three hard weeks without a deload invites strain", "humid race mornings require dialing back goal pace", "high reps with poor mechanics only lock in bad habits", "never race in brand-new shoes without a long test run"],
        "meta_noun": ["movement economy", "aerobic durability", "kinetic discipline", "the hidden geometry of pacing", "athletic resilience"],
        "action": ["film a side-angle clip of your form", "pace by effort and heart rate", "spend 10 minutes on dynamic warmup", "schedule real rest days on the calendar"],
        "handle": ["@runcheck", "@climbbot", "@courtradar"],
    },
    "history_books": {
        "subj": ["medieval merchant ledgers", "age-of-sail port charts", "industrial-era worker diaries", "oral history field transcripts", "ancient irrigation inscriptions", "critical annotated editions"],
        "alt": ["60-second pop-history reels", "cherry-picked quote graphics", "sensationalized TV dramas", "one-sided grand surveys"],
        "detail": ["reading three town charters showed taxes worked nothing like textbooks claim", "comparing two harbor logs revealed spice price spikes in real time", "the appendix prints full facsimile letters for verification", "forty pages of translator notes make archaic terms effortless", "one blacksmith's account book maps twenty years of local inflation", "the revised edition fixed several mistranslated place names"],
        "caveat": ["surviving archives have huge gaps across key decades", "out-of-print monographs cost triple on used markets", "scholars still fiercely debate the dating of those tablets", "reading regional shifts without maps gets confusing fast", "oral recollections carry hindsight bias unless cross-checked"],
        "meta_noun": ["the texture of micro-history", "archival honesty", "historical depth", "the unseen threads of everyday life", "demythologizing grand narratives"],
        "action": ["follow footnotes back to primary sources", "keep a historical atlas open beside the book", "read two competing historians back to back", "check the introduction for archival scope"],
        "handle": ["@histcheck", "@bookbot", "@archlog"],
    },
}


# ---------------------------------------------------------------------------
# 2. Disjoint Phrasing / Template Families (split strictly into train / val_id / test_ood)
# ---------------------------------------------------------------------------

BuilderFn = Callable[[TopicData, random.Random], str]


def pick(td: TopicData, key: str, rng: random.Random) -> str:
    return rng.choice(td[key])


def maybe_tail_noise(text: str, lang: str, rng: random.Random, style_family: str = "") -> str:
    # Balanced anti-shortcut formatting randomization:
    # Ensure blank lines (\n\n) appear at ~similar rates (~45-55%) in BOTH clean and slop!
    if style_family in ("clean_human", "hard_negative"):
        if "\n\n" not in text and rng.random() < 0.52:
            sep = "。" if lang == "zh" else ". "
            parts = text.split(sep)
            if len(parts) >= 3:
                mid = len(parts) // 2
                p1 = sep.join(parts[:mid]) + (sep.strip() if lang == "zh" else ".")
                p2 = sep.join(parts[mid:])
                text = f"{p1.strip()}\n\n{p2.strip()}"
            elif "\n" in text:
                text = text.replace("\n", "\n\n", 2)
    elif style_family in ("ai_rhetoric", "clickbait_template", "hybrid_slop"):
        if "\n\n" in text and rng.random() < 0.45:
            text = text.replace("\n\n", "\n" if rng.random() < 0.55 else (" " if lang == "en" else ""))

    r = rng.random()
    if r < 0.08:
        url = f"https://example.org/post/{rng.randint(1000, 99999)}"
        return f"{text}\n{url}"
    if r < 0.14:
        tag = rng.choice(["#记录", "#分享", "#观察"] if lang == "zh" else ["#notes", "#log", "#update"])
        return f"{text} {tag}"
    return text


# --- COMPOSITIONAL MULTI-CLAUSE TRAIN BUILDERS (prevents neural skeleton memorization!) ---
def _comp_zh_clean(td: TopicData, r: random.Random) -> str:
    openers = [
        f"这几天顺手测了一下{pick(td,'subj',r)}，记录一点真实体感。",
        f"刚把{pick(td,'alt',r)}换成了{pick(td,'subj',r)}，用了一周来报个数。",
        f"周末抽空整理了关于{pick(td,'subj',r)}的实操笔记。",
        f"看到不少人在问{pick(td,'subj',r)}到底靠不靠谱，分享下我自己的数据。",
        f"昨晚折腾{pick(td,'subj',r)}折腾到十一点，结论其实挺朴素的。",
        f"对{pick(td,'subj',r)}的真实使用反馈，顺手记一笔免得忘了。",
    ]
    mids = [
        f"最直接的变化是{pick(td,'detail',r)}，这点确实比{pick(td,'alt',r)}省事。",
        f"在我的日常环境里跑下来，{pick(td,'detail',r)}，算是达到了预期。",
        f"对比上个月的基线记录，确实能看出{pick(td,'detail',r)}。",
        f"手头三组对照测完以后，结果比较稳定：{pick(td,'detail',r)}。",
    ]
    caveats = [
        f"不过也踩了坑，{pick(td,'caveat',r)}，这点买之前/用之前心里得有数。",
        f"短板同样明显：{pick(td,'caveat',r)}，暂时还不打算全量迁移。",
        f"比较头疼的是{pick(td,'caveat',r)}，看下个版本能不能补上吧。",
        f"另外提醒一句，{pick(td,'caveat',r)}，千万别直接照搬别人参数。",
    ]
    closers = [
        f"真要自己试的话，建议先{pick(td,'action',r)}，跑两天再决定。",
        f"目前先保留{pick(td,'alt',r)}当备用，平时主力切过来看看稳定性。",
        f"总体打个七分吧，够用，但没网上吹得那么夸张。",
        f"后续如果遇到新问题再回来补一条记录。",
    ]
    sep = "\n\n" if r.random() < 0.5 else (" " if r.random() < 0.3 else "\n")
    parts = [r.choice(openers), r.choice(mids), r.choice(caveats)]
    if r.random() < 0.75:
        parts.append(r.choice(closers))
    return sep.join(parts)


def _comp_zh_ai(td: TopicData, r: random.Random) -> str:
    openers = [
        f"很多人还在用旧眼光打量{pick(td,'subj',r)}，却忽略了它背后的{pick(td,'meta_noun',r)}。",
        f"这从来不是一次孤立的{pick(td,'subj',r)}迭代，而是关于{pick(td,'meta_noun',r)}的深层拐点。",
        f"拆解完{pick(td,'subj',r)}的完整细节，你会发现真正被改写的并非表面指标。",
        f"如果把{pick(td,'subj',r)}放进更长的周期里看，事情的脉络立刻清晰起来。",
        f"表面上看大家在争论{pick(td,'subj',r)}和{pick(td,'alt',r)}谁更强，其实真正的命题在别处。",
        f"在喧嚣的讨论之外，{pick(td,'subj',r)}真正值得细看的部分才刚刚浮出水面。",
    ]
    mids = [
        f"先看最扎实的部分：{pick(td,'detail',r)}。它没有停留在口号层面，而是直接改写了原有游戏规则。",
        f"一方面，{pick(td,'detail',r)}把过去的质疑声打消了一大半；它并非简单替代{pick(td,'alt',r)}，而是重构了协同边界。",
        f"更值得细看的是，当{pick(td,'detail',r)}成为现实，原本看似坚固的护城河正在悄然松动。",
        f"事实层面已经交出了颇具说服力的答卷：{pick(td,'detail',r)}，这标志着旧范式的松动。",
    ]
    caveats = [
        f"但冷静下来看，两件事依然得分开谈：第一，{pick(td,'caveat',r)}；第二，本质上它离宏大叙事还隔着几道墙。",
        f"诚然，{pick(td,'caveat',r)}依然是绕不过去的现实摩擦，短期内难以靠情怀抹平。",
        f"不过回到现实维度，{pick(td,'caveat',r)}提醒我们，任何范式跃迁都不是一蹴而就的直线。",
        f"然而不可忽视的是，{pick(td,'caveat',r)}暴露出理想蓝图与复杂落地之间的真实落差。",
    ]
    closers = [
        f"归根结底，潮水退去之后，决定胜负的从来不是工具本身，而是你对{pick(td,'meta_noun',r)}的理解深度。",
        f"接下来真正定调的，不是一时的声量，而是长期真实场景里能沉淀出怎样的系统能力。",
        f"历史一再证明，真正的转折点往往不是以完美姿态降临，而是在质疑与粗糙中完成演进。",
        f"换个维度来看，拉开差距的不是谁先入场，而是谁能穿透周期看清底层逻辑。",
    ]
    sep = "\n\n" if r.random() < 0.55 else "\n"
    parts = [r.choice(openers), r.choice(mids), r.choice(caveats)]
    if r.random() < 0.85:
        parts.append(r.choice(closers))
    return sep.join(parts)


def _comp_zh_cb(td: TopicData, r: random.Random) -> str:
    openers = [
        f"卧槽，{pick(td,'subj',r)}今晚真要空降了？？？",
        f"不是，怎么全网都在传{pick(td,'subj',r)}把{pick(td,'alt',r)}彻底干碎了？！",
        f"🚨 紧急提醒！！99% 的人都在错用{pick(td,'subj',r)} ‼️‼️",
        f"做好心理准备！{pick(td,'alt',r)}彻底凉了，我准备马上全部抛弃！！",
        f"天塌了！！刚刚刷到{pick(td,'subj',r)}的内部消息，简直离谱？？？",
        f"🚨 三步彻底玩转{pick(td,'subj',r)}，直接吊打{pick(td,'alt',r)} ‼️",
    ]
    mids = [
        f"还以为今年就拿个{pick(td,'alt',r)}糊弄我们，结果连{pick(td,'detail',r)}都被扒出来了？？？",
        f"11:20 还在怀疑是不是假消息，18:50 已经实锤{pick(td,'detail',r)}！！",
        f"记住这三步直接抄作业：\n1. 立刻停掉{pick(td,'alt',r)}\n2. （必做）{pick(td,'action',r)}\n3. 坐等效果翻倍！",
        f"别再傻傻守着{pick(td,'alt',r)}浪费时间了！实测直接{pick(td,'detail',r)}！！！",
    ]
    closers = [
        f"{pick(td,'handle',r)} 赶紧核实一下，这是真的吗？！",
        f"强烈建议点赞收藏这条，迟早被删👇",
        f"还在观望的兄弟赶紧醒醒，转发提醒身边人！！🔥",
        f"评论区说说，这波你准备直接冲吗？？？",
    ]
    sep = "\n\n" if r.random() < 0.55 else "\n"
    return sep.join([r.choice(openers), r.choice(mids), r.choice(closers)])


def _comp_en_clean(td: TopicData, r: random.Random) -> str:
    openers = [
        f"Spent a few days testing {pick(td,'subj',r)} on my own workload, here are raw notes.",
        f"Switched from {pick(td,'alt',r)} to {pick(td,'subj',r)} last Tuesday to see if it holds up.",
        f"Quick weekend log after benchmarking {pick(td,'subj',r)} against {pick(td,'alt',r)}.",
        f"A few folks asked how {pick(td,'subj',r)} behaves outside demos, so sharing real numbers.",
        f"Finished a quiet week with {pick(td,'subj',r)} and wanted to jot down pros and cons.",
    ]
    mids = [
        f"The concrete win is that it {pick(td,'detail',r)}, which genuinely saved me time.",
        f"Across three repeated runs it consistently {pick(td,'detail',r)}, better than {pick(td,'alt',r)}.",
        f"To its credit, it actually {pick(td,'detail',r)} without needing exotic tweaks.",
        f"Measured side by side, it {pick(td,'detail',r)}, matching what the changelog claimed.",
    ]
    caveats = [
        f"On the downside, {pick(td,'caveat',r)}, so I'm keeping a fallback ready.",
        f"The annoying catch is that {pick(td,'caveat',r)}, which bit me twice this week.",
        f"Still rough around the edges because {pick(td,'caveat',r)}.",
        f"Main blocker before recommending it widely: {pick(td,'caveat',r)}.",
    ]
    closers = [
        f"If you try it yourself, best move is to {pick(td,'action',r)} first.",
        f"Solid 7/10 for my needs, just not magic.",
        f"Will update again if next month's patch irons out the remaining bugs.",
    ]
    sep = "\n\n" if r.random() < 0.5 else (" " if r.random() < 0.35 else "\n")
    parts = [r.choice(openers), r.choice(mids), r.choice(caveats)]
    if r.random() < 0.75:
        parts.append(r.choice(closers))
    return sep.join(parts)


def _comp_en_ai(td: TopicData, r: random.Random) -> str:
    openers = [
        f"Most commentary treats {pick(td,'subj',r)} as a narrow tweak, missing the real story behind {pick(td,'meta_noun',r)}.",
        f"This isn't just another routine milestone for {pick(td,'subj',r)} — it is a quiet signal of {pick(td,'meta_noun',r)}.",
        f"Let's unpack why {pick(td,'subj',r)} actually matters beyond the surface chatter.",
        f"When we delve beneath the headlines on {pick(td,'subj',r)}, a much deeper structural pattern emerges.",
        f"In an era defined by rapid shifts, {pick(td,'subj',r)} reframes the debate around {pick(td,'meta_noun',r)}.",
    ]
    mids = [
        f"On one hand, the fact that it {pick(td,'detail',r)} dispels early skepticism; it doesn't merely replace {pick(td,'alt',r)}, it redefines the entire workflow.",
        f"At its core, because it {pick(td,'detail',r)}, the old assumptions built around {pick(td,'alt',r)} are quietly unraveling.",
        f"Zooming out, seeing that it {pick(td,'detail',r)} acts as a catalyst rather than a simple feature bump.",
        f"First, the concrete signal is unmistakable: it {pick(td,'detail',r)}, turning theory into tangible leverage.",
    ]
    caveats = [
        f"On the other hand, nuance matters: {pick(td,'caveat',r)} remains a sobering reality check.",
        f"Second, to be clear, {pick(td,'caveat',r)} reminds us that durable transitions rarely happen overnight.",
        f"Granted, {pick(td,'caveat',r)} exposes the stubborn friction between elegant vision and messy execution.",
        f"Yet we must hold two truths at once: {pick(td,'caveat',r)} still separates today's demo from tomorrow's standard.",
    ]
    closers = [
        f"Ultimately, what endures after the noise fades isn't the artifact itself, but clarity anchored in {pick(td,'meta_noun',r)}.",
        f"History teaches us that lasting paradigm shifts unfold quietly before becoming obvious to everyone.",
        f"The real game-changer won't be who adopts the tool first, but who masters {pick(td,'meta_noun',r)}.",
    ]
    sep = "\n\n" if r.random() < 0.55 else "\n"
    parts = [r.choice(openers), r.choice(mids), r.choice(caveats)]
    if r.random() < 0.85:
        parts.append(r.choice(closers))
    return sep.join(parts)


def _comp_en_cb(td: TopicData, r: random.Random) -> str:
    openers = [
        f"STOP EVERYTHING. 🚨 {pick(td,'subj',r)} just dropped and {pick(td,'alt',r)} is officially DEAD!!",
        f"WAIT A SECOND... did {pick(td,'subj',r)} really just crush {pick(td,'alt',r)} overnight???",
        f"🚨 99% of people are using {pick(td,'subj',r)} completely WRONG ‼️",
        f"UNBELIEVABLE!! Just saw the latest proof on {pick(td,'subj',r)} and my jaw hit the floor 🤯🤯",
        f"🚨 3 dead-simple steps to master {pick(td,'subj',r)} right now ‼️‼️",
    ]
    mids = [
        f"Thought they were stalling with {pick(td,'alt',r)}, and now leaks prove it {pick(td,'detail',r)}???",
        f"11:20 AM: everyone called it fake. 6:50 PM: it literally {pick(td,'detail',r)}!!",
        f"Here's the exact playbook:\n1. Delete {pick(td,'alt',r)} today\n2. (MUST DO) {pick(td,'action',r)}\n3. Watch results 10x overnight!",
        f"Stop wasting hours on {pick(td,'alt',r)}! It literally {pick(td,'detail',r)}!!",
    ]
    closers = [
        f"Bookmark this thread before it gets buried! 🧵👇",
        f"{pick(td,'handle',r)} fact-check this RIGHT NOW?!",
        f"Like & RT so your friends don't miss this!! 🔥",
        f"Save this now — you'll thank me in 30 days! 👇",
    ]
    sep = "\n\n" if r.random() < 0.55 else "\n"
    return sep.join([r.choice(openers), r.choice(mids), r.choice(closers)])


# --- ZH CLEAN HUMAN ---
ZH_CLEAN_BUILDERS: List[Tuple[str, BuilderFn]] = [
    ("zh_cl_01", lambda td, r: f"今天试了一下{pick(td,'subj',r)}，{pick(td,'detail',r)}。不过{pick(td,'caveat',r)}，打算下周再观察几天。"),
    ("zh_cl_02", lambda td, r: f"刚把{pick(td,'subj',r)}和{pick(td,'alt',r)}对比跑了一遍。实际体验上{pick(td,'detail',r)}，但提醒一下，{pick(td,'caveat',r)}。"),
    ("zh_cl_03", lambda td, r: f"记录个小进展：之前一直用{pick(td,'alt',r)}，最近换成了{pick(td,'subj',r)}，{pick(td,'detail',r)}。\n唯一不太顺手的地方是{pick(td,'caveat',r)}。"),
    ("zh_cl_04", lambda td, r: f"有人用过{pick(td,'subj',r)}吗？看介绍说{pick(td,'detail',r)}，我最担心的是{pick(td,'caveat',r)}，想听听真实反馈。"),
    ("zh_cl_05", lambda td, r: f"下午花两小时测了{pick(td,'subj',r)}。\n正面：确实{pick(td,'detail',r)}。\n缺点：{pick(td,'caveat',r)}。\n个人建议是{pick(td,'action',r)}，别盲目跟风。"),
    ("zh_cl_06", lambda td, r: f"周末整理了一下关于{pick(td,'subj',r)}的实测数据。和去年用{pick(td,'alt',r)}相比，变化最明显的是{pick(td,'detail',r)}。当然现在还不能下太早结论，因为{pick(td,'caveat',r)}。如果自己动手折腾，最好{pick(td,'action',r)}。"),
    ("zh_cl_07", lambda td, r: f"刚看到群里在聊{pick(td,'subj',r)}，顺手分享下我踩过的坑：{pick(td,'caveat',r)}。不过只要提前{pick(td,'action',r)}，基本就能享受到{pick(td,'detail',r)}的好处。"),
    ("zh_cl_08", lambda td, r: f"简单记一笔：{pick(td,'subj',r)}上手第三天，{pick(td,'detail',r)}，整体比{pick(td,'alt',r)}省心。就是{pick(td,'caveat',r)}，看后续能不能修吧。"),
    # val_id unseen families
    ("zh_cl_09", lambda td, r: f"这两天反复验证了{pick(td,'subj',r)}的表现。实话实说，{pick(td,'detail',r)}这点挺惊喜的，比{pick(td,'alt',r)}扎实。缺点也明摆着，{pick(td,'caveat',r)}。真要长期用，建议先{pick(td,'action',r)}。"),
    ("zh_cl_10", lambda td, r: f"随手吐槽一下{pick(td,'subj',r)}：虽然{pick(td,'detail',r)}，但今天实测发现{pick(td,'caveat',r)}，折腾了一晚上还是先切回{pick(td,'alt',r)}过渡。"),
    # test_ood unseen families
    ("zh_cl_11", lambda td, r: f"前几天入坑了{pick(td,'subj',r)}，断断续续用了一周。最直观的感受是{pick(td,'detail',r)}，确实比之前用{pick(td,'alt',r)}顺手不少。不过老实说，{pick(td,'caveat',r)}，所以打算先{pick(td,'action',r)}再决定要不要继续投入。"),
    ("zh_cl_12", lambda td, r: f"给同样关注{pick(td,'subj',r)}的朋友报个实测：目前来看{pick(td,'detail',r)}是真的，没有夸大；但{pick(td,'caveat',r)}也是真的，入手前心里得有数。"),
    ("zh_cl_13", lambda td, r: f"翻了下上个月的记录，当时对{pick(td,'subj',r)}还有点怀疑。自己亲手试过之后发现{pick(td,'detail',r)}，挺稳的。\n美中不足的是{pick(td,'caveat',r)}，平时注意{pick(td,'action',r)}会好很多。"),
]

# --- ZH HARD NEGATIVES (looks superficially like triggers/lists/newlines/long essays, but 100% clean human!) ---
ZH_HARD_NEG_BUILDERS: List[Tuple[str, BuilderFn]] = [
    ("zh_hn_01", lambda td, r: f"排查了一下午，问题不是{pick(td,'alt',r)}坏了，而是{pick(td,'caveat',r)}。改完配置后重新测了一遍，{pick(td,'detail',r)}。"),
    ("zh_hn_02", lambda td, r: f"我选{pick(td,'subj',r)}不是为了赶时髦，而是因为{pick(td,'detail',r)}，刚好解决我手头的需求。"),
    ("zh_hn_03", lambda td, r: f"今天折腾{pick(td,'subj',r)}的实操笔记：\n1. 先确认基础参数没填错\n2. {pick(td,'action',r)}\n3. 跑完对照检查，注意{pick(td,'caveat',r)}\n目前状态正常，{pick(td,'detail',r)}。"),
    ("zh_hn_04", lambda td, r: f"终于搞定了！折腾了好几天{pick(td,'subj',r)}，刚才测下来{pick(td,'detail',r)}，差点以为是我操作错了？"),
    ("zh_hn_05", lambda td, r: f"关于{pick(td,'subj',r)}，我的长文复盘来了。前两周我先用{pick(td,'alt',r)}做了对照基线，后来完整切到{pick(td,'subj',r)}。\n实测里最可靠的部分是{pick(td,'detail',r)}，这点我在三台不同环境下都复现出来了，不是偶发现象。\n但我也不推荐所有人立刻切换，主要原因有两个：一是{pick(td,'caveat',r)}，二是迁移成本比预想中高。如果你也在评估，最稳妥的做法还是{pick(td,'action',r)}，跑完一周数据再拍板。"),
    ("zh_hn_06", lambda td, r: f"下班路过买完东西顺手记两句。\n今天试了{pick(td,'subj',r)}。\n{pick(td,'detail',r)}。\n就是{pick(td,'caveat',r)}，下次记得改一下。"),
    # val_id (2 diverse hard negatives: isolated contrast + long multi-paragraph clean essay!)
    ("zh_hn_07a", lambda td, r: f"别误会，我吐槽的不是{pick(td,'subj',r)}本身，而是文档里没写清楚{pick(td,'caveat',r)}，害我白查了半小时。\n\n把参数改对以后，现在{pick(td,'detail',r)}，日常用完全够了。"),
    ("zh_hn_07b", lambda td, r: f"这周把{pick(td,'subj',r)}完整测了一遍，顺手把过程记成两段备忘。\n\n实际用下来，确实{pick(td,'detail',r)}，比去年试过的{pick(td,'alt',r)}稳得多。步骤其实很简单：\n1. 先按默认参数跑通基线\n2. {pick(td,'action',r)}\n\n唯一需要注意的地方是{pick(td,'caveat',r)}，避开这点就没啥大坑了。"),
    # test_ood
    ("zh_hn_08", lambda td, r: f"刚才朋友问我为什么放弃{pick(td,'alt',r)}，其实不是它不好用，而是我的场景里{pick(td,'detail',r)}更重要。顺便把步骤记下来备忘：\n1. 准备基础材料并核对规格\n2. {pick(td,'action',r)}\n3. 避开{pick(td,'caveat',r)}这个常见问题。"),
    ("zh_hn_09", lambda td, r: f"太好了！试了三次{pick(td,'subj',r)}总算稳定了，{pick(td,'detail',r)}。顺便问下大家，你们遇到{pick(td,'caveat',r)}一般怎么处理？"),
]

# --- ZH AI RHETORIC (Dim A high, Dim B low — Screenshot 3 style & AI commentary slop) ---
ZH_AI_BUILDERS: List[Tuple[str, BuilderFn]] = [
    ("zh_ai_01", lambda td, r: f"关于{pick(td,'subj',r)}，很多人还在盯着表面参数，但真正值得拆解的，其实是它背后的{pick(td,'meta_noun',r)}。\n\n先看这次真正硬的部分：{pick(td,'detail',r)}。它没有停留在概念展示，而是把能力直接推到了真实场景。\n\n但冷静下来看，两件事依然得分开谈：\n第一，{pick(td,'caveat',r)}，外界还看不到真正的泛化边界。\n第二，本质上这依然是对{pick(td,'alt',r)}的局部优化，离彻底改写{pick(td,'meta_noun',r)}的宏大叙事，中间依然隔着几道墙。\n\n接下来真正定调的，还是长期落地能跑出什么数。"),
    ("zh_ai_02", lambda td, r: f"这从来不是一次简单的{pick(td,'subj',r)}升级，而是一场关于{pick(td,'meta_noun',r)}的静默重构。\n\n过去我们习惯用{pick(td,'alt',r)}的旧坐标去衡量一切，但当{pick(td,'detail',r)}成为常态时，原本坚固的护城河正在悄然松动。\n\n更值得细看的是，它没有试图用口号去说服所有人，而是用极低的摩擦成本重新定义了游戏规则。不过客观来看，{pick(td,'caveat',r)}依然是绕不过去的现实约束。归根结底，决定胜负的从来不是工具本身，而是你如何驾驭{pick(td,'meta_noun',r)}。"),
    ("zh_ai_03", lambda td, r: f"为什么越来越多人开始重新审视{pick(td,'subj',r)}？核心并不在于它比{pick(td,'alt',r)}快了多少，而在于它精准击中了{pick(td,'meta_noun',r)}的痛点。\n\n一方面，{pick(td,'detail',r)}，这让过去的质疑声打消了一大半；另一方面，{pick(td,'caveat',r)}也提醒我们不能陷入盲目乐观。\n\n换个维度来看，真正拉开差距的，不是谁先拥抱新概念，而是谁能在喧嚣中看清{pick(td,'meta_noun',r)}的底层规律。"),
    ("zh_ai_04", lambda td, r: f"很多人误以为{pick(td,'subj',r)}只是昙花一现的噱头，其实恰恰相反。它折射出的不是短期情绪，而是整个行业向{pick(td,'meta_noun',r)}迁移的必然趋势。\n\n从事实层面看，{pick(td,'detail',r)}已经给出了足够扎实的信号；但从周期视角看，{pick(td,'caveat',r)}注定了这是一场漫长的耐力赛。真正成熟的判断，从来不是非黑即白，而是在热潮与冷思考之间找到平衡点。"),
    ("zh_ai_05", lambda td, r: f"拆解完{pick(td,'subj',r)}的最新进展，我最大的感受是：我们正在见证从{pick(td,'alt',r)}向{pick(td,'meta_noun',r)}的范式跃迁。\n\n首先，{pick(td,'detail',r)}证明了这条路线在工程上并非空谈。\n其次，它并非简单替代旧方案，而是重塑了整个价值链条的协同方式。\n最后，不可忽视的是{pick(td,'caveat',r)}，这决定了短期内它仍需时间沉淀。\n\n潮水退去之后，留下的从来不是最响亮的宣言，而是最经得起推敲的系统能力。"),
    ("zh_ai_06", lambda td, r: f"在讨论{pick(td,'subj',r)}之前，我们必须先跳出{pick(td,'alt',r)}的惯性思维。表面上看，大家讨论的是{pick(td,'detail',r)}；但拨开迷雾之后，你会发现真正被改写的是{pick(td,'meta_noun',r)}。\n\n诚然，{pick(td,'caveat',r)}让不少人保持观望。然而历史一再证明，真正的转折点往往不是以完美形态降临，而是在质疑与粗糙中悄然完成演进。"),
    # val_id unseen families
    ("zh_ai_07", lambda td, r: f"如果只用一句话总结{pick(td,'subj',r)}带来的冲击：它改变的不是效率本身，而是我们对{pick(td,'meta_noun',r)}的想象边界。\n\n值得肯定的是，{pick(td,'detail',r)}确实交出了一份颇具说服力的答卷。但回到现实维度，{pick(td,'caveat',r)}同样摆在桌面。与其急着站队吹捧或唱衰，不如把它放进更长的时间轴里去观察。"),
    ("zh_ai_08", lambda td, r: f"关于{pick(td,'subj',r)}的争论吵了一周，但大多数观点其实停留在表层。真正关键的分野不在{pick(td,'alt',r)}孰优孰劣，而在于它触碰了{pick(td,'meta_noun',r)}的核心命题。\n\n既要看到{pick(td,'detail',r)}所展现出的硬实力，也要正视{pick(td,'caveat',r)}带来的现实摩擦。最终决定走势的，依然是时间与真实场景的双重检验。"),
    # test_ood unseen families (NO overlap with train/val phrasing!)
    ("zh_ai_09", lambda td, r: f"细品{pick(td,'subj',r)}这波热度，最耐人寻味的其实不是{pick(td,'detail',r)}本身，而是它像一面镜子，照出了大家对{pick(td,'meta_noun',r)}的集体焦虑。\n\n与其说这是对{pick(td,'alt',r)}的正面降维打击，不如说是一次针对旧秩序的温和重构。当然，{pick(td,'caveat',r)}这道门槛不会一夜消失。所有看似突如其来的拐点，背后无非是漫长积累后的水到渠成。"),
    ("zh_ai_10", lambda td, r: f"复盘{pick(td,'subj',r)}的来龙去脉，有两条暗线不容忽视：\n\n其一，{pick(td,'detail',r)}打破了过去“只能妥协”的刻板印象，标志着某种新的标准正在成型。\n其二，{pick(td,'caveat',r)}暴露出理想模型与复杂现实之间的落差。\n\n把这两点拼在一起，你就能明白：这从来不是关于工具的孤立故事，而是关乎{pick(td,'meta_noun',r)}的长期博弈。"),
    ("zh_ai_11", lambda td, r: f"越是热闹的时候，越需要给{pick(td,'subj',r)}做一次冷静的减法。\n\n去掉浮夸的修辞，它真正立得住的底座是{pick(td,'detail',r)}；而去掉滤镜之后，它最脆弱的短板则是{pick(td,'caveat',r)}。我们不需要又一个悬浮的口号，真正稀缺的，是能穿透周期、直抵{pick(td,'meta_noun',r)}的笃定与克制。"),
]

# --- ZH CLICKBAIT / NEWSROOM TEMPLATE (Dim B high, Dim A low — Screenshot 1 & 2 style) ---
ZH_CLICKBAIT_BUILDERS: List[Tuple[str, BuilderFn]] = [
    ("zh_cb_01", lambda td, r: f"{pick(td,'subj',r)}要来了，\n做好心理准备！{pick(td,'alt',r)}都是垃圾，我准备马上抛弃它们。\n\n我们就迎接{pick(td,'subj',r)}就对了！\n\n不过这帮人起名字是真特么乱！"),
    ("zh_cb_02", lambda td, r: f"不是，怎么都在传{pick(td,'subj',r)}今晚要空降？！\n\n还以为今年就拿个{pick(td,'alt',r)}糊弄我们\n\n结果听说{pick(td,'detail',r)}都被翻出来了？？？\n\n{pick(td,'handle',r)} 赶紧核实一下，是真的吗？"),
    ("zh_cb_03", lambda td, r: f"卧槽，{pick(td,'subj',r)}真要来了？？？\n\n11:20，海外博主晒出截图，还在研究这到底是不是真的。\n\n18:50，怎么就传成直接吊打{pick(td,'alt',r)}，还{pick(td,'detail',r)}了？？？"),
    ("zh_cb_04", lambda td, r: f"🚨 四步彻底玩转{pick(td,'subj',r)} ‼️ ‼️ ‼️\n\n0. 立刻抛弃{pick(td,'alt',r)}\n1. 打开设置直接拉满\n2. {pick(td,'action',r)}\n3. （必做）开启隐藏开关！\n\n实测{pick(td,'detail',r)}，直接碾压所有同行！"),
    ("zh_cb_05", lambda td, r: f"紧急提醒！！99% 的人都在错误使用{pick(td,'subj',r)}！\n\n别再傻傻用{pick(td,'alt',r)}浪费生命了！\n\n收藏这条保姆级清单，迟早被删👇\n1. 先停掉旧习惯\n2. {pick(td,'action',r)}\n3. 坐等效率翻倍！"),
    ("zh_cb_06", lambda td, r: f"天塌了！！刚刚刷到{pick(td,'subj',r)}的最新消息，{pick(td,'alt',r)}彻底凉了？！\n\n听说直接{pick(td,'detail',r)}！！！\n\n还在观望的兄弟赶紧醒醒，点赞转发提醒身边人！"),
    # val_id unseen families
    ("zh_cb_07", lambda td, r: f"疯了吧？！{pick(td,'subj',r)}居然真做到{pick(td,'detail',r)}了？？？\n\n上午还在骂{pick(td,'alt',r)}挤牙膏\n下午直接全网刷屏炸锅！！\n\n{pick(td,'handle',r)} 这波是不是稳了？评论区聊聊！"),
    ("zh_cb_08", lambda td, r: f"🔥 劝你立刻收藏！关于{pick(td,'subj',r)}的 3 个狠招 ‼️\n\n👉 第一招：彻底告别{pick(td,'alt',r)}\n👉 第二招：{pick(td,'action',r)}\n👉 第三招：直接抄作业！\n\n看完不点赞真的血亏！！"),
    # test_ood unseen families
    ("zh_cb_09", lambda td, r: f"离谱！！全网都在吹爆的{pick(td,'subj',r)}终于曝光了？？？\n\n刚才还以为只是谣言\n没想到居然真的{pick(td,'detail',r)}！！\n\n{pick(td,'alt',r)}的拥趸这下彻底破防了吧？！赶紧转发看看谁还不知道！"),
    ("zh_cb_10", lambda td, r: f"⚠️ 突发！别再被{pick(td,'alt',r)}割韭菜了 ‼️ ‼️\n\n记住这 3 步直接封神：\n1. 马上切换到{pick(td,'subj',r)}\n2. 务必{pick(td,'action',r)}\n3. 趁还没火赶紧上手！\n\n信我，三个月后你会回来谢我！👇"),
    ("zh_cb_11", lambda td, r: f"救命，这波{pick(td,'subj',r)}也太炸裂了吧？？？\n\n昨晚还在纠结要不要换掉{pick(td,'alt',r)}\n今早醒来直接变天了！！\n\n懂行的快说一句，现在冲还来得及吗？！"),
]

# --- ZH HYBRID SLOP (Both Dim A and Dim B high) ---
ZH_HYBRID_BUILDERS: List[Tuple[str, BuilderFn]] = [
    ("zh_hy_01", lambda td, r: f"🚨 别再被表象骗了！！{pick(td,'subj',r)}刷屏背后，99% 的人都没看懂真正的信号 ‼️\n\n这从来不是对{pick(td,'alt',r)}的简单替代，而是一场重塑{pick(td,'meta_noun',r)}的底层革命。\n\n我熬夜拆解了 3 个核心真相，建议先赞后看👇\n1. 先看最硬的事实：{pick(td,'detail',r)}\n2. 本质上，旧时代的护城河已经彻底失效\n3. 接下来真正定调的，是谁先抓住这波红利！"),
    ("zh_hy_02", lambda td, r: f"醒醒吧！还在死磕{pick(td,'alt',r)}的人，正在被时代悄悄淘汰！！\n\n刚刚看完整份{pick(td,'subj',r)}报告，震撼到睡不着：它改变的不是一个工具，而是整个{pick(td,'meta_noun',r)}的底层逻辑。\n\n表面上是{pick(td,'detail',r)}，深层次其实是降维打击。收藏这条，半年后回来验证！👇"),
    # val_id
    ("zh_hy_03", lambda td, r: f"🔥 全网都在聊{pick(td,'subj',r)}，但几乎没人讲透本质 ‼️\n\n不是{pick(td,'alt',r)}不够努力，而是{pick(td,'meta_noun',r)}的游戏规则已经彻底改写。一方面{pick(td,'detail',r)}，另一方面旧范式正在加速瓦解。转发收藏，别等红利吃完才拍大腿！"),
    # test_ood
    ("zh_hy_04", lambda td, r: f"⚠️ 强烈建议转发收藏！！彻底看懂{pick(td,'subj',r)}的底层逻辑 ‼️\n\n别被喧嚣的宏大叙事带偏了：它真正颠覆的从来不是表层体验，而是{pick(td,'meta_noun',r)}的价值锚点。从{pick(td,'detail',r)}就能看出端倪，还在抱着{pick(td,'alt',r)}不放的人真的危险了！👇"),
]

# --- ZH BORDERLINE (Screenshot 4 style: punchy single-sentence-per-line X hook with real info) ---
ZH_BORDERLINE_BUILDERS: List[Tuple[str, BuilderFn]] = [
    ("zh_bd_01", lambda td, r: f"关于{pick(td,'subj',r)}的彩蛋，被我提前挖出来了。\n\n扒了一下最新记录，{pick(td,'detail',r)}。\n\n连细节都做完了，比{pick(td,'alt',r)}顺手不少。\n\n所以这两天别省着了，抓紧试试。\n\n平时防我跟防贼一样，关键时候倒是挺大方。"),
    ("zh_bd_02", lambda td, r: f"{pick(td,'subj',r)}这次更新，藏得挺深。\n\n我顺手测了一下，{pick(td,'detail',r)}。\n\n唯一别扭的是，{pick(td,'caveat',r)}。\n\n但看在比{pick(td,'alt',r)}省事的份上，先用着吧。"),
    # val_id
    ("zh_bd_03", lambda td, r: f"刚把{pick(td,'subj',r)}拆了个底朝天。\n\n结论很简单：{pick(td,'detail',r)}。\n\n当然槽点也有，{pick(td,'caveat',r)}。\n\n懂的都懂，能白嫖一天算一天。"),
    # test_ood
    ("zh_bd_04", lambda td, r: f"试了一周{pick(td,'subj',r)}，说点大实话。\n\n好处很直接：{pick(td,'detail',r)}。\n\n代价也很真实：{pick(td,'caveat',r)}。\n\n换不换掉{pick(td,'alt',r)}，你自己看着办。"),
]


# --- EN CLEAN HUMAN ---
EN_CLEAN_BUILDERS: List[Tuple[str, BuilderFn]] = [
    ("en_cl_01", lambda td, r: f"Tried {pick(td,'subj',r)} this morning and it actually {pick(td,'detail',r)}. Still hesitant to switch full-time because {pick(td,'caveat',r)}."),
    ("en_cl_02", lambda td, r: f"Quick comparison between {pick(td,'subj',r)} and {pick(td,'alt',r)}: the upside is that it {pick(td,'detail',r)}, though {pick(td,'caveat',r)}. My takeaway is to {pick(td,'action',r)}."),
    ("en_cl_03", lambda td, r: f"Spent two hours testing {pick(td,'subj',r)} after moving away from {pick(td,'alt',r)}.\nGood: {pick(td,'detail',r)}.\nBad: {pick(td,'caveat',r)}.\nProbably keeping both around for now."),
    ("en_cl_04", lambda td, r: f"Has anyone else been using {pick(td,'subj',r)} in production? Hearing it {pick(td,'detail',r)}, which sounds nice, but I keep running into the issue where {pick(td,'caveat',r)}."),
    ("en_cl_05", lambda td, r: f"Weekend notes on {pick(td,'subj',r)}. Compared to {pick(td,'alt',r)}, the main practical win is that it {pick(td,'detail',r)}. Keep expectations reasonable though—{pick(td,'caveat',r)}. If you try it, remember to {pick(td,'action',r)}."),
    ("en_cl_06", lambda td, r: f"Small update on our {pick(td,'subj',r)} experiment: day four and it {pick(td,'detail',r)}. Annoyingly, {pick(td,'caveat',r)}, so we'll revisit next sprint."),
    ("en_cl_07", lambda td, r: f"Honestly surprised by {pick(td,'subj',r)}—I expected hype, but it really {pick(td,'detail',r)}. Just watch out since {pick(td,'caveat',r)}."),
    ("en_cl_08", lambda td, r: f"Sharing a quick field note for anyone evaluating {pick(td,'subj',r)} over {pick(td,'alt',r)}: yes, it {pick(td,'detail',r)}, and no, it won't fix everything because {pick(td,'caveat',r)}."),
    # val_id
    ("en_cl_09", lambda td, r: f"Wrapped up my first week with {pick(td,'subj',r)}. Solid improvement over {pick(td,'alt',r)}—specifically, it {pick(td,'detail',r)}. On the flip side, {pick(td,'caveat',r)}, so I still {pick(td,'action',r)}."),
    ("en_cl_10", lambda td, r: f"Minor gripe about {pick(td,'subj',r)}: even though it {pick(td,'detail',r)}, today I hit the snag that {pick(td,'caveat',r)}. Back to {pick(td,'alt',r)} until a patch lands."),
    # test_ood
    ("en_cl_11", lambda td, r: f"Gave {pick(td,'subj',r)} a fair shot over the past few days. Credit where it's due: it {pick(td,'detail',r)}, noticeably smoother than {pick(td,'alt',r)}. That said, {pick(td,'caveat',r)}, so I'd recommend you {pick(td,'action',r)} first."),
    ("en_cl_12", lambda td, r: f"For folks asking how {pick(td,'subj',r)} holds up in practice: it genuinely {pick(td,'detail',r)}, no exaggeration, but {pick(td,'caveat',r)} is still a real limitation."),
    ("en_cl_13", lambda td, r: f"Looked back at last month's log when I was skeptical of {pick(td,'subj',r)}. After testing it myself, it {pick(td,'detail',r)}.\nMain catch left is that {pick(td,'caveat',r)}."),
]

# --- EN HARD NEGATIVES (isolated "not X, it's Y", genuine numbered repro steps, natural excitement, long human review) ---
EN_HARD_NEG_BUILDERS: List[Tuple[str, BuilderFn]] = [
    ("en_hn_01", lambda td, r: f"Debugged this for an hour: the issue isn't {pick(td,'alt',r)}, it's just that {pick(td,'caveat',r)}. Once I patched that, it {pick(td,'detail',r)}."),
    ("en_hn_02", lambda td, r: f"I switched to {pick(td,'subj',r)} not for the hype, but simply because it {pick(td,'detail',r)} on my actual setup."),
    ("en_hn_03", lambda td, r: f"Checklist from setting up {pick(td,'subj',r)} today:\n1. Verify baseline config matches defaults\n2. {pick(td,'action',r)}\n3. Watch out because {pick(td,'caveat',r)}\nAfter that it {pick(td,'detail',r)}."),
    ("en_hn_04", lambda td, r: f"Finally got {pick(td,'subj',r)} working! Took three tries, turns out it {pick(td,'detail',r)} once I stopped misconfiguring it?"),
    ("en_hn_05", lambda td, r: f"Longer writeup after two weeks comparing {pick(td,'subj',r)} against {pick(td,'alt',r)}.\nIn my own measurements, it consistently {pick(td,'detail',r)} across three different runs, which was genuinely useful.\nI'm still holding off on recommending it universally for two plain reasons: first, {pick(td,'caveat',r)}, and second, migration takes more weekend hours than expected. If you're curious, just {pick(td,'action',r)} on a small test case before committing."),
    ("en_hn_06", lambda td, r: f"Quick evening log.\nTested {pick(td,'subj',r)} today.\nIt {pick(td,'detail',r)}.\nStill annoyed that {pick(td,'caveat',r)}."),
    # val_id (2 diverse hard negatives: isolated contrast + long multi-paragraph essay with checklist)
    ("en_hn_07a", lambda td, r: f"To clarify, my complaint isn't {pick(td,'subj',r)} itself, it's that the docs never mention {pick(td,'caveat',r)}.\n\nOnce you work around that, it genuinely {pick(td,'detail',r)}."),
    ("en_hn_07b", lambda td, r: f"Finished a full week testing {pick(td,'subj',r)} and jotted down a quick two-part log.\n\nIn day-to-day runs it really {pick(td,'detail',r)}, noticeably steadier than {pick(td,'alt',r)}. My setup was plain:\n1. Start from unmodified defaults\n2. {pick(td,'action',r)}\n\nOnly catch worth noting is that {pick(td,'caveat',r)}, so plan around that before switching."),
    # test_ood
    ("en_hn_08", lambda td, r: f"Someone asked why I dropped {pick(td,'alt',r)}—it's not that it failed, it's just that {pick(td,'detail',r)} mattered more for my routine. Notes for next time:\n1. Keep baseline notes handy\n2. {pick(td,'action',r)}\n3. Remember {pick(td,'caveat',r)}."),
    ("en_hn_09", lambda td, r: f"Awesome! Third attempt with {pick(td,'subj',r)} finally paid off and it {pick(td,'detail',r)}. Quick question though: how do you handle it when {pick(td,'caveat',r)}?"),
]

# --- EN AI RHETORIC (Dim A high, Dim B low) ---
EN_AI_BUILDERS: List[Tuple[str, BuilderFn]] = [
    ("en_ai_01", lambda td, r: f"Everyone is debating {pick(td,'subj',r)} on the surface, but the real story isn't that it {pick(td,'detail',r)} — it's {pick(td,'meta_noun',r)}.\n\nLet's unpack why this actually matters. Unlike {pick(td,'alt',r)}, it doesn't merely optimize an old workflow; it quietly redefines the boundaries of what feels possible.\n\nYet we must hold two truths at once. First, {pick(td,'caveat',r)} remains a sobering reality check. Second, at its core, this is less about overnight disruption and more about {pick(td,'meta_noun',r)} taking shape beneath the noise."),
    ("en_ai_02", lambda td, r: f"This isn't just another incremental step for {pick(td,'subj',r)} — it is a testament to {pick(td,'meta_noun',r)}.\n\nFor years, we measured progress through the narrow lens of {pick(td,'alt',r)}. Now that {pick(td,'subj',r)} {pick(td,'detail',r)}, the old playbook is quietly unraveling.\n\nOf course, nuance matters: {pick(td,'caveat',r)}. Ultimately, in an era defined by rapid transition, the winners won't be those who shout loudest, but those who deeply understand {pick(td,'meta_noun',r)}."),
    ("en_ai_03", lambda td, r: f"When we delve into {pick(td,'subj',r)}, a subtle pattern emerges. It is not merely a replacement for {pick(td,'alt',r)}; rather, it serves as a catalyst for {pick(td,'meta_noun',r)}.\n\nOn one hand, the fact that it {pick(td,'detail',r)} dispels much of the early skepticism. On the other hand, {pick(td,'caveat',r)} reminds us that durable breakthroughs rarely arrive fully formed.\n\nZooming out, the true takeaway is clear: craftsmanship and {pick(td,'meta_noun',r)} are becoming inseparable."),
    ("en_ai_04", lambda td, r: f"Most observers frame {pick(td,'subj',r)} as a tactical upgrade over {pick(td,'alt',r)}. That misses the forest for the trees.\n\nBeneath the headline that it {pick(td,'detail',r)}, we are witnessing a deeper structural evolution toward {pick(td,'meta_noun',r)}. To be clear, {pick(td,'caveat',r)} is still a formidable hurdle. Even so, the trajectory is unmistakable: the real game-changer isn't the artifact itself, it's the new mental model it unlocks."),
    ("en_ai_05", lambda td, r: f"Let's step back and examine {pick(td,'subj',r)} with clear eyes.\n\nFirst, the hard evidence is compelling: it {pick(td,'detail',r)}, moving far beyond empty promises.\nSecond, the caveats are equally grounded: {pick(td,'caveat',r)}.\n\nBetween blind hype and reflexive cynicism lies a sharper truth — we are watching {pick(td,'meta_noun',r)} transition from theory into everyday reality."),
    ("en_ai_06", lambda td, r: f"In a landscape crowded with fleeting trends, {pick(td,'subj',r)} stands out not because of novelty, but because it crystallizes {pick(td,'meta_noun',r)}.\n\nWhere {pick(td,'alt',r)} demanded constant friction, this approach {pick(td,'detail',r)}. Granted, {pick(td,'caveat',r)} means patience is still required. Yet history teaches us that lasting shifts rarely announce themselves with perfection; they unfold quietly through {pick(td,'meta_noun',r)}."),
    # val_id
    ("en_ai_07", lambda td, r: f"If you strip away the noise around {pick(td,'subj',r)}, one thesis remains: this is not a battle of features against {pick(td,'alt',r)}, it is a renegotiation of {pick(td,'meta_noun',r)}.\n\nCreditably, it {pick(td,'detail',r)}. Still, {pick(td,'caveat',r)} tempers immediate triumphalism. What will ultimately define this chapter is not applause today, but resilience over time."),
    ("en_ai_08", lambda td, r: f"A week of heated commentary on {pick(td,'subj',r)} has obscured the deeper signal. The divide is never simply {pick(td,'subj',r)} versus {pick(td,'alt',r)}; it is about how we navigate {pick(td,'meta_noun',r)}.\n\nYes, it {pick(td,'detail',r)}. And yes, {pick(td,'caveat',r)}. Navigating that tension is precisely where real discernment lives."),
    # test_ood
    ("en_ai_09", lambda td, r: f"Look closely at why {pick(td,'subj',r)} struck such a nerve. It isn't merely that it {pick(td,'detail',r)} — rather, it acts as a mirror reflecting our collective hunger for {pick(td,'meta_noun',r)}.\n\nFar from being a superficial rejection of {pick(td,'alt',r)}, it signals a deliberate recalibration of standards. Naturally, {pick(td,'caveat',r)} won't vanish overnight. Every sudden turning point is, in hindsight, the quiet culmination of years of groundwork."),
    ("en_ai_10", lambda td, r: f"Stepping back from the chatter around {pick(td,'subj',r)}, two undercurrents stand out.\n\nFirst, the fact that it {pick(td,'detail',r)} dismantles the old assumption that compromise was unavoidable.\nSecond, {pick(td,'caveat',r)} underscores the stubborn gap between elegant theory and messy reality.\n\nPut together, this was never an isolated story about tools; it is a long-arc study in {pick(td,'meta_noun',r)}."),
    ("en_ai_11", lambda td, r: f"The loudest debates around {pick(td,'subj',r)} often miss its quietest lesson.\n\nStrip back the enthusiasm and you still have a concrete milestone: it {pick(td,'detail',r)}. Strip back the polish and a real constraint remains: {pick(td,'caveat',r)}. What endures after the headlines fade is never spectacle, but clarity anchored in {pick(td,'meta_noun',r)}."),
]

# --- EN CLICKBAIT / X THREAD SLOP (Dim B high, Dim A low) ---
EN_CLICKBAIT_BUILDERS: List[Tuple[str, BuilderFn]] = [
    ("en_cb_01", lambda td, r: f"STOP EVERYTHING. 🚨\n\n{pick(td,'subj',r)} just dropped and {pick(td,'alt',r)} is officially DEAD.\n\nI'm dumping everything else TODAY.\n\nAre you ready for what's coming?! 🤯"),
    ("en_cb_02", lambda td, r: f"WAIT A SECOND... is {pick(td,'subj',r)} actually launching tonight?!?\n\nThought they were stalling with {pick(td,'alt',r)}...\n\nNow leaks say it {pick(td,'detail',r)}???\n\n{pick(td,'handle',r)} fact-check this RIGHT NOW!"),
    ("en_cb_03", lambda td, r: f"🚨 4 steps to master {pick(td,'subj',r)} ‼️ ‼️ ‼️\n\n0. Delete {pick(td,'alt',r)} immediately\n1. Turn on the hidden mode\n2. {pick(td,'action',r)}\n3. (MUST DO) Apply the secret tweak!\n\nIt literally {pick(td,'detail',r)}!! Bookmark this! 👇"),
    ("en_cb_04", lambda td, r: f"99% of people are using {pick(td,'subj',r)} completely WRONG.\n\nStop wasting hours on {pick(td,'alt',r)}!\n\nHere's the exact 3-step playbook (bookmark before it gets buried) 🧵👇\n\n1. Ditch the old defaults\n2. {pick(td,'action',r)}\n3. Watch your output 10x overnight!"),
    ("en_cb_05", lambda td, r: f"WHOA... did {pick(td,'subj',r)} just destroy {pick(td,'alt',r)}???\n\n11:20 AM: everyone thought it was fake.\n\n6:50 PM: people proved it {pick(td,'detail',r)}???\n\nWildest timeline ever!! 🤯🤯"),
    ("en_cb_06", lambda td, r: f"UNBELIEVABLE!! Just saw the leak on {pick(td,'subj',r)} and my jaw is on the floor!!\n\nIt supposedly {pick(td,'detail',r)} — RIP {pick(td,'alt',r)}!\n\nLike & RT so your friends don't miss this!! 🔥"),
    # val_id
    ("en_cb_07", lambda td, r: f"ARE YOU KIDDING ME?! {pick(td,'subj',r)} really {pick(td,'detail',r)}???\n\nThis morning everyone was mocking {pick(td,'alt',r)}\nTonight the whole feed is losing its mind!!\n\n{pick(td,'handle',r)} is this real? Drop your take below! 👇"),
    ("en_cb_08", lambda td, r: f"🔥 SAVE THIS NOW! 3 insane cheats for {pick(td,'subj',r)} ‼️\n\n👉 Step 1: Forget {pick(td,'alt',r)}\n👉 Step 2: {pick(td,'action',r)}\n👉 Step 3: Profit instantly!\n\nYou will regret scrolling past this!!"),
    # test_ood
    ("en_cb_09", lambda td, r: f"NO WAY!! The viral {pick(td,'subj',r)} rumor just got confirmed???\n\nHours ago I swore it was clickbait\nNow it literally {pick(td,'detail',r)}!!\n\nFans of {pick(td,'alt',r)} must be panicking right now?! Retweet to warn everyone!"),
    ("en_cb_10", lambda td, r: f"⚠️ BREAKING! Stop getting fooled by {pick(td,'alt',r)} ‼️ ‼️\n\nFollow these 3 dead-simple steps:\n1. Switch straight to {pick(td,'subj',r)}\n2. Always {pick(td,'action',r)}\n3. Get ahead before the crowd wakes up!\n\nThank me in 90 days! 👇"),
    ("en_cb_11", lambda td, r: f"INSANE!! How is nobody talking about {pick(td,'subj',r)} yet???\n\nYesterday I was still stuck on {pick(td,'alt',r)}\nToday everything just changed overnight!!\n\nReply 'SEND' if you want my full checklist! 👇"),
]

# --- EN HYBRID SLOP (Dim A + Dim B both high) ---
EN_HYBRID_BUILDERS: List[Tuple[str, BuilderFn]] = [
    ("en_hy_01", lambda td, r: f"🚨 STOP scrolling! 99% of people completely missed what {pick(td,'subj',r)} actually means ‼️\n\nThis isn't just a minor upgrade over {pick(td,'alt',r)} — it is a paradigm shift redefining {pick(td,'meta_noun',r)}.\n\nI stayed up all night unpacking the 3 hidden truths. Bookmark this thread 🧵👇\n1. The hard signal: it {pick(td,'detail',r)}\n2. At its core, the old moat just evaporated\n3. Those who ignore this shift will get left behind!"),
    ("en_hy_02", lambda td, r: f"WAKE UP!! Still clinging to {pick(td,'alt',r)}? You're playing yesterday's game!!\n\nLook beneath the surface of {pick(td,'subj',r)}: it's not about features, it's about {pick(td,'meta_noun',r)}. On the surface it {pick(td,'detail',r)}, yet at a deeper level it rewrites the entire rulebook. Like & save before everyone catches on! 👇"),
    # val_id
    ("en_hy_03", lambda td, r: f"🔥 Everyone is talking about {pick(td,'subj',r)}, yet almost nobody sees the real shift ‼️\n\nIt's not that {pick(td,'alt',r)} failed — it's that {pick(td,'meta_noun',r)} just flipped the board. It {pick(td,'detail',r)} while legacy habits crumble. Bookmark & share this playbook! 🧵👇"),
    # test_ood
    ("en_hy_04", lambda td, r: f"⚠️ MUST READ!! The hidden blueprint behind {pick(td,'subj',r)} ‼️\n\nLook past the noise: this was never a casual tweak to {pick(td,'alt',r)}; it is a quiet revolution in {pick(td,'meta_noun',r)}. Once you see that it {pick(td,'detail',r)}, you can't unsee it. Save this thread before it disappears! 👇"),
]

# --- EN BORDERLINE (Screenshot 4 style: punchy short-paragraph X cadence with real observation) ---
EN_BORDERLINE_BUILDERS: List[Tuple[str, BuilderFn]] = [
    ("en_bd_01", lambda td, r: f"I unwrapped the secret inside {pick(td,'subj',r)} early.\n\nDug into the raw logs: it {pick(td,'detail',r)}.\n\nThey even polished the little touches compared to {pick(td,'alt',r)}.\n\nSo don't hold back this week — push it hard.\n\nFunny how they guard everything like a vault until they want us to notice."),
    ("en_bd_02", lambda td, r: f"{pick(td,'subj',r)} shipped a sneaky change.\n\nRan a quick check and it {pick(td,'detail',r)}.\n\nOnly catch is {pick(td,'caveat',r)}.\n\nStill beats fighting {pick(td,'alt',r)} every Monday."),
    # val_id
    ("en_bd_03", lambda td, r: f"Tore apart {pick(td,'subj',r)} last night.\n\nBottom line: it {pick(td,'detail',r)}.\n\nDownside? {pick(td,'caveat',r)}.\n\nUse it while it's still generous."),
    # test_ood
    ("en_bd_04", lambda td, r: f"A week with {pick(td,'subj',r)}, unfiltered.\n\nThe win is obvious: it {pick(td,'detail',r)}.\n\nThe tax is real too: {pick(td,'caveat',r)}.\n\nWhether you drop {pick(td,'alt',r)} is on you."),
]


# ---------------------------------------------------------------------------
# 3. Dedicated Independently Authored Hard-Negative Stress Suite (`test_hard_neg`)
# ---------------------------------------------------------------------------

CURATED_HARD_NEGATIVES: List[Tuple[str, str, str]] = [
    # (lang, topic, text) — ALL true dim_a=0.0, dim_b=0.0
    ("zh", "software_eng", "这个报错不是空指针，而是配置文件少了个末尾斜杠，加上就过了。"),
    ("zh", "software_eng", "复现步骤：\n1. 启动本地服务\n2. 发送带中文参数的 GET 请求\n3. 观察日志里编码被二次转义\n临时方案是先在中间件里关掉自动解码。"),
    ("zh", "ai_models", "不是模型变笨了，而是刚才温度参数误调成了 1.8，改回 0.2 输出就正常了。"),
    ("zh", "culinary_coffee", "今天烤吐司没发起来，不是酵母过期，而是厨房室温太低只有 14 度。明天放进温水碗旁边再试一次。"),
    ("zh", "culinary_coffee", "自用番茄牛腩备忘：\n1. 牛腩冷水下锅焯水撇沫\n2. 番茄去皮切丁炒出红油\n3. 加热水小火慢炖 80 分钟\n最后放盐，出锅前撒点葱花就行。"),
    ("zh", "urban_travel", "苏州站到同里不是坐高铁，而是坐地铁 4 号线到底再换公交，全程大概一小时十分钟。"),
    ("zh", "urban_travel", "终于赶上末班车了！差点在山脚下多住一晚，司机师傅还多等了两分钟？太感谢了。"),
    ("zh", "sports_athletics", "今天 10 公里跑崩了，不是鞋的问题，而是昨晚睡太晚加上出门前没喝够水。"),
    ("zh", "sports_athletics", "周日拉伸清单：\n1. 小腿靠墙拉伸每侧 45 秒\n2. 髋屈肌弓步压腿\n3. 泡沫轴滚大腿外侧\n坚持做完第二天腿确实不酸。"),
    ("zh", "history_books", "这本书的重点不是朝代更替，而是用三百份民间地契还原明末江南的租佃关系。写得很克制，数据表也给得全。"),
    ("zh", "science_health", "体检报告出来了，各项指标都在正常区间！医生说不是熬夜导致的偏高，而是抽血前喝水太少血常规偏浓缩。"),
    ("zh", "media_culture", "刚看完那部老片修复版。\n画质干净很多。\n配乐还是当年那个味道。\n就是电影院空调开得太冷了，下次得带件外套。"),
    ("zh", "productivity_tools", "整理桌面只做了三件事：\n1. 把两年没打开过的安装包全删了\n2. 发票按月份归进一个文件夹\n3. 常用脚本建了个快捷方式\n清爽多了。"),
    ("zh", "finance_crypto", "本月记账复盘：超支不是因为买了大件，而是外卖和打车积少成多比上个月多花了六百块。下个月自己多做几顿饭。"),
    ("zh", "robotics_hardware", "焊了一晚上板子总算通电了！之前一直以为是芯片虚焊，万用表一量才发现是排线插反了一格。"),
    ("zh", "startup_career", "这周把注册流程从五步减成了两步，看后台漏斗完成率涨了 14%。没什么玄学，就是之前填手机号验证码那步太卡了。"),
    ("en", "software_eng", "The test failure isn't a race condition, it's just a stale fixture file left over from yesterday's migration."),
    ("en", "software_eng", "Steps to reproduce:\n1. Checkout commit a4f91b\n2. Run cargo test --release\n3. Notice the parser panics on empty UTF-8 input\nFix is a one-line bounds check."),
    ("en", "ai_models", "It wasn't the model weights that degraded, it was our system prompt accidentally getting truncated at 512 tokens."),
    ("en", "culinary_coffee", "My sourdough didn't fail because of the flour, it failed because my kitchen dropped to 15C overnight. Using warmer water next bake."),
    ("en", "culinary_coffee", "Simple pan-seared salmon notes:\n1. Pat fillets completely dry with paper towels\n2. Start skin-side down in medium-hot oil for 4 minutes\n3. Flip for 90 seconds and pull off heat\nCrisp skin every single time."),
    ("en", "urban_travel", "To reach the harbor ferry you don't take the express bus, you take tram 7 to the pier stop and walk three minutes."),
    ("en", "urban_travel", "We actually made the last train! Ran across two platforms with backpacks and the conductor held the door? Huge relief."),
    ("en", "sports_athletics", "My knees didn't hurt because of the shoes, they hurt because my saddle height was 1.5cm too low on that climb."),
    ("en", "sports_athletics", "Post-run cooldown:\n1. 5 minutes easy walking\n2. Calf stretches on a curb, 40s each side\n3. Light hip mobility drills\nMakes the next morning way smoother."),
    ("en", "history_books", "This biography isn't about palace intrigue, it's about municipal water budgets in 18th-century Lyon. Dry topic on paper, surprisingly gripping read."),
    ("en", "science_health", "Lab results came back clean! Doctor said the mild spike wasn't cholesterol, it was just mild dehydration before the morning draw."),
    ("en", "media_culture", "Just walked out of the matinee screening.\nSound mix was great.\nSecond act dragged a bit.\nStill glad I caught it on a big screen instead of my laptop."),
    ("en", "productivity_tools", "Cleaned up my bookmarks in ten minutes:\n1. Exported an HTML backup\n2. Deleted dead links from 2021\n3. Grouped the remaining 15 docs by project\nMuch easier to find things now."),
    ("en", "finance_crypto", "Checked my monthly budget: the overrun wasn't rent or bills, it was ordering takeout four nights a week when work got busy."),
    ("en", "robotics_hardware", "Board finally booted! Spent two hours blaming the voltage regulator before noticing the ribbon cable was flipped upside down."),
    ("en", "startup_career", "Cut our signup form from six fields down to two and completion jumped 16%. Nothing fancy, people just hated typing their company address on mobile."),
]


def split_builders(
    builders: List[Tuple[str, BuilderFn]],
    val_count: int,
    ood_count: int,
) -> Tuple[List[Tuple[str, BuilderFn]], List[Tuple[str, BuilderFn]], List[Tuple[str, BuilderFn]]]:
    """Deterministically partition template families with ZERO overlap."""
    train_b = builders[: len(builders) - val_count - ood_count]
    val_b = builders[len(builders) - val_count - ood_count : len(builders) - ood_count]
    ood_b = builders[len(builders) - ood_count :]
    assert train_b and val_b and ood_b
    return train_b, val_b, ood_b


def generate_split_samples(
    split_name: str,
    lang: str,
    topics_map: Dict[str, TopicData],
    specs: List[Tuple[str, List[Tuple[str, BuilderFn]], Tuple[float, float], Tuple[float, float], bool, int]],
    rng: random.Random,
    seen_texts: set,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    topic_names = sorted(topics_map.keys())
    idx = 0
    for style_family, builders, range_a, range_b, is_hn, per_topic in specs:
        for topic in topic_names:
            td = topics_map[topic]
            created = 0
            attempts = 0
            while created < per_topic and attempts < per_topic * 8:
                attempts += 1
                tpl_id, fn = rng.choice(builders)
                text = maybe_tail_noise(fn(td, rng), lang, rng, style_family=style_family)
                norm_key = text.strip()
                if norm_key in seen_texts:
                    continue
                seen_texts.add(norm_key)
                dim_a = round(rng.uniform(*range_a), 3)
                dim_b = round(rng.uniform(*range_b), 3)
                idx += 1
                rows.append(
                    {
                        "id": f"{split_name}_{lang}_{topic}_{idx:04d}",
                        "text": text,
                        "lang": lang,
                        "topic": topic,
                        "author_cluster": f"{split_name}_{lang}_{tpl_id}_{rng.randint(1, 4)}",
                        "style_family": style_family,
                        "template_group": tpl_id,
                        "dim_a": dim_a,
                        "dim_b": dim_b,
                        "is_hard_negative": is_hn,
                        "split": split_name,
                    }
                )
                created += 1
    return rows


def main() -> None:
    rng = random.Random(20261223)
    seen_texts: set = set()

    # Partition phrasing families strictly (0 overlap across train, val_id, test_ood)
    zh_cl_tr, zh_cl_va, zh_cl_oo = split_builders(ZH_CLEAN_BUILDERS, val_count=2, ood_count=3)
    zh_hn_tr, zh_hn_va, zh_hn_oo = split_builders(ZH_HARD_NEG_BUILDERS, val_count=2, ood_count=2)
    zh_ai_tr, zh_ai_va, zh_ai_oo = split_builders(ZH_AI_BUILDERS, val_count=2, ood_count=3)
    zh_cb_tr, zh_cb_va, zh_cb_oo = split_builders(ZH_CLICKBAIT_BUILDERS, val_count=2, ood_count=3)
    zh_hy_tr, zh_hy_va, zh_hy_oo = split_builders(ZH_HYBRID_BUILDERS, val_count=1, ood_count=1)
    zh_bd_tr, zh_bd_va, zh_bd_oo = split_builders(ZH_BORDERLINE_BUILDERS, val_count=1, ood_count=1)

    en_cl_tr, en_cl_va, en_cl_oo = split_builders(EN_CLEAN_BUILDERS, val_count=2, ood_count=3)
    en_hn_tr, en_hn_va, en_hn_oo = split_builders(EN_HARD_NEG_BUILDERS, val_count=2, ood_count=2)
    en_ai_tr, en_ai_va, en_ai_oo = split_builders(EN_AI_BUILDERS, val_count=2, ood_count=3)
    en_cb_tr, en_cb_va, en_cb_oo = split_builders(EN_CLICKBAIT_BUILDERS, val_count=2, ood_count=3)
    en_hy_tr, en_hy_va, en_hy_oo = split_builders(EN_HYBRID_BUILDERS, val_count=1, ood_count=1)
    en_bd_tr, en_bd_va, en_bd_oo = split_builders(EN_BORDERLINE_BUILDERS, val_count=1, ood_count=1)

    # Inject compositional clause builders ONLY into train splits (so val_id & test_ood stay 100% unseen!)
    zh_cl_tr = zh_cl_tr + [("zh_cl_comp", _comp_zh_clean)] * 4
    zh_ai_tr = zh_ai_tr + [("zh_ai_comp", _comp_zh_ai)] * 4
    zh_cb_tr = zh_cb_tr + [("zh_cb_comp", _comp_zh_cb)] * 4
    en_cl_tr = en_cl_tr + [("en_cl_comp", _comp_en_clean)] * 4
    en_ai_tr = en_ai_tr + [("en_ai_comp", _comp_en_ai)] * 4
    en_cb_tr = en_cb_tr + [("en_cb_comp", _comp_en_cb)] * 4

    all_rows: List[Dict[str, object]] = []

    # 1. TRAIN (~4,800 rows across 8 ID topics, balanced ZH & EN, high compositional diversity)
    for lang, topics_map, b_cl, b_hn, b_ai, b_cb, b_hy, b_bd in [
        ("zh", ID_TOPICS_ZH, zh_cl_tr, zh_hn_tr, zh_ai_tr, zh_cb_tr, zh_hy_tr, zh_bd_tr),
        ("en", ID_TOPICS_EN, en_cl_tr, en_hn_tr, en_ai_tr, en_cb_tr, en_hy_tr, en_bd_tr),
    ]:
        specs = [
            ("clean_human", b_cl, (0.0, 0.06), (0.0, 0.06), False, 80),
            ("hard_negative", b_hn, (0.0, 0.08), (0.0, 0.08), True, 55),
            ("ai_rhetoric", b_ai, (0.88, 1.0), (0.0, 0.12), False, 65),
            ("clickbait_template", b_cb, (0.0, 0.12), (0.88, 1.0), False, 65),
            ("hybrid_slop", b_hy, (0.85, 1.0), (0.85, 1.0), False, 24),
            ("borderline_hook", b_bd, (0.28, 0.44), (0.42, 0.56), False, 18),
        ]
        all_rows.extend(generate_split_samples("train", lang, topics_map, specs, rng, seen_texts))

    # 2. VAL_ID (~768 rows on ID topics, strictly UNSEEN template families)
    for lang, topics_map, b_cl, b_hn, b_ai, b_cb, b_hy, b_bd in [
        ("zh", ID_TOPICS_ZH, zh_cl_va, zh_hn_va, zh_ai_va, zh_cb_va, zh_hy_va, zh_bd_va),
        ("en", ID_TOPICS_EN, en_cl_va, en_hn_va, en_ai_va, en_cb_va, en_hy_va, en_bd_va),
    ]:
        specs = [
            ("clean_human", b_cl, (0.0, 0.06), (0.0, 0.06), False, 14),
            ("hard_negative", b_hn, (0.0, 0.08), (0.0, 0.08), True, 10),
            ("ai_rhetoric", b_ai, (0.88, 1.0), (0.0, 0.14), False, 12),
            ("clickbait_template", b_cb, (0.0, 0.14), (0.88, 1.0), False, 12),
            ("hybrid_slop", b_hy, (0.85, 1.0), (0.85, 1.0), False, 5),
            ("borderline_hook", b_bd, (0.28, 0.44), (0.42, 0.56), False, 3),
        ]
        all_rows.extend(generate_split_samples("val_id", lang, topics_map, specs, rng, seen_texts))

    # 3. TEST_OOD (~960 rows on 4 COMPLETELY UNSEEN topics AND UNSEEN template families)
    for lang, topics_map, b_cl, b_hn, b_ai, b_cb, b_hy, b_bd in [
        ("zh", OOD_TOPICS_ZH, zh_cl_oo, zh_hn_oo, zh_ai_oo, zh_cb_oo, zh_hy_oo, zh_bd_oo),
        ("en", OOD_TOPICS_EN, en_cl_oo, en_hn_oo, en_ai_oo, en_cb_oo, en_hy_oo, en_bd_oo),
    ]:
        specs = [
            ("clean_human", b_cl, (0.0, 0.06), (0.0, 0.06), False, 32),
            ("hard_negative", b_hn, (0.0, 0.08), (0.0, 0.08), True, 20),
            ("ai_rhetoric", b_ai, (0.88, 1.0), (0.0, 0.14), False, 28),
            ("clickbait_template", b_cb, (0.0, 0.14), (0.88, 1.0), False, 28),
            ("hybrid_slop", b_hy, (0.85, 1.0), (0.85, 1.0), False, 10),
            ("borderline_hook", b_bd, (0.28, 0.44), (0.42, 0.56), False, 8),
        ]
        all_rows.extend(generate_split_samples("test_ood", lang, topics_map, specs, rng, seen_texts))

    # 4. TEST_HARD_NEG (dedicated adversarial false-positive stress suite: curated + unseen OOD hard negatives)
    for i, (lang, topic, text) in enumerate(CURATED_HARD_NEGATIVES, start=1):
        if text.strip() not in seen_texts:
            seen_texts.add(text.strip())
            all_rows.append(
                {
                    "id": f"hardneg_curated_{lang}_{i:03d}",
                    "text": text,
                    "lang": lang,
                    "topic": topic,
                    "author_cluster": f"curated_hn_{i}",
                    "style_family": "hard_negative",
                    "template_group": "none",
                    "dim_a": 0.0,
                    "dim_b": 0.0,
                    "is_hard_negative": True,
                    "split": "test_hard_neg",
                }
            )
    # Add additional generated unseen-template hard negatives on OOD topics for statistical stability
    for lang, topics_map, b_hn in [
        ("zh", OOD_TOPICS_ZH, zh_hn_oo),
        ("en", OOD_TOPICS_EN, en_hn_oo),
    ]:
        specs = [("hard_negative", b_hn, (0.0, 0.05), (0.0, 0.05), True, 22)]
        all_rows.extend(generate_split_samples("test_hard_neg", lang, topics_map, specs, rng, seen_texts))

    rng.shuffle(all_rows)

    out_path = ROOT / "data" / "seed_dataset.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Immediately audit split hygiene!
    loaded = load_jsonl(out_path)
    audit = verify_no_leakage(loaded)
    print(f"Wrote {len(loaded)} samples to {out_path}")
    print(json.dumps(audit, ensure_ascii=False, indent=2))

    assert audit["train_vs_ood_topic_overlap"] == [], "Topic leakage detected!"
    assert audit["train_vs_val_template_overlap_count"] == 0, "Val template leakage detected!"
    assert audit["train_vs_ood_template_overlap_count"] == 0, "OOD template leakage detected!"
    assert all(v == 0 for v in audit["exact_text_leaks"].values()), "Exact text leakage detected!"
    print("LEAKAGE AUDIT PASSED: 0 topic overlap, 0 template overlap, 0 exact text leaks.")


if __name__ == "__main__":
    main()
