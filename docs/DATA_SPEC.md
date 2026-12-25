# Anti-Overfitting Data Construction & Labeling Specification

## 1. Task Definition (Style-Only Dual-Dimension Continuous Scoring)

To ensure all three model families (Rule/N-gram, Traditional ML, `<500KB` Transformer) generalize across topics without world knowledge, labels measure **observable rhetorical and formatting style**, NOT factual accuracy:

- `dim_a` (`ai_rhetoric`, float in `[0.0, 1.0]`): Intensity of synthetic AI-ese / commentary slop rhetoric:
  - **Chinese**: Overused contrastive/pseudo-deep frames ("不是……而是……", "本质上是……", "宏大叙事", "隔着这几道墙", "先看真正硬的部分", "更值得细看的是", "第一……第二……", "接下来真正定调的，还是……", hollow abstract metaphors).
  - **English**: "It's not just X — it's Y", "Let's unpack why this actually matters", "At its core, this represents a paradigm shift", "The real story isn't X; it's the quiet architecture of Y", "In an era where...", "delve into / testament to / game-changer / tapestry".
- `dim_b` (`clickbait_template`, float in `[0.0, 1.0]`): Intensity of newsroom clickbait / engagement-bait / viral-account templates:
  - **Chinese**: Emotional hype & engagement bait ("做好心理准备！都是垃圾", "不是，怎么都在传……？！？？？@grok", "卧槽……？？？ + 时间线体", "🚨 四步解决……‼️‼️‼️ + 编号清单", "震惊！99%的人不知道", excessive single-sentence-per-line punchy hook cadence).
  - **English**: "STOP EVERYTHING 🚨", "99% of people are doing X wrong. Here's the playbook 🧵👇", "WAIT A SECOND... did X just kill Y??? 🤯", "Bookmark this before it gets deleted!", hype listicles & aggressive single-line dramatic hooks.
- `combined` (derived continuous score, `[0.0, 1.0]`):
  - Default formula: `1 - (1 - dim_a) * (1 - dim_b)` (noisy-OR) or `0.55 * max(dim_a, dim_b) + 0.45 * mean(dim_a, dim_b)` — we use `max(dim_a, dim_b)` blended with noisy-OR `0.5 * max(dim_a, dim_b) + 0.5 * (1 - (1 - dim_a) * (1 - dim_b))`, keeping single-dimension high slop strongly flagged while rewarding dual-slop highest.

## 2. Schema (`JSONL`)

Each line in a dataset file is a UTF-8 JSON object:

```json
{
  "id": "zh_ai_models_0001",
  "text": "Raw text with native \\n linebreaks, punctuation, and emojis preserved.",
  "lang": "zh",
  "topic": "ai_models",
  "author_cluster": "cluster_012",
  "style_family": "ai_rhetoric",
  "template_group": "tr_zh_ai_03",
  "dim_a": 0.95,
  "dim_b": 0.10,
  "is_hard_negative": false,
  "split": "train"
}
```

## 3. Four Mandatory Anti-Overfitting Rules

### Rule 1: Counterfactual Topic-Matched Minimal Pairs (Eliminate Topic Correlation)
Never collect positives from Tech/AI Twitter and negatives from Wikipedia/Books.
For **every topic** (Tech, Finance, Coding, Cooking, Travel, Sports, History, etc.) and **both languages (ZH & EN)**, balance:
- Clean human posts (short tweets AND long essays)
- AI-ese slop posts (`dim_a` high)
- Clickbait/engagement-bait posts (`dim_b` high)
- Hybrid slop posts (`dim_a` & `dim_b` high)
- Borderline posts (e.g., factual post with punchy X layout like Screenshot 4, or parody post using a clickbait shell like Screenshot 2)

Target topic-label correlation: `|corr(topic_i, label)| < 0.05`.

### Rule 2: Hard-Negative Injection (Prevent Single-Trigger False Positives)
Every training and evaluation split MUST include explicit `is_hard_negative = true` (`dim_a <= 0.1, dim_b <= 0.1`) samples:
1. Natural human sentences containing isolated `"不是……而是……"` or `"It's not X, it's Y"` used plainly for factual clarification.
2. Genuine bug-reproduction steps / recipes / technical instructions using `1. 2. 3.` numbered lists without clickbait hooks.
3. Genuine human excitement using `!` or `?` naturally without engagement-bait framing.
4. Long, thoughtful, data-rich human technical essays matching AI-commentary length (`300-800` chars) with zero AI clichés.
5. Short multi-line casual human notes/observations matching X line-break density without viral hook clichés.

### Rule 3: Strict Anti-Leakage Splits
1. **Near-Duplicate Removal**: Before splitting, deduplicate via character 5-gram MinHash/SimHash (Jaccard >= 0.75) so paraphrased reposts never cross splits.
2. **In-Domain Validation (`val_id`)**: Group-split by `author_cluster` AND `template_group` (no author or phrasing family appears in both `train` and `val_id`).
3. **Strict Out-of-Domain Holdout (`test_ood`)**: Entire **unseen topics** (e.g., `culinary_coffee`, `urban_travel`, `sports_athletics`, `history_books`) AND **unseen phrasing/template families** NEVER present in `train` or `val_id`.
4. **Hard-Negative Stress Suite (`test_hard_neg`)**: Independently written trap posts + realistic variants inspired by real social media posts, evaluated strictly on False Positive Rate (`FPR @ threshold`).

### Rule 4: Real-World Open-World Corpora & Production Scaling (`data/fetch_and_build_real_dataset.py`)
To prevent closed-world negative collapse (where unseen real human genres such as GitHub Issues or long Q&A posts get misclassified as AI-ese), the training set MUST be anchored by **real wild human text (~65% negative prior)** across diverse genres, paired with a strictly repo-separated **100% real wild holdout gate (`test_wild_human`)**:

1. **Implemented Real Open-Source Corpora (`data/real_dataset.jsonl`)**:
   - **Real GitHub Issues (ZH + EN)**: `ant-design/ant-design`, `clash-verge-rev/clash-verge-rev`, `rust-lang/rust`, `microsoft/vscode`, `tailwindlabs/tailwindcss` (train/val), with **`openRin/Rin`, `halo-dev/halo`, `vitejs/vite`, `fastapi/fastapi` strictly held out in `test_wild_human`**.
   - **Real Human & AI-ese Q&A (`Hello-SimpleAI/HC3-Chinese` & `HC3`)**: Baike, OpenQA, Finance, Medicine, Reddit ELI5, Wiki-CSAI (`real_medicine` and `real_finance_en` strictly held out). ChatGPT answers are filtered strictly to those with `>= 3` observable AI-ese rhetorical cues so concise helpful AI responses are NOT blindly labeled as slop.
   - **Real Zhihu KOL (`wangrui6/Zhihu-KOL`)**, **Real ZH & EN Wikipedia (`wikimedia/wikipedia`)**, **Real EN Tweets (`cardiffnlp/tweet_eval`)**, and **Real EN Clickbait vs Normal Headlines (`marksverdhei/clickbait_title_classification`)**.
   - **Counterfactual X-Style Bilingual Pairs**: strictly topic- and template-disjoint ZH/EN X-style AI commentary & clickbait templates so X-specific idioms (e.g. `不是，怎么都在传？！`, `🚨 四步解决 ‼️`, `宏大叙事`, `STOP EVERYTHING 🧵👇`) are covered alongside real wild text.
2. **Length-Invariant Feature Guarantee**:
   - Raw length (`log_len`), mean line length (`mean_line`), TTR (Heaps' Law length proxy), single `?` density, and ASCII `:` are **strictly banned** from model features so long technical issues, logs, and documentation can never trigger length-shortcut false positives.
3. **Production Acceptance Gates**:
   - `test_wild_human` (525+ unseen real GitHub/Zhihu/Reddit/Wiki/Tweet posts): **FPR @ 0.50 < 3%** and **FPR @ 0.65 < 1.5%**.
   - `test_hard_neg` (isolated `"不是…而是…"`, `"It's not X, it's Y"`, numbered checklists): **FPR @ 0.50 < 3%**.
   - Calibration: `ECE <= 0.06`.
