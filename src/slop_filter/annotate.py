"""Stage 1: OpenAI-compatible, cache-friendly multi-model 8-dim LLM rubric annotator.

Features:
- Uses ONLY `config.load_llm_config()` (`BASE_URL`/`MODEL_API_KEY`/`MODELS` or `SLOP_LLM_*`).
- NEVER reads `DEEPSEEK_API_KEY`, and NEVER logs raw `BASE_URL` or `MODEL_API_KEY`.
- Uses a strictly static, byte-identical few-shot `SYSTEM_PROMPT` to maximize KV prefix cache
  hit rate (80–90%+) when pinning a model.
- Tracks exact token usage (`prompt_tokens`, `cached_tokens`, `completion_tokens`, hit rate).
- Supports pinned single model, multi-model failover, 2-model consensus averaging, and
  `benchmark_models()` over `benchmarks/blind_gold.json`.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import LLMConfig
from .taxonomy import DIM_NAMES, DIM_RUBRIC_ZH, ORDINAL_TO_PROB, compute_policy_score

# Strictly static, byte-identical system prompt with bilingual boundary calibration examples.
# Placing the entire rubric + calibration set here guarantees maximum KV prefix cache hits.
SYSTEM_PROMPT = (
    "你是一名严谨、克制的中英双语文本内容与文风标注员。"
    "你的任务是对输入的每一条文本，独立地从 8 个正交维度打 0~3 分的整数标签。\n\n"
    "## 分值标准\n"
    "- 0：完全不具备该特征，或仅有极微弱巧合\n"
    "- 1：轻微/边缘特征（不构成主导风格或主要意图）\n"
    "- 2：明显具备该特征（普通读者能一眼识别）\n"
    "- 3：非常典型、强烈具备该特征\n\n"
    "## 8 个正交维度定义\n"
    + "\n".join(f"- **{name}**: {DIM_RUBRIC_ZH[name]}" for name in DIM_NAMES)
    + "\n\n"
    "## 关键边界原则（务必严格遵守）\n"
    "1. **去平台偏见**：不要猜测数据来自微博/知乎/StackOverflow/维基/Reddit，只依据文本本身的内容与文风打分。\n"
    "2. **严格区分「AI 辅助撰写」与「ai_slop 注水文风」**：\n"
    "   - 一篇结构清晰、信息扎实、步骤准确的报错排查说明或客观科普，即使像是 AI 润色过的，ai_slop 也必须是 0。\n"
    "   - 只有空洞宏大、频繁使用“不是……而是……”升华排比、过度堆砌抒情比喻、信息密度低却强行拔高/总结的腔调，才给 ai_slop 打 2~3。\n"
    "3. **严格区分「真实体验/产品评价」与「promo_ad 商业推广」**：\n"
    "   - 个人客观吐槽或夸赞某酒店/耳机/软件（有具体优缺点、无购买链接/私域导流/促销口吻），promo_ad=0，human_social=2~3。\n"
    "   - 带有“免费送/闭眼入/限量抢/评论区扣1/加微领取/卖点堆砌/电商详情页宣传腔”的，promo_ad=2~3。\n"
    "4. **严格区分「客观资讯 factual_news」与「skit_digest 搬运速报 / clickbait_hype 标题党」**：\n"
    "   - 传统克制新闻电讯、官方发布日志、客观数据通报：factual_news=2~3，clickbait_hype=0，skit_digest=0。\n"
    "   - 用“吊打/干沉默/连夜加班/灰度还没轮到你”包装的功能速报或开源项目拼盘摘要：skit_digest=2~3（若有强烈煽动/震惊词再叠加 clickbait_hype=2~3）。\n"
    "   - 一句一段的职场段子演戏、反反转对话、LinkedIn bro-etry 鸡汤故事：skit_digest=2~3。\n"
    "5. **多标签独立**：允许一条文本同时在多个维度得高分（如电商 AI 生成广告：promo_ad=3, ai_slop=2；煽动性开源快讯：clickbait_hype=2, skit_digest=2, tech_dev=1）。\n"
    "6. **普通日常短吐槽**（例如天气冷、地铁挤、吃啥、调试烦躁）属于 human_social=2~3，切勿误判为 promo_ad 或 ai_slop。\n\n"
    "## 双语校准示例（仅作标准参考，输出时不要复制这些示例）\n"
    "### 示例 1（中文空洞 AI 升华比喻）\n"
    "文本：阅读的意义从来不是记住几页铅字，而是把喧嚣的日常折叠进安静的思考棱镜里。当你学会与模糊共处，时间便会悄然为你雕塑出通透的答案。\n"
    '评分：{"ai_slop":3,"promo_ad":0,"clickbait_hype":0,"skit_digest":0,"tech_dev":0,"knowledge_qa":0,"factual_news":0,"human_social":0}\n\n'
    "### 示例 2（中文实用工程排错笔记，即使句式工整也不算 ai_slop）\n"
    "文本：把 Nginx 的 keepalive_timeout 调到 65s 并打开 proxy_http_version 1.1 后，上游长连接频繁 502 的现象明显减少，P99 响应时间降了约 30ms。\n"
    '评分：{"ai_slop":0,"promo_ad":0,"clickbait_hype":0,"skit_digest":0,"tech_dev":3,"knowledge_qa":1,"factual_news":0,"human_social":0}\n\n'
    "### 示例 3（中文日常真实吐槽）\n"
    "文本：楼下那家面馆换了厨子以后汤头淡了好多，辣椒油也不香了，下次午饭还是老老实实去吃盖饭吧。\n"
    '评分：{"ai_slop":0,"promo_ad":0,"clickbait_hype":0,"skit_digest":0,"tech_dev":0,"knowledge_qa":0,"factual_news":0,"human_social":3}\n\n'
    "### 示例 4（中文焦虑煽动标题党）\n"
    "文本：彻底破防了！刚才试完这套新工作流，以前一整周的报表五分钟全出完，还在手工贴表格的人真的该慌了！\n"
    '评分：{"ai_slop":1,"promo_ad":0,"clickbait_hype":3,"skit_digest":1,"tech_dev":0,"knowledge_qa":0,"factual_news":0,"human_social":0}\n\n'
    "### 示例 5（中文电商软文/私域引流）\n"
    "文本：这款加厚珊瑚绒睡衣亲肤不掉毛，宽松版型遮肉显瘦，限时拍一发二还送发带，想薅羊毛的姐妹私信我发暗号链接。\n"
    '评分：{"ai_slop":0,"promo_ad":3,"clickbait_hype":1,"skit_digest":0,"tech_dev":0,"knowledge_qa":0,"factual_news":0,"human_social":0}\n\n'
    "### 示例 6（客观中立消费体验）\n"
    "文本：这把人体工学椅腰托支撑挺扎实，扶手可以上下左右调，缺点是网面偏硬夏天坐久了大腿略微发麻，算对得起一千出头的价位。\n"
    '评分：{"ai_slop":0,"promo_ad":0,"clickbait_hype":0,"skit_digest":0,"tech_dev":0,"knowledge_qa":0,"factual_news":0,"human_social":3}\n\n'
    "### 示例 7（模板化职场对话段子剧场）\n"
    "文本：面试官问：“你最大的缺点是什么？”\\n\\n我答：“太诚实。”\\n\\n他说：“我不觉得这是缺点。”\\n\\n我说：“我不在乎你怎么觉得。”\n"
    '评分：{"ai_slop":0,"promo_ad":0,"clickbait_hype":0,"skit_digest":3,"tech_dev":0,"knowledge_qa":0,"factual_news":0,"human_social":0}\n\n'
    "### 示例 8（搬运式功能拼盘速报）\n"
    "文本：安卓版地图昨晚悄悄推了一轮内测，导航能显示红绿灯倒计时读秒，车道指引也换成了更清晰的窄箭头，目前还是随机放量中。\n"
    '评分：{"ai_slop":1,"promo_ad":0,"clickbait_hype":0,"skit_digest":3,"tech_dev":0,"knowledge_qa":0,"factual_news":1,"human_social":0}\n\n'
    "### 示例 9（英文客观新闻通报）\n"
    "文本：Municipal transit officials confirmed Tuesday that weekend rail maintenance on the east line will conclude two weeks ahead of the original schedule.\n"
    '评分：{"ai_slop":0,"promo_ad":0,"clickbait_hype":0,"skit_digest":0,"tech_dev":0,"knowledge_qa":0,"factual_news":3,"human_social":0}\n\n'
    "### 示例 10（英文一句一段鸡汤互动帖）\n"
    "文本：Five months ago I quit a director role at a bank.\\n\\nCoworkers assumed I had lost it.\\n\\nWhat nobody warns you about solo work:\\n\\nPlaying safe silently dulls your edge. Sound familiar?\n"
    '评分：{"ai_slop":1,"promo_ad":0,"clickbait_hype":2,"skit_digest":3,"tech_dev":0,"knowledge_qa":0,"factual_news":0,"human_social":0}\n\n'
    "### 示例 11（英文空洞 AI 抒情评论）\n"
    "文本：Lasting clarity blooms when we release the rush for quick answers and let patient curiosity weave texture into every passing moment.\n"
    '评分：{"ai_slop":3,"promo_ad":0,"clickbait_hype":0,"skit_digest":0,"tech_dev":0,"knowledge_qa":0,"factual_news":0,"human_social":0}\n\n'
    "### 示例 12（理性知识科普）\n"
    "文本：数据库 B+ 树索引把所有真实记录放在叶子节点，并按主键顺序用双向链表串起来，这样范围查询只需定位起点后顺序扫描即可减少随机 IO。\n"
    '评分：{"ai_slop":0,"promo_ad":0,"clickbait_hype":0,"skit_digest":0,"tech_dev":2,"knowledge_qa":3,"factual_news":0,"human_social":0}\n\n'
    "## 输出格式要求\n"
    "仅输出合法 JSON 对象，不要输出 Markdown 代码块、解释或多余文字。格式如下：\n"
    '{"items":[{"id":"<原始id>","scores":{"ai_slop":0,"promo_ad":0,"clickbait_hype":0,'
    '"skit_digest":0,"tech_dev":0,"knowledge_qa":0,"factual_news":0,"human_social":0}}]}'
)


def _build_user_prompt(items: Sequence[Dict[str, object]]) -> str:
    payload = [{"id": str(it["id"]), "text": str(it["text"])} for it in items]
    return (
        "请按系统标准对以下每条文本独立打分，确保返回 items 的数量和每条 id 与输入完全一致：\n"
        + json.dumps({"items": payload}, ensure_ascii=False)
    )


def _extract_json_object(content: str) -> Dict[str, Any]:
    s = content.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(s[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("LLM response did not contain a valid JSON object.")


def _validate_scores(raw_scores: Any) -> Tuple[List[int], List[float]]:
    if not isinstance(raw_scores, dict):
        raise ValueError("scores field must be an object")
    ordinals: List[int] = []
    probs: List[float] = []
    for name in DIM_NAMES:
        if name not in raw_scores:
            raise ValueError(f"missing dimension {name!r}")
        v = raw_scores[name]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"invalid score for {name!r}: {v!r}")
        iv = int(round(v))
        if iv != v and abs(v - iv) > 1e-6:
            raise ValueError(f"non-integer score for {name!r}: {v!r}")
        if not (0 <= iv <= 3):
            raise ValueError(f"score out of range 0..3 for {name!r}: {iv}")
        ordinals.append(iv)
        probs.append(ORDINAL_TO_PROB[iv])
    return ordinals, probs


class UsageTracker:
    """Thread-safe accumulator for prompt, cached, and completion tokens."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests = 0
        self.prompt_tokens = 0
        self.cached_tokens = 0
        self.completion_tokens = 0

    def add(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        cached = 0
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            cached = int(details.get("cached_tokens") or 0)
        if cached == 0:
            cached = int(usage.get("prompt_cache_hit_tokens") or 0)
        if cached == 0:
            cached = int(usage.get("cache_read_input_tokens") or 0)
        with self._lock:
            self.requests += 1
            self.prompt_tokens += pt
            self.cached_tokens += cached
            self.completion_tokens += ct

    def snapshot(self) -> Dict[str, object]:
        with self._lock:
            hit_rate = self.cached_tokens / self.prompt_tokens if self.prompt_tokens > 0 else 0.0
            return {
                "requests": self.requests,
                "prompt_tokens": self.prompt_tokens,
                "cached_tokens": self.cached_tokens,
                "cache_hit_rate": round(hit_rate, 4),
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens,
            }


class OpenAICompatClient:
    """Zero-dependency OpenAI-compatible chat completions client with usage tracking."""

    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg
        self._rf_disabled: set[str] = set()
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
        with urllib.request.urlopen(req, timeout=self.cfg.timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)

    def chat_json(self, user_prompt: str, model: str) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": model,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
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
            raise ValueError(f"Empty choices in API response: keys={list(resp.keys())}")
        content = choices[0].get("message", {}).get("content", "")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Empty assistant message content.")
        return _extract_json_object(content)


def _annotate_batch(
    client: OpenAICompatClient,
    items: Sequence[Dict[str, object]],
    model_order: Sequence[str],
    max_retries: int = 3,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Annotate batch using `model_order[0]` primarily (KV cache hit!) and failing over on retry."""
    expected_by_id = {str(it["id"]): it for it in items}
    parsed_by_id: Dict[str, Dict[str, object]] = {}
    last_err = ""

    for attempt in range(max_retries):
        pending_items = [it for it in items if str(it["id"]) not in parsed_by_id]
        if not pending_items:
            break
        model = model_order[attempt % len(model_order)]
        # Keep batch together on attempt 0; split individually after partial failure
        sub_batches: List[Sequence[Dict[str, object]]] = (
            [pending_items] if attempt == 0 else [[it] for it in pending_items]
        )
        for sub in sub_batches:
            try:
                obj = client.chat_json(_build_user_prompt(sub), model=model)
                raw_items = obj.get("items")
                if not isinstance(raw_items, list):
                    raise ValueError("response JSON missing 'items' list")
                for entry in raw_items:
                    if not isinstance(entry, dict):
                        continue
                    eid = str(entry.get("id", ""))
                    if eid not in expected_by_id or eid in parsed_by_id:
                        continue
                    ordinals, probs = _validate_scores(entry.get("scores"))
                    src_item = expected_by_id[eid]
                    parsed_by_id[eid] = {
                        "id": eid,
                        "text": src_item["text"],
                        "lang": src_item["lang"],
                        "source": src_item["source"],
                        "split": src_item["split"],
                        "scores_ord": ordinals,
                        "labels": probs,
                        "annotator_model": model,
                    }
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < max_retries:
                    time.sleep(min(2.0 ** attempt, 6.0))

    succeeded = [parsed_by_id[str(it["id"])] for it in items if str(it["id"]) in parsed_by_id]
    failed = [
        {"id": str(it["id"]), "source": it["source"], "error": last_err or "missing from response"}
        for it in items
        if str(it["id"]) not in parsed_by_id
    ]
    return succeeded, failed


def _build_model_order(
    cfg: LLMConfig,
    pinned: Optional[str],
    allowed_selectors: Optional[Sequence[str]] = None,
) -> Tuple[str, ...]:
    pool = tuple(cfg.resolve_model(s) for s in allowed_selectors) if allowed_selectors else cfg.models
    if pinned is not None:
        m = cfg.resolve_model(pinned)
        rest = tuple(x for x in pool if x != m)
        return (m,) + rest
    return pool


def run_annotation(
    cfg: LLMConfig,
    input_path: Path,
    output_path: Path,
    failures_path: Path,
    limit: Optional[int] = None,
    dry_run: bool = False,
    pinned_model: Optional[str] = None,
    fallback_models: Optional[Sequence[str]] = None,
    round_robin: bool = False,
    splits_filter: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Run resumable concurrent 8-dim annotation over `input_path`."""
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input file not found: {input_path}. Run `python scripts/build_pool.py` first."
        )

    allowed_splits = set(splits_filter) if splits_filter else None
    rows: List[Dict[str, object]] = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if allowed_splits is not None and str(obj.get("split")) not in allowed_splits:
                continue
            rows.append(obj)
            if limit is not None and len(rows) >= limit:
                break

    done_ids: set[str] = set()
    if output_path.is_file():
        with output_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done_ids.add(str(json.loads(line)["id"]))
                except (json.JSONDecodeError, KeyError):
                    continue

    pending = [r for r in rows if str(r["id"]) not in done_ids]
    batches = [pending[i : i + cfg.batch_size] for i in range(0, len(pending), cfg.batch_size)]
    base_order = _build_model_order(cfg, pinned_model, fallback_models)

    summary: Dict[str, object] = {
        "config": cfg.safe_summary(),
        "primary_model": base_order[0],
        "round_robin": round_robin,
        "input_total": len(rows),
        "already_done": len(rows) - len(pending),
        "pending": len(pending),
        "batches": len(batches),
        "dry_run": dry_run,
    }
    if dry_run or not pending:
        return summary

    output_path.parent.mkdir(parents=True, exist_ok=True)
    failures_path.parent.mkdir(parents=True, exist_ok=True)

    client = OpenAICompatClient(cfg)
    write_lock = threading.Lock()
    ok_count = 0
    fail_count = 0
    t0 = time.monotonic()

    def order_for_batch(b_idx: int) -> Tuple[str, ...]:
        if not round_robin or len(base_order) <= 1:
            return base_order
        shift = b_idx % len(base_order)
        return base_order[shift:] + base_order[:shift]

    with (
        output_path.open("a", encoding="utf-8") as out_f,
        failures_path.open("a", encoding="utf-8") as fail_f,
        ThreadPoolExecutor(max_workers=cfg.concurrency) as pool,
    ):
        futures = [
            pool.submit(_annotate_batch, client, b, order_for_batch(i))
            for i, b in enumerate(batches)
        ]
        for idx, fut in enumerate(as_completed(futures), 1):
            succ, fail = fut.result()
            with write_lock:
                for rec in succ:
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                for rec in fail:
                    fail_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                fail_f.flush()
            ok_count += len(succ)
            fail_count += len(fail)
            if idx % max(1, len(batches) // 20) == 0 or idx == len(batches):
                elapsed = max(time.monotonic() - t0, 1e-3)
                rate = (ok_count + fail_count) / elapsed
                us = client.usage.snapshot()
                print(
                    f"  [{idx}/{len(batches)}] ok={ok_count} fail={fail_count} "
                    f"rate={rate:.1f} items/s tok={us['total_tokens']} "
                    f"cache={float(us['cache_hit_rate'])*100:.1f}%"
                )

    summary["succeeded"] = ok_count
    summary["failed"] = fail_count
    summary["elapsed_sec"] = round(time.monotonic() - t0, 2)
    summary["usage"] = client.usage.snapshot()
    return summary


def run_consensus_annotation(
    cfg: LLMConfig,
    input_path: Path,
    output_path: Path,
    failures_path: Path,
    model_selectors: Sequence[str],
    work_dir: Path,
    splits_filter: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
) -> Dict[str, object]:
    """Annotate items with 2+ models independently and average probabilities into gold labels."""
    if len(model_selectors) < 2:
        raise ValueError("consensus annotation requires at least 2 models")
    models = [cfg.resolve_model(sel) for sel in model_selectors]
    per_model_records: List[Dict[str, Dict[str, object]]] = []
    summaries: List[Dict[str, object]] = []

    for i, m in enumerate(models):
        tmp_out = work_dir / f"_consensus_m{i}.jsonl"
        tmp_fail = work_dir / f"_consensus_m{i}_fail.jsonl"
        s = run_annotation(
            cfg=cfg,
            input_path=input_path,
            output_path=tmp_out,
            failures_path=tmp_fail,
            limit=limit,
            pinned_model=m,
            fallback_models=[m],
            splits_filter=splits_filter,
        )
        summaries.append(s)
        rec_map: Dict[str, Dict[str, object]] = {}
        if tmp_out.is_file():
            with tmp_out.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        rec_map[str(obj["id"])] = obj
        per_model_records.append(rec_map)

    common_ids = set(per_model_records[0].keys())
    for rm in per_model_records[1:]:
        common_ids &= set(rm.keys())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged = 0
    with output_path.open("w", encoding="utf-8") as out_f:
        for eid in sorted(common_ids):
            base = dict(per_model_records[0][eid])
            probs_list = [rm[eid]["labels"] for rm in per_model_records]
            avg_probs = [
                round(sum(float(p[d]) for p in probs_list) / len(probs_list), 4)
                for d in range(len(DIM_NAMES))
            ]
            avg_ords = [
                int(round(sum(int(rm[eid]["scores_ord"][d]) for rm in per_model_records) / len(per_model_records)))
                for d in range(len(DIM_NAMES))
            ]
            base["labels"] = avg_probs
            base["scores_ord"] = avg_ords
            base["annotator_model"] = "consensus:" + ",".join(models)
            out_f.write(json.dumps(base, ensure_ascii=False) + "\n")
            merged += 1

    return {
        "models": models,
        "merged_count": merged,
        "runs": summaries,
    }


def benchmark_models_on_blind_gold(
    cfg: LLMConfig,
    benchmark_path: Path,
    out_path: Path,
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Evaluate every model in `cfg.models` on `benchmarks/blind_gold.json` (zero secrets logged)."""
    items_raw = json.loads(benchmark_path.read_text(encoding="utf-8"))
    bench_items = [
        {
            "id": str(it["name"]),
            "text": str(it["text"]),
            "lang": str(it.get("lang", "zh")),
            "source": "blind_gold",
            "split": "gold",
            "expected_group": str(it["expected_group"]),
            "expected_dims": list(it.get("expected_dims", [])),
        }
        for it in items_raw
    ]
    batch_sz = min(max(cfg.batch_size, 1), 8)
    batches = [bench_items[i : i + batch_sz] for i in range(0, len(bench_items), batch_sz)]

    results: List[Dict[str, object]] = []
    for idx, model in enumerate(cfg.models):
        client = OpenAICompatClient(cfg)
        t0 = time.monotonic()
        parsed: Dict[str, Dict[str, object]] = {}
        failures: List[Dict[str, object]] = []
        for b in batches:
            succ, fail = _annotate_batch(client, b, model_order=(model,), max_retries=2)
            for rec in succ:
                parsed[str(rec["id"])] = rec
            failures.extend(fail)
        elapsed = time.monotonic() - t0

        noise_hit = 0
        noise_total = 0
        normal_fp = 0
        normal_total = 0
        dim_hit = 0
        dim_total = 0
        misses: List[Dict[str, object]] = []

        for it in bench_items:
            eid = str(it["id"])
            grp = str(it["expected_group"])
            if grp == "noise":
                noise_total += 1
            else:
                normal_total += 1
            rec = parsed.get(eid)
            if rec is None:
                misses.append({"name": eid, "reason": "parse_fail"})
                continue
            probs = [float(v) for v in rec["labels"]]
            pol = compute_policy_score(probs)
            ok = (pol >= threshold) if grp == "noise" else (pol < threshold)
            if grp == "noise":
                if ok:
                    noise_hit += 1
                else:
                    misses.append({"name": eid, "expected": grp, "policy": round(pol, 3), "ords": rec["scores_ord"]})
            else:
                if not ok:
                    normal_fp += 1
                    misses.append({"name": eid, "expected": grp, "policy": round(pol, 3), "ords": rec["scores_ord"]})

            exp_dims = it["expected_dims"]
            if exp_dims:
                dim_total += 1
                if any(probs[DIM_NAMES.index(d)] >= 0.7 for d in exp_dims if d in DIM_NAMES):
                    dim_hit += 1

        results.append(
            {
                "model_idx": idx,
                "model": model,
                "parsed_ok": f"{len(parsed)}/{len(bench_items)}",
                "noise_caught": f"{noise_hit}/{noise_total}",
                "normal_fp": f"{normal_fp}/{normal_total}",
                "dim_match": f"{dim_hit}/{dim_total}",
                "elapsed_sec": round(elapsed, 2),
                "usage": client.usage.snapshot(),
                "misses": misses,
            }
        )

    report = {
        "config": cfg.safe_summary(),
        "benchmark_total": len(bench_items),
        "threshold": threshold,
        "models": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def summarize_annotations(path: Path) -> Dict[str, object]:
    if not path.is_file():
        return {"exists": False, "path": str(path)}
    total = 0
    by_split: Dict[str, int] = {}
    ord_hist = [[0, 0, 0, 0] for _ in DIM_NAMES]
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            total += 1
            sp = str(obj.get("split", "unknown"))
            by_split[sp] = by_split.get(sp, 0) + 1
            ords = obj.get("scores_ord") or []
            for d, v in enumerate(ords):
                if 0 <= int(v) <= 3:
                    ord_hist[d][int(v)] += 1
    dims_summary = {}
    for d, name in enumerate(DIM_NAMES):
        pos_ge2 = ord_hist[d][2] + ord_hist[d][3]
        dims_summary[name] = {
            "hist_0_1_2_3": ord_hist[d],
            "pos_ge2_rate": round(pos_ge2 / max(total, 1), 4),
        }
    return {"exists": True, "total": total, "by_split": by_split, "dims": dims_summary}
