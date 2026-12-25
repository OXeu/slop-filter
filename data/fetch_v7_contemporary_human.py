"""Fetch 2024-2026 contemporary REAL human tech/AI/dev comments (`data/raw_cache/v7_contemporary_human.jsonl`).

Eliminates the temporal topic-word leak where 2019-2023 human negatives rarely mentioned
`AI / Claude / Codex / Agent / LLM / version / release / GPU / MCP`, causing false positives
on modern AI/dev communities like `zed`, `v2rayN`, and Hacker News!

STRICT ZERO-LEAKAGE GUARANTEE:
- NEVER touches any repo from `test_wild_human` (`openRin/Rin`, `halo-dev/halo`, `vitejs/vite`, `fastapi/fastapi`)
- NEVER touches any repo from `live_external_fp_audit.py` (`bun`, `uv`, `zed`, `v2rayN`, `alist`, `MaaAssistantArknights`)
- Uses ONLY historical Hacker News comments (`created_at_i < 1758000000`, months older than today's live HN!).
- Filters out GitHub bots AND AI-written promotional PRs/marketing copy so clean negatives stay genuinely human!
"""

from __future__ import annotations

import concurrent.futures
import html
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "raw_cache"
OUT_FILE = CACHE_DIR / "v7_contemporary_human.jsonl"

# Strictly disjoint from ALL eval/audit repos!
TRAIN_GH_REPOS_ZH = [
    "langgenius/dify",
    "lobehub/lobe-chat",
    "ChatGPTNextWeb/NextChat",
    "deepseek-ai/DeepSeek-V3",
    "deepseek-ai/DeepSeek-R1",
    "QwenLM/Qwen",
    "QwenLM/Qwen3",
    "SagerNet/sing-box",
    "clash-verge-rev/clash-verge-rev",
    "THUDM/GLM-4",
    "hiyouga/LLaMA-Factory",
    "vllm-project/vllm",
    "ollama/ollama",
    "comfyanonymous/ComfyUI",
]

TRAIN_GH_REPOS_EN = [
    "ollama/ollama",
    "ggml-org/llama.cpp",
    "vllm-project/vllm",
    "open-webui/open-webui",
    "cline/cline",
    "continuedev/continue",
    "huggingface/transformers",
    "langchain-ai/langchain",
    "anthropics/claude-code",
    "openai/codex",
]

# Historical HN Algolia queries (created_at_i < 1758000000 -> strictly months before 2026-12 live HN!)
HN_QUERIES = [
    ("AI", 1), ("AI", 2), ("AI", 3), ("AI", 4),
    ("Claude", 1), ("Claude", 2), ("Claude", 3),
    ("LLM", 1), ("LLM", 2), ("LLM", 3),
    ("agent", 1), ("agent", 2),
    ("slop", 1), ("slop", 2),
    ("OpenAI", 1), ("OpenAI", 2),
    ("DeepSeek", 1), ("DeepSeek", 2),
    ("Cursor", 1), ("Rust", 1), ("SQLite", 1), ("release", 1),
    ("benchmark", 1), ("open source", 1), ("pricing", 1), ("bullshit", 1),
]


def fetch_json(url: str, timeout: int = 12):
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "slop-filter-v7-corpus/1.0", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", errors="ignore"))


def clean_html_hn(s: str) -> str:
    s = re.sub(r"<p>", "\n\n", s, flags=re.I)
    s = re.sub(r"<br\s*/?>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def clean_gh(s: str) -> str:
    s = re.sub(r"<!--[\s\S]*?-->", "", s)
    s = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", s)
    s = re.sub(r"```[\s\S]*?```", "", s)
    s = re.sub(r"\r\n", "\n", s)
    # Remove markdown quote lines starting with `>`
    lines = [ln for ln in s.splitlines() if not ln.strip().startswith(">")]
    s = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def is_zh(s: str) -> bool:
    cjk = sum(1 for c in s if "\u4e00" <= c <= "\u9fff")
    return cjk >= 3 and (cjk / max(len(s), 1)) >= 0.18


def looks_like_bot_or_ai_promo(text: str) -> bool:
    """Reject automated GitHub bot comments & obvious AI-written promo spam."""
    low = text.lower()
    if any(b in low for b in (
        "stalebot", "github-actions", "claassistant", "dependabot", "signed-off-by",
        "thank you for opening", "thanks for submitting", "this issue has been automatically",
        "duplicate of #", "closing as completed", "auto-generated", "pull request checklist",
        "at its core", "paradigm shift", "game-changer", "let's unpack", "bookmark this",
        "宏大叙事", "底层逻辑", "降维打击", "欢迎star", "欢迎体验",
    )):
        return True
    # Reject heavily templated issue forms with multiple ### headers
    if text.count("### ") >= 3 or text.count("## ") >= 3:
        return True
    return False


def fetch_gh_comments(repo: str, target_lang: str) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for page in (1, 2):
        url = f"https://api.github.com/repos/{repo}/issues/comments?per_page=80&page={page}&sort=updated&direction=desc"
        try:
            data = fetch_json(url, timeout=12)
        except Exception:
            break
        if not isinstance(data, list) or not data:
            break
        for c in data:
            user = c.get("user") or {}
            login = str(user.get("login") or "").lower()
            if user.get("type") == "Bot" or "bot" in login or login in ("github-actions[bot]", "codecov"):
                continue
            body = clean_gh(str(c.get("body") or ""))
            if not (8 <= len(body) <= 650) or looks_like_bot_or_ai_promo(body):
                continue
            zh_flag = is_zh(body)
            if target_lang == "zh" and zh_flag:
                out.append({"source": f"gh_v7_zh:{repo}", "lang": "zh", "domain": repo.split("/")[-1], "text": body})
            elif target_lang == "en" and not zh_flag and len(body) >= 15:
                out.append({"source": f"gh_v7_en:{repo}", "lang": "en", "domain": repo.split("/")[-1], "text": body})
    return out


def fetch_hn_batch(query: str, page: int) -> List[Dict[str, str]]:
    q = urllib.parse.quote(query)
    # Strictly historical (created_at_i < 1758000000 -> Sep 2025 or earlier, zero overlap with Dec 2026 live HN!)
    url = (
        f"https://hn.algolia.com/api/v1/search_by_date?tags=comment&query={q}"
        f"&hitsPerPage=80&page={page}&numericFilters=created_at_i<1758000000,created_at_i>1704067200"
    )
    out: List[Dict[str, str]] = []
    try:
        data = fetch_json(url, timeout=12)
        for hit in data.get("hits", []):
            txt = clean_html_hn(str(hit.get("comment_text") or ""))
            if not (15 <= len(txt) <= 650) or looks_like_bot_or_ai_promo(txt) or is_zh(txt):
                continue
            out.append({"source": f"hn_v7_hist:{query}", "lang": "en", "domain": f"hn_{query.lower()}", "text": txt})
    except Exception:
        pass
    return out


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, str]] = []
    seen = set()

    tasks = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for repo in TRAIN_GH_REPOS_ZH:
            tasks.append(ex.submit(fetch_gh_comments, repo, "zh"))
        for repo in TRAIN_GH_REPOS_EN:
            tasks.append(ex.submit(fetch_gh_comments, repo, "en"))
        for q, pg in HN_QUERIES:
            tasks.append(ex.submit(fetch_hn_batch, q, pg))

        for fut in concurrent.futures.as_completed(tasks):
            try:
                batch = fut.result()
                for row in batch:
                    key = re.sub(r"\s+", " ", row["text"])[:140]
                    if key not in seen:
                        seen.add(key)
                        results.append(row)
            except Exception:
                pass

    zh_n = sum(1 for r in results if r["lang"] == "zh")
    en_n = sum(1 for r in results if r["lang"] == "en")
    gh_zh = sum(1 for r in results if r["source"].startswith("gh_v7_zh"))
    gh_en = sum(1 for r in results if r["source"].startswith("gh_v7_en"))
    hn_en = sum(1 for r in results if r["source"].startswith("hn_v7_hist"))

    with OUT_FILE.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Fetched {len(results)} contemporary 2024-2025 real human comments -> {OUT_FILE}")
    print(f"  ZH={zh_n} (GH_ZH={gh_zh}) | EN={en_n} (GH_EN={gh_en}, HN_HIST={hn_en})")


if __name__ == "__main__":
    main()
