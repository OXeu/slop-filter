// ==UserScript==
// @name         SlopFilter — 本地 8 维中英文本分类与偏好过滤
// @namespace    https://github.com/OXeu/slop-filter
// @homepageURL  https://github.com/OXeu/slop-filter
// @downloadURL  https://github.com/OXeu/slop-filter/releases/latest/download/slop-filter.user.js
// @updateURL    https://github.com/OXeu/slop-filter/releases/latest/download/slop-filter.user.js
// @version      1.0.4
// @description  本地毫秒级 8 维中英文本分类（4 类干扰信号 + 4 类正常内容），按个人偏好屏蔽/忽略/保护。首次运行自动从 GitHub Release 拉取并缓存模型与 WASM（内置纯 JS 兜底引擎）。
// @author       SlopFilter
// @match        https://x.com/*
// @match        https://twitter.com/*
// @match        https://www.v2ex.com/*
// @match        https://v2ex.com/*
// @match        https://weibo.com/*
// @match        https://www.weibo.com/*
// @match        https://www.zhihu.com/*
// @match        https://news.ycombinator.com/*
// @run-at       document-end
// @grant        GM_xmlhttpRequest
// @grant        GM_getValue
// @grant        GM_setValue
// @grant        GM_deleteValue
// @grant        GM_registerMenuCommand
// @grant        GM_addStyle
// @connect      github.com
// @connect      objects.githubusercontent.com
// @connect      release-assets.githubusercontent.com
// @connect      127.0.0.1
// @connect      localhost
// ==/UserScript==

(function () {
  "use strict";

  // =========================================================================
  // 1. Canonical 8-Dimension Taxonomy & Preference Policy
  // =========================================================================
  const DEFAULT_MANIFEST_URL =
    "https://github.com/OXeu/slop-filter/releases/latest/download/manifest.json";
  const CACHE_CHUNK_CHARS = 512 * 1024;
  const CACHE_META_KEY = "sf_cache_meta";
  const MODEL_CHUNK_PREFIX = "sf_model_c";
  const WASM_CHUNK_PREFIX = "sf_wasm_c";
  const PREFS_KEY = "sf_user_prefs";
  const FEEDBACK_KEY = "sf_feedback_samples_v1";
  const FEEDBACK_MAX = 2000;

  const NUM_DIMS = 8;
  const DIM_NAMES = [
    "ai_slop",
    "promo_ad",
    "clickbait_hype",
    "skit_digest",
    "tech_dev",
    "knowledge_qa",
    "factual_news",
    "human_social",
  ];
  const DIM_LABELS_ZH = {
    ai_slop: "AI 腔 / 注水套话",
    promo_ad: "营销推广 / 软文引流",
    clickbait_hype: "标题党 / 情绪引战",
    skit_digest: "段子剧场 / 搬运速报",
    tech_dev: "技术工程 / 排错实践",
    knowledge_qa: "知识科普 / 深度问答",
    factual_news: "客观资讯 / 事实公告",
    human_social: "真实讨论 / 生活体验",
  };
  const DEFAULT_WEIGHTS = [1.0, 1.0, 1.0, 1.0, -0.35, -0.25, 0.0, 0.0];
  const POLICY_PRESETS = {
    balanced: { label: "均衡去噪", weights: [1.0, 1.0, 1.0, 1.0, -0.35, -0.25, 0.0, 0.0] },
    geek: { label: "极客阅读", weights: [1.0, 1.0, 1.0, 0.6, -0.6, -0.4, -0.3, 0.0] },
    signal_only: { label: "只看干货", weights: [1.0, 1.0, 1.0, 1.0, -0.5, -0.4, -0.3, 0.75] },
    ads_bait_only: { label: "只去广告/标题党", weights: [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0] },
    observe: { label: "仅标签观察", weights: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] },
  };

  function computePolicyScore(scores, weights = DEFAULT_WEIGHTS) {
    let riskMax = 0.0;
    let oneMinusProd = 1.0;
    let protMax = 0.0;
    for (let i = 0; i < Math.min(scores.length, weights.length); i++) {
      const s = Math.min(Math.max(Number(scores[i]) || 0, 0), 1);
      const w = Math.min(Math.max(Number(weights[i]) || 0, -1), 1);
      if (w > 0) {
        const p = Math.min(Math.max(w * s, 0), 1);
        if (p > riskMax) riskMax = p;
        oneMinusProd *= 1.0 - p;
      } else if (w < 0) {
        const pr = Math.min(Math.max(-w * s, 0), 1);
        if (pr > protMax) protMax = pr;
      }
    }
    const rawRisk = 0.5 * riskMax + 0.5 * (1.0 - oneMinusProd);
    return Math.min(Math.max(rawRisk * (1.0 - 0.55 * protMax), 0), 1);
  }

  function getDimDisplayLabel(dimName, postKind = "post", short = false) {
    if (dimName === "clickbait_hype") {
      if (postKind === "reply") return short ? "情绪引战" : "情绪引战 / 夸张煽动";
      return short ? "标题党 / 引战" : "标题党 / 情绪引战";
    }
    const base = DIM_LABELS_ZH[dimName] || dimName;
    return short ? base.split(" / ")[0] : base;
  }

  function buildFeedbackRecord({
    text,
    hash,
    scores,
    weights = DEFAULT_WEIGHTS,
    threshold = 0.6,
    topDim = "",
    feedbackType = "false_positive",
    postKind = "post",
    site = "",
    pageUrl = "",
    postUrl = "",
    modelVersion = "",
    modelSha256 = "",
    note = "",
  }) {
    const fType = feedbackType === "false_negative" ? "false_negative" : "false_positive";
    const safeScores = Array.from({ length: NUM_DIMS }, (_, i) => Number((Number(scores && scores[i]) || 0).toFixed(4)));
    const scoreMap = {};
    for (let i = 0; i < NUM_DIMS; i++) scoreMap[DIM_NAMES[i]] = safeScores[i];
    const safeWeights = Array.from({ length: NUM_DIMS }, (_, i) => Number(weights && weights[i] !== undefined ? weights[i] : DEFAULT_WEIGHTS[i]));
    return {
      id: String(hash || hashText(String(text || ""))),
      feedback_type: fType,
      expected_group: fType === "false_negative" ? "noise" : "normal",
      text: String(text || ""),
      post_kind: postKind === "reply" ? "reply" : "post",
      site: String(site || ""),
      page_url: String(pageUrl || ""),
      post_url: String(postUrl || ""),
      policy_score: Number(computePolicyScore(safeScores, safeWeights).toFixed(4)),
      threshold: Number((Number(threshold) || 0.6).toFixed(2)),
      top_dim: String(topDim || DIM_NAMES[0]),
      scores: scoreMap,
      weights: safeWeights,
      model_version: String(modelVersion || ""),
      model_sha256: String(modelSha256 || ""),
      note: String(note || ""),
      created_at: new Date().toISOString(),
    };
  }

  function loadFeedbackSamples(gmGet) {
    const get = gmGet || ((k, d) => GM_getValue(k, d));
    try {
      const raw = get(FEEDBACK_KEY, []);
      if (!Array.isArray(raw)) return [];
      return raw.filter((item) => item && typeof item === "object" && typeof item.id === "string" && typeof item.text === "string");
    } catch {
      return [];
    }
  }

  function upsertFeedbackSample(record, gmGet, gmSet) {
    const get = gmGet || ((k, d) => GM_getValue(k, d));
    const set = gmSet || ((k, v) => GM_setValue(k, v));
    const prev = loadFeedbackSamples(get);
    const keyType = record.feedback_type === "false_negative" ? "false_negative" : "false_positive";
    const filtered = prev.filter((item) => !(item.id === record.id && item.feedback_type === keyType));
    const existed = filtered.length !== prev.length;
    const list = [record, ...filtered].slice(0, FEEDBACK_MAX);
    set(FEEDBACK_KEY, list);
    return { list, existed, total: list.length };
  }

  function removeFeedbackSample(id, feedbackType, gmGet, gmSet) {
    const get = gmGet || ((k, d) => GM_getValue(k, d));
    const set = gmSet || ((k, v) => GM_setValue(k, v));
    const prev = loadFeedbackSamples(get);
    const list = prev.filter((item) => !(item.id === id && (!feedbackType || item.feedback_type === feedbackType)));
    set(FEEDBACK_KEY, list);
    return list;
  }

  function clearFeedbackSamples(gmSet) {
    const set = gmSet || ((k, v) => GM_setValue(k, v));
    set(FEEDBACK_KEY, []);
    return [];
  }

  function formatFeedbackJsonl(samples) {
    if (!Array.isArray(samples) || samples.length === 0) return "";
    return samples.map((s) => JSON.stringify(s)).join("\n") + "\n";
  }

  function formatFeedbackJson(samples) {
    return JSON.stringify(Array.isArray(samples) ? samples : [], null, 2) + "\n";
  }

  // =========================================================================
  // 2. Pure-JS Base64 + UTF-8 + RFC 1952/1951 Gunzip (Zero external deps)
  // =========================================================================
  function bytesToB64(bytes) {
    const step = 0x8000;
    const parts = [];
    for (let i = 0; i < bytes.length; i += step) {
      parts.push(String.fromCharCode.apply(null, bytes.subarray(i, i + step)));
    }
    return btoa(parts.join(""));
  }

  function b64ToBytes(b64) {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  function utf8Encode(str) {
    const out = [];
    for (let i = 0; i < str.length; i++) {
      let cp = str.charCodeAt(i);
      if (cp >= 0xd800 && cp <= 0xdbff && i + 1 < str.length) {
        const lo = str.charCodeAt(i + 1);
        if (lo >= 0xdc00 && lo <= 0xdfff) {
          cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
          i++;
        }
      }
      if (cp < 0x80) out.push(cp);
      else if (cp < 0x800) out.push(0xc0 | (cp >> 6), 0x80 | (cp & 0x3f));
      else if (cp < 0x10000) out.push(0xe0 | (cp >> 12), 0x80 | ((cp >> 6) & 0x3f), 0x80 | (cp & 0x3f));
      else {
        out.push(
          0xf0 | (cp >> 18),
          0x80 | ((cp >> 12) & 0x3f),
          0x80 | ((cp >> 6) & 0x3f),
          0x80 | (cp & 0x3f)
        );
      }
    }
    return new Uint8Array(out);
  }

  function gunzipBytes(src) {
    if (src.length < 18 || src[0] !== 0x1f || src[1] !== 0x8b || src[2] !== 8) {
      throw new Error("Invalid gzip header");
    }
    const flg = src[3];
    let p = 10;
    if (flg & 4) {
      const xlen = src[p] | (src[p + 1] << 8);
      p += 2 + xlen;
    }
    if (flg & 8) while (src[p++] !== 0) {}
    if (flg & 16) while (src[p++] !== 0) {}
    if (flg & 2) p += 2;

    const isize =
      (src[src.length - 4] |
        (src[src.length - 3] << 8) |
        (src[src.length - 2] << 16) |
        (src[src.length - 1] << 24)) >>>
      0;
    let out = new Uint8Array(Math.max(isize, 64));
    let outPos = 0;
    const ensureCap = (extra) => {
      if (outPos + extra <= out.length) return;
      let cap = out.length;
      while (cap < outPos + extra) cap *= 2;
      const next = new Uint8Array(cap);
      next.set(out.subarray(0, outPos));
      out = next;
    };

    let bitBuf = 0;
    let bitCnt = 0;
    const readBits = (n) => {
      while (bitCnt < n) {
        bitBuf |= src[p++] << bitCnt;
        bitCnt += 8;
      }
      const val = bitBuf & ((1 << n) - 1);
      bitBuf >>>= n;
      bitCnt -= n;
      return val;
    };

    const buildTree = (lengths, numSyms) => {
      const blCount = new Int32Array(16);
      let maxBits = 0;
      for (let i = 0; i < numSyms; i++) {
        const l = lengths[i];
        if (l > 0) {
          blCount[l]++;
          if (l > maxBits) maxBits = l;
        }
      }
      const nextCode = new Int32Array(16);
      let code = 0;
      for (let bits = 1; bits <= 15; bits++) {
        code = (code + blCount[bits - 1]) << 1;
        nextCode[bits] = code;
      }
      const size = 1 << maxBits;
      const table = new Int32Array(size).fill(-1);
      for (let sym = 0; sym < numSyms; sym++) {
        const len = lengths[sym];
        if (len === 0) continue;
        const c = nextCode[len]++;
        let rev = 0;
        for (let b = 0; b < len; b++) rev = (rev << 1) | ((c >> b) & 1);
        const step = 1 << len;
        for (let k = rev; k < size; k += step) table[k] = (sym << 5) | len;
      }
      return { table, maxBits, mask: size - 1 };
    };

    const decodeSym = (tree) => {
      while (bitCnt < tree.maxBits && p < src.length) {
        bitBuf |= src[p++] << bitCnt;
        bitCnt += 8;
      }
      const entry = tree.table[bitBuf & tree.mask];
      if (entry < 0) throw new Error("Corrupt Huffman stream");
      const len = entry & 31;
      bitBuf >>>= len;
      bitCnt -= len;
      return entry >>> 5;
    };

    const lenBase = [3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258];
    const lenExt  = [0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0];
    const distBase = [1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577];
    const distExt  = [0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13];
    const clOrder  = [16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15];

    const fixedLitLen = new Uint8Array(288);
    for (let i = 0; i <= 143; i++) fixedLitLen[i] = 8;
    for (let i = 144; i <= 255; i++) fixedLitLen[i] = 9;
    for (let i = 256; i <= 279; i++) fixedLitLen[i] = 7;
    for (let i = 280; i <= 287; i++) fixedLitLen[i] = 8;
    const fixedLitTree = buildTree(fixedLitLen, 288);
    const fixedDistLen = new Uint8Array(32).fill(5);
    const fixedDistTree = buildTree(fixedDistLen, 32);

    let bfinal = 0;
    do {
      bfinal = readBits(1);
      const btype = readBits(2);
      if (btype === 0) {
        bitBuf = 0;
        bitCnt = 0;
        const len = src[p] | (src[p + 1] << 8);
        p += 4;
        ensureCap(len);
        out.set(src.subarray(p, p + len), outPos);
        outPos += len;
        p += len;
      } else {
        let litTree = fixedLitTree;
        let distTree = fixedDistTree;
        if (btype === 2) {
          const hlit = readBits(5) + 257;
          const hdist = readBits(5) + 1;
          const hclen = readBits(4) + 4;
          const clLens = new Uint8Array(19);
          for (let i = 0; i < hclen; i++) clLens[clOrder[i]] = readBits(3);
          const clTree = buildTree(clLens, 19);
          const allLens = new Uint8Array(hlit + hdist);
          let idx = 0;
          while (idx < hlit + hdist) {
            const sym = decodeSym(clTree);
            if (sym < 16) allLens[idx++] = sym;
            else if (sym === 16) {
              const rep = readBits(2) + 3;
              const prev = allLens[idx - 1];
              for (let r = 0; r < rep; r++) allLens[idx++] = prev;
            } else if (sym === 17) {
              const rep = readBits(3) + 3;
              for (let r = 0; r < rep; r++) allLens[idx++] = 0;
            } else {
              const rep = readBits(7) + 11;
              for (let r = 0; r < rep; r++) allLens[idx++] = 0;
            }
          }
          litTree = buildTree(allLens.subarray(0, hlit), hlit);
          distTree = buildTree(allLens.subarray(hlit), hdist);
        }
        while (true) {
          const sym = decodeSym(litTree);
          if (sym === 256) break;
          if (sym < 256) {
            ensureCap(1);
            out[outPos++] = sym;
          } else {
            const li = sym - 257;
            const length = lenBase[li] + (lenExt[li] ? readBits(lenExt[li]) : 0);
            const di = decodeSym(distTree);
            const dist = distBase[di] + (distExt[di] ? readBits(distExt[di]) : 0);
            ensureCap(length);
            for (let k = 0; k < length; k++) {
              out[outPos] = out[outPos - dist];
              outPos++;
            }
          }
        }
      }
    } while (!bfinal);
    return out.subarray(0, outPos);
  }

  async function sha256Hex(bytes) {
    if (typeof crypto === "undefined" || !crypto.subtle || !crypto.subtle.digest) return null;
    const buf = await crypto.subtle.digest("SHA-256", bytes);
    const arr = new Uint8Array(buf);
    let hex = "";
    for (let i = 0; i < arr.length; i++) hex += arr[i].toString(16).padStart(2, "0");
    return hex;
  }

  // =========================================================================
  // 3. Bit-Aligned Normalization & Pruned Unigram Viterbi DP Tokenizer
  // =========================================================================
  const BOS_ID = 0;
  const EOS_ID = 2;
  const UNK_ID = 3;
  const FIRST_REAL_ID = 4;
  const METASPACE = "\u2581";
  const UNK_PENALTY = -100.0;
  const LN_EPS = 1e-12;

  const HASH_BOUNDARY = new Set([" ","\n","\t",",",".","!","?",":",";","(",")","[","]"]);
  const HASH_STOP = new Set([" ","\n","\t","#",",",".","!","?",":",";","(",")","[","]","\"","'"]);
  const PUNCT_FOLD = {
    "，": ",", "。": ".", "！": "!", "？": "?", "：": ":", "；": ";",
    "（": "(", "）": ")", "“": '"', "”": '"', "‘": "'", "’": "'", "～": "~", "…": ".",
  };

  const isAsciiAlpha = (ch) => {
    const c = ch.charCodeAt(0);
    return (c >= 0x41 && c <= 0x5a) || (c >= 0x61 && c <= 0x7a);
  };
  const isAsciiDigit = (ch) => {
    const c = ch.charCodeAt(0);
    return c >= 0x30 && c <= 0x39;
  };
  const isHandleChar = (ch) => isAsciiAlpha(ch) || isAsciiDigit(ch) || ch === "_";
  const isUrlChar = (ch) => {
    const c = ch.charCodeAt(0);
    return c >= 0x21 && c <= 0x7e && !"< >\"'`()[]{}，".includes(ch);
  };

  function toChars(str) {
    return Array.from(str);
  }

  function startsWithSeq(str, idx, pat) {
    return str.startsWith(pat, idx);
  }

  function normalizeText(text) {
    const raw = toChars(text);
    const step1 = [];
    for (let i = 0; i < raw.length; i++) {
      const ch = raw[i];
      const cp = ch.codePointAt(0);
      if (cp === 0x200b || cp === 0x200c || cp === 0x200d || cp === 0xfeff || cp === 0x2060 || cp === 0x00ad) continue;
      if (ch === "\r") {
        if (i + 1 < raw.length && raw[i + 1] === "\n") i++;
        step1.push("\n");
      } else if (cp >= 0xff10 && cp <= 0xff19) step1.push(String.fromCharCode(cp - 0xff10 + 0x30));
      else if (cp >= 0xff21 && cp <= 0xff3a) step1.push(String.fromCharCode(cp - 0xff21 + 0x41));
      else if (cp >= 0xff41 && cp <= 0xff5a) step1.push(String.fromCharCode(cp - 0xff41 + 0x61));
      else if (ch === "\u3000" || ch === "\t") step1.push(" ");
      else if (PUNCT_FOLD[ch] !== undefined) step1.push(PUNCT_FOLD[ch]);
      else step1.push(ch);
    }
    const step2 = [];
    let nlRun = 0;
    let spRun = 0;
    let dotRun = 0;
    for (const ch of step1) {
      if (ch === "\n") {
        spRun = 0; dotRun = 0; nlRun++;
        if (nlRun <= 2) step2.push(ch);
      } else if (ch === " ") {
        nlRun = 0; dotRun = 0; spRun++;
        if (spRun === 1) step2.push(ch);
      } else if (ch === ".") {
        nlRun = 0; spRun = 0; dotRun++;
        if (dotRun === 1) step2.push(ch);
      } else {
        nlRun = 0; spRun = 0; dotRun = 0;
        step2.push(ch);
      }
    }
    const s = step2.join("");
    const res = [];
    const n = s.length;
    let i = 0;
    while (i < n) {
      if (startsWithSeq(s, i, "http://") || startsWithSeq(s, i, "https://") || startsWithSeq(s, i, "www.")) {
        let j = i;
        while (j < n && isUrlChar(s[j])) j++;
        res.push("<URL>");
        i = j;
        continue;
      }
      if (s[i] === "@" && (i === 0 || !isHandleChar(s[i - 1]))) {
        let j = i + 1;
        while (j < n && isHandleChar(s[j])) j++;
        if (j - (i + 1) >= 2) {
          res.push("<USER>");
          i = j;
          continue;
        }
      }
      if (s[i] === "#" && (i === 0 || HASH_BOUNDARY.has(s[i - 1]))) {
        let j = i + 1;
        while (j < n && !HASH_STOP.has(s[j])) j++;
        const hlen = j - (i + 1);
        if (hlen >= 1 && hlen <= 32) {
          res.push("<HASH>");
          i = j;
          continue;
        }
      }
      if (isAsciiDigit(s[i])) {
        let j = i;
        while (j < n && isAsciiDigit(s[j])) j++;
        res.push(j - i >= 3 ? "<NUM>" : s.slice(i, j));
        i = j;
        continue;
      }
      res.push(s[i]);
      i++;
    }
    let out = res.join("").replace(/^[ \t\n]+|[ \t\n]+$/g, "");
    const outChars = toChars(out);
    if (outChars.length >= 2 && ".,".includes(outChars[outChars.length - 1])) {
      outChars.pop();
      out = outChars.join("");
    }
    return out;
  }

  const utf8Decoder = typeof TextDecoder !== "undefined" ? new TextDecoder("utf-8") : null;
  function decodeUtf8(bytes, start, len) {
    const slice = bytes.subarray(start, start + len);
    if (utf8Decoder) return utf8Decoder.decode(slice);
    let s = "";
    for (let i = 0; i < len; ) {
      const b0 = slice[i++];
      if (b0 < 0x80) s += String.fromCharCode(b0);
      else if (b0 < 0xe0) s += String.fromCharCode(((b0 & 0x1f) << 6) | (slice[i++] & 0x3f));
      else if (b0 < 0xf0) s += String.fromCharCode(((b0 & 0x0f) << 12) | ((slice[i++] & 0x3f) << 6) | (slice[i++] & 0x3f));
      else {
        const cp = ((b0 & 0x07) << 18) | ((slice[i++] & 0x3f) << 12) | ((slice[i++] & 0x3f) << 6) | (slice[i++] & 0x3f);
        s += String.fromCodePoint(cp);
      }
    }
    return s;
  }

  const isCjk = (cp) =>
    (cp >= 0x4e00 && cp <= 0x9fff) || (cp >= 0x3400 && cp <= 0x4dbf) || (cp >= 0xf900 && cp <= 0xfaff);
  const CJK_BOUNDARY_PUNCT = new Set([".", ",", "!", "?", ":", ";", "(", ")", "[", "]", '"', "'", "—", "~"]);

  class PrunedUnigramVocab {
    constructor(pieceMap, maxPieceChars, vocabSize) {
      this.pieceMap = pieceMap;
      this.maxPieceChars = maxPieceChars;
      this.vocabSize = vocabSize;
    }
    static fromBlob(bytes, dv, offset, byteLen, vocabSize) {
      const end = offset + byteLen;
      let pos = offset;
      const pieceMap = new Map();
      let maxPieceChars = 1;
      for (let tid = 0; tid < vocabSize; tid++) {
        if (pos + 2 > end) throw new Error("Truncated vocab len");
        const plen = dv.getUint16(pos, true);
        pos += 2;
        if (pos + plen + 4 > end) throw new Error("Truncated vocab payload/score");
        const piece = decodeUtf8(bytes, pos, plen);
        pos += plen;
        const score = dv.getFloat32(pos, true);
        pos += 4;
        if (tid >= FIRST_REAL_ID && piece.length > 0 && !pieceMap.has(piece)) {
          pieceMap.set(piece, [tid, score]);
          const clen = toChars(piece).length;
          if (clen > maxPieceChars) maxPieceChars = clen;
        }
      }
      if (pos !== end) throw new Error("Vocab blob length mismatch");
      return new PrunedUnigramVocab(pieceMap, maxPieceChars, vocabSize);
    }
    encodeRaw(text) {
      const norm = normalizeText(text);
      if (!norm) return [];
      const parts = norm.split(/\s+/).filter(Boolean);
      if (!parts.length) return [];
      let joined = METASPACE + parts[0];
      let prevChars = toChars(parts[0]);
      let prevLast = prevChars[prevChars.length - 1];
      for (let pi = 1; pi < parts.length; pi++) {
        const curChars = toChars(parts[pi]);
        const curFirst = curChars[0];
        const plCp = prevLast.codePointAt(0);
        const cfCp = curFirst.codePointAt(0);
        const omit =
          (isCjk(cfCp) && (isCjk(plCp) || CJK_BOUNDARY_PUNCT.has(prevLast))) ||
          (isCjk(plCp) && CJK_BOUNDARY_PUNCT.has(curFirst));
        if (!omit) joined += METASPACE;
        joined += parts[pi];
        prevLast = curChars[curChars.length - 1];
      }
      const chars = toChars(joined);
      const n = chars.length;
      const bestScore = new Float64Array(n + 1).fill(-Infinity);
      const backPos = new Int32Array(n + 1);
      const backTid = new Int32Array(n + 1).fill(UNK_ID);
      bestScore[0] = 0.0;

      const maxL = this.maxPieceChars;
      const pMap = this.pieceMap;
      for (let i = 0; i < n; i++) {
        const base = bestScore[i];
        if (base === -Infinity) continue;
        const hi = Math.min(maxL, n - i);
        let sub = "";
        for (let len = 1; len <= hi; len++) {
          sub += chars[i + len - 1];
          const entry = pMap.get(sub);
          if (entry !== undefined) {
            const cand = base + entry[1];
            const j = i + len;
            if (cand > bestScore[j]) {
              bestScore[j] = cand;
              backPos[j] = i;
              backTid[j] = entry[0];
            }
          }
        }
        const candUnk = base + UNK_PENALTY;
        if (candUnk > bestScore[i + 1]) {
          bestScore[i + 1] = candUnk;
          backPos[i + 1] = i;
          backTid[i + 1] = UNK_ID;
        }
      }

      const ids = [];
      let pos = n;
      while (pos > 0) {
        ids.push(backTid[pos]);
        pos = backPos[pos];
      }
      ids.reverse();
      return ids;
    }
  }

  function getShortWindows(rawIds, windowSize, windowStride, maxWindows) {
    const n = rawIds.length;
    if (n === 0) return [[BOS_ID, EOS_ID]];
    if (n <= windowSize) return [[BOS_ID, ...rawIds, EOS_ID]];
    const span = n - windowSize;
    const stride = Math.max(1, windowStride);
    const starts = [];
    if (maxWindows <= 1) {
      starts.push(0);
    } else if (span <= (maxWindows - 1) * stride) {
      let pos = 0;
      while (pos < span) {
        starts.push(pos);
        pos += stride;
      }
      if (starts.length === 0 || starts[starts.length - 1] !== span) starts.push(span);
    } else {
      for (let w = 0; w < maxWindows; w++) {
        starts.push(Math.floor((w * span) / (maxWindows - 1)));
      }
    }
    return starts.map((s) => [BOS_ID, ...rawIds.slice(s, s + windowSize), EOS_ID]);
  }

  // =========================================================================
  // 4. Pure-JS SFM v2 Fallback Engine (Post-LN BERT, Bit-Aligned)
  // =========================================================================
  function geluTanh(x) {
    return 0.5 * x * (1.0 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
  }
  function sigmoid(x) {
    const xc = Math.max(-40, Math.min(40, x));
    return 1.0 / (1.0 + Math.exp(-xc));
  }
  function layerNormInplace(x, w, b) {
    const d = x.length;
    let sum = 0;
    for (let i = 0; i < d; i++) sum += x[i];
    const mean = sum / d;
    let v = 0;
    for (let i = 0; i < d; i++) { const df = x[i] - mean; v += df * df; }
    const inv = 1.0 / Math.sqrt(v / d + LN_EPS);
    for (let i = 0; i < d; i++) x[i] = (x[i] - mean) * inv * w[i] + b[i];
  }
  function linear(inp, w, b, out) {
    const k = inp.length, m = out.length;
    for (let r = 0; r < m; r++) {
      let s = b[r];
      const base = r * k;
      for (let c = 0; c < k; c++) s += inp[c] * w[base + c];
      out[r] = s;
    }
  }

  function linearBatchQ8(xBatch, tLen, k, wScales, wQ, bias, outBatch, m) {
    for (let r = 0; r < m; r++) {
      const rowOff = r * k;
      const sc = wScales[r];
      const b = bias[r];
      let t = 0;
      for (; t + 4 <= tLen; t += 4) {
        const xb0 = t * k, xb1 = (t + 1) * k, xb2 = (t + 2) * k, xb3 = (t + 3) * k;
        let s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        let i = 0;
        for (; i + 4 <= k; i += 4) {
          const w0 = wQ[rowOff + i], w1 = wQ[rowOff + i + 1], w2 = wQ[rowOff + i + 2], w3 = wQ[rowOff + i + 3];
          s0 += xBatch[xb0 + i] * w0 + xBatch[xb0 + i + 1] * w1 + xBatch[xb0 + i + 2] * w2 + xBatch[xb0 + i + 3] * w3;
          s1 += xBatch[xb1 + i] * w0 + xBatch[xb1 + i + 1] * w1 + xBatch[xb1 + i + 2] * w2 + xBatch[xb1 + i + 3] * w3;
          s2 += xBatch[xb2 + i] * w0 + xBatch[xb2 + i + 1] * w1 + xBatch[xb2 + i + 2] * w2 + xBatch[xb2 + i + 3] * w3;
          s3 += xBatch[xb3 + i] * w0 + xBatch[xb3 + i + 1] * w1 + xBatch[xb3 + i + 2] * w2 + xBatch[xb3 + i + 3] * w3;
        }
        for (; i < k; i++) {
          const wv = wQ[rowOff + i];
          s0 += xBatch[xb0 + i] * wv;
          s1 += xBatch[xb1 + i] * wv;
          s2 += xBatch[xb2 + i] * wv;
          s3 += xBatch[xb3 + i] * wv;
        }
        outBatch[t * m + r] = s0 * sc + b;
        outBatch[(t + 1) * m + r] = s1 * sc + b;
        outBatch[(t + 2) * m + r] = s2 * sc + b;
        outBatch[(t + 3) * m + r] = s3 * sc + b;
      }
      for (; t < tLen; t++) {
        const xb = t * k;
        let s = 0.0;
        let i = 0;
        for (; i + 4 <= k; i += 4) {
          s += xBatch[xb + i] * wQ[rowOff + i]
             + xBatch[xb + i + 1] * wQ[rowOff + i + 1]
             + xBatch[xb + i + 2] * wQ[rowOff + i + 2]
             + xBatch[xb + i + 3] * wQ[rowOff + i + 3];
        }
        for (; i < k; i++) s += xBatch[xb + i] * wQ[rowOff + i];
        outBatch[t * m + r] = s * sc + b;
      }
    }
  }

  function createPureJsEngine(sfmBytes) {
    const u8 = sfmBytes instanceof Uint8Array ? sfmBytes : new Uint8Array(sfmBytes);
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    if (u8.byteLength < 64) throw new Error("SFM too short");
    const magic = String.fromCharCode(u8[0], u8[1], u8[2], u8[3]);
    const version = dv.getUint32(4, true);
    if (magic !== "SFM0" || version !== 2) throw new Error(`Unsupported SFM ${magic} format ${version}`);

    let p = 8;
    const u32 = () => { const v = dv.getUint32(p, true); p += 4; return v; };
    const vocabSize = u32(), dModel = u32(), nLayers = u32(), nHeads = u32(), dFf = u32(), maxSeqLen = u32();
    const windowSize = u32(), windowStride = u32(), maxWindows = u32(), numDims = u32(), vocabByteLen = u32(), flags = u32();
    u32(); u32(); // reserved

    const vocab = PrunedUnigramVocab.fromBlob(u8, dv, p, vocabByteLen, vocabSize);
    p += vocabByteLen;

    const readF32 = (cnt) => {
      const out = new Float32Array(cnt);
      for (let i = 0; i < cnt; i++) { out[i] = dv.getFloat32(p, true); p += 4; }
      return out;
    };
    const readQRowRaw = (rows, cols) => {
      const scales = readF32(rows);
      const qLen = rows * cols;
      const q = new Int8Array(u8.buffer, u8.byteOffset + p, qLen).slice();
      p += qLen;
      return { s: scales, q };
    };

    const calScale = readF32(numDims), calBias = readF32(numDims);
    const posEmb = readF32(maxSeqLen * dModel);
    const embLnW = readF32(dModel), embLnB = readF32(dModel);
    const wordEmb = readQRowRaw(vocabSize, dModel);
    const blocks = [];
    for (let l = 0; l < nLayers; l++) {
      const qkv = readQRowRaw(3 * dModel, dModel);
      const qkvb = readF32(3 * dModel);
      const out = readQRowRaw(dModel, dModel);
      const outb = readF32(dModel);
      const ln1w = readF32(dModel), ln1b = readF32(dModel);
      const ff1 = readQRowRaw(dFf, dModel);
      const ff1b = readF32(dFf);
      const ff2 = readQRowRaw(dModel, dFf);
      const ff2b = readF32(dModel);
      const ln2w = readF32(dModel), ln2b = readF32(dModel);
      blocks.push({
        qkvs: qkv.s, qkvq: qkv.q, qkvb,
        outs: out.s, outq: out.q, outb,
        ln1w, ln1b,
        ff1s: ff1.s, ff1q: ff1.q, ff1b,
        ff2s: ff2.s, ff2q: ff2.q, ff2b,
        ln2w, ln2b,
      });
    }
    const headLnW = readF32(dModel), headLnB = readF32(dModel);
    const headFcW = readF32(numDims * dModel), headFcB = readF32(numDims);
    if (p !== u8.byteLength) throw new Error("SFM trailing bytes mismatch");

    const hd = dModel / nHeads;
    const invSqrtHd = 1.0 / Math.sqrt(hd);
    const useEvGate = (flags & 1) !== 0;

    // Reusable scratch buffers across windows and layers (zero GC churn)
    let capT = 0;
    let xBuf, qkvBuf, attnScBuf, ctxBuf, projBuf, ffBuf;
    const ensureScratch = (tLen) => {
      if (tLen <= capT) return;
      capT = tLen;
      xBuf = new Float32Array(capT * dModel);
      qkvBuf = new Float32Array(capT * 3 * dModel);
      attnScBuf = new Float32Array(capT);
      ctxBuf = new Float32Array(capT * dModel);
      projBuf = new Float32Array(capT * dModel);
      ffBuf = new Float32Array(capT * dFf);
    };
    const pooled = new Float32Array(dModel);

    return {
      backend: "pure-js",
      info: { vocabSize, dModel, nLayers, nHeads, dFf, maxSeqLen, windowSize, numDims, windowStride, useEvGate },
      encode(text) { return vocab.encodeRaw(text); },
      score(text) {
        const rawIds = vocab.encodeRaw(text);
        const rawLen = rawIds.length;
        const windows = getShortWindows(rawIds, windowSize, windowStride, maxWindows);

        const scoreWindow = (ids) => {
          const tLen = ids.length;
          ensureScratch(tLen);
          const x = xBuf.subarray(0, tLen * dModel);
          const qkvAll = qkvBuf.subarray(0, tLen * 3 * dModel);
          const attnSc = attnScBuf.subarray(0, tLen);
          const ctxAll = ctxBuf.subarray(0, tLen * dModel);
          const projAll = projBuf.subarray(0, tLen * dModel);
          const ffAll = ffBuf.subarray(0, tLen * dFf);

          for (let t = 0; t < tLen; t++) {
            const tid = ids[t];
            const wsc = wordEmb.s[tid];
            const wb = tid * dModel;
            const pb = t * dModel;
            const row = x.subarray(t * dModel, (t + 1) * dModel);
            for (let j = 0; j < dModel; j++) row[j] = wordEmb.q[wb + j] * wsc + posEmb[pb + j];
            layerNormInplace(row, embLnW, embLnB);
          }

          for (const blk of blocks) {
            linearBatchQ8(x, tLen, dModel, blk.qkvs, blk.qkvq, blk.qkvb, qkvAll, 3 * dModel);
            ctxAll.fill(0);
            for (let h = 0; h < nHeads; h++) {
              for (let t = 0; t < tLen; t++) {
                const qBase = t * 3 * dModel + h * hd;
                let maxS = -Infinity;
                for (let s = 0; s < tLen; s++) {
                  const kBase = s * 3 * dModel + dModel + h * hd;
                  let dot = 0;
                  for (let j = 0; j < hd; j++) dot += qkvAll[qBase + j] * qkvAll[kBase + j];
                  const sc = dot * invSqrtHd;
                  attnSc[s] = sc;
                  if (sc > maxS) maxS = sc;
                }
                let sumE = 0;
                for (let s = 0; s < tLen; s++) { const e = Math.exp(attnSc[s] - maxS); attnSc[s] = e; sumE += e; }
                const invSum = 1.0 / sumE;
                const dstBase = t * dModel + h * hd;
                for (let s = 0; s < tLen; s++) {
                  const w = attnSc[s] * invSum;
                  const vBase = s * 3 * dModel + 2 * dModel + h * hd;
                  for (let j = 0; j < hd; j++) ctxAll[dstBase + j] += w * qkvAll[vBase + j];
                }
              }
            }
            linearBatchQ8(ctxAll, tLen, dModel, blk.outs, blk.outq, blk.outb, projAll, dModel);
            for (let t = 0; t < tLen; t++) {
              const row = x.subarray(t * dModel, (t + 1) * dModel);
              const rb = t * dModel;
              for (let j = 0; j < dModel; j++) row[j] += projAll[rb + j];
              layerNormInplace(row, blk.ln1w, blk.ln1b);
            }
            linearBatchQ8(x, tLen, dModel, blk.ff1s, blk.ff1q, blk.ff1b, ffAll, dFf);
            const ffLen = tLen * dFf;
            for (let j = 0; j < ffLen; j++) ffAll[j] = geluTanh(ffAll[j]);
            linearBatchQ8(ffAll, tLen, dFf, blk.ff2s, blk.ff2q, blk.ff2b, projAll, dModel);
            for (let t = 0; t < tLen; t++) {
              const row = x.subarray(t * dModel, (t + 1) * dModel);
              const rb = t * dModel;
              for (let j = 0; j < dModel; j++) row[j] += projAll[rb + j];
              layerNormInplace(row, blk.ln2w, blk.ln2b);
            }
          }

          pooled.fill(0);
          for (let t = 0; t < tLen; t++) {
            const rb = t * dModel;
            for (let j = 0; j < dModel; j++) pooled[j] += x[rb + j];
          }
          const invT = 1.0 / Math.max(tLen, 1);
          for (let j = 0; j < dModel; j++) pooled[j] *= invT;
          layerNormInplace(pooled, headLnW, headLnB);

          const logits = new Float32Array(numDims);
          linear(pooled, headFcW, headFcB, logits);
          return logits;
        };

        const agg = new Float32Array(numDims);
        for (let wi = 0; wi < windows.length; wi++) {
          const lg = scoreWindow(windows[wi]);
          if (wi === 0) agg.set(lg);
          else {
            for (let i = 0; i < numDims; i++) {
              if (i < 4) { if (lg[i] > agg[i]) agg[i] = lg[i]; }
              else agg[i] += lg[i];
            }
          }
        }
        if (windows.length > 1) {
          for (let i = 4; i < numDims; i++) agg[i] /= windows.length;
        }

        const gate = useEvGate ? 1.0 - Math.exp(-Math.pow(rawLen / 4.0, 2)) : 1.0;
        const scores = new Array(numDims);
        for (let i = 0; i < numDims; i++) {
          const p = sigmoid(agg[i] * calScale[i] + calBias[i]);
          scores[i] = useEvGate && i < 4 ? p * gate : p;
        }
        return { scores, tokLen: rawLen };
      },
    };
  }

  // Deterministic 64-bit FNV-1a hash (returned as 16-char hex string)
  function hashText(text) {
    let h1 = 0x811c9dc5 >>> 0;
    let h2 = 0xcbf29ce4 >>> 0;
    for (let i = 0; i < text.length; i++) {
      const c = text.charCodeAt(i);
      h1 ^= c;
      h1 = Math.imul(h1, 0x01000193) >>> 0;
      h2 ^= (c + (i & 255));
      h2 = Math.imul(h2, 0x01000193) >>> 0;
    }
    return h1.toString(16).padStart(8, "0") + h2.toString(16).padStart(8, "0");
  }

  async function gunzipAsync(src) {
    const u8 = src instanceof Uint8Array ? src : new Uint8Array(src);
    if (typeof DecompressionStream === "function" && typeof Response === "function") {
      try {
        const ds = new DecompressionStream("gzip");
        const writer = ds.writable.getWriter();
        writer.write(u8);
        writer.close();
        const buf = await new Response(ds.readable).arrayBuffer();
        return new Uint8Array(buf);
      } catch {
        // Fallback to Pure-JS gunzip if stream fails
      }
    }
    return gunzipBytes(u8);
  }

  // Per-origin IndexedDB binary cache for ~15ms warm startups (no Base64/gunzip overhead)
  const IDB_NAME = "slop_filter_bin_v1";
  const IDB_STORE = "artifacts";
  const IDB_KEY = "current";

  function openArtifactDb() {
    if (typeof indexedDB === "undefined") return Promise.resolve(null);
    return new Promise((resolve) => {
      try {
        const req = indexedDB.open(IDB_NAME, 1);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(IDB_STORE)) db.createObjectStore(IDB_STORE);
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => resolve(null);
      } catch {
        resolve(null);
      }
    });
  }

  async function idbGetArtifacts() {
    const db = await openArtifactDb();
    if (!db) return null;
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(IDB_STORE, "readonly");
        const req = tx.objectStore(IDB_STORE).get(IDB_KEY);
        req.onsuccess = () => { db.close(); resolve(req.result || null); };
        req.onerror = () => { db.close(); resolve(null); };
      } catch {
        try { db.close(); } catch { /* ignore */ }
        resolve(null);
      }
    });
  }

  async function idbPutArtifacts(entry) {
    const db = await openArtifactDb();
    if (!db) return;
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(IDB_STORE, "readwrite");
        tx.objectStore(IDB_STORE).put(entry, IDB_KEY);
        tx.oncomplete = () => { db.close(); resolve(); };
        tx.onerror = () => { db.close(); resolve(); };
      } catch {
        try { db.close(); } catch { /* ignore */ }
        resolve();
      }
    });
  }

  // Inline Blob Web Worker running WASM off the main thread
  function createWorkerEngine(wasmBytes, sfmBytes) {
    if (typeof Worker !== "function" || typeof Blob !== "function" || typeof URL === "undefined" || !URL.createObjectURL) {
      return Promise.reject(new Error("Web Worker unavailable"));
    }
    const workerSrc = `
      "use strict";
      let ex = null, outPtr = 0, numDims = 8, enc = new TextEncoder();
      self.onmessage = (e) => {
        const msg = e.data;
        if (msg.type === "init") {
          try {
            const mod = new WebAssembly.Module(msg.wasmBuf);
            const inst = new WebAssembly.Instance(mod, {});
            ex = inst.exports;
            const sfm = new Uint8Array(msg.sfmBuf);
            const mPtr = ex.alloc(sfm.length);
            new Uint8Array(ex.memory.buffer, mPtr, sfm.length).set(sfm);
            const rc = ex.init_model(mPtr, sfm.length);
            ex.dealloc(mPtr, sfm.length);
            if (rc !== 0) throw new Error("WASM init_model failed: " + rc);
            const infoPtr = ex.alloc(10 * 4);
            ex.get_model_info(infoPtr);
            const infoArr = new Uint32Array(ex.memory.buffer, infoPtr, 10).slice();
            ex.dealloc(infoPtr, 10 * 4);
            numDims = infoArr[7];
            outPtr = ex.alloc((numDims + 1) * 4);
            self.postMessage({ type: "ready", info: {
              vocabSize: infoArr[0], dModel: infoArr[1], nLayers: infoArr[2], nHeads: infoArr[3],
              dFf: infoArr[4], maxSeqLen: infoArr[5], windowSize: infoArr[6], numDims,
              windowStride: infoArr[8], useEvGate: infoArr[9] === 1,
            }});
          } catch (err) {
            self.postMessage({ type: "init_error", error: String(err && err.message || err) });
          }
          return;
        }
        if (msg.type === "score") {
          try {
            const b = enc.encode(msg.text);
            const tPtr = b.length ? ex.alloc(b.length) : 0;
            if (b.length) new Uint8Array(ex.memory.buffer, tPtr, b.length).set(b);
            const rc = ex.score_utf8(tPtr, b.length, outPtr);
            if (tPtr) ex.dealloc(tPtr, b.length);
            if (rc !== 0) throw new Error("WASM score_utf8 failed: " + rc);
            const out = new Float32Array(ex.memory.buffer, outPtr, numDims + 1);
            const scores = new Array(numDims);
            for (let i = 0; i < numDims; i++) scores[i] = out[i];
            self.postMessage({ type: "score_ok", id: msg.id, scores, tokLen: Math.round(out[numDims]) });
          } catch (err) {
            self.postMessage({ type: "score_err", id: msg.id, error: String(err && err.message || err) });
          }
        }
      };
    `;
    const blobUrl = URL.createObjectURL(new Blob([workerSrc], { type: "text/javascript" }));
    return new Promise((resolve, reject) => {
      let worker;
      let settled = false;
      let nextId = 1;
      const pending = new Map();
      try {
        worker = new Worker(blobUrl);
      } catch (err) {
        URL.revokeObjectURL(blobUrl);
        return reject(err);
      }
      const failInit = (err) => {
        if (settled) return;
        settled = true;
        try { worker.terminate(); } catch { /* ignore */ }
        URL.revokeObjectURL(blobUrl);
        reject(err instanceof Error ? err : new Error(String(err)));
      };
      worker.onerror = (ev) => {
        if (!settled) failInit(ev && ev.message ? ev.message : "Worker CSP/load error");
        else {
          for (const [, p] of pending) p.reject(new Error("Worker crashed"));
          pending.clear();
        }
      };
      worker.onmessage = (e) => {
        const msg = e.data;
        if (msg.type === "ready") {
          settled = true;
          URL.revokeObjectURL(blobUrl);
          resolve({
            backend: "wasm-worker",
            isWorker: true,
            info: msg.info,
            scoreAsync(text) {
              return new Promise((res, rej) => {
                const id = nextId++;
                pending.set(id, { resolve: res, reject: rej });
                worker.postMessage({ type: "score", id, text });
              });
            },
            terminate() {
              try { worker.terminate(); } catch { /* ignore */ }
              for (const [, p] of pending) p.reject(new Error("Worker terminated"));
              pending.clear();
            },
          });
        } else if (msg.type === "init_error") {
          failInit(msg.error);
        } else if (msg.type === "score_ok") {
          const p = pending.get(msg.id);
          if (p) { pending.delete(msg.id); p.resolve({ scores: msg.scores, tokLen: msg.tokLen }); }
        } else if (msg.type === "score_err") {
          const p = pending.get(msg.id);
          if (p) { pending.delete(msg.id); p.reject(new Error(msg.error)); }
        }
      };
      const wasmCopy = wasmBytes.slice().buffer;
      const sfmCopy = sfmBytes.slice().buffer;
      worker.postMessage({ type: "init", wasmBuf: wasmCopy, sfmBuf: sfmCopy }, [wasmCopy, sfmCopy]);
    });
  }

  // =========================================================================
  // 5. WASM Loader + Shared Chunked Release Cache (GM_xmlhttpRequest + GM_setValue)
  // =========================================================================
  function createWasmEngine(wasmBytes, sfmBytes) {
    const mod = new WebAssembly.Module(wasmBytes);
    const inst = new WebAssembly.Instance(mod, {});
    const ex = inst.exports;
    const mPtr = ex.alloc(sfmBytes.length);
    new Uint8Array(ex.memory.buffer, mPtr, sfmBytes.length).set(sfmBytes);
    const initRc = ex.init_model(mPtr, sfmBytes.length);
    ex.dealloc(mPtr, sfmBytes.length);
    if (initRc !== 0) throw new Error(`WASM init_model failed: ${initRc}`);

    const infoPtr = ex.alloc(10 * 4);
    ex.get_model_info(infoPtr);
    const infoArr = new Uint32Array(ex.memory.buffer, infoPtr, 10).slice();
    ex.dealloc(infoPtr, 10 * 4);
    const numDims = infoArr[7];
    const outPtr = ex.alloc((numDims + 1) * 4);

    return {
      backend: "wasm-simd128",
      info: {
        vocabSize: infoArr[0], dModel: infoArr[1], nLayers: infoArr[2], nHeads: infoArr[3],
        dFf: infoArr[4], maxSeqLen: infoArr[5], windowSize: infoArr[6], numDims,
        windowStride: infoArr[8], useEvGate: infoArr[9] === 1,
      },
      score(text) {
        const enc = utf8Encode(text);
        const tPtr = enc.length ? ex.alloc(enc.length) : 0;
        if (enc.length) new Uint8Array(ex.memory.buffer, tPtr, enc.length).set(enc);
        const rc = ex.score_utf8(tPtr, enc.length, outPtr);
        if (tPtr) ex.dealloc(tPtr, enc.length);
        if (rc !== 0) throw new Error(`WASM score_utf8 failed: ${rc}`);
        const out = new Float32Array(ex.memory.buffer, outPtr, numDims + 1);
        const scores = new Array(numDims);
        for (let i = 0; i < numDims; i++) scores[i] = out[i];
        return { scores, tokLen: Math.round(out[numDims]) };
      },
    };
  }

  function gmRequest(url, responseType, gmXhrFn, onProgress) {
    const fn = gmXhrFn || (typeof GM_xmlhttpRequest === "function" ? GM_xmlhttpRequest : null);
    if (!fn) return Promise.reject(new Error("GM_xmlhttpRequest unavailable"));
    return new Promise((resolve, reject) => {
      fn({
        method: "GET",
        url,
        responseType,
        timeout: 120000,
        onprogress: (e) => {
          if (typeof onProgress === "function") {
            onProgress({
              loaded: e && typeof e.loaded === "number" ? e.loaded : 0,
              total: e && e.lengthComputable && typeof e.total === "number" ? e.total : 0,
            });
          }
        },
        onload: (res) => {
          if (res.status >= 200 && res.status < 300) resolve(res.response);
          else reject(new Error(`HTTP ${res.status} fetching ${url}`));
        },
        onerror: () => reject(new Error(`Network error fetching ${url}`)),
        ontimeout: () => reject(new Error(`Timeout fetching ${url}`)),
      });
    });
  }

  function saveChunked(prefix, bytes, gmGet, gmSet, gmDel) {
    const b64 = bytesToB64(bytes);
    const oldCount = Number(gmGet(`${prefix}_count`, 0)) || 0;
    const count = Math.ceil(b64.length / CACHE_CHUNK_CHARS);
    for (let i = 0; i < count; i++) {
      gmSet(`${prefix}${i}`, b64.slice(i * CACHE_CHUNK_CHARS, (i + 1) * CACHE_CHUNK_CHARS));
    }
    for (let i = count; i < oldCount; i++) gmDel(`${prefix}${i}`);
    gmSet(`${prefix}_count`, count);
    return count;
  }

  function loadChunked(prefix, gmGet) {
    const count = Number(gmGet(`${prefix}_count`, 0)) || 0;
    if (count <= 0) return null;
    const parts = [];
    for (let i = 0; i < count; i++) {
      const ch = gmGet(`${prefix}${i}`, null);
      if (typeof ch !== "string") return null;
      parts.push(ch);
    }
    return b64ToBytes(parts.join(""));
  }

  function resolveUrl(base, file) {
    if (/^https?:\/\//.test(file)) return file;
    return base.replace(/[^/]*$/, "") + file;
  }

  async function loadReleaseArtifacts(manifestUrl, opts = {}) {
    const gmGet = opts.gmGet || ((k, d) => GM_getValue(k, d));
    const gmSet = opts.gmSet || ((k, v) => GM_setValue(k, v));
    const gmDel = opts.gmDel || ((k) => GM_deleteValue(k));
    const gmXhr = opts.gmXhr || undefined;
    const forceRefresh = Boolean(opts.forceRefresh);
    const emit = typeof opts.onProgress === "function" ? opts.onProgress : () => {};

    const meta = gmGet(CACHE_META_KEY, null);
    if (!forceRefresh && meta && typeof indexedDB !== "undefined") {
      const idbHit = await idbGetArtifacts();
      if (
        idbHit &&
        idbHit.modelSha256 === meta.modelSha256 &&
        idbHit.wasmSha256 === meta.wasmSha256 &&
        idbHit.sfmBuf &&
        idbHit.wasmBuf
      ) {
        emit({ phase: "cache_hit", loaded: idbHit.sfmBuf.byteLength, total: idbHit.sfmBuf.byteLength, version: meta.version || "" });
        emit({ phase: "initializing", loaded: 0, total: 0, version: meta.version || "" });
        return {
          meta,
          sfmBytes: new Uint8Array(idbHit.sfmBuf),
          wasmBytes: new Uint8Array(idbHit.wasmBuf),
          source: "cache",
        };
      }
    }

    let modelGz = !forceRefresh ? loadChunked(MODEL_CHUNK_PREFIX, gmGet) : null;
    let wasmGz = !forceRefresh ? loadChunked(WASM_CHUNK_PREFIX, gmGet) : null;

    if (!forceRefresh && meta && modelGz && wasmGz) {
      emit({ phase: "cache_hit", loaded: modelGz.length, total: modelGz.length, version: meta.version || "" });
      emit({ phase: "initializing", loaded: 0, total: 0, version: meta.version || "" });
      const [sfmBytes, wasmBytes] = await Promise.all([gunzipAsync(modelGz), gunzipAsync(wasmGz)]);
      if (typeof indexedDB !== "undefined") {
        idbPutArtifacts({
          modelSha256: meta.modelSha256,
          wasmSha256: meta.wasmSha256,
          version: meta.version || "",
          sfmBuf: sfmBytes.slice().buffer,
          wasmBuf: wasmBytes.slice().buffer,
        }).catch(() => {});
      }
      return { meta, sfmBytes, wasmBytes, source: "cache" };
    }

    emit({ phase: "checking", loaded: 0, total: 0 });
    const manifestText = await gmRequest(manifestUrl, "text", gmXhr);
    const manifest = JSON.parse(manifestText);
    if (!manifest.model || !manifest.wasm) throw new Error("manifest.json missing model or wasm entry");
    const ver = manifest.version || "0.0.0";

    const needModel = forceRefresh || !meta || meta.modelSha256 !== manifest.model.gz_sha256 || !modelGz;
    const needWasm = forceRefresh || !meta || meta.wasmSha256 !== manifest.wasm.gz_sha256 || !wasmGz;

    if (needModel) {
      const url = resolveUrl(manifestUrl, manifest.model.file);
      const expectedTotal = Number(manifest.model.gz_bytes) || 0;
      emit({ phase: "downloading_model", loaded: 0, total: expectedTotal, version: ver });
      const buf = await gmRequest(url, "arraybuffer", gmXhr, (p) => {
        emit({
          phase: "downloading_model",
          loaded: p.loaded,
          total: p.total || expectedTotal,
          version: ver,
        });
      });
      const bytes = new Uint8Array(buf);
      emit({ phase: "verifying_model", loaded: bytes.length, total: bytes.length, version: ver });
      const digest = await sha256Hex(bytes);
      if (digest && manifest.model.gz_sha256 && digest !== manifest.model.gz_sha256) {
        throw new Error(`Model SHA-256 mismatch: expected ${manifest.model.gz_sha256}, got ${digest}`);
      }
      saveChunked(MODEL_CHUNK_PREFIX, bytes, gmGet, gmSet, gmDel);
      modelGz = bytes;
    }
    if (needWasm) {
      const url = resolveUrl(manifestUrl, manifest.wasm.file);
      const expectedTotal = Number(manifest.wasm.gz_bytes) || 0;
      emit({ phase: "downloading_wasm", loaded: 0, total: expectedTotal, version: ver });
      const buf = await gmRequest(url, "arraybuffer", gmXhr, (p) => {
        emit({
          phase: "downloading_wasm",
          loaded: p.loaded,
          total: p.total || expectedTotal,
          version: ver,
        });
      });
      const bytes = new Uint8Array(buf);
      emit({ phase: "verifying_wasm", loaded: bytes.length, total: bytes.length, version: ver });
      const digest = await sha256Hex(bytes);
      if (digest && manifest.wasm.gz_sha256 && digest !== manifest.wasm.gz_sha256) {
        throw new Error(`WASM SHA-256 mismatch: expected ${manifest.wasm.gz_sha256}, got ${digest}`);
      }
      saveChunked(WASM_CHUNK_PREFIX, bytes, gmGet, gmSet, gmDel);
      wasmGz = bytes;
    }

    const newMeta = {
      version: ver,
      manifestUrl,
      modelSha256: manifest.model.gz_sha256,
      modelGzBytes: modelGz.length,
      wasmSha256: manifest.wasm.gz_sha256,
      wasmGzBytes: wasmGz.length,
      updatedAt: new Date().toISOString(),
    };
    gmSet(CACHE_META_KEY, newMeta);
    emit({ phase: "initializing", loaded: 0, total: 0, version: ver });
    const [sfmBytes, wasmBytes] = await Promise.all([gunzipAsync(modelGz), gunzipAsync(wasmGz)]);
    if (typeof indexedDB !== "undefined") {
      idbPutArtifacts({
        modelSha256: newMeta.modelSha256,
        wasmSha256: newMeta.wasmSha256,
        version: ver,
        sfmBuf: sfmBytes.slice().buffer,
        wasmBuf: wasmBytes.slice().buffer,
      }).catch(() => {});
    }
    return { meta: newMeta, sfmBytes, wasmBytes, source: "network" };
  }

  function computeQueuePriority(rect, vh, scrollDir, isScrolling) {
    const safeVh = Math.max(1, vh || 900);
    const prefetchPx = Math.max(2400, safeVh * 3);
    const isVisible = rect.bottom > 0 && rect.top < safeVh;
    const isBelow = rect.top >= safeVh;
    const isAbove = rect.bottom <= 0;

    if (isScrolling && scrollDir >= 0) {
      if (isBelow && rect.top <= safeVh + prefetchPx) return [0, rect.top - safeVh];
      if (isVisible) return [1, rect.top >= 0 ? rect.top : safeVh + Math.abs(rect.top)];
      if (isBelow) return [2, rect.top - safeVh];
      return [3, -rect.bottom];
    }
    if (isScrolling && scrollDir < 0) {
      if (isAbove && rect.bottom >= -prefetchPx) return [0, -rect.bottom];
      if (isVisible) return [1, Math.max(0, safeVh - rect.bottom)];
      if (isAbove) return [2, -rect.bottom];
      return [3, rect.top - safeVh];
    }
    if (isVisible) return [0, Math.max(0, rect.top)];
    if (isBelow && rect.top <= safeVh + prefetchPx) return [1, rect.top - safeVh];
    if (isBelow) return [2, rect.top - safeVh];
    return [3, -rect.bottom];
  }

  function decideCollapsePlan(rect, vh, fromCache) {
    if (fromCache || !rect) return "instant";
    const safeVh = Math.max(1, vh || 900);
    if (rect.bottom <= 0) return "instant_anchor";
    if (rect.top >= safeVh) return "instant";
    return "animate";
  }

  // Test hook ONLY when running headless outside browser DOM (Node/Bun parity suite)
  if (typeof window === "undefined") {
    globalThis.__SLOP_FILTER_TEST__ = {
      NUM_DIMS,
      DIM_NAMES,
      DEFAULT_WEIGHTS,
      computePolicyScore,
      gunzipBytes,
      bytesToB64,
      b64ToBytes,
      normalizeText,
      hashText,
      getDimDisplayLabel,
      buildFeedbackRecord,
      loadFeedbackSamples,
      upsertFeedbackSample,
      removeFeedbackSample,
      clearFeedbackSamples,
      formatFeedbackJsonl,
      formatFeedbackJson,
      computeQueuePriority,
      decideCollapsePlan,
      createPureJsEngine,
      createWasmEngine,
      loadReleaseArtifacts,
    };
    return;
  }

  // =========================================================================
  // 6. Browser Integration, Live Status, Hover-Peek & Native <dialog> UI
  // =========================================================================
  const DEFAULT_PREFS = {
    threshold: 0.6,
    weights: [...DEFAULT_WEIGHTS],
    manifestUrl: DEFAULT_MANIFEST_URL,
    displayMode: "collapse", // "collapse" | "dim"
  };
  const ACTIVE_PHASES = new Set([
    "checking",
    "downloading_model",
    "verifying_model",
    "downloading_wasm",
    "verifying_wasm",
    "initializing",
  ]);
  const WEIGHT_CHOICES = [
    { value: 1, label: "屏蔽 (1.0)", tone: "block" },
    { value: 0.6, label: "轻度过滤 (0.6)", tone: "mild" },
    { value: 0, label: "忽略 (0.0)", tone: "ignore" },
    { value: -0.35, label: "轻微保护 (-0.35)", tone: "protect" },
    { value: -0.6, label: "强保护 (-0.6)", tone: "protect" },
  ];

  function nearestWeightChoice(w) {
    return WEIGHT_CHOICES.reduce((a, b) => (Math.abs(b.value - w) < Math.abs(a.value - w) ? b : a));
  }

  function formatBytes(bytes) {
    const n = Number(bytes) || 0;
    if (n <= 0) return "0 KB";
    if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
    return `${Math.max(1, Math.round(n / 1024))} KB`;
  }

  function formatBackendLabel(backend) {
    if (backend === "wasm-worker") return "WASM Worker";
    if (backend === "wasm-simd128") return "WASM 加速";
    if (backend === "pure-js") return "纯 JS 引擎";
    return backend || "未加载";
  }

  function loadPrefs() {
    try {
      const saved = GM_getValue(PREFS_KEY, null);
      if (!saved) return { ...DEFAULT_PREFS, weights: [...DEFAULT_WEIGHTS] };
      const weights =
        Array.isArray(saved.weights) && saved.weights.length === NUM_DIMS
          ? saved.weights.map((v) => Math.max(-1, Math.min(1, Number(v) || 0)))
          : [...DEFAULT_WEIGHTS];
      return {
        threshold: Math.max(0.2, Math.min(0.95, Number(saved.threshold) || 0.6)),
        weights,
        manifestUrl:
          typeof saved.manifestUrl === "string" && saved.manifestUrl.trim()
            ? saved.manifestUrl.trim()
            : DEFAULT_MANIFEST_URL,
        displayMode: saved.displayMode === "dim" ? "dim" : "collapse",
      };
    } catch {
      return { ...DEFAULT_PREFS, weights: [...DEFAULT_WEIGHTS] };
    }
  }

  // --- Persistent Score LRU Cache (localStorage, synchronous <1ms at startup) ---
  const SCORE_CACHE_KEY = "sf_score_cache_v1";
  const SCORE_CACHE_MAX = 2000;
  let scoreCacheSha = "";
  let scoreCacheMap = new Map();
  let scoreCacheSaveTimer = 0;

  function loadScoreCache(expectedSha) {
    scoreCacheSha = expectedSha || "";
    scoreCacheMap = new Map();
    if (!scoreCacheSha) return;
    try {
      const raw = localStorage.getItem(SCORE_CACHE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (!parsed || parsed.sha !== scoreCacheSha || !Array.isArray(parsed.entries)) return;
      for (const pair of parsed.entries) {
        if (Array.isArray(pair) && typeof pair[0] === "string" && Array.isArray(pair[1]) && pair[1].length === NUM_DIMS) {
          scoreCacheMap.set(pair[0], pair[1]);
        }
      }
    } catch { /* ignore storage errors */ }
  }

  function scheduleSaveScoreCache() {
    clearTimeout(scoreCacheSaveTimer);
    scoreCacheSaveTimer = setTimeout(() => {
      if (!scoreCacheSha) return;
      try {
        const entries = Array.from(scoreCacheMap.entries()).slice(-SCORE_CACHE_MAX);
        localStorage.setItem(SCORE_CACHE_KEY, JSON.stringify({ sha: scoreCacheSha, entries }));
      } catch { /* quota exceeded or private browsing */ }
    }, 600);
  }

  function getCachedScores(h) {
    const q = scoreCacheMap.get(h);
    if (!q) return null;
    // Touch LRU order
    scoreCacheMap.delete(h);
    scoreCacheMap.set(h, q);
    return q.map((v) => v / 1000);
  }

  function setCachedScores(h, scores) {
    if (!scoreCacheSha) return;
    const q = scores.map((v) => Math.max(0, Math.min(1000, Math.round(v * 1000))));
    if (scoreCacheMap.has(h)) scoreCacheMap.delete(h);
    scoreCacheMap.set(h, q);
    while (scoreCacheMap.size > SCORE_CACHE_MAX) {
      const oldest = scoreCacheMap.keys().next().value;
      scoreCacheMap.delete(oldest);
    }
    scheduleSaveScoreCache();
  }

  // --- Per-tab Manually Expanded Memory (sessionStorage) ---
  const EXPANDED_KEY = "sf_expanded_v1";
  const EXPANDED_MAX = 500;
  const expandedHashes = new Set();
  try {
    const raw = sessionStorage.getItem(EXPANDED_KEY);
    if (raw) {
      const arr = JSON.parse(raw);
      if (Array.isArray(arr)) arr.slice(-EXPANDED_MAX).forEach((h) => expandedHashes.add(String(h)));
    }
  } catch { /* ignore */ }

  function setHashExpanded(h, expanded) {
    if (!h) return;
    if (expanded) expandedHashes.add(h);
    else expandedHashes.delete(h);
    while (expandedHashes.size > EXPANDED_MAX) {
      const first = expandedHashes.values().next().value;
      expandedHashes.delete(first);
    }
    try {
      sessionStorage.setItem(EXPANDED_KEY, JSON.stringify(Array.from(expandedHashes)));
    } catch { /* ignore */ }
  }

  // --- Cross-Site Local Misclassification Feedback State ---
  const reportedFpHashes = new Set();
  function syncReportedFpHashes() {
    reportedFpHashes.clear();
    const list = loadFeedbackSamples();
    for (const s of list) {
      if (s.feedback_type === "false_positive") reportedFpHashes.add(s.id);
    }
    return list;
  }
  syncReportedFpHashes();

  let lastCopyAnnounce = "";
  function legacyCopyText(text) {
    const prev = document.activeElement;
    const field = document.createElement("textarea");
    field.value = text;
    field.setAttribute("readonly", "");
    field.style.cssText = "position:fixed;inset-block-start:0;opacity:0;";
    document.body.appendChild(field);
    field.select();
    try {
      return document.execCommand("copy");
    } finally {
      field.remove();
      if (prev && typeof prev.focus === "function") prev.focus({ preventScroll: true });
    }
  }

  async function writeClipboardText(text) {
    try {
      if (!navigator.clipboard || typeof navigator.clipboard.writeText !== "function") {
        throw new Error("clipboard unavailable");
      }
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      return legacyCopyText(text);
    }
  }

  let prefs = loadPrefs();
  let engine = null;
  let cacheMeta = GM_getValue(CACHE_META_KEY, null);
  loadScoreCache(cacheMeta && cacheMeta.modelSha256);
  let activeInitPromise = null;
  let toastHideTimer = 0;
  let toastDismissed = false;
  let lastInitWasNetwork = false;
  const processedItems = new Map();
  const statusListeners = new Set();

  let modelState = {
    phase: cacheMeta ? "cached_idle" : "uncached",
    message: cacheMeta ? `已缓存 · v${cacheMeta.version || "1.0.0"} · ${formatBytes(cacheMeta.modelGzBytes)}` : "尚未缓存模型",
    detail: "",
    loaded: 0,
    total: 0,
    version: cacheMeta ? cacheMeta.version || "" : "",
    backend: "",
    source: cacheMeta ? "cache" : "",
    error: "",
  };

  function setModelState(patch) {
    modelState = { ...modelState, ...patch };
    statusListeners.forEach((fn) => {
      try { fn(modelState); } catch { /* ignore UI subscriber errors */ }
    });
    renderStatusToast();
  }

  function isBusyPhase(phase) {
    return ACTIVE_PHASES.has(phase);
  }

  function describeModelState(st) {
    const busy = isBusyPhase(st.phase);
    let dot = "idle";
    let text = st.message || "尚未缓存模型";
    let detail = st.detail || "";
    let determinate = false;
    let pct = 0;

    if (st.phase === "ready") {
      dot = "ready";
      const sizeStr = cacheMeta ? formatBytes(cacheMeta.modelGzBytes) : "";
      const verStr = st.version || (cacheMeta && cacheMeta.version) || "1.0.0";
      const parts = [`模型已就绪`, `v${verStr}`];
      if (sizeStr) parts.push(sizeStr);
      parts.push(formatBackendLabel(st.backend));
      text = parts.join(" · ");
      detail = st.source === "cache" ? "来自本地缓存" : "已下载并写入缓存";
    } else if (st.phase === "checking") {
      dot = "active";
      text = "正在检查模型清单…";
      detail = "连接 Release manifest.json";
    } else if (st.phase === "downloading_model") {
      dot = "active";
      if (st.total > 0) {
        determinate = true;
        pct = Math.max(0, Math.min(100, Math.round((st.loaded / st.total) * 100)));
        text = `正在下载模型 · ${formatBytes(st.loaded)} / ${formatBytes(st.total)} (${pct}%)`;
        detail = st.version ? `版本 v${st.version}` : "SHA-256 校验将在下载后自动执行";
      } else {
        text = `正在下载模型 · ${formatBytes(st.loaded)}`;
        detail = "正在接收模型文件";
      }
    } else if (st.phase === "verifying_model") {
      dot = "active";
      text = "正在校验并缓存模型…";
      detail = st.total > 0 ? `SHA-256 校验与分片存储 (${formatBytes(st.total)})` : "SHA-256 校验中";
    } else if (st.phase === "downloading_wasm") {
      dot = "active";
      if (st.total > 0) {
        determinate = true;
        pct = Math.max(0, Math.min(100, Math.round((st.loaded / st.total) * 100)));
        text = `正在下载 WASM 引擎 · ${formatBytes(st.loaded)} / ${formatBytes(st.total)} (${pct}%)`;
      } else {
        text = `正在下载 WASM 引擎 · ${formatBytes(st.loaded)}`;
      }
      detail = "用于加速本地推理";
    } else if (st.phase === "verifying_wasm") {
      dot = "active";
      text = "正在校验 WASM 引擎…";
      detail = "SHA-256 校验中";
    } else if (st.phase === "initializing") {
      dot = "active";
      text = "正在解压并初始化引擎…";
      detail = "准备本地推理运行时";
    } else if (st.phase === "error") {
      dot = "error";
      text = `拉取失败：${st.error || "未知错误"}`;
      detail = cacheMeta ? "可继续使用已缓存旧模型，或点击重试" : "请检查网络或高级来源设置";
    } else if (st.phase === "cached_idle") {
      dot = "idle";
      text = `已缓存模型 · v${st.version || "1.0.0"} · ${formatBytes(cacheMeta && cacheMeta.modelGzBytes)}`;
      detail = "等待引擎初始化";
    } else {
      dot = "uncached";
      text = "尚未缓存模型";
      detail = "点击「重新拉取」从 Release 下载并缓存";
    }

    return { busy, dot, text, detail, determinate, pct };
  }

  GM_addStyle(`
    :root {
      color-scheme: light dark;
      --sf-bg: #ffffff;
      --sf-surface-subtle: #f7f8fa;
      --sf-border: #e2e6ec;
      --sf-border-strong: #cbd2dc;
      --sf-text: #111827;
      --sf-text-muted: #5b6472;
      --sf-accent: #2563eb;
      --sf-accent-soft: rgba(37, 99, 235, 0.10);
      --sf-track: #d5dce6;
      --sf-ok: #16a34a;
      --sf-warn: #d97706;
      --sf-err: #dc2626;
      --sf-shadow: 0 18px 46px rgba(15, 23, 42, 0.14), 0 2px 8px rgba(15, 23, 42, 0.06);
      --sf-card-shadow: 0 10px 28px rgba(15, 23, 42, 0.14), 0 1px 4px rgba(15, 23, 42, 0.08);
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --sf-bg: #14161a;
        --sf-surface-subtle: #1c1f26;
        --sf-border: #2a2f3a;
        --sf-border-strong: #3b4252;
        --sf-text: #f3f4f6;
        --sf-text-muted: #9ca3af;
        --sf-accent: #3b82f6;
        --sf-accent-soft: rgba(59, 130, 246, 0.18);
        --sf-track: #374151;
        --sf-ok: #22c55e;
        --sf-warn: #f59e0b;
        --sf-err: #f87171;
        --sf-shadow: 0 20px 52px rgba(0, 0, 0, 0.55), 0 2px 10px rgba(0, 0, 0, 0.35);
        --sf-card-shadow: 0 12px 32px rgba(0, 0, 0, 0.5), 0 2px 6px rgba(0, 0, 0, 0.35);
      }
    }

    .sf-hidden { display: none !important; }
    .sf-animating { pointer-events: none !important; }

    /* Collapsed / Expanded Feed Bar */
    .sf-collapsed-bar {
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
      padding: 7px 10px 7px 12px; margin: 4px 0; border-radius: 8px;
      border: 1px solid var(--sf-border); background: var(--sf-bg); color: var(--sf-text-muted);
      font: 12px/1.4 system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
      box-sizing: border-box;
    }
    .sf-collapsed-bar.sf-bar-enter {
      transition: opacity 0.18s ease-out, translate 0.22s cubic-bezier(0.22, 1, 0.36, 1);
    }
    @starting-style {
      .sf-collapsed-bar.sf-bar-enter {
        opacity: 0;
        translate: 0 -4px;
      }
    }
    @media (prefers-reduced-motion: reduce) {
      .sf-collapsed-bar.sf-bar-enter {
        transition: none;
      }
      @starting-style {
        .sf-collapsed-bar.sf-bar-enter {
          opacity: 1;
          translate: none;
        }
      }
    }
    .sf-collapsed-bar[data-expanded="true"] {
      color: var(--sf-text);
      background: var(--sf-bg);
      border-color: var(--sf-border-strong);
      margin-bottom: 6px;
    }
    .sf-bar-label {
      min-width: 0; flex: 1;
      overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
    }
    .sf-bar-actions {
      display: flex; align-items: center; gap: 6px; flex-shrink: 0;
    }
    .sf-bar-btn {
      display: inline-flex; align-items: center; gap: 4px;
      border: 1px solid var(--sf-border); background: var(--sf-bg); color: var(--sf-text);
      border-radius: 6px; padding: 3px 8px; font: 500 12px/1.3 system-ui, -apple-system, sans-serif;
      cursor: pointer; white-space: nowrap; transition: border-color 0.15s, background-color 0.15s, color 0.15s;
    }
    .sf-bar-btn:hover { border-color: var(--sf-border-strong); background: var(--sf-surface-subtle); }
    .sf-bar-btn:focus-visible { outline: 2px solid var(--sf-accent); outline-offset: 2px; }
    .sf-bar-btn svg { width: 13px; height: 13px; flex-shrink: 0; opacity: 0.78; }
    .sf-peek-btn[aria-expanded="true"] {
      border-color: var(--sf-accent);
      color: var(--sf-accent);
      background: var(--sf-accent-soft);
    }
    .sf-report-btn[data-reported="true"] {
      border-color: rgba(22, 163, 74, 0.38);
      color: #15803d;
      background: rgba(22, 163, 74, 0.08);
    }
    @media (prefers-color-scheme: dark) {
      .sf-report-btn[data-reported="true"] {
        border-color: rgba(34, 197, 94, 0.42);
        color: #86efac;
        background: rgba(34, 197, 94, 0.14);
      }
    }
    @media (max-width: 480px) {
      .sf-collapsed-bar { gap: 6px; padding: 6px 8px 6px 10px; }
      .sf-bar-actions { gap: 4px; }
      .sf-bar-btn { padding: 2px 6px; font-size: 11.5px; }
      .sf-peek-btn svg { display: none; }
    }

    /* Shared Top-Layer Peek Hovercard */
    .sf-peek-card {
      position: fixed; inset: auto; margin: 0; z-index: 2147483646;
      width: min(440px, calc(100vw - 24px));
      max-height: min(300px, 45vh);
      display: none; flex-direction: column;
      border: 1px solid var(--sf-border); border-radius: 10px;
      background: var(--sf-bg); color: var(--sf-text);
      box-shadow: var(--sf-card-shadow);
      font: 13px/1.55 system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
      overflow: hidden; box-sizing: border-box; padding: 0;
    }
    .sf-peek-card.sf-peek-open,
    .sf-peek-card:is(:popover-open, .\:popover-open) {
      display: flex;
    }
    .sf-peek-head {
      display: flex; align-items: center; justify-content: space-between; gap: 6px 8px; flex-wrap: wrap;
      padding: 8px 12px; border-bottom: 1px solid var(--sf-border);
      background: var(--sf-surface-subtle); flex-shrink: 0;
      font-size: 11.5px; color: var(--sf-text-muted);
    }
    .sf-peek-title { font-weight: 600; color: var(--sf-text); white-space: nowrap; }
    .sf-peek-dims {
      display: flex; align-items: center; gap: 6px; flex-wrap: wrap; justify-content: flex-end;
      font-variant-numeric: tabular-nums;
    }
    .sf-peek-chip {
      padding: 1px 6px; border-radius: 999px;
      border: 1px solid var(--sf-border); background: var(--sf-bg); color: var(--sf-text-muted);
      font-size: 11px; line-height: 1.4;
    }
    .sf-peek-body {
      padding: 10px 12px; overflow-y: auto; overscroll-behavior: contain;
      white-space: pre-wrap; word-break: break-word; color: var(--sf-text);
    }

    /* Native <dialog> Settings Panel */
    dialog.sf-dialog {
      max-width: 520px; width: calc(100vw - 32px); border-radius: 14px;
      border: 1px solid var(--sf-border); background: var(--sf-bg); color: var(--sf-text);
      padding: 20px 22px 18px; box-shadow: var(--sf-shadow);
      font: 13.5px/1.5 system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
      box-sizing: border-box;
    }
    dialog.sf-dialog:modal { overscroll-behavior: contain; }
    dialog.sf-dialog::backdrop {
      overflow: hidden; overscroll-behavior: contain; background: rgba(15, 23, 42, 0.44);
      backdrop-filter: blur(2px);
    }
    @media (max-width: 480px) {
      dialog.sf-dialog { padding: 16px 16px 14px; }
    }
    .sf-status-text[data-wrap="true"] {
      white-space: normal; word-break: break-word;
    }
    .sf-dlg-head {
      display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 12px;
    }
    .sf-dlg-head-actions {
      display: flex; align-items: center; gap: 6px; flex-shrink: 0;
    }
    .sf-dialog h1 { font-size: 16px; margin: 0; font-weight: 650; letter-spacing: -0.01em; }

    /* Local Feedback Manager Dialog */
    dialog.sf-feedback-dialog {
      max-width: 620px; width: calc(100vw - 32px);
    }
    .sf-fb-toolbar {
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      flex-wrap: wrap; padding-bottom: 10px; border-bottom: 1px solid var(--sf-border);
    }
    .sf-fb-toolbar-left {
      display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
    }
    .sf-fb-status {
      min-height: 18px; margin: 6px 0; font-size: 12px; color: var(--sf-text-muted);
      line-height: 1.4;
    }
    .sf-fb-status[data-tone="ok"] { color: var(--sf-ok); }
    .sf-fb-status[data-tone="err"] { color: var(--sf-err); }
    .sf-btn-danger-confirm {
      border-color: rgba(220, 38, 38, 0.45);
      color: var(--sf-err);
      background: rgba(220, 38, 38, 0.08);
    }
    .sf-btn-danger-confirm:hover:not(:disabled) {
      border-color: var(--sf-err);
      background: rgba(220, 38, 38, 0.14);
    }
    .sf-fb-list {
      max-height: min(56vh, 460px); overflow-y: auto; overscroll-behavior: contain;
      display: flex; flex-direction: column;
    }
    .sf-fb-item {
      padding: 10px 2px; border-bottom: 1px solid var(--sf-border);
    }
    .sf-fb-item:last-child { border-bottom: 0; }
    .sf-fb-item-head {
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      margin-bottom: 5px;
    }
    .sf-fb-meta {
      display: flex; align-items: center; flex-wrap: wrap; gap: 6px;
      min-width: 0; flex: 1; font-size: 11.5px; color: var(--sf-text-muted);
      font-variant-numeric: tabular-nums;
    }
    .sf-fb-pill {
      display: inline-flex; align-items: center; padding: 1px 6px; border-radius: 999px;
      border: 1px solid var(--sf-border); background: var(--sf-bg);
      font-size: 11px; font-weight: 600; line-height: 1.4; white-space: nowrap;
    }
    .sf-fb-pill[data-type="false_positive"] {
      color: #b45309; border-color: rgba(217, 119, 6, 0.35); background: rgba(217, 119, 6, 0.08);
    }
    .sf-fb-pill[data-type="false_negative"] {
      color: #b91c1c; border-color: rgba(220, 38, 38, 0.35); background: rgba(220, 38, 38, 0.08);
    }
    @media (prefers-color-scheme: dark) {
      .sf-fb-pill[data-type="false_positive"] { color: #fcd34d; border-color: rgba(245, 158, 11, 0.35); background: rgba(245, 158, 11, 0.12); }
      .sf-fb-pill[data-type="false_negative"] { color: #fca5a5; border-color: rgba(248, 113, 113, 0.35); background: rgba(248, 113, 113, 0.12); }
    }
    .sf-fb-del {
      border: 1px solid transparent; background: transparent; color: var(--sf-text-muted);
      border-radius: 6px; padding: 2px 7px; font: 500 11.5px/1.3 system-ui, -apple-system, sans-serif;
      cursor: pointer; flex-shrink: 0; white-space: nowrap;
    }
    .sf-fb-del:hover { color: var(--sf-err); border-color: rgba(220, 38, 38, 0.3); background: rgba(220, 38, 38, 0.06); }
    .sf-fb-del:focus-visible { outline: 2px solid var(--sf-accent); outline-offset: 1px; }
    .sf-fb-body {
      font-size: 13px; line-height: 1.5; color: var(--sf-text);
      white-space: pre-wrap; word-break: break-word; cursor: pointer;
      display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden;
    }
    .sf-fb-body[data-expanded="true"] {
      display: block; overflow: visible;
    }
    .sf-fb-empty {
      padding: 28px 12px; text-align: center; color: var(--sf-text-muted); font-size: 13px;
    }
    .sf-fb-toast {
      position: fixed; right: 16px; bottom: 16px; z-index: 2147483646;
      max-width: min(340px, calc(100vw - 32px)); padding: 9px 12px; border-radius: 10px;
      border: 1px solid var(--sf-border-strong); background: var(--sf-bg); color: var(--sf-text);
      box-shadow: var(--sf-card-shadow);
      font: 500 12.5px/1.4 system-ui, -apple-system, sans-serif;
      display: flex; align-items: center; gap: 8px; cursor: pointer; box-sizing: border-box;
    }
    .sf-fb-toast[hidden] { display: none; }
    .sf-fb-toast-action {
      color: var(--sf-accent); font-weight: 600; white-space: nowrap; flex-shrink: 0;
    }
    .sf-icon-close {
      border: 1px solid transparent; background: transparent; color: var(--sf-text-muted);
      border-radius: 7px; width: 28px; height: 28px; display: inline-flex; align-items: center; justify-content: center;
      cursor: pointer; font-size: 16px; line-height: 1;
    }
    .sf-icon-close:hover { background: var(--sf-surface-subtle); color: var(--sf-text); }
    .sf-icon-close:focus-visible { outline: 2px solid var(--sf-accent); outline-offset: 1px; }

    /* Top Model Status Strip */
    .sf-status-box {
      border: 1px solid var(--sf-border); border-radius: 10px; padding: 10px 12px;
      background: var(--sf-bg); margin-bottom: 14px;
    }
    .sf-status-row {
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
    }
    .sf-status-main {
      display: flex; align-items: center; gap: 8px; min-width: 0; flex: 1;
    }
    .sf-status-dot {
      width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; background: var(--sf-warn);
    }
    .sf-status-dot[data-dot="ready"] { background: var(--sf-ok); }
    .sf-status-dot[data-dot="error"] { background: var(--sf-err); }
    .sf-status-dot[data-dot="idle"] { background: var(--sf-text-muted); }
    .sf-status-dot[data-dot="active"] {
      background: var(--sf-accent);
      box-shadow: 0 0 0 3px var(--sf-accent-soft);
      animation: sf-pulse 1.4s ease-in-out infinite;
    }
    @media (prefers-reduced-motion: reduce) {
      .sf-status-dot[data-dot="active"] { animation: none; }
    }
    @keyframes sf-pulse {
      0%, 100% { opacity: 1; }
      50% { opacity: 0.45; }
    }
    .sf-status-copy { min-width: 0; flex: 1; }
    .sf-status-text {
      font-size: 12.5px; font-weight: 550; color: var(--sf-text);
      overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
      font-variant-numeric: tabular-nums;
    }
    .sf-status-detail {
      font-size: 11.5px; color: var(--sf-text-muted);
      overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
    }
    .sf-progress-wrap { margin-top: 8px; }
    .sf-progress-wrap[hidden] { display: none; }

    /* Styled native <progress> */
    progress.sf-progress {
      appearance: none; -webkit-appearance: none;
      display: block; inline-size: 100%; block-size: 6px;
      border: 0 solid; border-radius: 999px;
      background: var(--sf-track);
      overflow: clip;
      container-type: inline-size;
      --progress-bar-indeterminate-size: 32%;
      --progress-bar-indeterminate-animation-duration: 1.35s;
    }
    @media (prefers-reduced-motion: reduce) {
      progress.sf-progress { --progress-bar-indeterminate-animation-duration: 8s; }
    }
    progress.sf-progress:indeterminate {
      --progress-bar-animation: sf-progress-slide var(--progress-bar-indeterminate-animation-duration) infinite linear;
    }
    progress.sf-progress::-webkit-progress-bar { background: transparent; }
    progress.sf-progress::-webkit-progress-value {
      background: var(--sf-accent); border-radius: 999px;
      transition: inline-size 0.2s ease-out;
      animation: var(--progress-bar-animation, none);
    }
    progress.sf-progress::-moz-progress-bar {
      background: var(--sf-accent); border-radius: 999px;
      animation: var(--progress-bar-animation, none);
    }
    @keyframes sf-progress-slide {
      from, to { inline-size: var(--progress-bar-indeterminate-size); margin-right: auto; }
      from { translate: -100%; }
      to { translate: 100cqi; }
    }

    /* Threshold Slider Block */
    .sf-slider-block { margin: 12px 0 14px; }
    .sf-slider-head {
      display: flex; align-items: center; justify-content: space-between; margin-bottom: 4px;
    }
    .sf-slider-label { font-size: 13px; font-weight: 550; color: var(--sf-text); }
    .sf-th-badge {
      display: inline-block; min-width: 44px; text-align: center;
      padding: 1px 8px; border-radius: 999px;
      background: var(--sf-accent-soft); color: var(--sf-accent);
      font: 600 12.5px/1.4 system-ui, -apple-system, sans-serif;
      font-variant-numeric: tabular-nums;
    }
    .sf-range {
      --slider-track-size: 6px;
      --slider-thumb-size: 18px;
      --slider-track-color: var(--sf-track);
      --slider-fill-color: var(--sf-accent);
      --attr-min: 0.2;
      --attr-max: 0.9;
      --control-value: 0.6;
      --slider-progress: calc(progress(var(--control-value), var(--attr-min), var(--attr-max)) * 100%);
      appearance: none; -webkit-appearance: none;
      display: block; inline-size: 100%; block-size: 28px;
      margin: 0; padding: 0; border: 0; background: transparent; cursor: pointer;
    }
    @supports not (opacity: progress(1, 0, 100)) {
      .sf-range {
        --slider-progress: calc((var(--control-value) - var(--attr-min)) / (var(--attr-max) - var(--attr-min)) * 100%);
      }
    }
    .sf-range:focus-visible { outline: 2px solid var(--sf-accent); outline-offset: 2px; border-radius: 6px; }
    .sf-range::-webkit-slider-runnable-track {
      block-size: var(--slider-track-size); border: 0; border-radius: 999px;
      background: linear-gradient(to right, var(--slider-fill-color) var(--slider-progress), var(--slider-track-color) var(--slider-progress));
    }
    .sf-range::-webkit-slider-thumb {
      -webkit-appearance: none; appearance: none; box-sizing: border-box;
      inline-size: var(--slider-thumb-size); block-size: var(--slider-thumb-size);
      margin-block-start: calc((var(--slider-track-size) - var(--slider-thumb-size)) / 2);
      border: 2.5px solid var(--sf-accent); border-radius: 50%;
      background: var(--sf-bg);
      box-shadow: 0 1px 4px rgba(15, 23, 42, 0.22);
      transition: transform 0.12s ease, box-shadow 0.12s ease;
    }
    .sf-range:hover::-webkit-slider-thumb { transform: scale(1.08); box-shadow: 0 0 0 4px var(--sf-accent-soft); }
    .sf-range::-moz-range-track {
      block-size: var(--slider-track-size); border: 0; border-radius: 999px;
      background: var(--slider-track-color);
    }
    .sf-range::-moz-range-progress {
      block-size: var(--slider-track-size); border-radius: 999px;
      background: var(--slider-fill-color);
    }
    .sf-range::-moz-range-thumb {
      box-sizing: border-box;
      inline-size: var(--slider-thumb-size); block-size: var(--slider-thumb-size);
      border: 2.5px solid var(--sf-accent); border-radius: 50%;
      background: var(--sf-bg);
      box-shadow: 0 1px 4px rgba(15, 23, 42, 0.22);
    }
    .sf-slider-scale {
      display: flex; justify-content: space-between;
      font-size: 11px; color: var(--sf-text-muted); margin-top: 1px;
      font-variant-numeric: tabular-nums;
    }

    /* Presets */
    .sf-presets { display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0 14px; }
    .sf-btn {
      border: 1px solid var(--sf-border); border-radius: 7px; padding: 5px 10px;
      background: var(--sf-bg); color: var(--sf-text);
      cursor: pointer; font: 500 12px/1.35 system-ui, -apple-system, sans-serif;
      white-space: nowrap; transition: border-color 0.14s, background-color 0.14s, color 0.14s;
    }
    .sf-btn:hover:not(:disabled) { border-color: var(--sf-border-strong); background: var(--sf-surface-subtle); }
    .sf-btn:disabled { opacity: 0.6; cursor: not-allowed; }
    .sf-btn:focus-visible { outline: 2px solid var(--sf-accent); outline-offset: 2px; }
    .sf-btn-active {
      border-color: var(--sf-accent); color: var(--sf-accent); background: var(--sf-accent-soft);
    }
    .sf-btn-primary {
      background: var(--sf-accent); border-color: var(--sf-accent); color: #fff;
    }
    .sf-btn-primary:hover:not(:disabled) { filter: brightness(0.95); background: var(--sf-accent); border-color: var(--sf-accent); }

    /* Dimension Rows & Custom Select */
    .sf-dim-group-title {
      font-size: 11px; font-weight: 600; color: var(--sf-text-muted);
      letter-spacing: 0.02em; margin: 10px 0 4px;
    }
    .sf-dim-group-title:first-child { margin-top: 0; }
    .sf-dim-row {
      display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 10px; align-items: center;
      padding: 6px 0; border-bottom: 1px solid var(--sf-border);
    }
    .sf-dim-row:last-child { border-bottom: 0; }
    .sf-dim-name {
      font-size: 13px; color: var(--sf-text);
      overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
    }

    .sf-select {
      min-width: 134px; padding: 5px 10px; border-radius: 8px;
      border: 1px solid var(--sf-border); background: var(--sf-bg); color: var(--sf-text);
      font: 500 12px/1.35 system-ui, -apple-system, sans-serif;
      cursor: pointer; transition: border-color 0.14s, background-color 0.14s;
    }
    @media (max-width: 480px) {
      .sf-select { min-width: 122px; }
    }
    .sf-select:hover { border-color: var(--sf-border-strong); background: var(--sf-surface-subtle); }
    .sf-select:focus-visible { outline: 2px solid var(--sf-accent); outline-offset: 2px; }
    .sf-select[data-tone="block"] { color: #b91c1c; border-color: rgba(220, 38, 38, 0.28); background: rgba(220, 38, 38, 0.05); }
    .sf-select[data-tone="mild"] { color: #b45309; border-color: rgba(217, 119, 6, 0.28); background: rgba(217, 119, 6, 0.06); }
    .sf-select[data-tone="protect"] { color: #15803d; border-color: rgba(22, 163, 74, 0.28); background: rgba(22, 163, 74, 0.06); }
    @media (prefers-color-scheme: dark) {
      .sf-select[data-tone="block"] { color: #fca5a5; border-color: rgba(248, 113, 113, 0.32); background: rgba(248, 113, 113, 0.10); }
      .sf-select[data-tone="mild"] { color: #fcd34d; border-color: rgba(245, 158, 11, 0.32); background: rgba(245, 158, 11, 0.10); }
      .sf-select[data-tone="protect"] { color: #86efac; border-color: rgba(34, 197, 94, 0.32); background: rgba(34, 197, 94, 0.10); }
    }

    /* Progressive enhancement: customizable <select> (Chrome/Edge 135+, Safari 27+) */
    @supports (appearance: base-select) {
      .sf-select,
      .sf-select::picker(select) {
        appearance: base-select;
      }
      .sf-select {
        display: inline-flex; align-items: center; justify-content: space-between; gap: 8px;
      }
      .sf-select::picker-icon {
        color: currentColor; opacity: 0.65; width: 12px; transition: rotate 0.15s ease;
      }
      .sf-select:open::picker-icon { rotate: 180deg; }
      .sf-select::picker(select) {
        margin-top: 4px; padding: 4px; border-radius: 10px;
        border: 1px solid var(--sf-border); background: var(--sf-bg); color: var(--sf-text);
        box-shadow: var(--sf-card-shadow);
        overscroll-behavior: contain;
      }
      .sf-select option {
        display: flex; align-items: center; gap: 6px;
        padding: 6px 10px; border-radius: 6px; font-size: 12.5px; cursor: pointer;
        color: var(--sf-text); background: transparent;
      }
      .sf-select option:hover { background: var(--sf-surface-subtle); }
      .sf-select option:checked { font-weight: 600; color: var(--sf-accent); }
      .sf-select option::checkmark { color: var(--sf-accent); }
    }
    /* Fallback for browsers without base-select (Firefox / older WebKit) */
    @supports not (appearance: base-select) {
      .sf-select {
        appearance: none; -webkit-appearance: none;
        padding-right: 26px;
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%236b7280' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m6 9 6 6 6-6'/%3E%3C/svg%3E");
        background-repeat: no-repeat;
        background-position: right 8px center;
      }
      .sf-select option {
        background-color: var(--sf-bg);
        color: var(--sf-text);
      }
      @media (prefers-color-scheme: dark) {
        .sf-select {
          background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%239ca3af' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m6 9 6 6 6-6'/%3E%3C/svg%3E");
        }
      }
    }

    /* Advanced details & footer */
    .sf-dialog details {
      margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--sf-border); font-size: 12px;
      color: var(--sf-text-muted);
    }
    .sf-dialog summary { cursor: pointer; user-select: none; font-weight: 500; }
    .sf-dialog summary:hover { color: var(--sf-text); }
    .sf-dialog input[type="url"] {
      width: 100%; padding: 6px 9px; border-radius: 7px;
      border: 1px solid var(--sf-border); background: var(--sf-bg); color: var(--sf-text);
      box-sizing: border-box; margin-top: 6px; font: 12px/1.4 ui-monospace, SFMono-Regular, monospace;
    }
    .sf-dialog input[type="url"]:focus-visible { outline: 2px solid var(--sf-accent); outline-offset: 1px; }
    .sf-actions { display: flex; justify-content: flex-end; gap: 8px; margin-top: 16px; }

    /* Unobtrusive Bottom-Right Status Toast (only during active download or error) */
    .sf-toast {
      position: fixed; right: 16px; bottom: 16px; z-index: 2147483645;
      width: min(320px, calc(100vw - 32px)); padding: 10px 12px; border-radius: 10px;
      border: 1px solid var(--sf-border); background: var(--sf-bg); color: var(--sf-text);
      box-shadow: var(--sf-card-shadow);
      font: 12px/1.4 system-ui, -apple-system, sans-serif;
      display: flex; flex-direction: column; gap: 6px; cursor: pointer; box-sizing: border-box;
    }
    .sf-toast[hidden] { display: none; }
    .sf-toast-row { display: flex; align-items: center; gap: 8px; }
    .sf-toast-text {
      flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
      font-weight: 550; font-variant-numeric: tabular-nums;
    }
    .sf-toast-close {
      border: 0; background: transparent; color: var(--sf-text-muted); cursor: pointer;
      padding: 0 3px; font-size: 14px; line-height: 1;
    }
    .sf-toast-close:hover { color: var(--sf-text); }

    /* Zero-CLS Dim Overlay Mode */
    .sf-dimmed-host {
      position: relative !important;
      contain: layout style;
    }
    .sf-dimmed-host > :not(.sf-dim-overlay) {
      opacity: 0.14 !important;
      filter: blur(4px) !important;
      pointer-events: none !important;
      user-select: none !important;
      transition: opacity 0.18s ease, filter 0.18s ease;
    }
    .sf-dim-overlay {
      position: absolute; top: 8px; left: 8px; right: 8px; z-index: 3;
      margin: 0 !important;
      box-shadow: 0 2px 10px rgba(15, 23, 42, 0.10);
    }

    /* Segmented Display Mode Control */
    .sf-seg-wrap { margin: 10px 0 4px; }
    .sf-seg-label { display: block; font-size: 13px; font-weight: 550; color: var(--sf-text); margin-bottom: 6px; }
    .sf-seg {
      display: grid; grid-template-columns: 1fr 1fr; gap: 4px;
      padding: 3px; border-radius: 9px; border: 1px solid var(--sf-border);
      background: var(--sf-surface-subtle);
    }
    .sf-seg button {
      border: 1px solid transparent; border-radius: 6px; padding: 5px 8px;
      background: transparent; color: var(--sf-text-muted);
      font: 500 12px/1.3 system-ui, -apple-system, sans-serif; cursor: pointer;
      transition: background-color 0.14s, color 0.14s, border-color 0.14s;
    }
    .sf-seg button[aria-pressed="true"] {
      background: var(--sf-bg); color: var(--sf-text); border-color: var(--sf-border);
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06);
    }
    .sf-seg button:focus-visible { outline: 2px solid var(--sf-accent); outline-offset: 1px; }
  `);

  const EYE_ICON_SVG =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/></svg>';

  // --- Unobtrusive Status Toast ---
  let toastEl = null;
  function ensureToast() {
    if (toastEl && toastEl.isConnected) return toastEl;
    if (!document.body) return null;
    toastEl = document.createElement("div");
    toastEl.id = "sf-status-toast";
    toastEl.className = "sf-toast";
    toastEl.setAttribute("role", "status");
    toastEl.setAttribute("aria-live", "polite");
    toastEl.hidden = true;
    toastEl.innerHTML = `
      <div class="sf-toast-row">
        <span class="sf-status-dot" id="sf-toast-dot"></span>
        <span class="sf-toast-text" id="sf-toast-text"></span>
        <button type="button" class="sf-toast-close" id="sf-toast-close" aria-label="关闭提示">×</button>
      </div>
      <progress class="sf-progress" id="sf-toast-progress" hidden></progress>
    `;
    toastEl.addEventListener("click", (e) => {
      if (e.target && e.target.id === "sf-toast-close") {
        toastDismissed = true;
        toastEl.hidden = true;
        return;
      }
      openSettingsDialog();
    });
    document.body.appendChild(toastEl);
    return toastEl;
  }

  function renderStatusToast() {
    const dlgOpen = Boolean(document.getElementById("sf-settings-dialog") || document.getElementById("sf-feedback-dialog"));
    const el = ensureToast();
    if (!el) return;
    clearTimeout(toastHideTimer);

    const view = describeModelState(modelState);
    const shouldShow =
      !toastDismissed &&
      !dlgOpen &&
      (view.busy || modelState.phase === "error" || (modelState.phase === "ready" && lastInitWasNetwork));

    if (!shouldShow) {
      el.hidden = true;
      return;
    }

    el.hidden = false;
    el.querySelector("#sf-toast-dot").dataset.dot = view.dot;
    el.querySelector("#sf-toast-text").textContent = view.text;
    const prog = el.querySelector("#sf-toast-progress");
    if (view.busy) {
      prog.hidden = false;
      if (view.determinate) {
        prog.max = 100;
        prog.value = view.pct;
      } else {
        prog.removeAttribute("value");
      }
    } else {
      prog.hidden = true;
    }

    if (modelState.phase === "ready" && lastInitWasNetwork) {
      toastHideTimer = setTimeout(() => {
        if (toastEl && modelState.phase === "ready") toastEl.hidden = true;
        lastInitWasNetwork = false;
      }, 2500);
    }
  }

  // --- Unobtrusive Feedback Action Toast ---
  let fbToastEl = null;
  let fbToastTimer = 0;
  let fbToastClick = null;

  function showFeedbackToast(message, actionLabel = "", onAction = null, durationMs = 3500) {
    if (!document.body) return;
    if (!fbToastEl || !fbToastEl.isConnected) {
      fbToastEl = document.createElement("div");
      fbToastEl.id = "sf-feedback-toast";
      fbToastEl.className = "sf-fb-toast";
      fbToastEl.setAttribute("role", "status");
      fbToastEl.setAttribute("aria-live", "polite");
      fbToastEl.innerHTML = `<span id="sf-fb-toast-msg"></span><span id="sf-fb-toast-act" class="sf-fb-toast-action"></span>`;
      fbToastEl.addEventListener("click", () => {
        clearTimeout(fbToastTimer);
        fbToastEl.hidden = true;
        if (typeof fbToastClick === "function") fbToastClick();
      });
      document.body.appendChild(fbToastEl);
    }
    fbToastClick = onAction;
    fbToastEl.querySelector("#sf-fb-toast-msg").textContent = message;
    const actEl = fbToastEl.querySelector("#sf-fb-toast-act");
    actEl.textContent = actionLabel;
    actEl.hidden = !actionLabel;
    fbToastEl.hidden = false;
    clearTimeout(fbToastTimer);
    fbToastTimer = setTimeout(() => {
      if (fbToastEl) fbToastEl.hidden = true;
    }, durationMs);
  }

  // --- Shared Top-Layer Peek Hovercard ---
  let peekCard = null;
  let peekAnchorBtn = null;
  let peekOpenTimer = 0;
  let peekCloseTimer = 0;
  const supportsPopover =
    typeof HTMLElement !== "undefined" && Object.hasOwn(HTMLElement.prototype, "popover");

  function ensurePeekCard() {
    if (peekCard && peekCard.isConnected) return peekCard;
    peekCard = document.createElement("div");
    peekCard.id = "sf-peek-card";
    peekCard.className = "sf-peek-card";
    peekCard.setAttribute("role", "tooltip");
    if (supportsPopover) peekCard.setAttribute("popover", "manual");
    peekCard.innerHTML = `
      <div class="sf-peek-head">
        <span class="sf-peek-title" id="sf-peek-title">原文速览</span>
        <span class="sf-peek-dims" id="sf-peek-dims"></span>
      </div>
      <div class="sf-peek-body" id="sf-peek-body"></div>
    `;
    peekCard.addEventListener("pointerenter", () => clearTimeout(peekCloseTimer));
    peekCard.addEventListener("pointerleave", () => scheduleHidePeek());
    document.body.appendChild(peekCard);
    return peekCard;
  }

  function positionPeekCard(card, btn) {
    const r = btn.getBoundingClientRect();
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const margin = 12;
    const cardW = Math.min(440, vw - margin * 2);
    card.style.width = `${cardW}px`;

    let left = r.right - cardW;
    if (left < margin) left = margin;
    if (left + cardW > vw - margin) left = vw - margin - cardW;
    card.style.left = `${Math.round(left)}px`;

    const spaceBelow = vh - r.bottom - margin;
    const spaceAbove = r.top - margin;
    const preferBelow = spaceBelow >= 220 || spaceBelow >= spaceAbove;
    const maxH = Math.max(120, Math.min(300, Math.floor((preferBelow ? spaceBelow : spaceAbove) - 8)));
    card.style.maxHeight = `${maxH}px`;

    if (preferBelow) {
      card.style.top = `${Math.round(r.bottom + 6)}px`;
      card.style.bottom = "auto";
    } else {
      card.style.top = "auto";
      card.style.bottom = `${Math.round(vh - r.top + 6)}px`;
    }
  }

  function showPeekFor(item) {
    clearTimeout(peekCloseTimer);
    if (item.expanded) return;
    const card = ensurePeekCard();
    if (peekAnchorBtn && peekAnchorBtn !== item.peekBtn) {
      peekAnchorBtn.setAttribute("aria-expanded", "false");
    }
    peekAnchorBtn = item.peekBtn;
    const pol = computePolicyScore(item.scores, prefs.weights);
    card.querySelector("#sf-peek-title").textContent = `原文速览 · 策略分 ${pol.toFixed(2)}`;
    const dimsEl = card.querySelector("#sf-peek-dims");
    dimsEl.textContent = "";
    const topDims = DIM_NAMES.map((name, i) => ({ name, p: item.scores[i] }))
      .sort((a, b) => b.p - a.p)
      .slice(0, 3)
      .filter((d) => d.p >= 0.15);
    topDims.forEach((d) => {
      const chip = document.createElement("span");
      chip.className = "sf-peek-chip";
      const shortLabel = getDimDisplayLabel(d.name, item.postKind, true);
      chip.textContent = `${shortLabel} ${Math.round(d.p * 100)}%`;
      dimsEl.appendChild(chip);
    });
    card.querySelector("#sf-peek-body").textContent = item.text;

    card.classList.add("sf-peek-open");
    if (supportsPopover) {
      try {
        if (!card.matches(":popover-open")) card.showPopover();
      } catch { /* fallback fixed positioning already applied */ }
    }
    positionPeekCard(card, item.peekBtn);
    item.peekBtn.setAttribute("aria-expanded", "true");
  }

  function hidePeekNow() {
    clearTimeout(peekOpenTimer);
    clearTimeout(peekCloseTimer);
    if (peekAnchorBtn) {
      peekAnchorBtn.setAttribute("aria-expanded", "false");
      peekAnchorBtn = null;
    }
    if (!peekCard) return;
    peekCard.classList.remove("sf-peek-open");
    if (supportsPopover) {
      try {
        if (peekCard.matches(":popover-open")) peekCard.hidePopover();
      } catch { /* ignore */ }
    }
  }

  function scheduleShowPeek(item) {
    clearTimeout(peekCloseTimer);
    clearTimeout(peekOpenTimer);
    peekOpenTimer = setTimeout(() => showPeekFor(item), 130);
  }

  function scheduleHidePeek() {
    clearTimeout(peekOpenTimer);
    clearTimeout(peekCloseTimer);
    peekCloseTimer = setTimeout(hidePeekNow, 180);
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && peekAnchorBtn) hidePeekNow();
  });
  window.addEventListener("scroll", (e) => {
    if (!peekAnchorBtn || !peekCard) return;
    if (e.target && peekCard.contains(e.target)) return;
    hidePeekNow();
  }, true);

  // --- Feed Scanning & Persistent Toggleable Bar ---
  function getPostSelectors() {
    const host = location.hostname;
    if (host.includes("x.com") || host.includes("twitter.com")) return ['article[data-testid="tweet"]'];
    if (host.includes("weibo.com")) return ["article", ".Feed_wrap_3v9LH"];
    if (host.includes("zhihu.com")) return [".ContentItem", ".AnswerItem"];
    if (host.includes("v2ex.com")) return [".cell.item", ".reply_content"];
    if (host.includes("ycombinator.com")) return [".athing.submission", ".comment"];
    return [];
  }

  function extractPostText(el) {
    const host = location.hostname;
    if (host.includes("x.com") || host.includes("twitter.com")) {
      const tweetTexts = el.querySelectorAll('[data-testid="tweetText"]');
      if (tweetTexts.length > 0) {
        const parts = [];
        tweetTexts.forEach((n) => {
          const t = (n.innerText || n.textContent || "").trim();
          if (t) parts.push(t);
        });
        const joined = parts.join("\n").trim();
        if (joined.length >= 12) return joined;
      }
    }
    const clone = el.cloneNode(true);
    clone.querySelectorAll(".sf-collapsed-bar, .sf-dim-overlay, script, style").forEach((n) => n.remove());
    return (clone.innerText || clone.textContent || "").trim();
  }

  function extractPostMeta(el) {
    const host = location.hostname;
    let postKind = "post";
    let postUrl = "";
    try {
      if (host.includes("x.com") || host.includes("twitter.com")) {
        const timeLink = el.querySelector('a[href*="/status/"] time');
        const linkEl = (timeLink && timeLink.closest('a[href*="/status/"]')) || el.querySelector('a[href*="/status/"]');
        let statusId = "";
        if (linkEl) {
          const href = linkEl.getAttribute("href") || "";
          try { postUrl = new URL(href, location.origin).href; } catch { postUrl = href; }
          const m = href.match(/\/status\/(\d+)/);
          if (m) statusId = m[1];
        }
        const pathMatch = location.pathname.match(/\/status\/(\d+)/);
        const textNode = el.querySelector('[data-testid="tweetText"]');
        let hasReplyBanner = false;
        if (textNode) {
          const walker = document.createTreeWalker(el, NodeFilter.SHOW_ELEMENT);
          let cur;
          while ((cur = walker.nextNode())) {
            if (cur === textNode) break;
            if (cur.children.length > 0) continue;
            const raw = (cur.textContent || "").trim();
            if (!raw || raw.length > 48) continue;
            if (/^(?:Replying to\b|回复(?:\s|@|给|$))/i.test(raw)) {
              hasReplyBanner = true;
              break;
            }
          }
        }
        if (pathMatch) {
          postKind = statusId && statusId === pathMatch[1] ? "post" : "reply";
        } else if (hasReplyBanner) {
          postKind = "reply";
        }
      } else if (host.includes("v2ex.com")) {
        if (el.matches && el.matches(".reply_content")) postKind = "reply";
        const link = el.closest && el.closest(".cell")?.querySelector('.item_title a, a[href*="/t/"]');
        if (link) {
          try { postUrl = new URL(link.getAttribute("href") || "", location.origin).href; } catch { /* ignore */ }
        }
      } else if (host.includes("ycombinator.com")) {
        if (el.matches && el.matches(".comment")) postKind = "reply";
        const ageLink = el.querySelector(".age a");
        if (ageLink) {
          try { postUrl = new URL(ageLink.getAttribute("href") || "", location.origin).href; } catch { /* ignore */ }
        }
      } else {
        const permalink = el.querySelector('a[href*="/status/"], a[href*="/answer/"], time');
        const linkEl = permalink && permalink.tagName === "A" ? permalink : permalink && permalink.closest ? permalink.closest("a") : null;
        if (linkEl) {
          try { postUrl = new URL(linkEl.getAttribute("href") || "", location.origin).href; } catch { /* ignore */ }
        }
      }
    } catch { /* ignore metadata extraction errors */ }
    return { postKind, postUrl };
  }

  function getTopDimIdx(scores) {
    let best = 0;
    let bestContrib = -Infinity;
    for (let i = 0; i < NUM_DIMS; i++) {
      const w = prefs.weights[i];
      const contrib = w > 0 ? scores[i] * w : -1;
      if (contrib > bestContrib) {
        bestContrib = contrib;
        best = i;
      }
    }
    if (bestContrib <= 0) {
      for (let i = 1; i < NUM_DIMS; i++) if (scores[i] > scores[best]) best = i;
    }
    return best;
  }

  function updateItemBar(item) {
    const pol = computePolicyScore(item.scores, prefs.weights);
    item.topIdx = getTopDimIdx(item.scores);
    const dimLabel = getDimDisplayLabel(DIM_NAMES[item.topIdx], item.postKind, false);
    const isDim = item.appliedMode === "dim";
    if (item.expanded) {
      item.bar.dataset.expanded = "true";
      item.label.textContent = isDim
        ? `SlopFilter 已显示 · ${dimLabel} (${pol.toFixed(2)})`
        : `SlopFilter 已展开 · ${dimLabel} (${pol.toFixed(2)})`;
      item.peekBtn.hidden = true;
      item.toggleBtn.textContent = isDim ? "重新弱化" : "收起内容";
      item.toggleBtn.setAttribute("aria-expanded", "true");
    } else {
      delete item.bar.dataset.expanded;
      item.label.textContent = isDim
        ? `SlopFilter 已弱化 · ${dimLabel} (${pol.toFixed(2)})`
        : `SlopFilter 已折叠 · ${dimLabel} (${pol.toFixed(2)})`;
      item.peekBtn.hidden = false;
      item.toggleBtn.textContent = isDim ? "清晰显示" : "展开原文";
      item.toggleBtn.setAttribute("aria-expanded", "false");
    }
    if (item.reportBtn) {
      const reported = reportedFpHashes.has(item.hash);
      item.reportBtn.textContent = reported ? "已标误判" : "误判";
      item.reportBtn.setAttribute("aria-pressed", String(reported));
      item.reportBtn.setAttribute("aria-label", reported ? "撤销误判标记" : "标记为误判并保存样本");
      if (reported) item.reportBtn.dataset.reported = "true";
      else delete item.reportBtn.dataset.reported;
    }
  }

  function createBarNodes(item) {
    const bar = document.createElement("div");
    bar.className = "sf-collapsed-bar";

    const label = document.createElement("span");
    label.className = "sf-bar-label";

    const actions = document.createElement("div");
    actions.className = "sf-bar-actions";

    const peekBtn = document.createElement("button");
    peekBtn.type = "button";
    peekBtn.className = "sf-bar-btn sf-peek-btn";
    peekBtn.setAttribute("aria-expanded", "false");
    peekBtn.setAttribute("aria-label", "悬浮速览原文");
    peekBtn.innerHTML = `${EYE_ICON_SVG}<span>速览</span>`;

    const reportBtn = document.createElement("button");
    reportBtn.type = "button";
    reportBtn.className = "sf-bar-btn sf-report-btn";
    reportBtn.setAttribute("aria-pressed", "false");
    reportBtn.textContent = "误判";

    const toggleBtn = document.createElement("button");
    toggleBtn.type = "button";
    toggleBtn.className = "sf-bar-btn sf-toggle-btn";
    toggleBtn.setAttribute("aria-expanded", "false");

    item.bar = bar;
    item.label = label;
    item.peekBtn = peekBtn;
    item.reportBtn = reportBtn;
    item.toggleBtn = toggleBtn;

    peekBtn.addEventListener("pointerenter", () => scheduleShowPeek(item));
    peekBtn.addEventListener("pointerleave", () => scheduleHidePeek());
    peekBtn.addEventListener("focus", () => showPeekFor(item));
    peekBtn.addEventListener("blur", () => scheduleHidePeek());
    peekBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (peekAnchorBtn === peekBtn) hidePeekNow();
      else showPeekFor(item);
    });

    reportBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (reportedFpHashes.has(item.hash)) {
        removeFeedbackSample(item.hash, "false_positive");
        reportedFpHashes.delete(item.hash);
        updateItemBar(item);
        showFeedbackToast("已撤销误判标记");
        return;
      }
      const meta = extractPostMeta(item.el);
      if (meta.postKind) item.postKind = meta.postKind;
      if (meta.postUrl) item.postUrl = meta.postUrl;
      const topDim = DIM_NAMES[getTopDimIdx(item.scores)];
      const rec = buildFeedbackRecord({
        text: item.text,
        hash: item.hash,
        scores: item.scores,
        weights: prefs.weights,
        threshold: prefs.threshold,
        topDim,
        feedbackType: "false_positive",
        postKind: item.postKind,
        site: location.hostname,
        pageUrl: location.href,
        postUrl: item.postUrl,
        modelVersion: (cacheMeta && cacheMeta.version) || modelState.version || "",
        modelSha256: (cacheMeta && cacheMeta.modelSha256) || "",
      });
      const res = upsertFeedbackSample(rec);
      reportedFpHashes.add(item.hash);
      if (!item.expanded) {
        hidePeekNow();
        item.expanded = true;
        setHashExpanded(item.hash, true);
        if (item.appliedMode === "dim") item.el.classList.remove("sf-dimmed-host");
        else animateExpand(item);
      }
      updateItemBar(item);
      showFeedbackToast(`已记录误判样本（共 ${res.total} 条）`, "查看导出", openFeedbackDialog);
    });

    toggleBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (!item.expanded) {
        hidePeekNow();
        item.expanded = true;
        setHashExpanded(item.hash, true);
        if (item.appliedMode === "dim") item.el.classList.remove("sf-dimmed-host");
        else animateExpand(item);
      } else {
        item.expanded = false;
        setHashExpanded(item.hash, false);
        if (item.appliedMode === "dim") item.el.classList.add("sf-dimmed-host");
        else animateCollapse(item, 0);
      }
      updateItemBar(item);
    });

    actions.append(peekBtn, reportBtn, toggleBtn);
    bar.append(label, actions);
  }

  // --- Cross-Browser Collapse / Expand Animation Helpers ---
  const ANIM_STYLE_PROPS = [
    "boxSizing",
    "overflow",
    "height",
    "minHeight",
    "maxHeight",
    "opacity",
    "paddingTop",
    "paddingBottom",
    "marginTop",
    "marginBottom",
    "borderTopWidth",
    "borderBottomWidth",
    "transition",
  ];
  const COLLAPSE_EASE = "0.24s cubic-bezier(0.22, 1, 0.36, 1)";
  const COLLAPSE_TRANSITION = [
    `height ${COLLAPSE_EASE}`,
    `max-height ${COLLAPSE_EASE}`,
    `padding-top ${COLLAPSE_EASE}`,
    `padding-bottom ${COLLAPSE_EASE}`,
    `margin-top ${COLLAPSE_EASE}`,
    `margin-bottom ${COLLAPSE_EASE}`,
    `border-top-width ${COLLAPSE_EASE}`,
    `border-bottom-width ${COLLAPSE_EASE}`,
    "opacity 0.17s ease-out",
  ].join(", ");
  const EXPAND_TRANSITION = [
    `height ${COLLAPSE_EASE}`,
    `max-height ${COLLAPSE_EASE}`,
    `padding-top ${COLLAPSE_EASE}`,
    `padding-bottom ${COLLAPSE_EASE}`,
    `margin-top ${COLLAPSE_EASE}`,
    `margin-bottom ${COLLAPSE_EASE}`,
    `border-top-width ${COLLAPSE_EASE}`,
    `border-bottom-width ${COLLAPSE_EASE}`,
    "opacity 0.20s ease-out",
  ].join(", ");

  function prefersReducedMotion() {
    return Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }

  function canAnimateHeight(el) {
    if (!el) return false;
    const tag = el.tagName;
    return tag !== "TR" && tag !== "TD" && tag !== "THEAD" && tag !== "TBODY";
  }

  function saveElStyle(item) {
    if (item.savedStyle) return;
    const snap = {};
    const st = item.el.style;
    for (const p of ANIM_STYLE_PROPS) snap[p] = st[p];
    item.savedStyle = snap;
  }

  function restoreElStyle(item) {
    const el = item.el;
    if (item.savedStyle) {
      const st = el.style;
      for (const p of ANIM_STYLE_PROPS) st[p] = item.savedStyle[p];
      item.savedStyle = null;
    }
    el.classList.remove("sf-animating");
  }

  function cancelItemAnim(item) {
    item.animToken = (item.animToken || 0) + 1;
    if (item.animCleanup) {
      const fn = item.animCleanup;
      item.animCleanup = null;
      fn();
    }
    restoreElStyle(item);
  }

  function waitTransitionsDone(el, failsafeMs, onDone) {
    const anims = typeof el.getAnimations === "function"
      ? el.getAnimations().filter((a) => (typeof CSSTransition === "function" ? a instanceof CSSTransition : true))
      : [];
    if (anims.length === 0) {
      onDone();
      return () => {};
    }
    let done = false;
    const once = () => {
      if (done) return;
      done = true;
      clearTimeout(tid);
      onDone();
    };
    const tid = setTimeout(once, failsafeMs);
    Promise.allSettled(anims.map((a) => a.finished)).then(once);
    return () => {
      done = true;
      clearTimeout(tid);
    };
  }

  function animateCollapse(item, barH = 0, preMeasuredH = null) {
    const el = item.el;
    const startH = preMeasuredH != null ? preMeasuredH : el.getBoundingClientRect().height;
    const effectiveStartH = Math.max(0, startH - barH);
    if (document.hidden || prefersReducedMotion() || !canAnimateHeight(el) || effectiveStartH < 4) {
      cancelItemAnim(item);
      el.classList.add("sf-hidden");
      return;
    }
    cancelItemAnim(item);
    const token = ++item.animToken;
    saveElStyle(item);

    el.classList.remove("sf-hidden");
    el.classList.add("sf-animating");
    const st = el.style;
    st.transition = "none";
    st.boxSizing = "border-box";
    st.overflow = "hidden";
    st.minHeight = "0px";
    st.height = `${effectiveStartH}px`;
    st.maxHeight = `${effectiveStartH}px`;
    st.opacity = "1";

    let stopWait = null;
    let rafId = requestAnimationFrame(() => {
      rafId = 0;
      if (item.animToken !== token || !el.isConnected) return;
      st.transition = COLLAPSE_TRANSITION;
      st.height = "0px";
      st.maxHeight = "0px";
      st.paddingTop = "0px";
      st.paddingBottom = "0px";
      st.marginTop = "0px";
      st.marginBottom = "0px";
      st.borderTopWidth = "0px";
      st.borderBottomWidth = "0px";
      st.opacity = "0";

      stopWait = waitTransitionsDone(el, 340, () => {
        if (item.animToken !== token) return;
        item.animCleanup = null;
        restoreElStyle(item);
        if (!item.expanded && item.appliedMode === "collapse") {
          el.classList.add("sf-hidden");
        }
      });
    });

    item.animCleanup = () => {
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
      if (stopWait) {
        stopWait();
        stopWait = null;
      }
    };
  }

  function animateExpand(item) {
    const el = item.el;
    cancelItemAnim(item);
    if (document.hidden || prefersReducedMotion() || !canAnimateHeight(el)) {
      el.classList.remove("sf-hidden");
      return;
    }
    const token = ++item.animToken;
    saveElStyle(item);

    el.classList.remove("sf-hidden");
    const cs = getComputedStyle(el);
    const targetH = el.getBoundingClientRect().height;
    const orig = {
      paddingTop: cs.paddingTop,
      paddingBottom: cs.paddingBottom,
      marginTop: cs.marginTop,
      marginBottom: cs.marginBottom,
      borderTopWidth: cs.borderTopWidth,
      borderBottomWidth: cs.borderBottomWidth,
    };
    if (targetH < 4) {
      restoreElStyle(item);
      return;
    }

    el.classList.add("sf-animating");
    const st = el.style;
    st.transition = "none";
    st.boxSizing = "border-box";
    st.overflow = "hidden";
    st.minHeight = "0px";
    st.height = "0px";
    st.maxHeight = "0px";
    st.paddingTop = "0px";
    st.paddingBottom = "0px";
    st.marginTop = "0px";
    st.marginBottom = "0px";
    st.borderTopWidth = "0px";
    st.borderBottomWidth = "0px";
    st.opacity = "0";

    let stopWait = null;
    let rafId = requestAnimationFrame(() => {
      rafId = 0;
      if (item.animToken !== token || !el.isConnected) return;
      st.transition = EXPAND_TRANSITION;
      st.height = `${targetH}px`;
      st.maxHeight = `${targetH}px`;
      st.paddingTop = orig.paddingTop;
      st.paddingBottom = orig.paddingBottom;
      st.marginTop = orig.marginTop;
      st.marginBottom = orig.marginBottom;
      st.borderTopWidth = orig.borderTopWidth;
      st.borderBottomWidth = orig.borderBottomWidth;
      st.opacity = "1";

      stopWait = waitTransitionsDone(el, 340, () => {
        if (item.animToken !== token) return;
        item.animCleanup = null;
        restoreElStyle(item);
      });
    });

    item.animCleanup = () => {
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
      if (stopWait) {
        stopWait();
        stopWait = null;
      }
    };
  }

  function unmountBar(item) {
    if (peekAnchorBtn && peekAnchorBtn === item.peekBtn) hidePeekNow();
    cancelItemAnim(item);
    item.el.classList.remove("sf-hidden", "sf-dimmed-host");
    if (item.bar) item.bar.remove();
    item.bar = null;
    item.label = null;
    item.peekBtn = null;
    item.reportBtn = null;
    item.toggleBtn = null;
    item.appliedMode = "";
  }

  function mountBarImmediate(item, mode, { animate = false } = {}) {
    cancelItemAnim(item);
    if (item.bar && item.appliedMode !== mode) {
      const keepExpanded = item.expanded;
      unmountBar(item);
      item.expanded = keepExpanded;
    }
    if (!item.bar) createBarNodes(item);
    item.appliedMode = mode;
    item.bar.classList.toggle("sf-bar-enter", Boolean(animate && !item.expanded));

    if (mode === "dim") {
      item.bar.classList.add("sf-dim-overlay");
      if (item.bar.parentNode !== item.el) item.el.insertBefore(item.bar, item.el.firstChild);
      item.el.classList.remove("sf-hidden");
      if (item.expanded) item.el.classList.remove("sf-dimmed-host");
      else item.el.classList.add("sf-dimmed-host");
    } else {
      item.bar.classList.remove("sf-dim-overlay");
      item.el.classList.remove("sf-dimmed-host");
      if (item.el.parentNode && item.bar.nextSibling !== item.el) {
        item.el.parentNode.insertBefore(item.bar, item.el);
      }
      if (animate && !item.expanded) {
        // Leave element visible for batched barH measurement and collapse animation
        item.el.classList.remove("sf-hidden");
      } else if (item.expanded) {
        item.el.classList.remove("sf-hidden");
      } else {
        item.el.classList.add("sf-hidden");
      }
    }
    updateItemBar(item);
  }

  // --- Batched rAF DOM Flush with Eager Pre-Fold, Collapse Animation & Anchor Compensation ---
  const pendingMutations = new Map();
  let domFlushRaf = 0;

  function scheduleDomFlush() {
    if (domFlushRaf) return;
    domFlushRaf = requestAnimationFrame(() => {
      domFlushRaf = 0;
      if (pendingMutations.size === 0) return;
      const batch = Array.from(pendingMutations.entries());
      pendingMutations.clear();
      const vh = window.innerHeight || 900;

      // Phase 1: Batch ALL DOM reads first (zero layout thrashing)
      const measured = batch.map(([item, entry]) => {
        if (!item.el.isConnected) return { item, action: "drop" };
        if (entry.action === "unmount") return { item, action: "unmount" };
        if (item.expanded || entry.fromCache || item.bar) {
          return { item, action: "mount", mode: entry.mode, plan: "instant", beforeH: 0 };
        }
        const rect = item.el.getBoundingClientRect();
        const plan = entry.mode === "dim"
          ? (rect.bottom > 0 && rect.top < vh ? "animate" : "instant")
          : decideCollapsePlan(rect, vh, false);
        return { item, action: "mount", mode: entry.mode, plan, beforeH: rect.height };
      });

      // Phase 2: Batch ALL DOM writes
      const toAnimate = [];
      const needScrollComp = [];
      for (const m of measured) {
        if (m.action === "drop") {
          cancelItemAnim(m.item);
          processedItems.delete(m.item.el);
          continue;
        }
        if (m.action === "unmount") {
          unmountBar(m.item);
          continue;
        }
        if (m.mode === "collapse" && m.plan === "animate") {
          mountBarImmediate(m.item, m.mode, { animate: true });
          toAnimate.push({ item: m.item, beforeH: m.beforeH });
        } else {
          mountBarImmediate(m.item, m.mode, { animate: m.mode === "dim" && m.plan === "animate" });
          if (m.mode === "collapse" && m.plan === "instant_anchor" && m.item.bar && !m.item.expanded) {
            needScrollComp.push({ item: m.item, beforeH: m.beforeH });
          }
        }
      }

      // Phase 2.5: Batched bar height reads + start smooth collapse animations
      if (toAnimate.length > 0) {
        const barHeights = toAnimate.map((a) => (a.item.bar ? a.item.bar.getBoundingClientRect().height : 0));
        for (let i = 0; i < toAnimate.length; i++) {
          animateCollapse(toAnimate[i].item, barHeights[i], toAnimate[i].beforeH);
        }
      }

      // Phase 3: Compensate scrollY for items collapsed completely above viewport
      if (needScrollComp.length > 0) {
        let deltaY = 0;
        for (const c of needScrollComp) {
          const afterH = c.item.bar ? c.item.bar.getBoundingClientRect().height : 0;
          deltaY += afterH - c.beforeH;
        }
        if (deltaY !== 0) window.scrollBy(0, deltaY);
      }
    });
  }

  function queueItemPolicy(item, fromCache) {
    const pol = computePolicyScore(item.scores, prefs.weights);
    if (pol >= prefs.threshold) {
      const prev = pendingMutations.get(item);
      const keepAnimated = prev && prev.action === "mount" && prev.fromCache === false;
      pendingMutations.set(item, {
        action: "mount",
        mode: prefs.displayMode,
        fromCache: keepAnimated ? false : fromCache,
      });
    } else if (item.bar) {
      pendingMutations.set(item, { action: "unmount", mode: prefs.displayMode, fromCache: true });
    } else {
      return;
    }
    scheduleDomFlush();
  }

  function reapplyAllPolicies() {
    for (const [el, item] of processedItems.entries()) {
      if (!el.isConnected) {
        cancelItemAnim(item);
        if (item.bar) item.bar.remove();
        processedItems.delete(el);
        continue;
      }
      queueItemPolicy(item, true);
    }
  }

  // --- Direction-Aware Pre-Fold Async Inference Queue ---
  const scoreQueue = [];
  const queuedSet = new WeakSet();
  let drainingQueue = false;

  let lastScrollY = window.scrollY;
  let scrollDir = 1;
  let lastScrollTs = 0;
  window.addEventListener("scroll", () => {
    const y = window.scrollY;
    const dy = y - lastScrollY;
    if (Math.abs(dy) >= 4) {
      scrollDir = dy > 0 ? 1 : -1;
      lastScrollTs = performance.now();
      lastScrollY = y;
    }
  }, { passive: true });

  function yieldToMain() {
    if (typeof scheduler !== "undefined" && typeof scheduler.yield === "function") {
      return scheduler.yield();
    }
    return new Promise((r) => setTimeout(r, 0));
  }

  function registerOrApplyCached(el) {
    if (processedItems.has(el)) {
      queueItemPolicy(processedItems.get(el), true);
      return true;
    }
    const text = extractPostText(el);
    if (text.length < 18) return true;
    const h = hashText(text);
    const cached = getCachedScores(h);
    if (!cached) return false;

    const meta = extractPostMeta(el);
    const item = {
      el,
      text,
      hash: h,
      postKind: meta.postKind,
      postUrl: meta.postUrl,
      scores: cached,
      bar: null,
      label: null,
      peekBtn: null,
      reportBtn: null,
      toggleBtn: null,
      expanded: expandedHashes.has(h),
      appliedMode: "",
      animToken: 0,
      animCleanup: null,
      savedStyle: null,
      topIdx: 0,
    };
    processedItems.set(el, item);
    queueItemPolicy(item, true);
    return true;
  }

  function enqueueUncached(el) {
    if (!engine || processedItems.has(el) || queuedSet.has(el)) return;
    const text = extractPostText(el);
    if (text.length < 18) return;
    const h = hashText(text);
    const cached = getCachedScores(h);
    if (cached) {
      registerOrApplyCached(el);
      return;
    }
    queuedSet.add(el);
    scoreQueue.push({ el, text, hash: h });
    drainQueue();
  }

  async function drainQueue() {
    if (drainingQueue || !engine) return;
    drainingQueue = true;
    try {
      while (scoreQueue.length > 0 && engine) {
        // Prune disconnected / already-processed jobs and pick best pre-fold priority
        const vh = window.innerHeight || 900;
        const isScrolling = (performance.now() - lastScrollTs) < 500;
        let pickIdx = -1;
        let bestTier = Infinity;
        let bestDist = Infinity;
        for (let i = scoreQueue.length - 1; i >= 0; i--) {
          const candidate = scoreQueue[i];
          if (!candidate.el.isConnected || processedItems.has(candidate.el)) {
            queuedSet.delete(candidate.el);
            scoreQueue.splice(i, 1);
            continue;
          }
          const [tier, dist] = computeQueuePriority(candidate.el.getBoundingClientRect(), vh, scrollDir, isScrolling);
          if (tier < bestTier || (tier === bestTier && dist < bestDist)) {
            bestTier = tier;
            bestDist = dist;
            pickIdx = i;
          }
        }
        if (pickIdx < 0) break;
        const job = scoreQueue.splice(pickIdx, 1)[0];
        queuedSet.delete(job.el);
        if (!job.el.isConnected || processedItems.has(job.el)) continue;

        const cached = getCachedScores(job.hash);
        let scores = cached;
        let fromCache = Boolean(cached);
        if (!scores) {
          try {
            const res = engine.scoreAsync
              ? await engine.scoreAsync(job.text)
              : engine.score(job.text);
            scores = res.scores;
            setCachedScores(job.hash, scores);
          } catch {
            continue;
          }
          // Yield after every main-thread inference so scrolling/input stay responsive
          if (!engine.isWorker) await yieldToMain();
        }

        if (!job.el.isConnected || processedItems.has(job.el)) continue;
        const meta = extractPostMeta(job.el);
        const item = {
          el: job.el,
          text: job.text,
          hash: job.hash,
          postKind: meta.postKind,
          postUrl: meta.postUrl,
          scores,
          bar: null,
          label: null,
          peekBtn: null,
          reportBtn: null,
          toggleBtn: null,
          expanded: expandedHashes.has(job.hash),
          appliedMode: "",
          animToken: 0,
          animCleanup: null,
          savedStyle: null,
          topIdx: 0,
        };
        processedItems.set(job.el, item);
        queueItemPolicy(item, fromCache);
      }
    } finally {
      drainingQueue = false;
    }
  }

  // Immediate 0ms cache-only pass (zero flash on Back/reload even before engine finishes loading!)
  function applyCachedPass() {
    for (const sel of getPostSelectors()) {
      document.querySelectorAll(sel).forEach(registerOrApplyCached);
    }
  }

  function scanPage() {
    applyCachedPass();
    if (!engine) return;
    for (const sel of getPostSelectors()) {
      document.querySelectorAll(sel).forEach(enqueueUncached);
    }
  }

  function initEngine(forceRefresh = false) {
    if (activeInitPromise) return activeInitPromise;
    toastDismissed = false;
    lastInitWasNetwork = forceRefresh;
    setModelState({
      phase: "checking",
      loaded: 0,
      total: 0,
      error: "",
    });
    const promise = (async () => {
      try {
        const loaded = await loadReleaseArtifacts(prefs.manifestUrl, {
          forceRefresh,
          onProgress: (evt) => {
            if (evt.phase === "cache_hit") {
              lastInitWasNetwork = false;
              return;
            }
            if (evt.phase === "downloading_model" || evt.phase === "downloading_wasm") {
              lastInitWasNetwork = true;
            }
            setModelState({
              phase: evt.phase,
              loaded: evt.loaded || 0,
              total: evt.total || 0,
              version: evt.version || modelState.version,
              error: "",
            });
          },
        });
        cacheMeta = loaded.meta;
        if (cacheMeta && cacheMeta.modelSha256 && cacheMeta.modelSha256 !== scoreCacheSha) {
          loadScoreCache(cacheMeta.modelSha256);
        }
        if (engine && typeof engine.terminate === "function") engine.terminate();

        let nextEngine = null;
        try {
          nextEngine = await createWorkerEngine(loaded.wasmBytes, loaded.sfmBytes);
        } catch {
          try {
            nextEngine = createWasmEngine(loaded.wasmBytes, loaded.sfmBytes);
          } catch {
            nextEngine = createPureJsEngine(loaded.sfmBytes);
          }
        }
        engine = nextEngine;
        setModelState({
          phase: "ready",
          version: loaded.meta.version || "1.0.0",
          backend: engine.backend,
          source: loaded.source,
          loaded: 0,
          total: 0,
          error: "",
        });
        scanPage();
      } catch (err) {
        const msg = err && err.message ? err.message : String(err);
        setModelState({
          phase: "error",
          error: msg,
          loaded: 0,
          total: 0,
        });
        console.warn("[SlopFilter] model load failed:", msg);
      } finally {
        activeInitPromise = null;
      }
    })();
    activeInitPromise = promise;
    return promise;
  }

  // --- Native <dialog> Settings Panel ---
  function syncRangeVars(slider) {
    slider.style.setProperty("--attr-min", slider.min || 0.2);
    slider.style.setProperty("--attr-max", slider.max || 0.9);
    slider.style.setProperty("--control-value", slider.value);
  }

  function weightsMatchPreset(draftWeights, presetWeights) {
    return presetWeights.every((pw, i) => Math.abs(nearestWeightChoice(draftWeights[i]).value - pw) < 0.01);
  }

  function openSettingsDialog() {
    let dlg = document.getElementById("sf-settings-dialog");
    if (dlg) dlg.remove();
    hidePeekNow();

    dlg = document.createElement("dialog");
    dlg.id = "sf-settings-dialog";
    dlg.className = "sf-dialog";
    dlg.setAttribute("closedby", "any");
    dlg.setAttribute("aria-labelledby", "sf-dlg-title");

    const draftWeights = [...prefs.weights];
    let draftDisplayMode = prefs.displayMode;
    const fbCount = syncReportedFpHashes().length;
    dlg.innerHTML = `
      <div class="sf-dlg-head">
        <h1 id="sf-dlg-title">SlopFilter 偏好设置</h1>
        <div class="sf-dlg-head-actions">
          <button type="button" class="sf-btn" id="sf-open-feedback">误判样本 (${fbCount})</button>
          <button type="button" class="sf-icon-close" id="sf-dlg-x" aria-label="关闭设置">×</button>
        </div>
      </div>

      <div class="sf-status-box">
        <div class="sf-status-row">
          <div class="sf-status-main">
            <span class="sf-status-dot" id="sf-dlg-dot"></span>
            <div class="sf-status-copy" role="status" aria-live="polite">
              <div class="sf-status-text" id="sf-dlg-status-text"></div>
              <div class="sf-status-detail" id="sf-dlg-status-detail"></div>
            </div>
          </div>
          <button type="button" class="sf-btn" id="sf-refresh-model">重新拉取</button>
        </div>
        <div class="sf-progress-wrap" id="sf-dlg-progress-wrap" hidden>
          <progress class="sf-progress" id="sf-dlg-progress" aria-label="模型下载进度"></progress>
        </div>
      </div>

      <div class="sf-seg-wrap">
        <span class="sf-seg-label">处理方式</span>
        <div class="sf-seg" role="group" aria-label="命中内容处理方式">
          <button type="button" id="sf-mode-collapse" data-mode="collapse" aria-pressed="${draftDisplayMode === "collapse"}">折叠隐藏</button>
          <button type="button" id="sf-mode-dim" data-mode="dim" aria-pressed="${draftDisplayMode === "dim"}">原地弱化（零偏移）</button>
        </div>
      </div>

      <div class="sf-slider-block">
        <div class="sf-slider-head">
          <label for="sf-th" class="sf-slider-label">折叠阈值</label>
          <output id="sf-th-val" class="sf-th-badge" for="sf-th">${prefs.threshold.toFixed(2)}</output>
        </div>
        <input id="sf-th" class="sf-range" type="range" min="0.20" max="0.90" step="0.05" value="${prefs.threshold.toFixed(2)}">
        <div class="sf-slider-scale"><span>0.20 严格</span><span>0.90 宽松</span></div>
      </div>

      <div class="sf-presets" id="sf-preset-row"></div>
      <div id="sf-dim-list"></div>

      <details>
        <summary>高级来源设置</summary>
        <label for="sf-manifest-url" style="display:block; margin-top:8px;">Manifest URL</label>
        <input id="sf-manifest-url" type="url" value="${prefs.manifestUrl.replace(/"/g, "&quot;")}">
      </details>

      <form method="dialog" class="sf-actions">
        <button type="submit" value="cancel" class="sf-btn">取消</button>
        <button type="submit" value="save" class="sf-btn sf-btn-primary" autofocus>保存并应用</button>
      </form>
    `;

    const dlgDot = dlg.querySelector("#sf-dlg-dot");
    const dlgStatusText = dlg.querySelector("#sf-dlg-status-text");
    const dlgStatusDetail = dlg.querySelector("#sf-dlg-status-detail");
    const dlgProgWrap = dlg.querySelector("#sf-dlg-progress-wrap");
    const dlgProg = dlg.querySelector("#sf-dlg-progress");
    const refreshBtn = dlg.querySelector("#sf-refresh-model");

    function updateDialogStatus(st) {
      const view = describeModelState(st);
      if (st.phase === "ready") lastInitWasNetwork = false;
      dlgDot.dataset.dot = view.dot;
      dlgStatusText.textContent = view.text;
      dlgStatusText.dataset.wrap = st.phase === "error" ? "true" : "false";
      dlgStatusDetail.textContent = view.detail;
      dlgStatusDetail.hidden = !view.detail;
      refreshBtn.disabled = view.busy;
      refreshBtn.textContent = view.busy ? "拉取中…" : st.phase === "error" ? "重试拉取" : "重新拉取";
      if (view.busy) {
        dlgProgWrap.hidden = false;
        if (view.determinate) {
          dlgProg.max = 100;
          dlgProg.value = view.pct;
        } else {
          dlgProg.removeAttribute("value");
        }
      } else {
        dlgProgWrap.hidden = true;
      }
    }

    updateDialogStatus(modelState);
    statusListeners.add(updateDialogStatus);

    dlg.querySelector("#sf-dlg-x").addEventListener("click", () => dlg.close("cancel"));
    dlg.querySelector("#sf-open-feedback").addEventListener("click", () => {
      dlg.close("cancel");
      openFeedbackDialog();
    });

    const modeCollapseBtn = dlg.querySelector("#sf-mode-collapse");
    const modeDimBtn = dlg.querySelector("#sf-mode-dim");
    const syncModeBtns = () => {
      modeCollapseBtn.setAttribute("aria-pressed", String(draftDisplayMode === "collapse"));
      modeDimBtn.setAttribute("aria-pressed", String(draftDisplayMode === "dim"));
    };
    modeCollapseBtn.addEventListener("click", () => { draftDisplayMode = "collapse"; syncModeBtns(); });
    modeDimBtn.addEventListener("click", () => { draftDisplayMode = "dim"; syncModeBtns(); });

    const thInput = dlg.querySelector("#sf-th");
    const thVal = dlg.querySelector("#sf-th-val");
    syncRangeVars(thInput);
    thInput.addEventListener("input", () => {
      syncRangeVars(thInput);
      thVal.textContent = Number(thInput.value).toFixed(2);
      thInput.setAttribute("aria-valuetext", Number(thInput.value).toFixed(2));
    });

    const presetButtons = [];
    function refreshPresetHighlights() {
      presetButtons.forEach(({ btn, weights }) => {
        btn.classList.toggle("sf-btn-active", weightsMatchPreset(draftWeights, weights));
      });
    }

    const dimList = dlg.querySelector("#sf-dim-list");
    const selects = [];
    const groups = [
      { title: "干扰信号 · 4 维", indices: [0, 1, 2, 3] },
      { title: "正常内容 · 4 维", indices: [4, 5, 6, 7] },
    ];
    groups.forEach((grp) => {
      const gt = document.createElement("div");
      gt.className = "sf-dim-group-title";
      gt.textContent = grp.title;
      dimList.appendChild(gt);

      grp.indices.forEach((idx) => {
        const name = DIM_NAMES[idx];
        const row = document.createElement("div");
        row.className = "sf-dim-row";
        const lbl = document.createElement("label");
        lbl.className = "sf-dim-name";
        lbl.setAttribute("for", `sf-dim-sel-${idx}`);
        lbl.textContent = DIM_LABELS_ZH[name];

        const sel = document.createElement("select");
        sel.id = `sf-dim-sel-${idx}`;
        sel.name = `sf_dim_${name}`;
        sel.className = "sf-select";
        WEIGHT_CHOICES.forEach((opt) => {
          const o = document.createElement("option");
          o.value = String(opt.value);
          o.textContent = opt.label;
          sel.appendChild(o);
        });
        const best = nearestWeightChoice(draftWeights[idx]);
        sel.value = String(best.value);
        sel.dataset.tone = best.tone;
        sel.addEventListener("change", () => {
          const val = Number(sel.value);
          draftWeights[idx] = val;
          sel.dataset.tone = nearestWeightChoice(val).tone;
          refreshPresetHighlights();
        });
        selects[idx] = sel;
        row.append(lbl, sel);
        dimList.appendChild(row);
      });
    });

    const presetRow = dlg.querySelector("#sf-preset-row");
    Object.values(POLICY_PRESETS).forEach((p) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "sf-btn";
      b.textContent = p.label;
      b.addEventListener("click", () => {
        p.weights.forEach((w, idx) => {
          const choice = nearestWeightChoice(w);
          draftWeights[idx] = choice.value;
          selects[idx].value = String(choice.value);
          selects[idx].dataset.tone = choice.tone;
        });
        refreshPresetHighlights();
      });
      presetButtons.push({ btn: b, weights: p.weights });
      presetRow.appendChild(b);
    });
    refreshPresetHighlights();

    refreshBtn.addEventListener("click", () => {
      prefs.manifestUrl = dlg.querySelector("#sf-manifest-url").value.trim() || DEFAULT_MANIFEST_URL;
      GM_setValue(PREFS_KEY, prefs);
      initEngine(true);
    });

    // Safari fallback for closedby="any" light dismiss
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const outside = (e) => {
        const r = dlg.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      let pressedOut = false;
      dlg.addEventListener("pointerdown", (e) => { pressedOut = outside(e); });
      dlg.addEventListener("pointerup", (e) => { if (pressedOut && outside(e)) dlg.close("cancel"); });
    }

    dlg.addEventListener("close", () => {
      statusListeners.delete(updateDialogStatus);
      const rv = dlg.returnValue;
      dlg.returnValue = "";
      if (rv === "save") {
        prefs = {
          threshold: Number(thInput.value),
          weights: draftWeights,
          manifestUrl: dlg.querySelector("#sf-manifest-url").value.trim() || DEFAULT_MANIFEST_URL,
          displayMode: draftDisplayMode,
        };
        GM_setValue(PREFS_KEY, prefs);
        reapplyAllPolicies();
        scanPage();
      }
      dlg.remove();
      renderStatusToast();
    });

    document.body.appendChild(dlg);
    renderStatusToast();
    dlg.showModal();
  }

  function downloadTextFile(filename, content, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function buildExportFilename(ext) {
    const d = new Date();
    const pad = (n) => String(n).padStart(2, "0");
    const stamp = `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
    return `slop-filter-feedback-${stamp}.${ext}`;
  }

  function refreshAllBarReportStates() {
    for (const [, item] of processedItems.entries()) {
      if (item && item.bar) updateItemBar(item);
    }
  }

  function formatShortTime(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "";
    const pad = (n) => String(n).padStart(2, "0");
    return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
  }

  function openFeedbackDialog() {
    let dlg = document.getElementById("sf-feedback-dialog");
    if (dlg) dlg.remove();
    hidePeekNow();

    dlg = document.createElement("dialog");
    dlg.id = "sf-feedback-dialog";
    dlg.className = "sf-dialog sf-feedback-dialog";
    dlg.setAttribute("closedby", "any");
    dlg.setAttribute("aria-labelledby", "sf-fb-title");

    dlg.innerHTML = `
      <div class="sf-dlg-head">
        <h1 id="sf-fb-title">误判样本库 (<span id="sf-fb-count">0</span>)</h1>
        <button type="button" class="sf-icon-close" id="sf-fb-x" aria-label="关闭样本库">×</button>
      </div>
      <div class="sf-fb-toolbar">
        <div class="sf-fb-toolbar-left">
          <button type="button" class="sf-btn sf-btn-primary" id="sf-fb-dl-jsonl" autofocus>下载 JSONL</button>
          <button type="button" class="sf-btn" id="sf-fb-dl-json">下载 JSON</button>
          <button type="button" class="sf-btn" id="sf-fb-copy">复制 JSONL</button>
        </div>
        <button type="button" class="sf-btn" id="sf-fb-clear">清空</button>
      </div>
      <div class="sf-fb-status" id="sf-fb-status" role="status" aria-live="polite"></div>
      <div class="sf-fb-list" id="sf-fb-list"></div>
    `;

    const countEl = dlg.querySelector("#sf-fb-count");
    const statusEl = dlg.querySelector("#sf-fb-status");
    const listEl = dlg.querySelector("#sf-fb-list");
    const dlJsonlBtn = dlg.querySelector("#sf-fb-dl-jsonl");
    const dlJsonBtn = dlg.querySelector("#sf-fb-dl-json");
    const copyBtn = dlg.querySelector("#sf-fb-copy");
    const clearBtn = dlg.querySelector("#sf-fb-clear");
    let statusTimer = 0;
    let clearArmedTimer = 0;
    let clearArmed = false;

    function announceStatus(msg, tone = "") {
      clearTimeout(statusTimer);
      let finalMsg = msg;
      if (finalMsg && finalMsg === lastCopyAnnounce) finalMsg += "\u00A0";
      lastCopyAnnounce = msg;
      statusEl.textContent = "";
      statusEl.dataset.tone = tone;
      requestAnimationFrame(() => { statusEl.textContent = finalMsg; });
      if (finalMsg) {
        statusTimer = setTimeout(() => {
          statusEl.textContent = "";
          delete statusEl.dataset.tone;
        }, 2800);
      }
    }

    function resetClearArm() {
      clearTimeout(clearArmedTimer);
      clearArmed = false;
      clearBtn.textContent = "清空";
      clearBtn.classList.remove("sf-btn-danger-confirm");
    }

    function renderList() {
      const samples = syncReportedFpHashes();
      countEl.textContent = String(samples.length);
      dlJsonlBtn.disabled = samples.length === 0;
      dlJsonBtn.disabled = samples.length === 0;
      clearBtn.disabled = samples.length === 0;
      if (samples.length === 0) resetClearArm();
      listEl.textContent = "";

      if (samples.length === 0) {
        const empty = document.createElement("div");
        empty.className = "sf-fb-empty";
        empty.textContent = "暂无记录。在被误折叠的帖子栏点击「误判」，或选中漏判文本后从油猴菜单记为漏判。";
        listEl.appendChild(empty);
        return;
      }

      samples.forEach((s) => {
        const row = document.createElement("div");
        row.className = "sf-fb-item";

        const head = document.createElement("div");
        head.className = "sf-fb-item-head";

        const meta = document.createElement("div");
        meta.className = "sf-fb-meta";

        const pill = document.createElement("span");
        pill.className = "sf-fb-pill";
        pill.dataset.type = s.feedback_type;
        pill.textContent = s.feedback_type === "false_negative" ? "漏判" : "误杀";
        meta.appendChild(pill);

        const dimScore = s.scores && typeof s.scores[s.top_dim] === "number" ? s.scores[s.top_dim] : null;
        const dimTxt = getDimDisplayLabel(s.top_dim, s.post_kind, true);
        const info = document.createElement("span");
        const parts = [];
        parts.push(dimScore !== null ? `${dimTxt} ${dimScore.toFixed(2)}` : dimTxt);
        if (typeof s.policy_score === "number") parts.push(`策略 ${s.policy_score.toFixed(2)}`);
        parts.push(s.post_kind === "reply" ? "回复" : "主帖");
        if (s.site) parts.push(s.site.replace(/^www\./, ""));
        const ts = formatShortTime(s.created_at);
        if (ts) parts.push(ts);
        info.textContent = parts.join(" · ");
        meta.appendChild(info);

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "sf-fb-del";
        delBtn.textContent = "删除";
        delBtn.setAttribute("aria-label", "删除此条误判样本");
        delBtn.addEventListener("click", () => {
          removeFeedbackSample(s.id, s.feedback_type);
          syncReportedFpHashes();
          refreshAllBarReportStates();
          renderList();
          announceStatus("已删除 1 条样本");
        });

        head.append(meta, delBtn);

        const body = document.createElement("div");
        body.className = "sf-fb-body";
        body.textContent = s.text;
        body.title = "点击展开或收起全文";
        body.addEventListener("click", () => {
          body.dataset.expanded = body.dataset.expanded === "true" ? "false" : "true";
        });

        row.append(head, body);
        listEl.appendChild(row);
      });
    }

    dlg.querySelector("#sf-fb-x").addEventListener("click", () => dlg.close("close"));

    dlJsonlBtn.addEventListener("click", () => {
      const samples = loadFeedbackSamples();
      if (!samples.length) return;
      downloadTextFile(buildExportFilename("jsonl"), formatFeedbackJsonl(samples), "application/x-ndjson;charset=utf-8");
      announceStatus(`已导出 ${samples.length} 条 JSONL 样本`, "ok");
    });

    dlJsonBtn.addEventListener("click", () => {
      const samples = loadFeedbackSamples();
      if (!samples.length) return;
      downloadTextFile(buildExportFilename("json"), formatFeedbackJson(samples), "application/json;charset=utf-8");
      announceStatus(`已导出 ${samples.length} 条 JSON 样本`, "ok");
    });

    copyBtn.addEventListener("click", async () => {
      const samples = loadFeedbackSamples();
      if (!samples.length) {
        announceStatus("暂无可复制的样本");
        return;
      }
      const ok = await writeClipboardText(formatFeedbackJsonl(samples));
      announceStatus(ok ? `已复制 ${samples.length} 条 JSONL` : "复制失败，请使用下载", ok ? "ok" : "err");
    });

    clearBtn.addEventListener("click", () => {
      const samples = loadFeedbackSamples();
      if (!samples.length) return;
      if (!clearArmed) {
        clearArmed = true;
        clearBtn.textContent = "确认清空？";
        clearBtn.classList.add("sf-btn-danger-confirm");
        announceStatus("再次点击「确认清空？」将移除全部本地样本");
        clearArmedTimer = setTimeout(resetClearArm, 4000);
        return;
      }
      clearFeedbackSamples();
      syncReportedFpHashes();
      refreshAllBarReportStates();
      resetClearArm();
      renderList();
      announceStatus("已清空本地样本库", "ok");
    });

    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const outside = (e) => {
        const r = dlg.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      let pressedOut = false;
      dlg.addEventListener("pointerdown", (e) => { pressedOut = outside(e); });
      dlg.addEventListener("pointerup", (e) => { if (pressedOut && outside(e)) dlg.close("close"); });
    }

    dlg.addEventListener("close", () => {
      clearTimeout(statusTimer);
      clearTimeout(clearArmedTimer);
      dlg.returnValue = "";
      dlg.remove();
      renderStatusToast();
    });

    renderList();
    document.body.appendChild(dlg);
    renderStatusToast();
    dlg.showModal();
  }

  async function reportSelectionAsMissedNoise() {
    const sel = window.getSelection ? window.getSelection() : null;
    const text = sel ? sel.toString().trim() : "";
    if (text.length < 4) {
      showFeedbackToast("请先选中一段漏判的文本后再记录");
      return;
    }
    let scores = new Array(NUM_DIMS).fill(0);
    if (engine) {
      try {
        const res = engine.scoreAsync ? await engine.scoreAsync(text) : engine.score(text);
        scores = res.scores;
      } catch { /* fallback zero scores */ }
    }
    let postKind = "post";
    if (sel && sel.anchorNode) {
      const el = sel.anchorNode.nodeType === 1 ? sel.anchorNode : sel.anchorNode.parentElement;
      const host = el && el.closest ? el.closest(getPostSelectors().join(", ")) : null;
      if (host) postKind = extractPostMeta(host).postKind;
    }
    const rec = buildFeedbackRecord({
      text,
      hash: hashText(text),
      scores,
      weights: prefs.weights,
      threshold: prefs.threshold,
      topDim: DIM_NAMES[getTopDimIdx(scores)],
      feedbackType: "false_negative",
      postKind,
      site: location.hostname,
      pageUrl: location.href,
      postUrl: location.href,
      modelVersion: (cacheMeta && cacheMeta.version) || modelState.version || "",
      modelSha256: (cacheMeta && cacheMeta.modelSha256) || "",
    });
    const res = upsertFeedbackSample(rec);
    showFeedbackToast(`已记录漏判样本（共 ${res.total} 条）`, "查看导出", openFeedbackDialog);
  }

  GM_registerMenuCommand("SlopFilter：偏好与模型设置", openSettingsDialog);
  GM_registerMenuCommand("SlopFilter：误判样本库与导出", openFeedbackDialog);
  GM_registerMenuCommand("SlopFilter：将选中文本记为漏判", reportSelectionAsMissedNoise);
  GM_registerMenuCommand("SlopFilter：重新拉取 Release 模型", () => initEngine(true));

  // Synchronous 0ms cache-only pass before MutationObserver/engine boot (prevents flicker on Back/reload)
  applyCachedPass();

  let scanTimer = 0;
  const observer = new MutationObserver((mutations) => {
    const selectors = getPostSelectors();
    if (selectors.length === 0) return;
    const touched = new Set();
    for (const m of mutations) {
      for (let i = 0; i < m.addedNodes.length; i++) {
        const node = m.addedNodes[i];
        if (!node || node.nodeType !== 1) continue;
        for (const sel of selectors) {
          if (node.matches && node.matches(sel)) touched.add(node);
          if (node.querySelectorAll) {
            node.querySelectorAll(sel).forEach((el) => touched.add(el));
          }
          if (node.closest) {
            const anc = node.closest(sel);
            if (anc) touched.add(anc);
          }
        }
      }
    }
    for (const el of touched) {
      if (!registerOrApplyCached(el) && engine) {
        enqueueUncached(el);
      }
    }
    // Non-starving throttled full-page fallback scan
    if (!scanTimer) {
      scanTimer = setTimeout(() => {
        scanTimer = 0;
        scanPage();
      }, 120);
    }
  });
  observer.observe(document.documentElement, { childList: true, subtree: true });

  initEngine(false);
})();
