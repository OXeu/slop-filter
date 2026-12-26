// ==UserScript==
// @name         SlopFilter — 本地 8 维中英文本分类与偏好过滤
// @namespace    https://github.com/OXeu/slop-filter
// @homepageURL  https://github.com/OXeu/slop-filter
// @downloadURL  https://github.com/OXeu/slop-filter/releases/latest/download/slop-filter.user.js
// @updateURL    https://github.com/OXeu/slop-filter/releases/latest/download/slop-filter.user.js
// @version      1.0.0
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
// @run-at       document-idle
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
    const readQRow = (rows, cols) => {
      const scales = readF32(rows);
      const out = new Float32Array(rows * cols);
      for (let r = 0; r < rows; r++) {
        const sc = scales[r];
        const base = r * cols;
        for (let c = 0; c < cols; c++) {
          const iv = (u8[p++] << 24) >> 24;
          out[base + c] = iv * sc;
        }
      }
      return out;
    };

    const calScale = readF32(numDims), calBias = readF32(numDims);
    const posEmb = readF32(maxSeqLen * dModel);
    const embLnW = readF32(dModel), embLnB = readF32(dModel);
    const wordEmb = readQRow(vocabSize, dModel);
    const blocks = [];
    for (let l = 0; l < nLayers; l++) {
      blocks.push({
        qkvw: readQRow(3 * dModel, dModel), qkvb: readF32(3 * dModel),
        outw: readQRow(dModel, dModel), outb: readF32(dModel),
        ln1w: readF32(dModel), ln1b: readF32(dModel),
        ff1w: readQRow(dFf, dModel), ff1b: readF32(dFf),
        ff2w: readQRow(dModel, dFf), ff2b: readF32(dModel),
        ln2w: readF32(dModel), ln2b: readF32(dModel),
      });
    }
    const headLnW = readF32(dModel), headLnB = readF32(dModel);
    const headFcW = readF32(numDims * dModel), headFcB = readF32(numDims);
    if (p !== u8.byteLength) throw new Error("SFM trailing bytes mismatch");

    const hd = dModel / nHeads;
    const invSqrtHd = 1.0 / Math.sqrt(hd);
    const useEvGate = (flags & 1) !== 0;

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
          const x = new Float32Array(tLen * dModel);
          for (let t = 0; t < tLen; t++) {
            const wb = ids[t] * dModel;
            const pb = t * dModel;
            const row = x.subarray(t * dModel, (t + 1) * dModel);
            for (let j = 0; j < dModel; j++) row[j] = wordEmb[wb + j] + posEmb[pb + j];
            layerNormInplace(row, embLnW, embLnB);
          }
          const qkvAll = new Float32Array(tLen * 3 * dModel);
          const attnSc = new Float32Array(tLen);
          const ctxAll = new Float32Array(tLen * dModel);
          const proj = new Float32Array(dModel);
          const ffBuf = new Float32Array(dFf);

          for (const blk of blocks) {
            for (let t = 0; t < tLen; t++) {
              linear(x.subarray(t * dModel, (t + 1) * dModel), blk.qkvw, blk.qkvb, qkvAll.subarray(t * 3 * dModel, (t + 1) * 3 * dModel));
            }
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
                const dstBase = t * dModel + h * hd;
                for (let s = 0; s < tLen; s++) {
                  const w = attnSc[s] / sumE;
                  const vBase = s * 3 * dModel + 2 * dModel + h * hd;
                  for (let j = 0; j < hd; j++) ctxAll[dstBase + j] += w * qkvAll[vBase + j];
                }
              }
            }
            for (let t = 0; t < tLen; t++) {
              linear(ctxAll.subarray(t * dModel, (t + 1) * dModel), blk.outw, blk.outb, proj);
              const row = x.subarray(t * dModel, (t + 1) * dModel);
              for (let j = 0; j < dModel; j++) row[j] += proj[j];
              layerNormInplace(row, blk.ln1w, blk.ln1b);
              linear(row, blk.ff1w, blk.ff1b, ffBuf);
              for (let j = 0; j < dFf; j++) ffBuf[j] = geluTanh(ffBuf[j]);
              linear(ffBuf, blk.ff2w, blk.ff2b, proj);
              for (let j = 0; j < dModel; j++) row[j] += proj[j];
              layerNormInplace(row, blk.ln2w, blk.ln2b);
            }
          }

          const pooled = new Float32Array(dModel);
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

  function gmRequest(url, responseType, gmXhrFn) {
    const fn = gmXhrFn || (typeof GM_xmlhttpRequest === "function" ? GM_xmlhttpRequest : null);
    if (!fn) return Promise.reject(new Error("GM_xmlhttpRequest unavailable"));
    return new Promise((resolve, reject) => {
      fn({
        method: "GET",
        url,
        responseType,
        timeout: 120000,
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

    const meta = gmGet(CACHE_META_KEY, null);
    let modelGz = !forceRefresh ? loadChunked(MODEL_CHUNK_PREFIX, gmGet) : null;
    let wasmGz = !forceRefresh ? loadChunked(WASM_CHUNK_PREFIX, gmGet) : null;

    if (!forceRefresh && meta && modelGz && wasmGz) {
      return { meta, sfmBytes: gunzipBytes(modelGz), wasmBytes: gunzipBytes(wasmGz), source: "cache" };
    }

    const manifestText = await gmRequest(manifestUrl, "text", gmXhr);
    const manifest = JSON.parse(manifestText);
    if (!manifest.model || !manifest.wasm) throw new Error("manifest.json missing model or wasm entry");

    const needModel = forceRefresh || !meta || meta.modelSha256 !== manifest.model.gz_sha256 || !modelGz;
    const needWasm = forceRefresh || !meta || meta.wasmSha256 !== manifest.wasm.gz_sha256 || !wasmGz;

    if (needModel) {
      const url = resolveUrl(manifestUrl, manifest.model.file);
      const buf = await gmRequest(url, "arraybuffer", gmXhr);
      const bytes = new Uint8Array(buf);
      const digest = await sha256Hex(bytes);
      if (digest && manifest.model.gz_sha256 && digest !== manifest.model.gz_sha256) {
        throw new Error(`Model SHA-256 mismatch: expected ${manifest.model.gz_sha256}, got ${digest}`);
      }
      saveChunked(MODEL_CHUNK_PREFIX, bytes, gmGet, gmSet, gmDel);
      modelGz = bytes;
    }
    if (needWasm) {
      const url = resolveUrl(manifestUrl, manifest.wasm.file);
      const buf = await gmRequest(url, "arraybuffer", gmXhr);
      const bytes = new Uint8Array(buf);
      const digest = await sha256Hex(bytes);
      if (digest && manifest.wasm.gz_sha256 && digest !== manifest.wasm.gz_sha256) {
        throw new Error(`WASM SHA-256 mismatch: expected ${manifest.wasm.gz_sha256}, got ${digest}`);
      }
      saveChunked(WASM_CHUNK_PREFIX, bytes, gmGet, gmSet, gmDel);
      wasmGz = bytes;
    }

    const newMeta = {
      version: manifest.version || "0.0.0",
      manifestUrl,
      modelSha256: manifest.model.gz_sha256,
      modelGzBytes: modelGz.length,
      wasmSha256: manifest.wasm.gz_sha256,
      wasmGzBytes: wasmGz.length,
      updatedAt: new Date().toISOString(),
    };
    gmSet(CACHE_META_KEY, newMeta);
    return { meta: newMeta, sfmBytes: gunzipBytes(modelGz), wasmBytes: gunzipBytes(wasmGz), source: "network" };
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
      createPureJsEngine,
      createWasmEngine,
      loadReleaseArtifacts,
    };
    return;
  }

  // =========================================================================
  // 6. Browser Integration & Native <dialog> Settings UI
  // =========================================================================
  const DEFAULT_PREFS = {
    threshold: 0.6,
    weights: [...DEFAULT_WEIGHTS],
    manifestUrl: DEFAULT_MANIFEST_URL,
  };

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
        manifestUrl: typeof saved.manifestUrl === "string" && saved.manifestUrl.trim() ? saved.manifestUrl.trim() : DEFAULT_MANIFEST_URL,
      };
    } catch {
      return { ...DEFAULT_PREFS, weights: [...DEFAULT_WEIGHTS] };
    }
  }

  let prefs = loadPrefs();
  let engine = null;
  let cacheMeta = GM_getValue(CACHE_META_KEY, null);
  let loadError = "";
  const seenNodes = new WeakSet();

  GM_addStyle(`
    :root { color-scheme: light dark; }
    .sf-collapsed-bar {
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
      padding: 8px 12px; margin: 4px 0; border-radius: 8px;
      border: 1px solid #d9dce1; background: #fff; color: #374151;
      font: 12px/1.4 system-ui, -apple-system, sans-serif;
    }
    @media (prefers-color-scheme: dark) {
      .sf-collapsed-bar { border-color: #2f333a; background: #14161a; color: #d1d5db; }
    }
    .sf-collapsed-bar button {
      border: 1px solid #cfd4dc; background: transparent; color: inherit;
      border-radius: 6px; padding: 2px 8px; font-size: 12px; cursor: pointer;
    }
    .sf-hidden { display: none !important; }
    dialog.sf-dialog {
      max-width: 520px; width: calc(100vw - 32px); border-radius: 12px;
      border: 1px solid #d9dce1; background: #fff; color: #111827;
      padding: 20px; box-shadow: 0 20px 50px rgba(0,0,0,0.18);
      font: 14px/1.5 system-ui, -apple-system, sans-serif;
      accent-color: #2563eb;
    }
    @media (prefers-color-scheme: dark) {
      dialog.sf-dialog { border-color: #2f333a; background: #14161a; color: #f3f4f6; }
    }
    dialog.sf-dialog:modal { overscroll-behavior: contain; }
    dialog.sf-dialog::backdrop {
      overflow: hidden; overscroll-behavior: contain; background: rgba(15, 23, 42, 0.45);
    }
    .sf-dialog h1 { font-size: 16px; margin: 0 0 12px; font-weight: 600; }
    .sf-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin: 8px 0; }
    .sf-dim-row { display: grid; grid-template-columns: 1fr auto; gap: 8px; align-items: center; padding: 5px 0; border-bottom: 1px solid rgba(127,127,127,0.16); }
    .sf-presets { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0 12px; }
    .sf-btn { border: 1px solid #cfd4dc; border-radius: 6px; padding: 5px 10px; background: transparent; color: inherit; cursor: pointer; font-size: 12px; }
    .sf-btn-primary { background: #2563eb; border-color: #2563eb; color: #fff; }
    .sf-dialog details { margin-top: 12px; padding-top: 10px; border-top: 1px solid rgba(127,127,127,0.2); font-size: 12px; }
    .sf-dialog input[type="url"] { width: 100%; padding: 6px 8px; border-radius: 6px; border: 1px solid #cfd4dc; background: transparent; color: inherit; box-sizing: border-box; margin-top: 4px; }
    .sf-actions { display: flex; justify-content: flex-end; gap: 8px; margin-top: 16px; }
  `);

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
    const clone = el.cloneNode(true);
    clone.querySelectorAll(".sf-collapsed-bar, script, style").forEach((n) => n.remove());
    return (clone.innerText || clone.textContent || "").trim();
  }

  function processElement(el) {
    if (!engine || seenNodes.has(el)) return;
    const text = extractPostText(el);
    if (text.length < 18) return;
    seenNodes.add(el);

    let res;
    try {
      res = engine.score(text);
    } catch {
      return;
    }
    const pol = computePolicyScore(res.scores, prefs.weights);
    if (pol < prefs.threshold) return;

    let topIdx = 0;
    for (let i = 1; i < NUM_DIMS; i++) if (res.scores[i] > res.scores[topIdx]) topIdx = i;
    const bar = document.createElement("div");
    bar.className = "sf-collapsed-bar";
    const label = document.createElement("span");
    label.textContent = `SlopFilter 已折叠 · ${DIM_LABELS_ZH[DIM_NAMES[topIdx]]} (${pol.toFixed(2)})`;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = "展开原文";
    btn.addEventListener("click", () => {
      el.classList.remove("sf-hidden");
      bar.remove();
    });
    bar.append(label, btn);
    el.parentNode && el.parentNode.insertBefore(bar, el);
    el.classList.add("sf-hidden");
  }

  function scanPage() {
    if (!engine) return;
    for (const sel of getPostSelectors()) {
      document.querySelectorAll(sel).forEach(processElement);
    }
  }

  async function initEngine(forceRefresh = false) {
    loadError = "";
    try {
      const loaded = await loadReleaseArtifacts(prefs.manifestUrl, { forceRefresh });
      cacheMeta = loaded.meta;
      try {
        engine = createWasmEngine(loaded.wasmBytes, loaded.sfmBytes);
      } catch {
        engine = createPureJsEngine(loaded.sfmBytes);
      }
      scanPage();
    } catch (err) {
      loadError = err && err.message ? err.message : String(err);
      console.warn("[SlopFilter] model load failed:", loadError);
    }
  }

  function openSettingsDialog() {
    let dlg = document.getElementById("sf-settings-dialog");
    if (dlg) dlg.remove();
    dlg = document.createElement("dialog");
    dlg.id = "sf-settings-dialog";
    dlg.className = "sf-dialog";
    dlg.setAttribute("aria-labelledby", "sf-dlg-title");

    const draftWeights = [...prefs.weights];
    const metaText = cacheMeta
      ? `版本 ${cacheMeta.version} · 模型 ${(cacheMeta.modelGzBytes / 1024).toFixed(0)} KB · 引擎 ${engine ? engine.backend : "未加载"}`
      : loadError
      ? `加载失败：${loadError}`
      : "尚未缓存模型";

    dlg.innerHTML = `
      <h1 id="sf-dlg-title">SlopFilter 偏好设置</h1>
      <div class="sf-row">
        <label for="sf-th">折叠阈值：<strong id="sf-th-val">${prefs.threshold.toFixed(2)}</strong></label>
        <input id="sf-th" type="range" min="0.20" max="0.90" step="0.05" value="${prefs.threshold}">
      </div>
      <div class="sf-presets" id="sf-preset-row"></div>
      <div id="sf-dim-list"></div>
      <details>
        <summary>模型缓存与高级来源</summary>
        <p style="margin:6px 0;">${metaText}</p>
        <label for="sf-manifest-url">Manifest URL</label>
        <input id="sf-manifest-url" type="url" value="${prefs.manifestUrl.replace(/"/g, "&quot;")}">
        <div style="margin-top:8px;">
          <button type="button" class="sf-btn" id="sf-refresh-model">重新拉取模型</button>
        </div>
      </details>
      <form method="dialog" class="sf-actions">
        <button type="submit" value="cancel" class="sf-btn">取消</button>
        <button type="submit" value="save" class="sf-btn sf-btn-primary" autofocus>保存并应用</button>
      </form>
    `;

    const thInput = dlg.querySelector("#sf-th");
    const thVal = dlg.querySelector("#sf-th-val");
    thInput.addEventListener("input", () => { thVal.textContent = Number(thInput.value).toFixed(2); });

    const dimList = dlg.querySelector("#sf-dim-list");
    const selects = [];
    DIM_NAMES.forEach((name, idx) => {
      const row = document.createElement("div");
      row.className = "sf-dim-row";
      const lbl = document.createElement("span");
      lbl.textContent = DIM_LABELS_ZH[name];
      const sel = document.createElement("select");
      sel.innerHTML = `
        <option value="1">屏蔽 (1.0)</option>
        <option value="0.6">轻度过滤 (0.6)</option>
        <option value="0">忽略 (0.0)</option>
        <option value="-0.35">轻微保护 (-0.35)</option>
        <option value="-0.6">强保护 (-0.6)</option>
      `;
      const best = [1, 0.6, 0, -0.35, -0.6].reduce((a, b) =>
        Math.abs(b - draftWeights[idx]) < Math.abs(a - draftWeights[idx]) ? b : a
      );
      sel.value = String(best);
      sel.addEventListener("change", () => { draftWeights[idx] = Number(sel.value); });
      selects.push(sel);
      row.append(lbl, sel);
      dimList.appendChild(row);
    });

    const presetRow = dlg.querySelector("#sf-preset-row");
    Object.values(POLICY_PRESETS).forEach((p) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "sf-btn";
      b.textContent = p.label;
      b.addEventListener("click", () => {
        p.weights.forEach((w, idx) => {
          draftWeights[idx] = w;
          const best = [1, 0.6, 0, -0.35, -0.6].reduce((a, c) =>
            Math.abs(c - w) < Math.abs(a - w) ? c : a
          );
          selects[idx].value = String(best);
        });
      });
      presetRow.appendChild(b);
    });

    dlg.querySelector("#sf-refresh-model").addEventListener("click", async () => {
      prefs.manifestUrl = dlg.querySelector("#sf-manifest-url").value.trim() || DEFAULT_MANIFEST_URL;
      GM_setValue(PREFS_KEY, prefs);
      await initEngine(true);
      dlg.close("cancel");
    });

    dlg.addEventListener("close", () => {
      const rv = dlg.returnValue;
      dlg.returnValue = "";
      if (rv === "save") {
        prefs = {
          threshold: Number(thInput.value),
          weights: draftWeights,
          manifestUrl: dlg.querySelector("#sf-manifest-url").value.trim() || DEFAULT_MANIFEST_URL,
        };
        GM_setValue(PREFS_KEY, prefs);
        scanPage();
      }
      dlg.remove();
    });

    document.body.appendChild(dlg);
    dlg.showModal();
  }

  GM_registerMenuCommand("SlopFilter：偏好与模型设置", openSettingsDialog);
  GM_registerMenuCommand("SlopFilter：重新拉取 Release 模型", () => initEngine(true));

  let scanTimer = 0;
  const observer = new MutationObserver(() => {
    clearTimeout(scanTimer);
    scanTimer = setTimeout(scanPage, 250);
  });
  observer.observe(document.documentElement, { childList: true, subtree: true });

  initEngine(false);
})();
