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

const DIM_LABELS = {
  ai_slop: "AI 腔 / 注水套话",
  promo_ad: "营销推广 / 软文引流",
  clickbait_hype: "标题党 / 情绪引战",
  skit_digest: "段子剧场 / 搬运速报",
  tech_dev: "技术工程 / 排错实践",
  knowledge_qa: "知识科普 / 深度问答",
  factual_news: "客观资讯 / 事实公告",
  human_social: "真实讨论 / 生活体验",
};

const POLICY_PRESETS = {
  balanced: { label: "均衡去噪", weights: [1.0, 1.0, 1.0, 1.0, -0.35, -0.25, 0.0, 0.0] },
  geek: { label: "极客阅读", weights: [1.0, 1.0, 1.0, 0.6, -0.6, -0.4, -0.3, 0.0] },
  signal_only: { label: "只看干货", weights: [1.0, 1.0, 1.0, 1.0, -0.5, -0.4, -0.3, 0.75] },
  ads_bait_only: { label: "只去广告/标题党", weights: [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0] },
  observe: { label: "仅标签观察", weights: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] },
};

const SAMPLE_PRESETS = [
  {
    label: "AI 注水腔",
    text: "真正厉害的人从不急着证明自己。成长不是一条笔直的高速公路，而是一场在迷雾里独自校准罗盘的漫长修行。慢一点没关系，因为风会把浮躁吹散，只留下扎根最深的树。",
  },
  {
    label: "软文推广",
    text: "这款轻薄防晒衣面料冰凉透气，显瘦不挑身材，现在直播间下单立减50，库存有限速冲！评论区扣1领券。",
  },
  {
    label: "标题党引战",
    text: "刚试了最新版，彻底震撼到了！以前两天的工作喝杯咖啡直接一把过，还在手写样板代码的兄弟可以提前考虑转行了。",
  },
  {
    label: "搬运速报",
    text: "iOS 微信这几天又悄悄灰度了一批功能，视频通话能调布局，消息朗读能换音色，群聊能看进群时间。没收到不代表没更新，是灰度还没轮到你。",
  },
  {
    label: "技术排错",
    text: "把 SQLite 的 busy_timeout 设成 5000ms 之后，并发写偶发报错的问题总算消失了。顺便把同步模式改成了 NORMAL，WAL 模式下性能稳了不少。",
  },
  {
    label: "知识科普",
    text: "TCP 三次握手是为了确认双方的发送与接收能力正常。SYN 携带初始序列号 ISN，ACK 对收到的序列号加一确认，避免旧连接报文误建立会话。",
  },
  {
    label: "客观资讯",
    text: "The central bank held its benchmark interest rate steady at 4.5% on Wednesday, citing moderating inflation and stable employment figures.",
  },
  {
    label: "日常吐槽",
    text: "今天地铁空调开得跟冰窖一样，穿了件薄衬衫冻得直打哆嗦。早知道出门带件外套了，晚上回家赶紧喝点热水。",
  },
];

function computePolicyScore(scores, weights) {
  let riskMax = 0, oneMinusProd = 1, protMax = 0;
  for (let i = 0; i < DIM_NAMES.length; i++) {
    const s = Math.max(0, Math.min(1, scores[i] || 0));
    const w = Math.max(-1, Math.min(1, weights[i] || 0));
    if (w > 0) {
      const p = Math.min(1, w * s);
      if (p > riskMax) riskMax = p;
      oneMinusProd *= 1 - p;
    } else if (w < 0) {
      const pr = Math.min(1, -w * s);
      if (pr > protMax) protMax = pr;
    }
  }
  return Math.max(0, Math.min(1, (0.5 * riskMax + 0.5 * (1 - oneMinusProd)) * (1 - 0.55 * protMax)));
}

const el = (id) => document.getElementById(id);
let weights = [...POLICY_PRESETS.balanced.weights];
let lastScores = new Array(DIM_NAMES.length).fill(0);
let lastMs = null;
let lastTokens = null;

const worker = new Worker("./inference-worker.js", { type: "module" });
let reqSeq = 1;
const pending = new Map();

worker.addEventListener("message", (ev) => {
  const { id, type, payload, error } = ev.data;
  const p = pending.get(id);
  if (!p) return;
  pending.delete(id);
  if (error) p.reject(new Error(error));
  else p.resolve({ type, payload });
});

function callWorker(type, payload) {
  const id = reqSeq++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, type, payload });
  });
}

let modelReady = false;
async function ensureModel() {
  if (modelReady) return;
  el("engine-status").textContent = "正在加载 WASM 与模型...";
  const { payload } = await callWorker("init", {
    wasmUrl: "../dist/slop_filter_wasm.wasm",
    modelUrl: "../dist/model.sfm",
  });
  modelReady = true;
  el("engine-status").textContent = "就绪（纯本地 WASM SIMD128）";
  el("meta-strip").hidden = false;
  const modelSizeLabel = payload.modelBytes >= 1024 * 1024
    ? `${(payload.modelBytes / (1024 * 1024)).toFixed(1)} MB`
    : `${(payload.modelBytes / 1024).toFixed(0)} KB`;
  el("meta-size").textContent = `模型 ${modelSizeLabel} · WASM ${(payload.wasmBytes / 1024).toFixed(0)} KB`;
  el("meta-arch").textContent = `vocab ${payload.info.vocabSize} · L${payload.info.nLayers} D${payload.info.dModel} H${payload.info.nHeads}`;
  el("meta-load").textContent = `冷启动 ${payload.initMs.toFixed(1)} ms`;
}

function renderBars(containerId, indices, kind) {
  const box = el(containerId);
  box.innerHTML = "";
  for (const idx of indices) {
    const name = DIM_NAMES[idx];
    const p = Math.max(0, Math.min(1, lastScores[idx] || 0));
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <div class="bar-head">
        <span class="bar-name">${DIM_LABELS[name]}</span>
        <strong>${(p * 100).toFixed(1)}%</strong>
      </div>
      <div class="bar-track"><div class="bar-fill ${kind}" style="width:${(p * 100).toFixed(1)}%"></div></div>
    `;
    box.appendChild(row);
  }
}

function renderVerdict() {
  const threshold = Number(el("threshold-slider").value);
  const pol = computePolicyScore(lastScores, weights);
  el("metric-policy").textContent = pol.toFixed(3);
  el("metric-ms").textContent = lastMs === null ? "—" : `${lastMs.toFixed(2)} ms`;
  el("metric-tokens").textContent = lastTokens === null ? "—" : `${lastTokens} tokens`;

  const badge = el("verdict-badge");
  if (!el("input-text").value.trim()) {
    badge.textContent = "等待输入";
    badge.className = "verdict-badge neutral";
  } else if (pol >= threshold) {
    badge.textContent = "折叠 / 拦截";
    badge.className = "verdict-badge noise";
  } else {
    badge.textContent = "正常保留";
    badge.className = "verdict-badge normal";
  }

  const top = DIM_NAMES.map((name, i) => ({ name, p: lastScores[i] || 0 }))
    .sort((a, b) => b.p - a.p)
    .slice(0, 2);
  const tags = el("top-tags");
  tags.innerHTML = "";
  if (el("input-text").value.trim()) {
    for (const item of top) {
      const span = document.createElement("span");
      span.className = "tag-pill";
      span.textContent = `${DIM_LABELS[item.name]} ${(item.p * 100).toFixed(0)}%`;
      tags.appendChild(span);
    }
  }

  renderBars("bars-noise", [0, 1, 2, 3], "noise");
  renderBars("bars-normal", [4, 5, 6, 7], "normal");
}

async function scoreCurrent() {
  const text = el("input-text").value;
  if (!text.trim()) {
    lastScores = new Array(DIM_NAMES.length).fill(0);
    lastMs = null;
    lastTokens = null;
    renderVerdict();
    return;
  }
  try {
    await ensureModel();
    const { payload } = await callWorker("score", { text });
    lastScores = payload.scores;
    lastMs = payload.ms;
    lastTokens = payload.tokLen;
    renderVerdict();
  } catch (err) {
    el("engine-status").textContent = `未找到本地构建产物：${err.message}（先运行 train_student.py 与 build_wasm.sh）`;
  }
}

// Mount preset buttons
const presetGrid = el("preset-grid");
SAMPLE_PRESETS.forEach((p) => {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "chip";
  btn.textContent = p.label;
  btn.addEventListener("click", () => {
    el("input-text").value = p.text;
    scoreCurrent();
  });
  presetGrid.appendChild(btn);
});

const policyGrid = el("policy-presets");
const matrixBox = el("custom-matrix");
const selects = [];

DIM_NAMES.forEach((name, idx) => {
  const row = document.createElement("div");
  row.className = "matrix-row";
  const lbl = document.createElement("span");
  lbl.textContent = DIM_LABELS[name];
  const sel = document.createElement("select");
  sel.innerHTML = `
    <option value="1">屏蔽 (1.0)</option>
    <option value="0.6">轻度 (0.6)</option>
    <option value="0">忽略 (0.0)</option>
    <option value="-0.35">保护 (-0.35)</option>
    <option value="-0.6">强护 (-0.6)</option>
  `;
  const nearest = [1, 0.6, 0, -0.35, -0.6].reduce((a, b) => Math.abs(b - weights[idx]) < Math.abs(a - weights[idx]) ? b : a);
  sel.value = String(nearest);
  sel.addEventListener("change", () => { weights[idx] = Number(sel.value); renderVerdict(); });
  selects.push(sel);
  row.append(lbl, sel);
  matrixBox.appendChild(row);
});

Object.entries(POLICY_PRESETS).forEach(([key, p]) => {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = key === "balanced" ? "chip active" : "chip";
  btn.textContent = p.label;
  btn.addEventListener("click", () => {
    policyGrid.querySelectorAll(".chip").forEach((c) => c.classList.remove("active"));
    btn.classList.add("active");
    weights = [...p.weights];
    weights.forEach((w, idx) => {
      const nearest = [1, 0.6, 0, -0.35, -0.6].reduce((a, b) => Math.abs(b - w) < Math.abs(a - w) ? b : a);
      selects[idx].value = String(nearest);
    });
    renderVerdict();
  });
  policyGrid.appendChild(btn);
});

el("threshold-slider").addEventListener("input", () => {
  el("threshold-val").textContent = Number(el("threshold-slider").value).toFixed(2);
  renderVerdict();
});
el("btn-score").addEventListener("click", scoreCurrent);
el("btn-clear").addEventListener("click", () => { el("input-text").value = ""; scoreCurrent(); });
el("btn-bench").addEventListener("click", async () => {
  try {
    await ensureModel();
    const t0 = performance.now();
    for (let i = 0; i < 20; i++) {
      await callWorker("score", { text: SAMPLE_PRESETS[i % SAMPLE_PRESETS.length].text });
    }
    const elapsed = performance.now() - t0;
    const box = el("bench-box");
    box.hidden = false;
    box.textContent = `浏览器端连续推理 20 条样本耗时 ${elapsed.toFixed(1)} ms（均值 ${(elapsed / 20).toFixed(2)} ms/条）`;
  } catch (err) {
    el("engine-status").textContent = `压测失败：${err.message}`;
  }
});

renderVerdict();
