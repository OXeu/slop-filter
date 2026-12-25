const PRESETS = [
  {
    label: "图1风格 · 引战传闻",
    text: "不是，怎么都在传新一代大模型今晚要空降？！\n\n还以为年底就拿个小版本糊弄我们\n\n结果后台配额里连新标识都被翻出来了？？？\n\n@grok 赶紧核实一下，是真的吗？",
  },
  {
    label: "图2风格 · 营销壳子整活",
    text: "🚨 四步解决模型降智问题 ‼️ ‼️ ‼️\n\n0. 下载客户端\n1. 切换到最高版本\n2. 推理等级拉到最大\n3. （必做）点击桌面小猫向隔壁模型借取智力！\n\n直接超越所有竞品！",
  },
  {
    label: "图3风格 · 重度AI评论体",
    text: "10 天前宣称「彻底解决控制难题」的团队，今晚终于交出第一份真机答卷了：18M 参数、纯仿真轨迹、5ms 推理。\n\n先看这次真正硬的部分：\n他没有只剪十几秒高光，而是把 1 倍原速的无剪辑长录像全挂出来了。更值得细看的是多任务抗干扰测试。\n\n但评论区的追问也很现实，两件事依然得分开看：\n第一，目前只有演示视频，论文和代码库都还没放出来，外界没法复现，也看不到失败边界。\n第二，本质上这依然是高频运动小脑，离「彻底改写多模态新时代」的宏大叙事，中间依然隔着长程规划和跨模态泛化这几道墙。\n\n接下来真正定调的，还是论文、开源代码，以及放进标准评测里能跑出什么数。",
  },
  {
    label: "图4风格 · 一行一段边界帖",
    text: "官方的圣诞彩蛋，被我提前拆了。\n\n扒了一下最新安装包，12 月 25 号重置额度，文案都写好了。\n\n连动画都做完了，输入框上扣了顶帽子。\n\n所以这两天别省着用了，抓紧测。\n\n平时防我跟防贼一样，过节了知道给我戴帽子了。",
  },
  {
    label: "EN · AI Slop Essay",
    text: "Everyone is debating the latest browser engine update on the surface, but the real story isn't raw benchmark speed — it's the quiet architecture of local-first computing.\n\nLet's unpack why this actually matters. It doesn't merely optimize legacy pipelines; rather, it redefines what feels possible on consumer hardware. On one hand, memory savings are compelling. On the other hand, ecosystem compatibility remains a sobering hurdle. Ultimately, in an era defined by rapid shifts, durability belongs to those who grasp the deeper paradigm.",
  },
  {
    label: "EN · X Thread Clickbait",
    text: "STOP EVERYTHING. 🚨\n\n99% of developers are profiling CPU bottlenecks completely WRONG.\n\nHere's the exact 3-step playbook (bookmark this before it gets buried!) 🧵👇\n\n1. Delete your old tooling immediately\n2. Turn on the hidden profiler flag\n3. Watch your latency drop 10x overnight!!\n\nLike & RT so your team doesn't miss this!! 🔥",
  },
  {
    label: "防误杀 · 正常「不是…而是…」",
    text: "查了一小时日志，线上 502 不是数据库连接打满了，而是 Nginx 反代超时默认设成了 30 秒，改成 90 秒重启就恢复正常了。",
  },
  {
    label: "防误杀 · 正常编号复现步骤",
    text: "本地编译报错复现步骤：\n1. 拉取最新主分支代码\n2. 执行 cargo build --target wasm32-unknown-unknown\n3. 观察链接阶段提示缺少标准库目标\n用 rustup target add 补齐即可解决。",
  },
  {
    label: "防误杀 · EN Clean Note",
    text: "Turns out the build error wasn't a missing Rust crate, it was just an outdated path variable in my Windows shell profile.",
  },
  {
    label: "防误杀 · 真实 GitHub Issue",
    text: "设置中已经选中在前台显示了。前台不显示，我想知道这个页面怎么在rin后台创建，因为一般关于页都是页面，不放转载声明，但是我没发现后台有管理和创建页面的选项？页面自定义的链接中也不显示时间，我想不通过导入的方式，直接在文章中怎么创建？您能明白我的意思吗？\n就是进入后页面的链接直接是 https://347777.xyz/wordpress-js-zhuanyi 这样的而不是 https://347777.xyz/2026/06/about 的，我不知道怎么表述就是不带这个 2026/06/ 的页面，在rin的后台如何创建？\nExpected vs Actual Behavior / 预期行为与实际结果\n页面在文章中不显示是逻辑是对的，但是后台怎么创建页面？我刚开始以为rin不支持页面，后来导入了wordpress后发现是支持的。在文章编辑页看了也没有什么特殊选项啊。",
  },
];

const statusEl = document.getElementById("engine-status");
const metaStrip = document.getElementById("meta-strip");
const metaSize = document.getElementById("meta-size");
const metaArch = document.getElementById("meta-arch");
const metaLoad = document.getElementById("meta-load");
const presetGrid = document.getElementById("preset-grid");
const inputEl = document.getElementById("input-text");
const sliderEl = document.getElementById("threshold-slider");
const thresholdValEl = document.getElementById("threshold-val");
const verdictEl = document.getElementById("verdict-badge");
const metricMs = document.getElementById("metric-ms");
const metricTokens = document.getElementById("metric-tokens");
const valA = document.getElementById("val-a");
const valB = document.getElementById("val-b");
const valC = document.getElementById("val-c");
const barA = document.getElementById("bar-a");
const barB = document.getElementById("bar-b");
const barC = document.getElementById("bar-c");
const benchBox = document.getElementById("bench-box");

const worker = new Worker(new URL("./inference-worker.js", import.meta.url), { type: "module" });
let reqId = 0;
let lastResult = null;
let debounceTimer = null;

function renderMeta(meta) {
  if (!meta) return;
  const totalKb = (meta.wasmBytes + meta.sfmBytes) / 1024;
  metaSize.textContent = `总包体积: ${totalKb.toFixed(1)} KB (SFM ${(meta.sfmBytes / 1024).toFixed(1)} KB + WASM ${(meta.wasmBytes / 1024).toFixed(1)} KB)`;
  metaArch.textContent = `架构: DualHash B=${meta.hashBuckets} E=${meta.embedDim} → D=${meta.dModel} L=${meta.nLayers} H=${meta.nHeads}`;
  metaLoad.textContent = `加载耗时: ${meta.loadMs.toFixed(1)} ms${meta.fromCache ? " (Cache API)" : ""}`;
  metaStrip.hidden = false;
  statusEl.textContent = "WASM 推理核就绪（离主线程运行）";
}

function renderVerdict(result) {
  lastResult = result;
  const thr = parseFloat(sliderEl.value);
  const warnThr = Math.max(0.35, thr - 0.25);

  valA.textContent = result.dimA.toFixed(3);
  valB.textContent = result.dimB.toFixed(3);
  valC.textContent = result.combined.toFixed(3);
  barA.style.width = `${(result.dimA * 100).toFixed(1)}%`;
  barB.style.width = `${(result.dimB * 100).toFixed(1)}%`;
  barC.style.width = `${(result.combined * 100).toFixed(1)}%`;
  metricMs.textContent = `${result.inferMs.toFixed(2)} ms`;
  metricTokens.textContent = `${result.tokens} tokens`;

  verdictEl.className = "verdict-badge";
  if (result.combined >= thr) {
    verdictEl.classList.add("block");
    verdictEl.textContent = `建议折叠 / 过滤（≥ ${thr.toFixed(2)}）`;
  } else if (result.combined >= warnThr) {
    verdictEl.classList.add("warn");
    verdictEl.textContent = `轻度灰显 / 警戒（${warnThr.toFixed(2)} ~ ${thr.toFixed(2)}）`;
  } else {
    verdictEl.classList.add("pass");
    verdictEl.textContent = `正常放行（< ${warnThr.toFixed(2)}）`;
  }
}

worker.addEventListener("message", ({ data }) => {
  if (data.type === "ready") {
    renderMeta(data.meta);
  } else if (data.type === "result") {
    renderMeta(data.meta);
    if (data.id === reqId) {
      renderVerdict(data.result);
    }
  } else if (data.type === "benchmark_result") {
    const s = data.stats;
    benchBox.hidden = false;
    benchBox.textContent =
      `Browser WASM Benchmark (${s.runs} runs): ` +
      `mean=${s.meanMs.toFixed(3)} ms | p50=${s.p50Ms.toFixed(3)} ms | ` +
      `p95=${s.p95Ms.toFixed(3)} ms | p99=${s.p99Ms.toFixed(3)} ms`;
  } else if (data.type === "error") {
    statusEl.textContent = `加载失败: ${data.message}（请通过 scripts/serve_demo.py 启动本地 HTTP 服务）`;
  }
});

function triggerScore() {
  const text = inputEl.value;
  if (!text.trim()) {
    verdictEl.className = "verdict-badge neutral";
    verdictEl.textContent = "等待输入";
    return;
  }
  statusEl.textContent = "推理中…";
  reqId += 1;
  worker.postMessage({ type: "infer", id: reqId, text });
}

for (const preset of PRESETS) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "preset-btn";
  btn.textContent = preset.label;
  btn.addEventListener("click", () => {
    inputEl.value = preset.text;
    triggerScore();
  });
  presetGrid.appendChild(btn);
}

inputEl.addEventListener("input", () => {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(triggerScore, 80);
});

sliderEl.addEventListener("input", () => {
  thresholdValEl.textContent = parseFloat(sliderEl.value).toFixed(2);
  if (lastResult) renderVerdict(lastResult);
});

document.getElementById("btn-score").addEventListener("click", triggerScore);
document.getElementById("btn-clear").addEventListener("click", () => {
  inputEl.value = "";
  lastResult = null;
  valA.textContent = "0.000";
  valB.textContent = "0.000";
  valC.textContent = "0.000";
  barA.style.width = "0%";
  barB.style.width = "0%";
  barC.style.width = "0%";
  metricMs.textContent = "—";
  metricTokens.textContent = "—";
  verdictEl.className = "verdict-badge neutral";
  verdictEl.textContent = "等待输入";
});

document.getElementById("btn-bench").addEventListener("click", () => {
  benchBox.hidden = false;
  benchBox.textContent = "正在浏览器 Web Worker 中运行 600+ 次 WASM 推理压测…";
  worker.postMessage({
    type: "benchmark",
    texts: PRESETS.map((p) => p.text),
    iters: 70,
  });
});
