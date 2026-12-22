const $ = (id) => document.getElementById(id);
const chat = $("chat"), form = $("form"), q = $("q"), send = $("send"), drawer = $("drawer");
let graphData = null, graph3d = null, activeTab = null, errors = 0, gate = null;

function log(text, level = "") {
  const li = document.createElement("li");
  li.className = level;
  li.innerHTML = `<time>${new Date().toLocaleTimeString("en-GB")}</time><span></span>`;
  li.lastChild.textContent = text;
  $("log").appendChild(li);
  li.scrollIntoView({ block: "nearest" });
  if (level === "err") {
    $("badge-log").textContent = ++errors;
    $("badge-log").classList.add("err");
  }
}

$("clear-log").onclick = () => {
  $("log").innerHTML = "";
  errors = 0;
  $("badge-log").textContent = "";
};

fetch("/api/health").then(r => r.json()).then(h => {
  gate = h.gate_threshold;
  $("status").textContent = `${h.model} · graf ${h.graph_nodes} node · top-${h.top_k} · gate ${h.gate_threshold}`;
  $("status").classList.add("ok");
  log(`Terhubung ke server · model ${h.model} · graf ${h.graph_nodes} node · top-${h.top_k} · gate ${h.gate_threshold}`, "ok");
}).catch(err => {
  $("status").textContent = "server tidak terhubung";
  $("status").classList.add("err");
  log("Server tidak terhubung: " + err.message, "err");
});

document.querySelectorAll(".chips button").forEach(b =>
  b.onclick = () => { q.value = b.textContent; form.requestSubmit(); });

document.querySelectorAll("#tabs button").forEach(b =>
  b.onclick = () => openTab(activeTab === b.dataset.tab ? null : b.dataset.tab));

document.querySelectorAll(".close").forEach(b => b.onclick = () => openTab(null));

function openTab(name) {
  activeTab = name;
  drawer.classList.toggle("open", !!name);
  document.querySelectorAll("#tabs button").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".pane").forEach(p => p.classList.toggle("active", p.dataset.pane === name));
  if (name === "graph") setTimeout(renderGraph, 320);
  else if (graph3d) { graph3d._destructor(); graph3d = null; }
}

function esc(s) {
  return String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

function renderAnswer(text, invalid = []) {
  return esc(text).replace(/\[(\d+|G)\]/g, (_, n) => invalid.includes(n)
    ? `<span class="cite bad" title="Nomor ini tidak ada di daftar sumber">[${n}]</span>`
    : `<span class="cite${n === "G" ? " g" : ""}" data-n="${n}">[${n}]</span>`);
}

chat.onclick = (e) => {
  const n = e.target.dataset?.n;
  if (!n) return;
  if (n === "G") return openTab("graph");
  openTab("sources");
  const card = $("src-" + n);
  if (!card) return;
  setTimeout(() => card.scrollIntoView({ behavior: "smooth", block: "center" }), 320);
  card.classList.remove("flash");
  void card.offsetWidth;
  card.classList.add("flash");
  setTimeout(() => card.classList.remove("flash"), 1800);
};

function addMsg(cls, html) {
  const div = document.createElement("div");
  div.className = "msg " + cls;
  div.innerHTML = html;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}

function showSources(data) {
  const box = $("sources");
  const reason = data.blocked ? "Diblokir: pertanyaan meminta instruksi internal."
                              : "Ditolak gate: skor relevansi sumber terlalu rendah.";
  box.innerHTML = data.gated ? `<p class="muted">${reason}</p>` : "";
  for (const s of data.sources) {
    const width = Math.max(0, Math.min(1, s.score)) * 100;
    const link = /^https?:\/\//.test(s.url || "") ? `<a href="${esc(s.url)}" target="_blank">${esc(s.url)}</a>` : "";
    box.innerHTML += `<div class="src" id="src-${s.n}">
      <div class="head"><span class="n">[${s.n}]</span><span class="label">${esc(s.label)}</span><span class="score">${s.score}</span></div>
      <div class="bar"><i style="width:${width}%"></i></div>
      ${link}<p>${esc(s.preview)}…</p></div>`;
  }
  $("badge-sources").textContent = data.sources.length || "";
  if (data.blocked) log("Pemeriksaan pertanyaan: meminta instruksi internal, diblokir · retrieval dan LLM tidak dipanggil", "warn");
  else logRetrieval(data);
  $("graph-text").textContent = data.graph || "(tidak ada entitas graf yang cocok)";
  graphData = toGraph(data.graph, data.entities || []);
  $("badge-graph").textContent = graphData ? graphData.nodes.length : "";
  if (activeTab === "graph") renderGraph();
}

function logRetrieval(data) {
  const top = data.sources[0]?.score ?? 0;
  log("Pemeriksaan pertanyaan: aman", "ok");
  log(`Retrieval selesai: ${data.sources.length} chunk, skor reranker teratas ${top.toFixed(3)}`, "ok");
  log(data.entities?.length ? `Graf: entitas ${data.entities.join(", ")} · ${(data.graph.match(/\n- /g) || []).length} fakta [G]` : "Graf: tidak ada entitas yang cocok");
  log(data.gated ? `Gate menolak: skor ${top.toFixed(3)} < ${gate ?? "ambang"} dan graf tidak menjawab · LLM tidak dipanggil`
                 : "Gate lolos → prompt bersitasi dikirim ke LLM", data.gated ? "warn" : "ok");
}

function toGraph(block, entities) {
  const links = [];
  for (const line of (block || "").split("\n")) {
    const m = line.match(/^- ([^:]+?) dari ([^:]+?): (.+?)( \(paling relevan dengan pertanyaan\))?$/);
    if (m) links.push({ source: m[2], target: m[3], rel: m[1], hit: !!m[4] });
  }
  if (!links.length) return null;
  const centers = entities.length ? entities : [links[0].source];
  const names = new Set(links.flatMap(l => [l.source, l.target]));
  return { nodes: [...names].map(id => ({ id, center: centers.includes(id) })), links };
}

function renderGraph() {
  const box = $("graph");
  if (graph3d) { graph3d._destructor(); graph3d = null; }
  box.innerHTML = "";
  if (!graphData) {
    box.innerHTML = '<p class="empty">Tidak ada entitas graf yang cocok</p>';
    return;
  }
  const labels = document.createElement("div");
  labels.className = "labels";
  const data = structuredClone(graphData);
  graph3d = ForceGraph3D()(box)
    .width(box.clientWidth).height(box.clientHeight)
    .backgroundColor("#161b24")
    .showNavInfo(false)
    .cooldownTicks(80)
    .graphData(data)
    .nodeLabel("id")
    .nodeVal(n => (n.center ? 10 : 2))
    .nodeColor(n => (n.center ? "#e07b2e" : "#d9c49a"))
    .nodeOpacity(0.95)
    .linkLabel(l => `${l.source.id} → ${l.rel} → ${l.target.id}`)
    .linkColor(l => (l.hit ? "#e07b2e" : "#6b7385"))
    .linkWidth(l => (l.hit ? 1.6 : 0.4))
    .linkDirectionalParticles(l => (l.hit ? 4 : 1))
    .linkDirectionalParticleWidth(l => (l.hit ? 2 : 0.8))
    .onNodeClick(focusNode)
    .onEngineStop(() => graph3d?.zoomToFit(800, 30));
  graph3d.d3Force("link").distance(l => (l.hit ? 50 : 70));
  box.appendChild(labels);
  for (const n of data.nodes) {
    n.label = document.createElement("span");
    n.label.textContent = n.id;
    if (n.center) n.label.className = "center";
    labels.appendChild(n.label);
  }
  const tick = () => {
    if (!graph3d) return;
    for (const n of data.nodes) {
      const { x, y } = graph3d.graph2ScreenCoords(n.x, n.y, n.z);
      n.label.style.transform = `translate(${x + 8}px, ${y - 8}px)`;
    }
    requestAnimationFrame(tick);
  };
  tick();
}

function focusNode(n) {
  const ratio = 1 + 80 / Math.hypot(n.x, n.y, n.z || 1);
  graph3d.cameraPosition({ x: n.x * ratio, y: n.y * ratio, z: n.z * ratio }, n, 1200);
}

function showTiming(data) {
  const fmt = (t) => (t == null ? "–" : t.toFixed(1) + " dtk");
  const values = [data.t_retrieval, data.ttft, data.t_total];
  $("timing").querySelectorAll("b").forEach((b, i) => b.textContent = fmt(values[i]));
  $("timing").lastElementChild.querySelector("span").textContent = data.truncated ? "total (dipotong)" : "total";
  $("badge-timing").textContent = Math.round(data.t_total) + "s";
  log(`Selesai · retrieval ${fmt(data.t_retrieval)} · token pertama ${fmt(data.ttft)} · total ${fmt(data.t_total)}`, "ok");
  if (data.truncated) log("Jawaban dipotong karena melewati batas waktu 45 dtk", "warn");
}

form.onsubmit = async (e) => {
  e.preventDefault();
  const question = q.value.trim();
  if (!question) return;
  q.value = ""; send.disabled = true;
  addMsg("user", esc(question));
  const bot = addMsg("bot typing", "<span class='muted'>mencari di sumber…</span>");
  let answer = "", finished = false, gated = false;
  log("Pertanyaan: " + question, "q");
  log("Mengirim ke /api/chat · hybrid retrieval + graf …");
  try {
    const resp = await fetch("/api/chat", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status} ${resp.statusText}`);
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const events = buf.split("\n\n"); buf = events.pop();
      for (const ev of events) {
        if (!ev.startsWith("data: ")) continue;
        const { type, data } = JSON.parse(ev.slice(6));
        if (type === "sources") { gated = data.gated; showSources(data); bot.innerHTML = "<span class='muted'>menyusun jawaban…</span>"; }
        if (type === "token") {
          if (!answer && !gated) log("Token pertama diterima, jawaban sedang di-stream");
          answer += data; bot.innerHTML = renderAnswer(answer); chat.scrollTop = chat.scrollHeight;
        }
        if (type === "done") {
          finished = true;
          if (data.gated) bot.classList.add("refused");
          bot.innerHTML = renderAnswer(data.answer, data.invalid_citations);
          if (data.leaked) log("Pemeriksaan jawaban: LLM mulai menyebut aturan internal, bagian itu dibuang", "warn");
          if (data.invalid_citations.length) {
            log(`Sitasi tidak valid: ${data.invalid_citations.map(n => `[${n}]`).join(" ")} tidak ada di daftar sumber`, "warn");
          }
          showTiming(data);
        }
        if (type === "error") {
          finished = true;
          log("Error di server: " + data, "err");
          bot.innerHTML = renderAnswer(answer) + "<br><span class='muted'>Terjadi kesalahan, lihat tab Log.</span>";
        }
      }
    }
    if (!finished) log("Stream terputus sebelum jawaban selesai", "warn");
  } catch (err) {
    bot.textContent = "Terjadi kesalahan: " + err.message;
    log("Gagal: " + err.message, "err");
  }
  bot.classList.remove("typing");
  send.disabled = false; q.focus();
};
