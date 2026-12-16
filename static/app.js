// Per-tab session id keeps each browser tab's documents isolated on the server.
const SID = (() => {
  try {
    let s = sessionStorage.getItem("rag-sid");
    if (!s) { s = crypto.randomUUID().replace(/-/g, ""); sessionStorage.setItem("rag-sid", s); }
    return s;
  } catch { return crypto.randomUUID().replace(/-/g, ""); }
})();

const $ = (id) => document.getElementById(id);
const store = {
  get: (k) => { try { return sessionStorage.getItem(k); } catch { return null; } },
  set: (k, v) => { try { sessionStorage.setItem(k, v); } catch {} },
};

// Adds the session id (and access code, if the deployment requires one). On 401, asks once and retries.
async function api(path, opts = {}, retried = false) {
  const headers = { "X-Session-Id": SID, ...(opts.headers || {}) };
  const code = store.get("rag-code");
  if (code) headers["X-Access-Code"] = code;
  const res = await fetch(path, { ...opts, headers });
  if (res.status === 401 && !retried) {
    const entered = prompt("This demo needs an access code:");
    if (entered) { store.set("rag-code", entered.trim()); return api(path, opts, true); }
  }
  return res;
}

async function errorText(res) {
  try {
    const body = await res.json();
    const d = body.detail;
    if (d && d.errors) return d.errors.map((e) => `${e.file}: ${e.error}`).join("\n");
    return typeof d === "string" ? d : JSON.stringify(d);
  } catch { return `HTTP ${res.status}`; }
}

// ---------- documents ----------
async function refreshDocs() {
  const res = await api("/api/documents");
  const { documents } = await res.json();
  const list = $("doc-list");
  list.replaceChildren();
  for (const d of documents) {
    const li = document.createElement("li");
    const info = document.createElement("div");
    info.className = "name";
    info.textContent = d.name;
    const meta = document.createElement("small");
    meta.textContent = `${d.chunks} chunk${d.chunks === 1 ? "" : "s"} · ${(d.chars / 1000).toFixed(1)}k chars`;
    info.append(meta);
    const del = document.createElement("button");
    del.textContent = "Remove";
    del.setAttribute("aria-label", `Remove ${d.name}`);
    del.onclick = async () => { await api(`/api/documents/${d.id}`, { method: "DELETE" }); refreshDocs(); };
    li.append(info, del);
    list.append(li);
  }
  $("ask-btn").disabled = documents.length === 0;
  $("question").placeholder = documents.length ? "e.g. What is the refund policy?" : "Upload a .txt file first";
}

async function upload(files) {
  const status = $("upload-status");
  if (!files.length) return;
  const form = new FormData();
  for (const f of files) form.append("files", f);
  status.textContent = `Uploading ${files.length} file${files.length > 1 ? "s" : ""}…`;
  const res = await api("/api/documents", { method: "POST", body: form });
  status.replaceChildren();
  if (!res.ok) {
    const s = document.createElement("span"); s.className = "err"; s.textContent = await errorText(res);
    status.append(s);
  } else {
    const { added, errors } = await res.json();
    status.append(`Added ${added.length} file${added.length === 1 ? "" : "s"}.`);
    for (const e of errors) {
      const s = document.createElement("span"); s.className = "err"; s.textContent = `${e.file}: ${e.error}`;
      status.append(s);
    }
  }
  refreshDocs();
}

$("sample-btn").onclick = async () => {
  const res = await api("/api/sample", { method: "POST" });
  $("upload-status").textContent = res.ok ? "Sample handbook loaded. Try: “How many leave days can I carry over?”" : await errorText(res);
  await refreshDocs();
  if (res.ok) { $("question").value = "How many leave days can I carry over?"; $("question").focus(); }
};

const drop = $("drop"), input = $("file-input");
input.onchange = () => { upload([...input.files]); input.value = ""; };
drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } };
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => upload([...e.dataTransfer.files]));

// ---------- Q&A ----------
function renderAnswer(el, text, sources) {
  // Turn [n] markers into clickable chips that reveal the cited source. Built with DOM nodes, never innerHTML.
  el.replaceChildren();
  const valid = new Set(sources.map((s) => s.n));
  let last = 0;
  for (const m of text.matchAll(/\[(\d+)\]/g)) {
    const n = Number(m[1]);
    if (!valid.has(n)) continue;
    el.append(text.slice(last, m.index));
    const chip = document.createElement("button");
    chip.className = "cite"; chip.textContent = n; chip.type = "button";
    chip.title = sources.find((s) => s.n === n).file;
    chip.onclick = () => {
      const art = el.closest(".qa"), det = art.querySelector("details");
      det.open = true;
      const li = det.querySelectorAll("li")[n - 1];
      li.scrollIntoView({ block: "nearest", behavior: "smooth" });
      li.classList.add("flash"); setTimeout(() => li.classList.remove("flash"), 1200);
    };
    el.append(chip);
    last = m.index + m[0].length;
  }
  el.append(text.slice(last));
}

$("ask-form").onsubmit = async (e) => {
  e.preventDefault();
  const q = $("question").value.trim();
  if (!q) return;
  const node = $("answer-tpl").content.firstElementChild.cloneNode(true);
  node.querySelector(".q").textContent = q;
  const a = node.querySelector(".a"), meta = node.querySelector(".meta"), det = node.querySelector("details");
  a.textContent = "Thinking…"; a.classList.add("pending"); det.hidden = true;
  $("thread").append(node);
  $("ask-btn").disabled = true;
  try {
    const res = await api("/api/ask", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: q }),
    });
    a.classList.remove("pending");
    if (!res.ok) { a.classList.add("error"); a.textContent = await errorText(res); return; }
    const data = await res.json();
    renderAnswer(a, data.answer, data.sources);
    meta.textContent = { llm: `Answered by ${data.model}`, extractive: "Extractive mode (no LLM)", no_match: "No relevant passages" }[data.mode] || "";
    if (data.sources.length) {
      det.hidden = false;
      const ol = det.querySelector("ol");
      for (const s of data.sources) {
        const li = document.createElement("li");
        const head = document.createElement("div"); head.className = "src-head";
        head.textContent = `${s.file} · chunk ${s.chunk + 1} · relevance ${s.score}`;
        const body = document.createElement("div"); body.className = "src-text"; body.textContent = s.text;
        li.append(head, body); ol.append(li);
      }
    }
    $("question").value = "";
  } catch (err) {
    a.classList.remove("pending"); a.classList.add("error"); a.textContent = `Request failed: ${err.message}`;
  } finally {
    $("ask-btn").disabled = $("doc-list").children.length === 0;
  }
};
$("question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("ask-form").requestSubmit(); }
});

refreshDocs();
