"use strict";

const $ = (id) => document.getElementById(id);
const els = {
  appName: $("app-name"), dropzone: $("dropzone"), fileInput: $("file-input"),
  uploadStatus: $("upload-status"), demoNote: $("demo-note"), docList: $("doc-list"),
  docEmpty: $("doc-empty"), messages: $("messages"), chatEmpty: $("chat-empty"),
  form: $("chat-form"), question: $("question"), send: $("send"),
};
let config = { demo_mode: false, max_file_mb: 10 };
let abortCtl = null;

/* ---------- helpers (all user/document text is rendered via textContent, never parsed as HTML) ---------- */
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

async function api(path, opts) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    const detail = Array.isArray(body.detail) ? "Invalid request." : body.detail;
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return res;
}

function setStatus(text, isError = false) {
  els.uploadStatus.textContent = text;
  els.uploadStatus.classList.toggle("error", isError);
}

/* ---------- documents ---------- */
async function loadDocs() {
  const docs = await (await api("/api/documents")).json();
  els.docList.replaceChildren(...docs.map(docItem));
  els.docEmpty.hidden = docs.length > 0;
}

function docItem(d) {
  const del = el("button", { className: "icon-btn", title: "Delete document", textContent: "×" });
  del.setAttribute("aria-label", `Delete ${d.filename}`);
  del.hidden = config.demo_mode;
  del.onclick = async () => {
    if (!confirm(`Delete "${d.filename}"?`)) return;
    try { await api(`/api/documents/${d.doc_id}`, { method: "DELETE" }); await loadDocs(); }
    catch (e) { setStatus(e.message, true); }
  };
  return el("li", {},
    el("span", { className: "name", title: d.filename, textContent: d.filename }),
    el("span", { className: "meta", textContent: `${d.pages}p · ${d.chunks} chunks` }),
    del);
}

async function uploadFiles(files) {
  for (const file of files) {
    if (!/\.pdf$/i.test(file.name) && file.type !== "application/pdf") {
      setStatus(`${file.name}: only PDF files are accepted.`, true); continue;
    }
    if (file.size > config.max_file_mb * 1024 * 1024) {
      setStatus(`${file.name}: larger than ${config.max_file_mb} MB.`, true); continue;
    }
    setStatus(`Indexing ${file.name}… (the first upload downloads the embedding model)`);
    const fd = new FormData();
    fd.append("file", file);
    try {
      await api("/api/documents", { method: "POST", body: fd });
      setStatus(`Indexed ${file.name}.`);
      await loadDocs();
    } catch (e) { setStatus(`${file.name}: ${e.message}`, true); }
  }
}

function setupDropzone() {
  const dz = els.dropzone;
  dz.onclick = () => els.fileInput.click();
  dz.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); els.fileInput.click(); } };
  els.fileInput.onchange = () => { uploadFiles([...els.fileInput.files]); els.fileInput.value = ""; };
  ["dragenter", "dragover"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.remove("over"); }));
  dz.addEventListener("drop", (e) => uploadFiles([...e.dataTransfer.files]));
}

/* ---------- chat ---------- */
function addMessage(role) {
  els.chatEmpty.hidden = true;
  const bubble = el("div", { className: "bubble" });
  const msg = el("div", { className: `msg ${role}` }, bubble);
  els.messages.append(msg);
  scrollDown();
  return { msg, bubble };
}

function scrollDown() { els.messages.scrollTop = els.messages.scrollHeight; }

/* Turn "[1]" markers in the answer into buttons that jump to the matching source card. */
function renderAnswer(bubble, text, msg) {
  const parts = text.split(/(\[\d+\])/g).map((p) => {
    const m = p.match(/^\[(\d+)\]$/);
    if (!m) return p;
    const btn = el("button", { className: "cite", type: "button", textContent: m[1], title: `Show source ${m[1]}` });
    btn.onclick = () => focusSource(msg, Number(m[1]));
    return btn;
  });
  bubble.replaceChildren(...parts);
}

function focusSource(msg, n) {
  const card = msg.querySelector(`.source[data-ns~="${n}"]`); // a merged card has several markers
  if (!card) return;
  card.open = true;
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  card.classList.add("flash");
  setTimeout(() => card.classList.remove("flash"), 1400);
}

function renderSources(msg, sources) {
  msg.querySelector(".sources")?.remove();
  if (!sources.length) return;
  const cards = sources.map((s) => {
    const card = el("details", { className: "source" },
      el("summary", {},
        el("span", { className: "n", textContent: s.ns.join(", ") }),
        el("span", { className: "where", textContent: s.filename }),
        el("span", { className: "page", textContent: `p. ${s.page}` })),
      el("blockquote", { textContent: s.snippet + (s.snippet.length >= 300 ? "…" : "") }));
    card.dataset.ns = s.ns.join(" ");
    return card;
  });
  msg.append(el("div", { className: "sources" }, el("div", { className: "sources-title", textContent: "Sources" }), ...cards));
}

function setBusy(busy) {
  els.send.textContent = busy ? "Stop" : "Send";
  els.send.classList.toggle("stop", busy);
  els.question.disabled = busy;
  if (!busy) els.question.focus();
}

async function* readSSE(res) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) !== -1) {
      const block = buf.slice(0, i); buf = buf.slice(i + 2);
      const ev = /^event: (.*)$/m.exec(block)?.[1];
      const data = /^data: (.*)$/m.exec(block)?.[1];
      if (ev && data !== undefined) yield [ev, JSON.parse(data)];
    }
  }
}

async function ask(question) {
  addMessage("user").bubble.textContent = question;
  const { msg, bubble } = addMessage("bot");
  bubble.classList.add("streaming");
  let text = "";
  abortCtl = new AbortController();
  setBusy(true);
  try {
    const res = await api("/api/chat", {
      method: "POST", signal: abortCtl.signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    for await (const [ev, data] of readSSE(res)) {
      if (ev === "sources") renderSources(msg, data);
      else if (ev === "token") { text += data; renderAnswer(bubble, text, msg); }
      else if (ev === "error") { bubble.classList.add("error"); bubble.textContent = data; }
      scrollDown();
    }
  } catch (e) {
    if (e.name === "AbortError") { if (!text) bubble.textContent = "Stopped."; }
    else { bubble.classList.add("error"); bubble.textContent = e.message; }
  } finally {
    bubble.classList.remove("streaming");
    abortCtl = null;
    setBusy(false);
  }
}

els.form.onsubmit = (e) => {
  e.preventDefault();
  if (abortCtl) { abortCtl.abort(); return; }
  const q = els.question.value.trim();
  if (!q) return;
  els.question.value = "";
  ask(q);
};

/* ---------- boot ---------- */
(async function init() {
  setupDropzone();
  try { config = await (await api("/api/config")).json(); } catch { /* keep defaults */ }
  els.appName.textContent = config.app_name || "Pagewise";
  document.title = config.app_name || "Pagewise";
  if (config.demo_mode) {
    els.dropzone.classList.add("disabled");
    els.demoNote.hidden = false;
  }
  try { await loadDocs(); } catch (e) { setStatus(e.message, true); }
  els.question.focus();
})();
