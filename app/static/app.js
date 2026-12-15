// Minimal vanilla-JS client for the Vault API. The token lives in sessionStorage
// (cleared when the tab closes) and every request sends it as a Bearer token.
const $ = (sel) => document.querySelector(sel);
const state = { token: sessionStorage.getItem("vault_token"), mode: "login", conversationId: null };

async function api(path, { method = "GET", body, form, raw } = {}) {
  const headers = {};
  if (state.token) headers.Authorization = `Bearer ${state.token}`;
  let payload;
  if (form) payload = form;
  else if (raw) { payload = raw; headers["Content-Type"] = "application/x-www-form-urlencoded"; }
  else if (body !== undefined) { payload = JSON.stringify(body); headers["Content-Type"] = "application/json"; }
  const res = await fetch(path, { method, headers, body: payload });
  if (res.status === 401 && state.token) { logout(); throw new Error("Session expired, please sign in again."); }
  if (res.status === 204) return null;
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = data.detail;
    throw new Error(Array.isArray(d) ? d.map((e) => e.msg).join("; ") : d || `Request failed (${res.status})`);
  }
  return data;
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v; else if (k.startsWith("on")) node.addEventListener(k.slice(2), v); else node.setAttribute(k, v);
  }
  for (const c of children) if (c !== null && c !== undefined) node.append(c.nodeType ? c : document.createTextNode(String(c)));
  return node;
}
const fmtSize = (b) => (b < 1024 ? `${b} B` : b < 1048576 ? `${(b / 1024).toFixed(1)} KB` : `${(b / 1048576).toFixed(1)} MB`);

// ---------------------------------------------------------------- auth
document.querySelectorAll(".auth-card .tab").forEach((t) =>
  t.addEventListener("click", () => {
    document.querySelectorAll(".auth-card .tab").forEach((x) => x.classList.remove("active"));
    t.classList.add("active");
    state.mode = t.dataset.mode;
    $("#auth-submit").textContent = state.mode === "login" ? "Sign in" : "Create account";
    $("#password").autocomplete = state.mode === "login" ? "current-password" : "new-password";
    $("#auth-error").textContent = "";
  })
);

$("#auth-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("#auth-error").textContent = "";
  const email = $("#email").value.trim(), password = $("#password").value;
  try {
    if (state.mode === "register") await api("/api/auth/register", { method: "POST", body: { email, password } });
    const tok = await api("/api/auth/login", { method: "POST", raw: new URLSearchParams({ username: email, password }) });
    state.token = tok.access_token;
    sessionStorage.setItem("vault_token", state.token);
    await enterApp();
  } catch (err) { $("#auth-error").textContent = err.message; }
});

function logout() {
  state.token = null; state.conversationId = null;
  sessionStorage.removeItem("vault_token");
  $("#app-view").classList.add("hidden");
  $("#auth-view").classList.remove("hidden");
}
$("#logout").addEventListener("click", logout);

async function enterApp() {
  const me = await api("/api/auth/me");
  $("#whoami").textContent = me.email;
  $("#auth-view").classList.add("hidden");
  $("#app-view").classList.remove("hidden");
  api("/api/health").then((h) => ($("#provider").textContent = `${h.llm_provider} · ${h.embedding_provider}`)).catch(() => {});
  await loadDocuments();
}

// ---------------------------------------------------------------- documents
async function loadDocuments() {
  const docs = await api("/api/documents");
  $("#doc-count").textContent = docs.length;
  const list = $("#doc-list");
  list.replaceChildren();
  if (!docs.length) list.append(el("li", { class: "muted" }, "No documents yet."));
  for (const d of docs) {
    list.append(
      el("li", {},
        el("div", {}, el("div", { class: "name" }, d.filename),
          el("div", { class: "meta" }, `${fmtSize(d.size_bytes)} · ${d.num_pages} page(s) · ${d.num_chunks} chunks`)),
        el("button", { title: "Delete", onclick: async () => {
          if (!confirm(`Delete ${d.filename}? Its text and embeddings will be removed.`)) return;
          await api(`/api/documents/${d.id}`, { method: "DELETE" });
          loadDocuments();
        } }, "✕"))
    );
  }
}

async function uploadFiles(files) {
  for (const f of files) {
    $("#upload-status").textContent = `Indexing ${f.name}...`;
    const form = new FormData();
    form.append("file", f);
    try { const d = await api("/api/documents", { method: "POST", form }); $("#upload-status").textContent = `Indexed ${d.filename} (${d.num_chunks} chunks).`; }
    catch (err) { $("#upload-status").textContent = `${f.name}: ${err.message}`; }
  }
  loadDocuments();
}
const dz = $("#dropzone");
dz.addEventListener("click", () => $("#file-input").click());
dz.addEventListener("keydown", (e) => { if (e.key === "Enter") $("#file-input").click(); });
$("#file-input").addEventListener("change", (e) => { uploadFiles([...e.target.files]); e.target.value = ""; });
["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
dz.addEventListener("drop", (e) => uploadFiles([...e.dataTransfer.files]));

// ---------------------------------------------------------------- views
document.querySelectorAll(".topbar .tab").forEach((t) =>
  t.addEventListener("click", () => {
    document.querySelectorAll(".topbar .tab").forEach((x) => x.classList.remove("active"));
    t.classList.add("active");
    $("#chat-view").classList.toggle("hidden", t.dataset.view !== "chat");
    $("#search-view").classList.toggle("hidden", t.dataset.view !== "search");
  })
);

// ---------------------------------------------------------------- chat
function citationList(cites) {
  if (!cites || !cites.length) return null;
  return el("div", { class: "cites" }, ...cites.map((c) =>
    el("details", { class: "cite" },
      el("summary", {}, el("b", {}, `[${c.number}] ${c.filename}`), ` · page ${c.page} · score ${c.score.toFixed(3)}`),
      c.snippet ? el("p", {}, c.snippet + (c.snippet.length >= 400 ? "…" : "")) : null)));
}
function addMessage(role, text, extra) {
  const box = $("#messages");
  box.querySelector(".empty")?.remove();
  const node = el("div", { class: `msg ${role}` }, text);
  if (extra) node.append(extra);
  box.append(node);
  box.scrollTop = box.scrollHeight;
  return node;
}
$("#new-chat").addEventListener("click", () => {
  state.conversationId = null;
  $("#messages").replaceChildren(el("div", { class: "empty" }, el("h2", {}, "New conversation"), el("p", { class: "muted" }, "Ask a question about your documents.")));
});
$("#question").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#chat-form").requestSubmit(); } });
$("#chat-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("#question").value.trim();
  if (!q) return;
  $("#question").value = "";
  addMessage("user", q);
  const pending = addMessage("assistant", "Searching your documents...");
  pending.classList.add("typing");
  try {
    const r = await api("/api/chat", { method: "POST", body: { question: q, conversation_id: state.conversationId } });
    state.conversationId = r.conversation_id;
    pending.remove();
    const extra = el("div", {});
    if (r.warnings?.length) extra.append(el("div", { class: "warn" }, r.warnings.join(" ")));
    const cl = citationList(r.citations); if (cl) extra.append(cl);
    addMessage("assistant", r.answer, extra);
  } catch (err) { pending.textContent = err.message; pending.classList.remove("typing"); }
});

// ---------------------------------------------------------------- search
$("#search-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const out = $("#search-results");
  out.replaceChildren(el("p", { class: "muted" }, "Searching..."));
  try {
    const hits = await api("/api/search", { method: "POST", body: { query: $("#search-query").value, top_k: 8 } });
    out.replaceChildren();
    if (!hits.length) out.append(el("p", { class: "muted" }, "No matches in your documents."));
    for (const h of hits) out.append(el("div", { class: "result" },
      el("div", { class: "head" }, el("span", {}, `${h.filename} · page ${h.page} · chunk ${h.chunk_index}`), el("span", {}, `score ${h.score.toFixed(3)}`)),
      el("div", {}, h.text)));
  } catch (err) { out.replaceChildren(el("p", { class: "error" }, err.message)); }
});

if (state.token) enterApp().catch(logout);
