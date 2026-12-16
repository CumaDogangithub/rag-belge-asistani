"use strict";

const $ = (id) => document.getElementById(id);

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (response.status === 204) return null;
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(body.detail) ? body.detail.map((d) => d.msg).join(", ") : body.detail;
    throw new Error(detail || `HTTP ${response.status}`);
  }
  return body;
}

async function loadStatus() {
  try {
    const health = await api("/health");
    $("status").textContent = `Depo: ${health.store} · Gömme: ${health.embedder} · Model: ${health.llm} · ${health.documents} belge`;
  } catch (err) {
    $("status").textContent = `Sunucuya ulaşılamadı: ${err.message}`;
  }
}

async function loadDocuments() {
  const list = $("documents");
  list.replaceChildren();
  const documents = await api("/documents");
  for (const doc of documents) {
    const item = document.createElement("li");
    const label = document.createElement("span");
    label.textContent = `${doc.title || doc.filename} (${doc.page_count} sayfa, ${doc.chunk_count} parça)`;
    const remove = document.createElement("button");
    remove.className = "link";
    remove.textContent = "Sil";
    remove.addEventListener("click", async () => {
      if (!confirm(`${doc.filename} silinsin mi?`)) return;
      await api(`/documents/${doc.id}`, { method: "DELETE" });
      await refresh();
    });
    item.append(label, remove);
    list.append(item);
  }
}

async function refresh() {
  await Promise.all([loadStatus(), loadDocuments()]);
}

$("upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = $("file").files[0];
  if (!file) return;
  const button = event.submitter;
  button.disabled = true;
  $("upload-msg").textContent = "Yükleniyor ve işleniyor…";
  try {
    const form = new FormData();
    form.append("file", file);
    const result = await api("/documents", { method: "POST", body: form });
    $("upload-msg").textContent = result.created
      ? `${result.document.filename} eklendi (${result.document.chunk_count} parça).`
      : `${result.document.filename} zaten yüklüydü.`;
    $("upload-form").reset();
    await refresh();
  } catch (err) {
    $("upload-msg").textContent = `Hata: ${err.message}`;
  } finally {
    button.disabled = false;
  }
});

$("ask-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question) return;
  const button = event.submitter;
  button.disabled = true;
  $("answer").hidden = false;
  $("answer-text").textContent = "Düşünüyor…";
  $("answer-meta").textContent = "";
  $("sources").replaceChildren();
  try {
    const result = await api("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    $("answer-text").textContent = result.answer;
    $("answer-meta").textContent = result.model ? `${result.model} · ${result.elapsed_ms} ms` : "";
    for (const source of result.sources) {
      const item = document.createElement("li");
      if (result.cited.includes(source.number)) item.className = "cited";
      item.textContent = `${source.filename}, sayfa ${source.page} (benzerlik ${source.score.toFixed(2)})`;
      const quote = document.createElement("blockquote");
      quote.textContent = source.text.length > 300 ? `${source.text.slice(0, 300)}…` : source.text;
      item.append(quote);
      $("sources").append(item);
    }
  } catch (err) {
    $("answer-text").textContent = `Hata: ${err.message}`;
  } finally {
    button.disabled = false;
  }
});

refresh();
