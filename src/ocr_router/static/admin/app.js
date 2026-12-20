"use strict";

const $ = (id) => document.getElementById(id);
const TABS = ["overview", "routing", "keys", "usage"];
const TAB_TITLES = {
  overview: "Overview",
  routing: "Routing & Models",
  keys: "API Keys",
  usage: "Usage & Latency"
};
const MODEL_ID_PATTERN = /^(?!.*\.\.)~?[A-Za-z0-9][A-Za-z0-9._:-]{0,99}(?:\/[A-Za-z0-9][A-Za-z0-9._:-]{0,99})?$/;
const MODEL_PICKERS = [
  { select: "primary-model", search: "primary-model-search", custom: "primary-model-custom", apply: "primary-model-custom-btn" },
  { select: "light-model", search: "light-model-search", custom: "light-model-custom", apply: "light-model-custom-btn" },
  { select: "secondary-model", search: "secondary-model-search", custom: "secondary-model-custom", apply: "secondary-model-custom-btn" },
  { select: "add-fallback-select", search: "fallback-search", custom: null, apply: null }
];

const state = {
  tab: "overview",
  overview: null,
  models: null,
  providers: [],
  providerPresets: {},
  providerKeys: [],
  userKeys: [],
  fallbacks: [],
  smartRouting: false,
  dirtyRouting: false,
  cmdList: [],
  cmdIndex: 0,
  lastOverlayTrigger: null
};

/* ---------- theme ---------- */

function initTheme() {
  try {
    const saved = localStorage.getItem("ocr_admin_theme");
    if (saved === "dark" || saved === "light") {
      document.documentElement.dataset.theme = saved;
    } else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
      document.documentElement.dataset.theme = "dark";
    }
  } catch (_) { /* ignore storage restrictions */ }
}

initTheme();

function toggleTheme() {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("ocr_admin_theme", next); } catch (_) {}
}

/* ---------- toast ---------- */

function clearMessage() {
  const el = $("message");
  el.classList.remove("show", "err", "warn");
}

function showMessage(text, kind = "ok") {
  const el = $("message");
  el.textContent = text;
  el.className = "toast show" + (kind === "err" ? " err" : (kind === "warn" ? " warn" : ""));
  clearTimeout(showMessage._t);
  showMessage._t = setTimeout(clearMessage, kind === "err" ? 6000 : 4200);
}

/* ---------- api ---------- */

async function api(method, path, body) {
  const headers = { "X-Requested-With": "ocr-admin" };
  const opts = { method, headers, credentials: "same-origin" };
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  let resp;
  try {
    resp = await fetch(path, opts);
  } catch (err) {
    throw new Error("Network error: " + err.message);
  }
  let data = null;
  try { data = await resp.json(); } catch (_) { data = null; }
  if (!resp.ok) {
    if (resp.status === 401 && !path.endsWith("/login")) {
      setVisible(false);
      const e = new Error("Session expired. Sign in again.");
      e.status = 401;
      throw e;
    }
    const detail = data && (data.detail || data.message)
      ? (data.detail || data.message)
      : ("HTTP " + resp.status);
    const e = new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    e.status = resp.status;
    throw e;
  }
  return data;
}

async function run(btn, fn) {
  if (btn && btn.disabled) return;
  if (btn) btn.disabled = true;
  try {
    await fn();
  } catch (e) {
    showMessage(e.message, "err");
  } finally {
    if (btn) btn.disabled = false;
    syncSaveButton();
  }
}

/* ---------- helpers ---------- */

function fmtTime(ts) {
  if (!ts) return "never";
  try { return new Date(ts * 1000).toLocaleString(); } catch (_) { return String(ts); }
}

function fmtUptime(sec) {
  const s = Number(sec);
  if (!Number.isFinite(s)) return "—";
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (d) return d + "d " + h + "h";
  if (h) return h + "h " + m + "m";
  if (m) return m + "m";
  return Math.floor(s) + "s";
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function makePill(text, tone = "") {
  return el("span", "pill" + (tone ? " " + tone : ""), text);
}

/* ---------- dynamic provider / model discovery (zero hardcoding) ---------- */

function discoveredProviders() {
  const providers = new Set();
  for (const p of state.providers) {
    if (p && p.slug) providers.add(p.slug);
  }
  if (state.models && typeof state.models === "object") {
    for (const [k, v] of Object.entries(state.models)) {
      if (k === "local_models" || k === "sources" || k === "errors" || k === "fetched_at_ist" || k === "providers") continue;
      if (Array.isArray(v)) providers.add(k);
    }
    for (const slug of Object.keys(state.models.providers || {})) providers.add(slug);
  }
  for (const k of state.providerKeys) {
    if (k && k.provider) providers.add(k.provider);
  }
  return Array.from(providers);
}

function allCloudModels() {
  const out = [];
  const seen = new Set();
  const add = (provider, id) => {
    if (typeof id !== "string" || !id) return;
    const key = provider + "\u0000" + id;
    if (seen.has(key)) return;
    seen.add(key);
    out.push({ provider, id });
  };
  if (!state.models || typeof state.models !== "object") return out;
  for (const [provider, list] of Object.entries(state.models)) {
    if (provider === "local_models" || provider === "sources" || provider === "errors" || provider === "fetched_at_ist" || provider === "providers") continue;
    if (!Array.isArray(list)) continue;
    for (const id of list) add(provider, id);
  }
  for (const [provider, list] of Object.entries(state.models.providers || {})) {
    if (!Array.isArray(list)) continue;
    for (const id of list) add(provider, id);
  }
  return out;
}

function providerLabel(slug) {
  if (slug === "gemini") return "Gemini";
  if (slug === "nvidia") return "NVIDIA";
  if (slug === "openrouter") return "OpenRouter";
  if (slug === "groq") return "Groq";
  if (slug === "mistral") return "Mistral AI";
  return slug || "Provider";
}

function getProviderStatus(slug) {
  const m = state.models || {};
  const raw = (m.provider_status && m.provider_status[slug]) || {};
  const prov = state.providers.find((p) => p && p.slug === slug) || {};
  const list = (m.providers && Array.isArray(m.providers[slug]))
    ? m.providers[slug]
    : (Array.isArray(m[slug]) ? m[slug] : []);
  const enabled = raw.enabled !== undefined ? !!raw.enabled : prov.enabled !== false;
  const sources = m.sources || {};
  const errors = m.errors || {};
  const source = raw.source || (enabled ? (sources[slug] || (list.length ? "fallback" : "none")) : "disabled");
  const enabledKeys = raw.enabled_key_count !== undefined
    ? Number(raw.enabled_key_count) || 0
    : state.providerKeys.filter((k) => k && k.provider === slug && k.enabled).length;
  return {
    slug,
    kind: raw.kind || prov.kind || "",
    label: providerLabel(slug),
    enabled,
    source,
    count: raw.model_count !== undefined ? Number(raw.model_count) || 0 : list.length,
    enabledKeys,
    needsKey: raw.needs_key !== undefined ? !!raw.needs_key : enabledKeys === 0,
    publicCatalog: !!raw.public_catalog,
    error: raw.error || errors[slug] || ""
  };
}

function catalogProviderSlugs() {
  const slugs = [];
  const add = (slug) => {
    if (slug && !slugs.includes(slug)) slugs.push(slug);
  };
  for (const p of state.providers) add(p && p.slug);
  if (state.models) {
    for (const slug of Object.keys(state.models.provider_status || {})) add(slug);
    for (const slug of Object.keys(state.models.sources || {})) add(slug);
    for (const slug of Object.keys(state.models.providers || {})) add(slug);
  }
  return slugs;
}

function renderModelOptions(select, selectedValue, filterText = "") {
  const selected = selectedValue || "";
  const query = (filterText || "").trim().toLowerCase();
  const groups = new Map();
  const allIds = new Set();
  for (const m of allCloudModels()) {
    allIds.add(m.id);
    if (query && !m.id.toLowerCase().includes(query) &&
        !providerLabel(m.provider).toLowerCase().includes(query) &&
        !m.provider.toLowerCase().includes(query)) {
      continue;
    }
    if (!groups.has(m.provider)) groups.set(m.provider, []);
    groups.get(m.provider).push(m.id);
  }

  select.textContent = "";
  select.appendChild(new Option("— Select a model —", ""));
  let selectedRendered = false;
  for (const [provider, ids] of groups) {
    const og = document.createElement("optgroup");
    og.label = providerLabel(provider) + " · " + ids.length;
    for (const id of ids) {
      const opt = new Option(id, id, false, id === selected);
      og.appendChild(opt);
      if (id === selected) selectedRendered = true;
    }
    select.appendChild(og);
  }
  if (selected && !selectedRendered) {
    const og = document.createElement("optgroup");
    og.label = "Current selection";
    const suffix = allIds.has(selected) ? " (selected)" : " (configured / custom)";
    og.appendChild(new Option(selected + suffix, selected, false, true));
    select.appendChild(og);
  }
  if (!groups.size && !(selected && selectedRendered)) {
    const og = document.createElement("optgroup");
    og.label = query ? "No matching models" : "No cloud models";
    const opt = new Option(
      query ? "No models match the filter" : "Add an API key or enter a custom model ID",
      "__no_match__",
      false,
      false
    );
    opt.disabled = true;
    og.appendChild(opt);
    select.appendChild(og);
  }
  select.value = selected;
}

function applyCustomModelToPicker(p) {
  const input = $(p.custom);
  const raw = input.value.trim();
  if (!raw) throw new Error("Enter a model ID first.");
  if (!MODEL_ID_PATTERN.test(raw)) {
    throw new Error("Model ID may use letters, digits, '.', '_', '-', ':', '~', and at most one '/' (for example nvidia/model-name or google/model:free).");
  }
  const select = $(p.select);
  const search = $(p.search);
  renderModelOptions(select, raw, search ? search.value : "");
  select.value = raw;
  input.value = "";
  const details = input.closest("details");
  if (details) details.open = false;
  setDirtyRouting(true);
  showMessage("Selected custom model " + raw + ". Save routing to apply.");
}

function enabledProviders() {
  return state.providers.filter((p) => p && p.slug && p.enabled !== false);
}

function populateProviderPicker(preferredSlug = null) {
  const sel = $("new-provider");
  const current = sel.value;
  sel.textContent = "";
  for (const p of enabledProviders()) {
    sel.appendChild(new Option(providerLabel(p.slug) + (p.kind === "openai" ? " (OpenAI-compatible)" : ""), p.slug));
  }
  if (preferredSlug && enabledProviders().some((p) => p.slug === preferredSlug)) sel.value = preferredSlug;
  else if (enabledProviders().some((p) => p.slug === current)) sel.value = current;
}

function openProviderKeySheet(slug) {
  switchTab("keys");
  populateProviderPicker(slug);
  openSheet("provider-sheet");
}

function renderProviders() {
  const box = $("providers-list");
  if (!box) return;
  box.textContent = "";
  if (!state.providers.length) {
    box.appendChild(el("div", "empty-msg", "No providers configured yet. Add one to enable cloud OCR."));
    return;
  }
  for (const p of state.providers) {
    const row = el("div", "key-row");
    const main = el("div", "key-main");
    const top = el("div", "key-top");
    const name = el("span", "", providerLabel(p.slug));
    name.style.fontWeight = "600";
    if (p.slug !== providerLabel(p.slug)) name.title = p.slug;
    top.appendChild(name);
    top.appendChild(makePill(p.kind === "gemini" ? "Gemini" : "OpenAI-compatible", p.kind === "gemini" ? "green" : ""));
    top.appendChild(makePill(p.enabled ? "enabled" : "disabled", p.enabled ? "green" : "red"));
    const keyCount = Number(p.key_count) || 0;
    top.appendChild(makePill(keyCount + " key" + (keyCount === 1 ? "" : "s"), keyCount === 0 ? "amber" : ""));
    if (state.models) {
      const st = getProviderStatus(p.slug);
      if (!st.enabled) {
        top.appendChild(makePill("catalog inactive"));
      } else if (st.source === "api") {
        top.appendChild(makePill("catalog live · " + st.count, "green"));
      } else if (st.source === "fallback") {
        top.appendChild(makePill("fallback catalog · " + st.count, "amber"));
      } else if (st.source === "no-keys") {
        top.appendChild(makePill("needs API key", "amber"));
      } else {
        top.appendChild(makePill("catalog unavailable", "red"));
      }
    }
    main.appendChild(top);

    const sub = el("div", "mono", p.base_url || "—");
    sub.style.color = "var(--text-muted)";
    main.appendChild(sub);

    const acts = el("div", "key-actions");
    const tog = el("button", "btn btn-sm", p.enabled ? "Disable" : "Enable");
    tog.type = "button";
    tog.onclick = () => run(tog, async () => {
      await api("PATCH", "/admin/api/providers/" + encodeURIComponent(p.slug), { enabled: !p.enabled });
      showMessage("Provider updated.");
      await Promise.all([loadProviders(), loadProviderKeys(), loadModels(true)]);
      syncRoutingForm({ modelsRefreshed: true });
    });

    const edit = el("button", "btn btn-sm", "Edit URL");
    edit.type = "button";
    edit.onclick = () => run(edit, async () => {
      const next = prompt("New base URL for " + p.slug + ":", p.base_url || "");
      if (next === null) return;
      const val = next.trim();
      if (!/^https?:\/\/.+/i.test(val)) throw new Error("Enter a valid http(s) base URL.");
      await api("PATCH", "/admin/api/providers/" + encodeURIComponent(p.slug), { base_url: val });
      showMessage("Provider URL updated.");
      await Promise.all([loadProviders(), loadModels(true)]);
      syncRoutingForm({ modelsRefreshed: true });
    });

    const del = el("button", "btn btn-sm btn-danger", "Delete");
    del.type = "button";
    if ((p.key_count ?? 0) > 0) {
      del.disabled = true;
      del.title = "Delete or move this provider's API keys first.";
    } else {
      del.onclick = () => run(del, async () => {
        if (!confirm("Delete provider " + p.slug + "?")) return;
        await api("DELETE", "/admin/api/providers/" + encodeURIComponent(p.slug));
        showMessage("Provider deleted.");
        await Promise.all([loadProviders(), loadModels(true)]);
        syncRoutingForm({ modelsRefreshed: true });
      });
    }

    acts.append(tog, edit, del);
    row.append(main, acts);
    box.appendChild(row);
  }
}

/* ---------- view & drawers ---------- */

function setDirtyRouting(val) {
  state.dirtyRouting = !!val;
  syncSaveButton();
}

function syncSaveButton() {
  $("save-settings-btn").disabled = !state.dirtyRouting;
}

function switchTab(tab, updateHash = true) {
  const next = TABS.includes(tab) ? tab : "overview";
  state.tab = next;
  for (const t of TABS) {
    const panel = $("p-" + t);
    const nav = $("nav-" + t);
    const mnav = $("mnav-" + t);
    panel.classList.toggle("active", t === next);
    nav.classList.toggle("active", t === next);
    if (mnav) mnav.classList.toggle("active", t === next);
    if (t === next) nav.setAttribute("aria-current", "page");
    else nav.removeAttribute("aria-current");
    if (mnav) {
      if (t === next) mnav.setAttribute("aria-current", "page");
      else mnav.removeAttribute("aria-current");
    }
  }
  $("crumb-title").textContent = TAB_TITLES[next] || next;
  if (updateHash && location.hash !== "#" + next) {
    try { history.replaceState(null, "", "#" + next); } catch (_) {}
  }
  closeOverlays(false);
  window.scrollTo(0, 0);
}

function closeOverlays(restoreFocus = false) {
  $("sidebar").classList.remove("open");
  $("menu-btn").setAttribute("aria-expanded", "false");
  for (const id of ["provider-sheet", "new-provider-sheet", "user-sheet"]) {
    const sheet = $(id);
    sheet.classList.remove("open");
    sheet.setAttribute("aria-hidden", "true");
  }
  $("drawer-bg").classList.remove("open");
  $("cmd-overlay").classList.remove("open");
  if (restoreFocus && state.lastOverlayTrigger && document.contains(state.lastOverlayTrigger) && !state.lastOverlayTrigger.disabled) {
    state.lastOverlayTrigger.focus();
  }
  state.lastOverlayTrigger = null;
}

function openSheet(id) {
  const trigger = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  closeOverlays(false);
  state.lastOverlayTrigger = trigger;
  const sheet = $(id);
  sheet.classList.add("open");
  sheet.setAttribute("aria-hidden", "false");
  $("drawer-bg").classList.add("open");
  const focusable = sheet.querySelector("input, select, textarea, button:not([data-close-sheet])");
  if (focusable) focusable.focus();
}

function clearSensitiveInputs() {
  for (const id of ["new-provider-slug", "new-provider-base-url", "new-provider-first-label", "new-provider-first-key", "new-provider-label", "new-provider-key", "new-user-label", "new-user-key", "password"]) {
    const el = $(id);
    if (el) el.value = "";
  }
  const kind = $("new-provider-kind");
  if (kind) kind.value = "openai";
  $("new-user-key-box").classList.add("hidden");
  $("new-user-key-pre").textContent = "";
}

function setVisible(loggedIn) {
  $("login-view").classList.toggle("hidden", loggedIn);
  $("app-view").classList.toggle("hidden", !loggedIn);
  if (loggedIn) {
    const hash = location.hash.replace(/^#/, "");
    switchTab(TABS.includes(hash) ? hash : state.tab, false);
  } else {
    state.overview = null;
    state.models = null;
    state.providerKeys = [];
    state.userKeys = [];
    state.providers = [];
    state.fallbacks = [];
    state.cmdList = [];
    state.cmdIndex = 0;
    setDirtyRouting(false);
    clearSensitiveInputs();
    closeOverlays(false);
  }
}

/* ---------- rendering: overview & runtime ---------- */

function currentMode(h) {
  if (h.pause_public_ocr) return "paused";
  if (h.force_local_only) return "local";
  return "live";
}

function cloudEngineNames() {
  const names = new Set(["gemini", "gemma", "nvidia"]);
  for (const p of state.providers) {
    if (p && p.slug) names.add(p.slug);
  }
  for (const slug of Object.keys(state.models?.providers || {})) names.add(slug);
  for (const slug of discoveredProviders()) names.add(slug);
  return names;
}

function isLocalEngine(name) {
  return typeof name === "string" && name !== "" && !cloudEngineNames().has(name);
}

function localEngineNames(h) {
  const out = [];
  const add = (name) => {
    if (isLocalEngine(name) && !out.includes(name)) out.push(name);
  };
  for (const name of h.available_engines || []) add(name);
  const localModels = h.local_models && typeof h.local_models === "object" && !Array.isArray(h.local_models)
    ? Object.keys(h.local_models)
    : [];
  for (const name of localModels) add(name);
  for (const name of h.loaded_engines || []) add(name);
  return out;
}

function renderOverview() {
  if (!state.overview) return;
  const h = state.overview.health || {};
  const s = state.overview.settings || {};
  const rows = state.overview.stats_today || [];
  const mode = currentMode(h);

  // Mode bar & sidebar dot
  const modePill = $("mode-pill");
  const modeDesc = $("mode-desc");
  const sbDot = $("sb-dot");
  if (mode === "paused") {
    modePill.className = "pill red";
    modePill.innerHTML = '<span class="dot red"></span> Paused';
    modeDesc.textContent = "Public OCR returns HTTP 503";
    sbDot.className = "dot red";
  } else if (mode === "local") {
    modePill.className = "pill amber";
    modePill.innerHTML = '<span class="dot amber"></span> Local Only';
    modeDesc.textContent = "Cloud providers bypassed · running local engines only";
    sbDot.className = "dot amber";
  } else {
    modePill.className = "pill green";
    modePill.innerHTML = '<span class="dot green"></span> Live';
    modeDesc.textContent = "Smart routing " + (h.smart_routing ? "on" : "off") +
      " · " + (h.system_prompt_set ? "custom prompt" : "default prompt");
    sbDot.className = "dot green";
  }
  for (const btn of $("mode-seg").querySelectorAll("button")) {
    const active = btn.dataset.mode === mode;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  }

  $("sb-status-text").textContent = (h.status === "ok" ? "Operational" : (h.status || "Unknown")) + " · " + fmtUptime(h.uptime_s);
  $("sb-cache-cnt").textContent = String(h.cache_count ?? 0);

  // KPI aggregations from stats_today
  let totalReqs = 0, totalCached = 0, totalErr = 0, weightedLat = 0;
  for (const r of rows) {
    const req = Number(r.requests) || 0;
    totalReqs += req;
    totalCached += Number(r.cached_hits) || 0;
    totalErr += Number(r.errors) || 0;
    weightedLat += req * (Number(r.avg_latency_ms) || 0);
  }
  const hitRate = totalReqs ? ((totalCached / totalReqs) * 100).toFixed(1) + "%" : "0.0%";
  const avgLat = totalReqs ? Math.round(weightedLat / totalReqs) + "ms" : "—";
  const errRate = totalReqs ? ((totalErr / totalReqs) * 100).toFixed(2) + "% rate" : "0% rate";

  $("kpi-reqs").textContent = totalReqs.toLocaleString();
  $("kpi-reqs-sub").textContent = rows.length + " active model" + (rows.length === 1 ? "" : "s");
  $("kpi-cache").textContent = hitRate;
  $("kpi-cache-sub").textContent = totalCached.toLocaleString() + " RAM hits";
  $("kpi-lat").textContent = avgLat;
  $("kpi-lat-sub").textContent = "weighted today";
  $("kpi-err").textContent = totalErr.toLocaleString();
  $("kpi-err-sub").textContent = errRate;

  // Execution chain
  const chainBox = $("overview-chain");
  chainBox.textContent = "";
  const steps = [];
  if (mode === "paused") {
    steps.push({ idx: "!", role: "Public OCR Paused", model: "Returning HTTP 503", tone: "red", badge: "503" });
  } else if (mode === "local") {
    const avail = localEngineNames(h);
    if (avail.length) {
      avail.forEach((eng, i) => steps.push({ idx: String(i + 1), role: i === 0 ? "Forced Local" : "Local Backup", model: eng, tone: "amber", badge: "Local" }));
    } else {
      steps.push({ idx: "1", role: "Forced Local", model: "No local engines reported", tone: "amber", badge: "Local" });
    }
  } else {
    if (s.smart_routing && s.light_model) {
      steps.push({ idx: "L", role: "Small Crop (< " + (s.small_crop_max_pixels ?? "—") + " px²)", model: s.light_model, tone: "green", badge: "Fast" });
    }
    steps.push({ idx: "1", role: "Primary", model: s.primary_model || "Unset", tone: "green", badge: "Primary" });
    (s.fallback_models || []).forEach((m, i) => {
      steps.push({ idx: String(i + 2), role: "Fallback " + (i + 1), model: m, tone: "", badge: "" });
    });
    if (s.secondary_model || s.nvidia_model) {
      steps.push({ idx: "S", role: "Dedicated Secondary", model: s.secondary_model || s.nvidia_model, tone: "", badge: "" });
    }
    const localLabel = localEngineNames(h).join(", ") || "none";
    steps.push({ idx: "∞", role: "Local Safety Net", model: localLabel, tone: "", badge: "" });
  }

  for (const st of steps) {
    const row = el("div", "route-step");
    row.appendChild(el("div", "step-idx", st.idx));
    const meta = el("div", "step-meta");
    meta.appendChild(el("div", "step-role", st.role));
    meta.appendChild(el("div", "step-model", st.model));
    row.appendChild(meta);
    if (st.badge) row.appendChild(makePill(st.badge, st.tone));
    chainBox.appendChild(row);
  }
  $("overview-updated").textContent = "Refreshed " + new Date().toLocaleTimeString() +
    (h.local_time_ist ? " · Server " + h.local_time_ist : "");

  // Host Runtime (Live RAM + Worker RSS + IST Warm Window)
  $("host-uptime-desc").textContent = "Uptime " + fmtUptime(h.uptime_s) + " · Threads: " + (h.onnx_threads ?? 1) + " · Live 4s";
  const sand = $("sandbox-pill");
  sand.textContent = h.sandboxed ? "Sandboxed" : "Unsandboxed";
  sand.className = "pill " + (h.sandboxed ? "green" : "amber");

  const warmPill = $("warm-pill");
  if (warmPill) {
    const warmOn = !!h.warm_hours_active;
    const win = h.warm_window_ist || "10:00-20:00";
    warmPill.textContent = warmOn ? "Warm " + win + " IST" : "Off-hours (30m idle)";
    warmPill.className = "pill " + (warmOn ? "green" : "amber");
  }

  const totalRam = Number(h.total_ram_mb);
  const usedRam = Number(h.used_ram_mb);
  const availRam = Number(h.available_ram_mb);
  const usedPct = Number(h.used_ram_pct);
  const hostRamVal = $("host-ram-val");
  const hostRamBar = $("host-ram-bar");
  if (hostRamVal && hostRamBar) {
    if (Number.isFinite(totalRam) && totalRam > 0 && Number.isFinite(usedRam)) {
      hostRamVal.textContent = Math.round(usedRam) + " / " + Math.round(totalRam) + " MB (" + usedPct.toFixed(0) + "%)";
      const pct = Math.min(100, Math.max(2, Math.round(usedPct)));
      hostRamBar.style.width = pct + "%";
      hostRamBar.className = "meter-fill " + (pct >= 85 ? "crit" : pct >= 68 ? "warn" : "ok");
    } else {
      hostRamVal.textContent = "—";
      hostRamBar.style.width = "0%";
      hostRamBar.className = "meter-fill";
    }
  }
  const availVal = $("avail-ram-val");
  if (availVal) {
    availVal.textContent = Number.isFinite(availRam) ? Math.round(availRam) + " MB free" : "—";
  }

  const wrss = Number(h.worker_rss_mb);
  const wrssVal = $("worker-rss-val");
  const wrssBar = $("worker-rss-bar");
  const loaded = new Set((h.loaded_engines || []).filter(isLocalEngine));
  if (wrssVal && wrssBar) {
    const activeName = loaded.size ? Array.from(loaded).join(", ") : "";
    wrssVal.textContent = (Number.isFinite(wrss) && wrss > 0)
      ? wrss.toFixed(1) + " MB" + (activeName ? " (" + activeName + ")" : "")
      : "0 MB (unloaded)";
    wrssBar.style.width = (Number.isFinite(wrss) && wrss > 0)
      ? Math.min(100, Math.max(4, Math.round((wrss / 750) * 100))) + "%"
      : "0%";
  }
  const unloadBtn = $("unload-worker-btn");
  if (unloadBtn) unloadBtn.disabled = loaded.size === 0;

  const rss = Number(h.rss_mb);
  $("rss-val").textContent = Number.isFinite(rss) ? rss.toFixed(1) + " MB" : "—";
  $("rss-bar").style.width = Number.isFinite(rss) ? Math.min(100, Math.max(4, Math.round((rss / 500) * 100))) + "%" : "0%";

  const load1 = Number(h.load_1m);
  const load5 = Number(h.load_5m);
  const loadTxt = (Number.isFinite(load1) ? load1.toFixed(2) : "—") + " / " + (Number.isFinite(load5) ? load5.toFixed(2) : "—");
  $("load-val").textContent = loadTxt;
  $("load-bar").style.width = Number.isFinite(load5) ? Math.min(100, Math.max(4, Math.round((load5 / 4) * 100))) + "%" : "0%";

  const cacheCnt = Number(h.cache_count) || 0;
  $("ram-val").textContent = cacheCnt + " cached";

  const setEngPill = (id, enabled, key, fallbackText) => {
    const p = $(id);
    if (!p) return;
    if (loaded.has(key)) {
      p.textContent = "loaded";
      p.className = "pill green";
    } else if (!enabled) {
      p.textContent = "disabled";
      p.className = "pill red";
    } else {
      p.textContent = fallbackText;
      p.className = "pill";
    }
  };
  setEngPill("eng-status-indra", h.indra_enabled !== false, "indra", "enabled");
  setEngPill("eng-status-local-en", h.local_en_enabled !== false, "local_en", "lazy fallback");
  setEngPill("eng-status-local-hi", h.local_hi_enabled !== false, "local", "lazy fallback");

  const engBox = $("engine-badges");
  engBox.textContent = "";
  const avail = localEngineNames(h);
  const allEng = Array.from(new Set([...avail, ...loaded]));
  if (!allEng.length) {
    engBox.appendChild(makePill("none"));
  } else {
    for (const eng of allEng) {
      const isLoaded = loaded.has(eng);
      engBox.appendChild(makePill(eng + (isLoaded ? " (loaded)" : ""), isLoaded ? "green" : ""));
    }
  }
}

/* ---------- rendering: routing ---------- */

function renderFallbackList() {
  const box = $("fallback-list");
  box.textContent = "";
  const atLimit = state.fallbacks.length >= 8;
  $("add-fallback-btn").disabled = atLimit;
  $("add-fallback-btn").title = atLimit ? "Maximum of 8 fallback models" : "";
  if (!state.fallbacks.length) {
    box.appendChild(el("div", "empty-msg", "No cloud fallbacks configured. Failures drop straight to local engines."));
    return;
  }
  state.fallbacks.forEach((modelId, idx) => {
    const row = el("div", "chain-item");
    row.appendChild(el("span", "step-idx", String(idx + 1)));
    const label = el("span", "mono", modelId);
    label.title = modelId;
    row.appendChild(label);
    const cloudMatch = allCloudModels().find((m) => m.id === modelId);
    if (cloudMatch) row.appendChild(makePill(providerLabel(cloudMatch.provider)));
    else row.appendChild(makePill("custom", "amber"));

    const up = el("button", "btn btn-sm btn-icon", "↑");
    up.type = "button"; up.title = "Move up"; up.disabled = idx === 0;
    up.onclick = () => {
      [state.fallbacks[idx - 1], state.fallbacks[idx]] = [state.fallbacks[idx], state.fallbacks[idx - 1]];
      renderFallbackList();
      setDirtyRouting(true);
    };

    const dn = el("button", "btn btn-sm btn-icon", "↓");
    dn.type = "button"; dn.title = "Move down"; dn.disabled = idx === state.fallbacks.length - 1;
    dn.onclick = () => {
      [state.fallbacks[idx + 1], state.fallbacks[idx]] = [state.fallbacks[idx], state.fallbacks[idx + 1]];
      renderFallbackList();
      setDirtyRouting(true);
    };

    const rm = el("button", "btn btn-sm btn-danger", "Remove");
    rm.type = "button";
    rm.onclick = () => {
      state.fallbacks.splice(idx, 1);
      renderFallbackList();
      setDirtyRouting(true);
    };

    row.append(up, dn, rm);
    box.appendChild(row);
  });
}

function readRoutingForm() {
  return {
    system_prompt: $("system-prompt").value,
    smart_routing: state.smartRouting,
    indra_enabled: state.indraEnabled,
    local_en_enabled: state.localEnEnabled,
    local_hi_enabled: state.localHiEnabled,
    default_local_lang: $("default-local-lang").value || "en",
    primary_model: $("primary-model").value,
    light_model: $("light-model").value,
    fallback_models: state.fallbacks.slice(),
    secondary_model: $("secondary-model").value,
    small_crop_max_pixels: $("small-crop-pixels").value
  };
}

function renderCatalogStatus() {
  const box = $("model-source");
  if (!box) return;
  box.textContent = "";
  if (!state.models) {
    box.textContent = "Loading model catalog…";
    return;
  }
  const slugs = catalogProviderSlugs();
  if (!slugs.length) {
    box.appendChild(el("div", "catalog-detail", "No cloud providers configured yet. Add a provider and API key in API Keys to discover models."));
    const btn = el("button", "btn btn-sm catalog-action", "Go to API Keys");
    btn.type = "button";
    btn.onclick = () => switchTab("keys");
    box.appendChild(btn);
    return;
  }
  const grid = el("div", "catalog-grid");
  for (const slug of slugs) {
    const st = getProviderStatus(slug);
    const card = el("div", "catalog-provider" + (st.enabled ? "" : " is-disabled"));
    const top = el("div", "catalog-top");
    const name = el("div", "catalog-name", st.label);
    name.title = slug;
    const pillar = el("span", "pill");
    let detail = "";
    let cta = "";

    if (!st.enabled) {
      pillar.textContent = "Disabled";
      detail = "This provider is disabled in API Keys, so its models are not included in routing.";
      cta = "Manage providers";
    } else if (st.source === "api") {
      pillar.textContent = "Live catalog · " + st.count;
      pillar.classList.add("green");
      if (st.publicCatalog || st.enabledKeys === 0) {
        detail = "Loaded from the provider's public model catalog.";
      } else {
        detail = "Loaded from the provider API using " + st.enabledKeys + " enabled key" + (st.enabledKeys === 1 ? "" : "s") + ".";
      }
      if (slug === "nvidia") {
        detail += " nvidia/nemotron-ocr-v2 uses the CV OCR endpoint; other vision models use Integrate chat/completions. The catalog also lists non-vision/embedding models.";
      }
      if (slug === "openrouter") {
        detail += " Free vision models use the :free suffix and are listed first; the public catalog is filtered to image-capable models.";
      }
      if (slug === "mistral") {
        detail += " mistral-ocr-latest uses the dedicated /ocr document endpoint; other vision models use chat/completions.";
      }
      if (slug === "groq") {
        detail += " Add an API key to load Groq's live catalog; choose a vision-capable model for OCR.";
      }
      if (st.enabledKeys === 0) {
        detail += " Add an API key before routing OCR requests to these models.";
        cta = "Add API key";
      }
      if (st.error) detail += " Partial refresh note: " + st.error + ".";
    } else if (st.source === "fallback") {
      pillar.textContent = "Built-in fallback · " + st.count;
      pillar.classList.add("amber");
      if (st.enabledKeys === 0) {
        if (slug === "gemini") {
          detail = "No Gemini API key is configured, so only a short built-in list is shown. Add a key to load all Gemini models available to your account.";
        } else if (st.error) {
          detail = "Live catalog unavailable (" + st.error + "), so a short built-in list is shown. Add an API key to load the full catalog and enable cloud OCR.";
        } else {
          detail = "No API key is configured, so a short built-in list is shown. Add a key to load the full catalog and enable cloud OCR.";
        }
        cta = "Add API key";
      } else {
        detail = "Live catalog refresh failed" + (st.error ? " (" + st.error + ")" : "") + ", so built-in fallback models are shown.";
        cta = "Manage keys";
      }
    } else if (st.source === "no-keys") {
      pillar.textContent = "Needs API key";
      pillar.classList.add("amber");
      detail = "No enabled API key is configured for this provider. Add a key to discover its models and enable routing.";
      cta = "Add API key";
    } else {
      pillar.textContent = "Catalog unavailable";
      pillar.classList.add("red");
      detail = "No models could be loaded" + (st.error ? " (" + st.error + ")" : "") + ". Check the provider URL and API key, then refresh.";
      cta = st.enabledKeys === 0 ? "Add API key" : "Manage keys";
    }

    top.appendChild(name);
    top.appendChild(pillar);
    card.appendChild(top);
    card.appendChild(el("div", "catalog-detail", detail));
    if (cta) {
      const btn = el("button", "btn btn-sm catalog-action", cta);
      btn.type = "button";
      btn.onclick = () => openProviderKeySheet(slug);
      card.appendChild(btn);
    }
    grid.appendChild(card);
  }
  box.appendChild(grid);

  const localCount = Array.isArray(state.models.local_models) ? state.models.local_models.length : 0;
  const total = allCloudModels().length;
  const footer = el("div", "catalog-footer");
  footer.appendChild(el("span", "", total + " cloud model" + (total === 1 ? "" : "s") + " + " + localCount + " local engine" + (localCount === 1 ? "" : "s") + " selectable"));
  footer.appendChild(el("span", "", "Last checked " + (state.models.fetched_at_ist || "—")));
  box.appendChild(footer);
}

function catalogRefreshMessage() {
  if (!state.models) return { kind: "warn", text: "Model catalog unavailable." };
  const enabled = catalogProviderSlugs().map(getProviderStatus).filter((st) => st.enabled);
  const total = allCloudModels().length;
  if (!enabled.length) {
    return { kind: "warn", text: "Provider catalog refreshed, but no enabled cloud providers are configured." };
  }
  const live = enabled.filter((st) => st.source === "api");
  const fallback = enabled.filter((st) => st.source === "fallback");
  const noKeys = enabled.filter((st) => st.source === "no-keys");
  const unavailable = enabled.filter((st) => st.source === "none");
  const keylessLive = live.filter((st) => st.enabledKeys === 0);

  if (live.length && !fallback.length && !noKeys.length && !unavailable.length) {
    if (keylessLive.length) {
      return {
        kind: "warn",
        text: "Catalog refreshed: " + total + " live model" + (total === 1 ? "" : "s") + " from public lists. Add an API key for " +
          keylessLive.map((st) => st.label).join(", ") + " to run cloud OCR."
      };
    }
    return { kind: "ok", text: "Model catalog refreshed from live provider APIs (" + total + " models)." };
  }

  const parts = [];
  if (live.length) parts.push(live.map((st) => st.label + " live (" + st.count + ")").join(", "));
  if (fallback.length) parts.push(fallback.map((st) => st.label + " built-in (" + st.count + ")").join(", "));
  if (noKeys.length) parts.push(noKeys.map((st) => st.label + " missing key").join(", "));
  if (unavailable.length) parts.push(unavailable.map((st) => st.label + " unavailable").join(", "));
  let text = "Catalog refreshed: " + parts.join("; ") + ".";
  const loadKeys = [];
  const addLoadKey = (label) => { if (label && !loadKeys.includes(label)) loadKeys.push(label); };
  fallback.filter((st) => st.enabledKeys === 0).forEach((st) => addLoadKey(st.label));
  noKeys.forEach((st) => addLoadKey(st.label));
  if (loadKeys.length) text += " Add an API key for " + loadKeys.join(", ") + " to load full catalogs.";
  if (keylessLive.length) text += " Add an API key for " + keylessLive.map((st) => st.label).join(", ") + " to run cloud OCR on live models.";
  if (unavailable.length) text += " Check provider settings for " + unavailable.map((st) => st.label).join(", ") + ".";
  return { kind: "warn", text };
}

function fillRoutingForm(s) {
  const cloud = allCloudModels();
  for (const p of MODEL_PICKERS) {
    const search = $(p.search);
    if (search) search.value = "";
  }
  renderModelOptions($("primary-model"), s.primary_model || "", "");
  renderModelOptions($("light-model"), s.light_model || "", "");
  // Dedicated secondary slot is provider-agnostic and sourced from all cloud models.
  renderModelOptions($("secondary-model"), s.secondary_model || s.nvidia_model || "", "");
  renderModelOptions($("add-fallback-select"), "", "");

  state.smartRouting = !!s.smart_routing;
  $("smart-routing-toggle").classList.toggle("on", state.smartRouting);
  $("smart-routing-toggle").setAttribute("aria-pressed", String(state.smartRouting));

  state.indraEnabled = s.indra_enabled !== false;
  if ($("indra-toggle")) {
    $("indra-toggle").classList.toggle("on", state.indraEnabled);
    $("indra-toggle").setAttribute("aria-pressed", String(state.indraEnabled));
  }

  state.localEnEnabled = s.local_en_enabled !== false;
  $("local-en-toggle").classList.toggle("on", state.localEnEnabled);
  $("local-en-toggle").setAttribute("aria-pressed", String(state.localEnEnabled));

  state.localHiEnabled = s.local_hi_enabled !== false;
  $("local-hi-toggle").classList.toggle("on", state.localHiEnabled);
  $("local-hi-toggle").setAttribute("aria-pressed", String(state.localHiEnabled));

  $("default-local-lang").value = s.default_local_lang === "hi" ? "hi" : "en";

  $("small-crop-pixels").value = s.small_crop_max_pixels ?? "";
  $("system-prompt").value = s.system_prompt || "";

  state.fallbacks = Array.isArray(s.fallback_models) ? s.fallback_models.slice() : [];
  renderFallbackList();

  const localCount = (state.models && Array.isArray(state.models.local_models)) ? state.models.local_models.length : 0;
  $("nav-model-count").textContent = String(cloud.length + localCount);

  if (state.models) {
    renderCatalogStatus();
    const localStr = (state.models.local_models || [])
      .map((m) => (m.label || m.id) + (m.model ? " (" + m.model + ")" : ""))
      .join(", ");
    $("local-models").textContent = "Local engines (always available as fallback): " + (localStr || "none");
  }
}

function syncRoutingForm({ force = false, modelsRefreshed = false } = {}) {
  if (!state.overview) return;
  const s = state.overview.settings || {};
  if (force || !state.dirtyRouting) {
    fillRoutingForm(s);
    setDirtyRouting(false);
  } else if (modelsRefreshed) {
    fillRoutingForm({ ...s, ...readRoutingForm() });
  }
}

/* ---------- rendering: keys & usage ---------- */

function updateKeyBadge() {
  $("nav-key-count").textContent = String(state.providerKeys.length + state.userKeys.length);
}

function renderProviderKeys() {
  const box = $("provider-keys-list");
  box.textContent = "";
  updateKeyBadge();
  if (!state.providerKeys.length) {
    box.appendChild(el("div", "empty-msg", "No provider keys yet. Add one to enable cloud OCR."));
    return;
  }
  for (const k of state.providerKeys) {
    const row = el("div", "key-row");
    const main = el("div", "key-main");
    const top = el("div", "key-top");
    top.appendChild(el("span", "", k.label || ("#" + k.id)));
    top.firstChild.style.fontWeight = "600";
    top.appendChild(makePill(k.provider || "provider"));
    const statusText = (k.status || "unknown") + (k.cooldown_remaining_s ? " (" + k.cooldown_remaining_s + "s)" : "");
    const statusTone = k.status === "healthy" ? "green" : (k.status === "cooldown" ? "amber" : (k.status === "exhausted" || k.status === "invalid" ? "red" : ""));
    top.appendChild(makePill(statusText, statusTone));
    if (!k.enabled) top.appendChild(makePill("disabled"));
    main.appendChild(top);

    const sub = el("div", "mono", (k.masked_key || "—") + " · ok/err: " + (k.success_count ?? 0) + "/" + (k.error_count ?? 0));
    sub.style.color = "var(--text-muted)";
    main.appendChild(sub);

    const acts = el("div", "key-actions");
    const tog = el("button", "btn btn-sm", k.enabled ? "Disable" : "Enable");
    tog.type = "button";
    tog.onclick = () => run(tog, async () => {
      await api("PATCH", "/admin/api/keys/" + k.id, { enabled: !k.enabled });
      showMessage("Provider key updated.");
      await loadProviderKeys();
    });

    const test = el("button", "btn btn-sm", "Test");
    test.type = "button";
    test.onclick = () => run(test, async () => {
      const r = await api("POST", "/admin/api/keys/" + k.id + "/test");
      showMessage("Key test: " + r.message + " (status=" + r.status + ")", r.ok ? "ok" : "err");
      await loadProviderKeys();
    });
    acts.append(tog, test);

    if (k.status !== "healthy") {
      const reset = el("button", "btn btn-sm", "Reset");
      reset.type = "button";
      reset.onclick = () => run(reset, async () => {
        await api("POST", "/admin/api/keys/" + k.id + "/reset");
        showMessage("Key cooldown reset.");
        await loadProviderKeys();
      });
      acts.appendChild(reset);
    }

    const del = el("button", "btn btn-sm btn-danger", "Delete");
    del.type = "button";
    del.onclick = () => run(del, async () => {
      if (!confirm("Delete provider key " + (k.label || ("#" + k.id)) + "?")) return;
      await api("DELETE", "/admin/api/keys/" + k.id);
      showMessage("Provider key deleted.");
      await loadProviderKeys();
    });
    acts.appendChild(del);

    row.append(main, acts);
    box.appendChild(row);
  }
}

function renderUserKeys() {
  const box = $("user-keys-list");
  box.textContent = "";
  updateKeyBadge();
  if (!state.userKeys.length) {
    box.appendChild(el("div", "empty-msg", "No client keys yet. Issue one to let an app call /ocr."));
    return;
  }
  for (const k of state.userKeys) {
    const row = el("div", "key-row");
    const main = el("div", "key-main");
    const top = el("div", "key-top");
    top.appendChild(el("span", "", k.label || ("#" + k.id)));
    top.firstChild.style.fontWeight = "600";
    top.appendChild(makePill(k.enabled ? "active" : "disabled", k.enabled ? "green" : "red"));
    main.appendChild(top);

    const sub = el("div", "mono", (k.key_hint || "—") + " · " + (k.request_count ?? 0) + " reqs · last: " + fmtTime(k.last_used_at));
    sub.style.color = "var(--text-muted)";
    main.appendChild(sub);

    const acts = el("div", "key-actions");
    const tog = el("button", "btn btn-sm", k.enabled ? "Disable" : "Enable");
    tog.type = "button";
    tog.onclick = () => run(tog, async () => {
      await api("PATCH", "/admin/api/user-keys/" + k.id, { enabled: !k.enabled });
      showMessage("Client key updated.");
      await loadUserKeys();
    });
    const del = el("button", "btn btn-sm btn-danger", "Delete");
    del.type = "button";
    del.onclick = () => run(del, async () => {
      if (!confirm("Delete client key " + (k.label || ("#" + k.id)) + "? Apps using it lose access immediately.")) return;
      await api("DELETE", "/admin/api/user-keys/" + k.id);
      showMessage("Client key deleted.");
      await loadUserKeys();
    });
    acts.append(tog, del);

    row.append(main, acts);
    box.appendChild(row);
  }
}

function labelStatsCells() {
  const table = $("stats-table");
  if (!table || !table.tHead || !table.tHead.rows[0] || !table.tBodies[0]) return;
  const heads = Array.from(table.tHead.rows[0].cells, (c) => c.textContent);
  for (const tr of table.tBodies[0].rows) {
    if (tr.cells.length !== heads.length) continue;
    for (let i = 0; i < heads.length; i++) tr.cells[i].setAttribute("data-label", heads[i]);
  }
}

function renderStats() {
  const tbody = $("stats-body");
  tbody.textContent = "";
  const rows = (state.overview && state.overview.stats_today) || [];
  if (!rows.length) {
    const tr = document.createElement("tr");
    const td = el("td", "empty-msg", "No requests recorded today.");
    td.colSpan = 6;
    tr.appendChild(td);
    tbody.appendChild(tr);
    labelStatsCells();
    return;
  }
  for (const r of rows) {
    const tr = document.createElement("tr");
    const tdProv = document.createElement("td");
    tdProv.appendChild(makePill(r.provider || "—"));
    tr.appendChild(tdProv);
    tr.appendChild(el("td", "mono", r.model_used || "—"));
    tr.appendChild(el("td", "num", Number(r.requests || 0).toLocaleString()));
    tr.appendChild(el("td", "num", Number(r.cached_hits || 0).toLocaleString()));
    const tdErr = el("td", "num", Number(r.errors || 0).toLocaleString());
    if (Number(r.errors) > 0) tdErr.style.color = "var(--red)";
    tr.appendChild(tdErr);
    tr.appendChild(el("td", "num", (r.avg_latency_ms ?? "—") + (r.avg_latency_ms !== undefined && r.avg_latency_ms !== null ? "ms" : "")));
    tbody.appendChild(tr);
  }
  labelStatsCells();
}

/* ---------- data loading ---------- */

async function loadOverview() {
  state.overview = await api("GET", "/admin/api/overview");
  renderOverview();
  renderStats();
}

async function loadModels(refresh = false) {
  try {
    state.models = await api("GET", "/admin/api/models" + (refresh ? "?refresh=1" : ""));
    populateProviderPicker();
    if (state.providers.length) renderProviders();
  } catch (e) {
    $("model-source").textContent = "Model catalog unavailable: " + e.message;
    throw e;
  }
}

async function loadProviders() {
  const data = await api("GET", "/admin/api/providers");
  state.providers = data.providers || [];
  state.providerPresets = data.presets || {};
  populateProviderPicker();
  renderProviders();
}

function providerPresetMap() {
  const presets = state.providerPresets && Object.keys(state.providerPresets).length
    ? state.providerPresets
    : {
        openrouter: { label: "OpenRouter", kind: "openai", base_url: "https://openrouter.ai/api/v1", description: "OpenAI-compatible router with free vision models (:free)." },
        groq: { label: "Groq", kind: "openai", base_url: "https://api.groq.com/openai/v1", description: "Fast OpenAI-compatible inference; API key required." },
        mistral: { label: "Mistral AI", kind: "openai", base_url: "https://api.mistral.ai/v1", description: "Mistral chat models plus dedicated mistral-ocr-latest OCR." }
      };
  return presets;
}

function renderProviderPresets() {
  const box = $("new-provider-presets");
  if (!box) return;
  box.textContent = "";
  for (const [slug, preset] of Object.entries(providerPresetMap())) {
    const btn = el("button", "btn btn-sm", preset.label || providerLabel(slug));
    btn.type = "button";
    btn.title = preset.description || preset.base_url || "";
    btn.onclick = () => run(btn, async () => {
      const existing = state.providers.find((p) => p && p.slug === slug);
      if (existing) {
        if (!existing.enabled) {
          await api("PATCH", "/admin/api/providers/" + encodeURIComponent(slug), { enabled: true });
          showMessage("Enabled " + (preset.label || providerLabel(slug)) + ". Add an API key next.");
          await Promise.all([loadProviders(), loadProviderKeys(), loadModels(true)]);
          syncRoutingForm({ modelsRefreshed: true });
        } else {
          showMessage((preset.label || providerLabel(slug)) + " is already enabled.");
        }
        closeOverlays(true);
        return;
      }
      $("new-provider-slug").value = slug;
      $("new-provider-kind").value = preset.kind || "openai";
      $("new-provider-base-url").value = preset.base_url || "";
      const hint = $("new-provider-preset-hint");
      if (hint) hint.textContent = (preset.description || "") + " You can add the first API key below or later.";
    });
    box.appendChild(btn);
  }
}

async function loadProviderKeys() {
  const data = await api("GET", "/admin/api/keys");
  state.providerKeys = data.keys || [];
  populateProviderPicker();
  renderProviderKeys();
}

async function loadUserKeys() {
  const data = await api("GET", "/admin/api/user-keys");
  state.userKeys = data.keys || [];
  renderUserKeys();
}

async function loadAll(refreshModels = false, force = false, skipOverview = false) {
  const jobs = [loadModels(refreshModels), loadProviders(), loadProviderKeys(), loadUserKeys()];
  if (!skipOverview) jobs.unshift(loadOverview());
  const results = await Promise.allSettled(jobs);
  const unauth = results.find((r) => r.status === "rejected" && r.reason && r.reason.status === 401);
  if (unauth) {
    showMessage(unauth.reason.message, "err");
    return false;
  }
  syncRoutingForm({ force, modelsRefreshed: true });
  const bad = results.find((r) => r.status === "rejected");
  if (bad) {
    showMessage(bad.reason.message, "err");
    return false;
  }
  return true;
}

/* ---------- actions ---------- */

async function applyServiceMode(mode) {
  const body = mode === "paused"
    ? { pause_public_ocr: true, force_local_only: false }
    : mode === "local"
      ? { pause_public_ocr: false, force_local_only: true }
      : { pause_public_ocr: false, force_local_only: false };
  await api("PATCH", "/admin/api/settings", body);
  showMessage("Service mode updated.");
  await loadOverview();
}

async function saveSettings() {
  const body = readRoutingForm();
  body.small_crop_max_pixels = parseInt(body.small_crop_max_pixels, 10);
  if (!body.primary_model || !body.light_model || !body.secondary_model) {
    throw new Error("Select Primary, Light, and Dedicated Secondary models first. Refresh the catalog if a list is empty.");
  }
  if (!Number.isFinite(body.small_crop_max_pixels)) {
    throw new Error("Small-crop threshold must be a whole number.");
  }
  await api("PATCH", "/admin/api/settings", body);
  setDirtyRouting(false);
  showMessage("Routing and prompt saved.");
  await loadOverview();
  syncRoutingForm({ force: true });
}

/* ---------- command palette (⌘K) ---------- */

function getCommands() {
  return [
    { label: "Go to Overview", hint: "tab", run: () => switchTab("overview") },
    { label: "Go to Routing & Models", hint: "tab", run: () => switchTab("routing") },
    { label: "Go to API Keys", hint: "tab", run: () => switchTab("keys") },
    { label: "Go to Usage & Latency", hint: "tab", run: () => switchTab("usage") },
    { label: "Mode: Cloud + Local", hint: "live", run: () => run(null, () => applyServiceMode("live")) },
    { label: "Mode: Local Only", hint: "local", run: () => run(null, () => applyServiceMode("local")) },
    { label: "Mode: Pause Public OCR (503)", hint: "pause", run: () => run(null, () => applyServiceMode("paused")) },
    { label: "Refresh Provider Model Catalog", hint: "api", run: () => $("refresh-models-btn").click() },
    { label: "Purge RAM OCR Cache", hint: "cache", run: () => $("clear-cache-btn").click() },
    { label: "Add Provider", hint: "provider", run: () => { switchTab("keys"); openSheet("new-provider-sheet"); } },
    { label: "Add Provider API Key", hint: "provider key", run: () => { switchTab("keys"); openSheet("provider-sheet"); } },
    { label: "Issue Client Access Key", hint: "token", run: () => { switchTab("keys"); openSheet("user-sheet"); } },
    { label: "Toggle Light / Dark Theme", hint: "ui", run: toggleTheme }
  ];
}

function renderCmdList(query = "") {
  const q = query.trim().toLowerCase();
  const list = getCommands().filter((c) => c.label.toLowerCase().includes(q) || c.hint.includes(q));
  const box = $("cmd-list");
  box.textContent = "";
  state.cmdList = list;
  if (!list.length) {
    state.cmdIndex = 0;
    box.appendChild(el("div", "empty-msg", "No matching commands"));
    return;
  }
  if (state.cmdIndex >= list.length) state.cmdIndex = 0;
  let activeBtn = null;
  list.forEach((item, idx) => {
    const btn = el("button", "cmd-item" + (idx === state.cmdIndex ? " active" : ""));
    btn.type = "button";
    btn.appendChild(el("span", "", item.label));
    btn.appendChild(el("small", "", item.hint));
    btn.onclick = () => {
      closeOverlays(true);
      item.run();
    };
    if (idx === state.cmdIndex) activeBtn = btn;
    box.appendChild(btn);
  });
  if (activeBtn) activeBtn.scrollIntoView({ block: "nearest" });
}

function openCmd() {
  if ($("cmd-overlay").classList.contains("open")) {
    $("cmd-input").focus();
    return;
  }
  const trigger = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  closeOverlays(false);
  state.lastOverlayTrigger = trigger;
  $("cmd-overlay").classList.add("open");
  $("cmd-input").value = "";
  state.cmdIndex = 0;
  renderCmdList("");
  $("cmd-input").focus();
}

/* ---------- wiring ---------- */

document.addEventListener("DOMContentLoaded", () => {
  $("message").addEventListener("click", clearMessage);

  // Theme toggles
  for (const id of ["login-theme-btn", "theme-btn-sb", "theme-btn-top"]) {
    $(id).addEventListener("click", toggleTheme);
  }

  // Navigation & Drawers
  for (const t of TABS) {
    $("nav-" + t).addEventListener("click", () => switchTab(t));
    const mnav = $("mnav-" + t);
    if (mnav) mnav.addEventListener("click", () => switchTab(t));
  }
  const unloadBtn = $("unload-worker-btn");
  if (unloadBtn) {
    unloadBtn.addEventListener("click", async () => {
      unloadBtn.disabled = true;
      try {
        const res = await api("POST", "/admin/api/worker/unload", {});
        showMessage(res.stopped ? "Local worker unloaded; RAM freed." : "No worker currently loaded.");
        await loadOverview();
      } catch (err) {
        showMessage("Unload failed: " + err.message, "err");
      }
    });
  }
  // Live resource meter polling (paused when tab is hidden or not on overview)
  if (!window.__ocrMeterTimer) {
    window.__ocrMeterTimer = setInterval(() => {
      if (document.visibilityState !== "visible") return;
      if (state.tab !== "overview") return;
      if ($("app-shell").classList.contains("hidden")) return;
      loadOverview().catch(() => {});
    }, 4000);
  }
  $("goto-routing-btn").addEventListener("click", () => switchTab("routing"));
  $("menu-btn").addEventListener("click", () => {
    const trigger = $("menu-btn");
    closeOverlays(false);
    state.lastOverlayTrigger = trigger;
    $("sidebar").classList.add("open");
    $("drawer-bg").classList.add("open");
    $("menu-btn").setAttribute("aria-expanded", "true");
  });
  $("drawer-bg").addEventListener("click", () => closeOverlays(true));
  document.querySelectorAll("[data-close-sheet]").forEach((b) => b.addEventListener("click", () => closeOverlays(true)));
  window.addEventListener("hashchange", () => {
    const h = location.hash.replace(/^#/, "");
    if (TABS.includes(h)) switchTab(h, false);
  });

  // Command palette
  $("open-cmd-sb").addEventListener("click", openCmd);
  $("open-cmd-top").addEventListener("click", openCmd);
  $("cmd-overlay").addEventListener("click", (e) => {
    if (e.target === $("cmd-overlay")) closeOverlays(true);
  });
  $("cmd-input").addEventListener("input", (e) => {
    state.cmdIndex = 0;
    renderCmdList(e.target.value);
  });
  window.addEventListener("keydown", (e) => {
    const cmdOpen = $("cmd-overlay").classList.contains("open");
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k" && !$("app-view").classList.contains("hidden")) {
      e.preventDefault();
      openCmd();
    } else if (cmdOpen && (e.key === "ArrowDown" || e.key === "ArrowUp")) {
      if (!state.cmdList.length) return;
      e.preventDefault();
      const delta = e.key === "ArrowDown" ? 1 : -1;
      state.cmdIndex = (state.cmdIndex + delta + state.cmdList.length) % state.cmdList.length;
      renderCmdList($("cmd-input").value);
    } else if (cmdOpen && e.key === "Enter") {
      const item = state.cmdList[state.cmdIndex];
      if (item) {
        e.preventDefault();
        closeOverlays(true);
        item.run();
      }
    } else if (e.key === "Escape") {
      closeOverlays(true);
    }
  });

  // Login & Logout
  $("login-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    clearMessage();
    run($("login-btn"), async () => {
      await api("POST", "/admin/api/login", { password: $("password").value });
      $("password").value = "";
      setVisible(true);
      await loadAll(false, true);
    });
  });

  $("logout-btn").addEventListener("click", async () => {
    try { await api("POST", "/admin/api/logout"); } catch (_) {}
    setVisible(false);
  });

  // Service mode switcher
  $("mode-seg").querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => run(btn, () => applyServiceMode(btn.dataset.mode)));
  });

  // Global refresh & cache purge
  $("refresh-all-btn").addEventListener("click", (ev) => run(ev.currentTarget, async () => {
    if (state.dirtyRouting && !confirm("Discard unsaved routing changes and reload?")) return;
    if (await loadAll(false, true)) showMessage("Refreshed.");
  }));

  $("clear-cache-btn").addEventListener("click", (ev) => run(ev.currentTarget, async () => {
    const r = await api("POST", "/admin/api/cache/clear");
    showMessage("Cleared " + r.cleared + " cached OCR result(s).");
    await loadOverview();
  }));

  // Routing form
  const markRoutingEdited = (ev) => {
    const target = ev.target;
    if (target && target.classList && target.classList.contains("model-search")) return;
    if (target && target.closest && target.closest(".custom-model")) return;
    setDirtyRouting(true);
  };
  $("routing-fields").addEventListener("input", markRoutingEdited);
  $("routing-fields").addEventListener("change", markRoutingEdited);

  for (const p of MODEL_PICKERS) {
    const select = $(p.select);
    const search = $(p.search);
    if (search && select) {
      search.addEventListener("input", () => renderModelOptions(select, select.value, search.value));
    }
    if (p.custom && p.apply) {
      const customInput = $(p.custom);
      const applyBtn = $(p.apply);
      if (applyBtn) {
        applyBtn.addEventListener("click", (ev) => run(ev.currentTarget, async () => applyCustomModelToPicker(p)));
      }
      if (customInput && applyBtn) {
        customInput.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter") {
            ev.preventDefault();
            applyBtn.click();
          }
        });
      }
    }
  }

  $("smart-routing-toggle").addEventListener("click", () => {
    state.smartRouting = !state.smartRouting;
    $("smart-routing-toggle").classList.toggle("on", state.smartRouting);
    $("smart-routing-toggle").setAttribute("aria-pressed", String(state.smartRouting));
    setDirtyRouting(true);
  });

  if ($("indra-toggle")) {
    $("indra-toggle").addEventListener("click", () => {
      state.indraEnabled = !state.indraEnabled;
      $("indra-toggle").classList.toggle("on", state.indraEnabled);
      $("indra-toggle").setAttribute("aria-pressed", String(state.indraEnabled));
      setDirtyRouting(true);
    });
  }

  $("local-en-toggle").addEventListener("click", () => {
    state.localEnEnabled = !state.localEnEnabled;
    $("local-en-toggle").classList.toggle("on", state.localEnEnabled);
    $("local-en-toggle").setAttribute("aria-pressed", String(state.localEnEnabled));
    setDirtyRouting(true);
  });

  $("local-hi-toggle").addEventListener("click", () => {
    state.localHiEnabled = !state.localHiEnabled;
    $("local-hi-toggle").classList.toggle("on", state.localHiEnabled);
    $("local-hi-toggle").setAttribute("aria-pressed", String(state.localHiEnabled));
    setDirtyRouting(true);
  });

  $("default-local-lang").addEventListener("change", () => setDirtyRouting(true));

  const addFallbackModel = (modelId) => {
    if (!modelId) return false;
    if (state.fallbacks.length >= 8) throw new Error("Maximum of 8 fallback models.");
    if (state.fallbacks.includes(modelId)) {
      showMessage(modelId + " is already in the fallback chain.", "warn");
      return false;
    }
    state.fallbacks.push(modelId);
    renderFallbackList();
    setDirtyRouting(true);
    return true;
  };

  $("add-fallback-btn").addEventListener("click", () => {
    const select = $("add-fallback-select");
    const val = select.value;
    if (!val) return;
    try {
      if (addFallbackModel(val)) {
        const search = $("fallback-search");
        if (search) search.value = "";
        renderModelOptions(select, "", "");
      }
    } catch (e) {
      showMessage(e.message, "err");
    }
  });

  const fallbackCustomInput = $("fallback-custom-input");
  const fallbackCustomBtn = $("fallback-custom-btn");
  fallbackCustomBtn.addEventListener("click", (ev) => run(ev.currentTarget, async () => {
    const raw = fallbackCustomInput.value.trim();
    if (!raw) throw new Error("Enter a model ID first.");
    if (!MODEL_ID_PATTERN.test(raw)) {
      throw new Error("Model ID may use letters, digits, '.', '_', '-', ':', '~', and at most one '/' (for example nvidia/model-name or google/model:free).");
    }
    if (addFallbackModel(raw)) {
      fallbackCustomInput.value = "";
      const details = fallbackCustomInput.closest("details");
      if (details) details.open = false;
      showMessage("Added custom fallback model " + raw + ". Save routing to apply.");
    }
  }));
  fallbackCustomInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      fallbackCustomBtn.click();
    }
  });

  $("refresh-models-btn").addEventListener("click", (ev) => run(ev.currentTarget, async () => {
    await loadModels(true);
    syncRoutingForm({ modelsRefreshed: true });
    const info = catalogRefreshMessage();
    showMessage(info.text, info.kind);
  }));

  $("save-settings-btn").addEventListener("click", (ev) => run(ev.currentTarget, saveSettings));

  // Keys sheets
  $("open-provider-sheet").addEventListener("click", () => {
    populateProviderPicker();
    openSheet("provider-sheet");
  });
  $("open-user-sheet").addEventListener("click", () => openSheet("user-sheet"));
  $("open-new-provider-sheet").addEventListener("click", () => {
    renderProviderPresets();
    openSheet("new-provider-sheet");
  });

  $("add-provider-btn").addEventListener("click", (ev) => run(ev.currentTarget, async () => {
    const slug = $("new-provider-slug").value.trim().toLowerCase();
    const kind = $("new-provider-kind").value;
    const baseUrl = $("new-provider-base-url").value.trim();
    const firstLabel = $("new-provider-first-label").value.trim();
    const firstKey = $("new-provider-first-key").value.trim();
    if (!/^[a-z0-9][a-z0-9_-]{0,49}$/.test(slug)) throw new Error("Enter a valid provider slug (lowercase letters, numbers, hyphen, underscore).");
    if (!["gemini", "openai"].includes(kind)) throw new Error("Choose a provider API kind.");
    if (!/^https?:\/\/.+/i.test(baseUrl)) throw new Error("Enter a valid http(s) base URL.");
    if (firstLabel && !firstKey) throw new Error("Enter the first API key, or leave both key fields blank.");
    if (firstKey && !firstLabel) throw new Error("Enter a label for the first API key, or leave both key fields blank.");
    await api("POST", "/admin/api/providers", { slug, kind, base_url: baseUrl, enabled: true });
    clearSensitiveInputs();
    closeOverlays(true);
    await Promise.all([loadProviders(), loadModels(true)]);
    syncRoutingForm({ modelsRefreshed: true });
    if (firstKey) {
      try {
        await api("POST", "/admin/api/keys", { provider: slug, label: firstLabel, api_key: firstKey });
        showMessage("Provider and first key added.");
      } catch (e) {
        showMessage("Provider added, but the first key failed: " + e.message, "err");
      }
      await Promise.all([loadProviders(), loadProviderKeys(), loadModels(true)]);
      syncRoutingForm({ modelsRefreshed: true });
    } else {
      showMessage("Provider added.");
    }
  }));

  $("add-provider-key-btn").addEventListener("click", (ev) => run(ev.currentTarget, async () => {
    const provider = $("new-provider").value;
    const label = $("new-provider-label").value.trim();
    const apiKey = $("new-provider-key").value.trim();
    if (!enabledProviders().some((p) => p.slug === provider)) throw new Error("Choose an enabled provider.");
    if (!label || !apiKey) throw new Error("Enter provider, label, and API key.");
    await api("POST", "/admin/api/keys", { provider, label, api_key: apiKey });
    $("new-provider-label").value = "";
    $("new-provider-key").value = "";
    closeOverlays(true);
    showMessage("Provider key added.");
    await Promise.all([loadProviderKeys(), loadProviders(), loadModels(true)]);
    syncRoutingForm({ modelsRefreshed: true });
  }));

  $("add-user-key-btn").addEventListener("click", (ev) => run(ev.currentTarget, async () => {
    const label = $("new-user-label").value.trim();
    const custom = $("new-user-key").value.trim();
    if (!label) throw new Error("Enter a label for the client key.");
    const body = { label };
    if (custom) body.api_key = custom;
    const r = await api("POST", "/admin/api/user-keys", body);
    $("new-user-label").value = "";
    $("new-user-key").value = "";
    closeOverlays(true);
    if (r.api_key) {
      $("new-user-key-pre").textContent = r.api_key;
      $("new-user-key-box").classList.remove("hidden");
    }
    showMessage(r.notice || "Client key created.");
    await loadUserKeys();
  }));

  $("copy-user-key-btn").addEventListener("click", async () => {
    const key = $("new-user-key-pre").textContent;
    if (!key) return;
    try {
      await navigator.clipboard.writeText(key);
      showMessage("API key copied to clipboard.");
    } catch (_) {
      showMessage("Copy failed. Select and copy manually.", "err");
    }
  });
  $("dismiss-user-key-btn").addEventListener("click", () => {
    $("new-user-key-box").classList.add("hidden");
    $("new-user-key-pre").textContent = "";
  });

  // Resume session on load
  loadOverview().then(() => {
    setVisible(true);
    return loadAll(false, true, true);
  }).catch((e) => {
    setVisible(false);
    if (e.status !== 401) showMessage(e.message, "err");
  });
});