/* ==========================================================================
   Disaster Triage & Advisory — Minimal Streaming Frontend Controller
   Pure Vanilla ES6+ · Real-Time SSE Pipeline · Safe XSS-Escaped Rendering
   ========================================================================== */

(function () {
  "use strict";

  const THEME_STORAGE_KEY = "disaster-ui-theme";
  const HISTORY_STORAGE_KEY = "disaster_triage_history_v1";
  const MAX_HISTORY_ITEMS = 20;
  const MAX_TEXT_LENGTH = 5000;
  const WARN_TEXT_THRESHOLD = 4500;
  const DEFAULT_TOP_K = 3;
  const TIER_ORDER = ["Critical", "High", "Medium", "Low"];

  const TIER_META = {
    Critical: {
      thLabel: "วิกฤตสูงสุด",
      badgeClass: "tier-critical",
      barClass: "critical",
      description: "อันตรายถึงชีวิตหรือความเสียหายรุนแรงมาก — อพยพและติดต่อสายด่วนฉุกเฉินทันที",
    },
    High: {
      thLabel: "ความรุนแรงสูง",
      badgeClass: "tier-high",
      barClass: "high",
      description: "ความเสี่ยงสูงและเร่งด่วน — เตรียมอพยพ หลีกเลี่ยงพื้นที่เสี่ยง และติดตามประกาศทางการ",
    },
    Medium: {
      thLabel: "ความรุนแรงปานกลาง",
      badgeClass: "tier-medium",
      barClass: "medium",
      description: "ระดับปานกลาง เช่น ประสานงานช่วยเหลือหรือผลกระทบจำกัด — ติดตามคำแนะนำจากหน่วยงาน",
    },
    Low: {
      thLabel: "ความรุนแรงต่ำ",
      badgeClass: "tier-low",
      barClass: "low",
      description: "ข่าวสารทั่วไปหรือความเสี่ยงต่ำ ยังไม่พบสัญญาณอันตรายเร่งด่วน",
    },
  };

  const state = {
    examples: [],
    selectedExampleId: null,
    history: [],
    currentResult: null,
    currentMode: null,
    currentAdviceRaw: "",
    lastFailedMode: null,
    activeRequestId: 0,
    healthState: {
      faiss_loading: false,
      faiss_ready: false,
    },
    healthTimerId: null,
    abortController: null,
  };

  const dom = {};

  function cacheDom() {
    const ids = [
      "status-cluster",
      "status-svm",
      "status-svm-sr",
      "status-faiss",
      "status-faiss-sr",
      "status-gemini",
      "status-gemini-sr",
      "status-summary",
      "theme-toggle",
      "theme-icon-sun",
      "theme-icon-moon",
      "theme-label",
      "post-input",
      "char-count",
      "input-error",
      "input-error-text",
      "btn-retry-request",
      "btn-analyze",
      "btn-classify",
      "btn-clear",
      "examples-status",
      "examples-list",
      "history-details",
      "history-count",
      "history-list",
      "btn-clear-history",
      "pipeline-stepper",
      "pipeline-progress-fill",
      "step-svm",
      "step-svm-time",
      "step-faiss",
      "step-faiss-time",
      "step-gemini",
      "step-gemini-time",
      "empty-state",
      "results-container",
      "severity-card",
      "severity-badge",
      "severity-th-label",
      "latency-pill",
      "severity-explanation",
      "low-confidence-note",
      "low-confidence-text",
      "severity-override-note",
      "severity-override-title",
      "severity-override-reason",
      "score-bars",
      "upgrade-analyze-row",
      "btn-upgrade-analyze",
      "insights-card",
      "insights-source-pill",
      "insight-sentiment",
      "insight-emotion",
      "insight-intent",
      "insight-disaster",
      "insight-panic-value",
      "insight-panic-bar",
      "insight-entities",
      "emergency-section",
      "emergency-grid",
      "stream-pending-note",
      "stream-pending-text",
      "advice-section",
      "btn-copy-advice",
      "gemini-warning",
      "gemini-warning-title",
      "gemini-warning-detail",
      "btn-retry-advice",
      "advice-content",
      "docs-details",
      "docs-count-badge",
      "docs-list",
      "toast-container",
    ];

    for (const id of ids) {
      dom[id] = document.getElementById(id);
    }
  }

  /* ------------------------------------------------------------------------
     Utilities
     ------------------------------------------------------------------------ */

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function normalizeTier(tier) {
    if (tier && Object.prototype.hasOwnProperty.call(TIER_META, tier)) {
      return tier;
    }
    const lower = String(tier || "").toLowerCase();
    for (const key of TIER_ORDER) {
      if (key.toLowerCase() === lower) return key;
    }
    return "Low";
  }

  function formatLatency(ms) {
    if (typeof ms !== "number" || !Number.isFinite(ms)) return "—";
    return ms >= 1000 ? (ms / 1000).toFixed(2) + " s" : Math.round(ms) + " ms";
  }

  function formatTime(isoString) {
    try {
      const d = new Date(isoString);
      if (Number.isNaN(d.getTime())) return "";
      return d.toLocaleTimeString("th-TH", { hour: "2-digit", minute: "2-digit" });
    } catch {
      return "";
    }
  }

  function extractFilename(sourcePath) {
    if (!sourcePath) return "คู่มือรับมือภัยพิบัติ";
    const normalized = String(sourcePath).replace(/\\/g, "/");
    const parts = normalized.split("/");
    return parts[parts.length - 1] || normalized;
  }

  async function copyToClipboard(text) {
    const value = String(text ?? "");
    if (!value) return false;

    if (navigator.clipboard && window.isSecureContext) {
      try {
        await navigator.clipboard.writeText(value);
        return true;
      } catch {
        // Fallback below
      }
    }

    try {
      const ta = document.createElement("textarea");
      ta.value = value;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.top = "-9999px";
      ta.style.left = "-9999px";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return ok;
    } catch {
      return false;
    }
  }

  function showToast(message) {
    if (!dom["toast-container"]) return;
    const toast = document.createElement("div");
    toast.className = "toast";
    toast.textContent = message;
    dom["toast-container"].appendChild(toast);

    window.setTimeout(() => {
      if (toast.parentNode) toast.parentNode.removeChild(toast);
    }, 2000);
  }

  function revealElement(el) {
    if (!el) return;
    el.classList.remove("hidden", "card-reveal");
    // Force reflow so fade-up replays cleanly on fresh reveal
    void el.offsetWidth;
    el.classList.add("card-reveal");
  }

  function showInputError(message, options = {}) {
    const el = dom["input-error"];
    const textEl = dom["input-error-text"];
    const retryBtn = dom["btn-retry-request"];
    if (!el || !textEl) return;

    if (!message) {
      textEl.textContent = "";
      el.classList.add("hidden");
      if (retryBtn) retryBtn.classList.add("hidden");
      return;
    }

    textEl.textContent = message;
    el.classList.remove("hidden");
    if (retryBtn) {
      retryBtn.classList.toggle("hidden", !options.showRetry);
    }
  }

  /* ------------------------------------------------------------------------
     Safe XSS-Escaped Markdown Renderer
     ------------------------------------------------------------------------ */

  function formatInlineMarkdown(escapedText) {
    const codeSlots = [];
    let out = escapedText.replace(/`([^`\n]+)`/g, (_, code) => {
      const idx = codeSlots.length;
      codeSlots.push("<code>" + code + "</code>");
      return "\u0000CODE" + idx + "\u0000";
    });

    out = out.replace(/\*\*([^*\n]+(?:\*(?!\*)[^*\n]*)*)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,!?:;]|$)/g, "$1<em>$2</em>");
    out = out.replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => codeSlots[Number(idx)] || "");
    return out;
  }

  function renderSafeMarkdown(rawText) {
    const text = String(rawText ?? "").replace(/\r\n?/g, "\n").trim();
    if (!text) {
      return '<p class="muted-text">ไม่มีข้อความคำแนะนำเพิ่มเติม</p>';
    }

    const escapedLines = escapeHtml(text).split("\n");
    const html = [];
    let inUl = false;
    let inOl = false;
    let paragraphBuf = [];

    function flushParagraph() {
      if (paragraphBuf.length > 0) {
        html.push("<p>" + paragraphBuf.join("<br />") + "</p>");
        paragraphBuf = [];
      }
    }

    function closeLists() {
      if (inUl) {
        html.push("</ul>");
        inUl = false;
      }
      if (inOl) {
        html.push("</ol>");
        inOl = false;
      }
    }

    for (const rawLine of escapedLines) {
      const line = rawLine.trim();

      if (!line) {
        flushParagraph();
        closeLists();
        continue;
      }

      if (/^([-*_]){3,}$/.test(line)) {
        flushParagraph();
        closeLists();
        html.push("<hr />");
        continue;
      }

      const headingMatch = line.match(/^(#{1,4})\s+(.+)$/);
      if (headingMatch) {
        flushParagraph();
        closeLists();
        const level = headingMatch[1].length;
        html.push("<h" + level + ">" + formatInlineMarkdown(headingMatch[2]) + "</h" + level + ">");
        continue;
      }

      const quoteMatch = line.match(/^&gt;\s?(.*)$/);
      if (quoteMatch) {
        flushParagraph();
        closeLists();
        html.push("<blockquote>" + formatInlineMarkdown(quoteMatch[1]) + "</blockquote>");
        continue;
      }

      const ulMatch = line.match(/^[-*•]\s+(.+)$/);
      if (ulMatch) {
        flushParagraph();
        if (inOl) {
          html.push("</ol>");
          inOl = false;
        }
        if (!inUl) {
          html.push("<ul>");
          inUl = true;
        }
        html.push("<li>" + formatInlineMarkdown(ulMatch[1]) + "</li>");
        continue;
      }

      const olMatch = line.match(/^\d+[.)]\s+(.+)$/);
      if (olMatch) {
        flushParagraph();
        if (inUl) {
          html.push("</ul>");
          inUl = false;
        }
        if (!inOl) {
          html.push("<ol>");
          inOl = true;
        }
        html.push("<li>" + formatInlineMarkdown(olMatch[1]) + "</li>");
        continue;
      }

      closeLists();
      paragraphBuf.push(formatInlineMarkdown(line));
    }

    flushParagraph();
    closeLists();
    return html.join("\n");
  }

  /* ------------------------------------------------------------------------
     3-Step Pipeline Flow Stepper Helpers
     ------------------------------------------------------------------------ */

  function setStepState(stepKey, stepState, timeText, tooltip) {
    const itemEl = dom["step-" + stepKey];
    const timeEl = dom["step-" + stepKey + "-time"];
    if (itemEl) {
      itemEl.setAttribute("data-state", stepState);
      itemEl.title = tooltip || "";
    }
    if (timeEl && timeText !== undefined) {
      timeEl.textContent = timeText;
    }
  }

  function setPipelineProgress(percent, busy) {
    if (dom["pipeline-progress-fill"]) {
      dom["pipeline-progress-fill"].style.width = Math.max(0, Math.min(100, percent)) + "%";
    }
    if (dom["pipeline-stepper"] && busy !== undefined) {
      dom["pipeline-stepper"].setAttribute("aria-busy", busy ? "true" : "false");
    }
  }

  function resetPipelineIdle() {
    setStepState("svm", "idle", "พร้อม", "");
    setStepState("faiss", "idle", "รอ", "");
    setStepState("gemini", "idle", "รอ", "");
    setPipelineProgress(0, false);
  }

  function setPendingNote(text) {
    const noteEl = dom["stream-pending-note"];
    const textEl = dom["stream-pending-text"];
    if (!noteEl || !textEl) return;
    if (!text) {
      noteEl.classList.add("hidden");
      textEl.textContent = "";
      return;
    }
    textEl.textContent = text;
    noteEl.classList.remove("hidden");
  }

  function syncStepperFromResult(result, mode) {
    if (!result) {
      resetPipelineIdle();
      return;
    }

    const timings = result.stage_timings || {};
    const isAnalyze = mode === "analyze" || Object.prototype.hasOwnProperty.call(result, "advice");

    if (!isAnalyze) {
      setStepState("svm", "done", formatLatency(result.latency_ms), "");
      setStepState("faiss", "skipped", "ข้าม", "ประเมินระดับอย่างเดียว");
      setStepState("gemini", "skipped", "ข้าม", "ประเมินระดับอย่างเดียว");
      setPipelineProgress(33, false);
      return;
    }

    const svmMs = typeof timings.svm === "number" ? formatLatency(timings.svm) : "เสร็จสิ้น";
    const faissOk = result.faiss_ok !== false;
    const faissMs = typeof timings.faiss === "number" ? formatLatency(timings.faiss) : faissOk ? "เสร็จสิ้น" : "จำกัด";
    const geminiOk = result.gemini_ok !== false;
    const geminiMs = typeof timings.done === "number" ? formatLatency(timings.done) : geminiOk ? "เสร็จสิ้น" : "จำกัด";

    setStepState("svm", "done", svmMs, "");
    setStepState("faiss", faissOk ? "done" : "warn", faissMs, result.faiss_error || "");
    setStepState("gemini", geminiOk ? "done" : "warn", geminiMs, result.gemini_error || "");
    setPipelineProgress(100, false);
  }

  /* ------------------------------------------------------------------------
     Theme Management (Light default / Monochrome Dark)
     ------------------------------------------------------------------------ */

  function applyTheme(theme) {
    const resolved = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", resolved);

    if (dom["theme-toggle"]) {
      dom["theme-toggle"].setAttribute("aria-pressed", resolved === "dark" ? "true" : "false");
    }

    if (dom["theme-icon-sun"] && dom["theme-icon-moon"] && dom["theme-label"]) {
      const isDark = resolved === "dark";
      dom["theme-icon-sun"].classList.toggle("hidden", !isDark);
      dom["theme-icon-moon"].classList.toggle("hidden", isDark);
      dom["theme-label"].textContent = isDark ? "Light" : "Dark";
    }

    try {
      localStorage.setItem(THEME_STORAGE_KEY, resolved);
    } catch {
      // Ignore storage failures
    }
  }

  function initTheme() {
    const current = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
    applyTheme(current);

    if (dom["theme-toggle"]) {
      dom["theme-toggle"].addEventListener("click", () => {
        const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
        applyTheme(next);
      });
    }
  }

  /* ------------------------------------------------------------------------
     Health Polling (GET /api/health)
     ------------------------------------------------------------------------ */

  function setStatusDot(el, variant, tooltip, srEl, srText) {
    if (!el) return;
    el.classList.remove("status-ok", "status-warn", "status-error", "status-idle");
    el.classList.add("status-" + variant);
    if (tooltip) el.title = tooltip;
    if (srEl && srText !== undefined) srEl.textContent = srText;
  }

  function updateStatusSummary() {
    const items = [dom["status-svm"], dom["status-faiss"], dom["status-gemini"]].filter(Boolean);
    const has = (cls) => items.some((el) => el.classList.contains(cls));
    let label = "พร้อมใช้งาน";
    if (dom["status-svm"] && dom["status-svm"].classList.contains("status-error")) {
      label = "ออฟไลน์";
    } else if (has("status-error") || has("status-warn")) {
      label = "ใช้งานได้บางส่วน";
    }
    if (dom["status-summary"]) dom["status-summary"].textContent = label;
    if (dom["status-cluster"]) {
      dom["status-cluster"].title =
        items.map((el) => el.title).filter(Boolean).join("\n") + "\n(คลิกเพื่อตรวจสอบใหม่)";
    }
  }

  async function pollHealth(manual = false) {
    if (state.healthTimerId) {
      window.clearTimeout(state.healthTimerId);
      state.healthTimerId = null;
    }

    let nextIntervalMs = 20000;

    try {
      const resp = await fetch("/api/health", { cache: "no-store" });
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const data = await resp.json();

      state.healthState.faiss_loading = Boolean(data.faiss_loading);
      state.healthState.faiss_ready = Boolean(data.faiss_ready);

      setStatusDot(
        dom["status-svm"],
        data.svm_ready ? "ok" : "error",
        data.svm_ready ? "ตัวประเมินระดับ: พร้อม" : "ตัวประเมินระดับ: ไม่พร้อม",
        dom["status-svm-sr"],
        data.svm_ready ? "พร้อมใช้งาน" : "ไม่พร้อมใช้งาน"
      );

      if (data.faiss_ready) {
        setStatusDot(dom["status-faiss"], "ok", "คลังคู่มือ: พร้อม", dom["status-faiss-sr"], "พร้อมใช้งาน");
      } else if (data.faiss_loading) {
        setStatusDot(dom["status-faiss"], "warn", "คลังคู่มือ: กำลังโหลด...", dom["status-faiss-sr"], "กำลังโหลดดัชนี");
        nextIntervalMs = 2500;
      } else if (data.faiss_error) {
        setStatusDot(dom["status-faiss"], "error", "คลังคู่มือ: " + String(data.faiss_error), dom["status-faiss-sr"], "เกิดข้อผิดพลาด");
      } else {
        setStatusDot(dom["status-faiss"], "idle", "คลังคู่มือ: โหลดเมื่อใช้งาน", dom["status-faiss-sr"], "พร้อมโหลดเมื่อใช้งาน");
      }

      const modelSuffix = data.model_name ? " (" + data.model_name + ")" : "";
      setStatusDot(
        dom["status-gemini"],
        data.gemini_configured ? "ok" : "warn",
        data.gemini_configured
          ? "ผู้ช่วยสรุปคำแนะนำ: พร้อม" + modelSuffix
          : "ผู้ช่วยสรุปคำแนะนำ: ยังไม่ได้ตั้งค่า API Key" + modelSuffix,
        dom["status-gemini-sr"],
        data.gemini_configured ? "พร้อมใช้งาน" : "ยังไม่ได้ตั้งค่า API Key"
      );

      updateStatusSummary();
      if (manual) showToast("อัปเดตสถานะระบบแล้ว");
    } catch {
      state.healthState.faiss_loading = false;
      state.healthState.faiss_ready = false;
      setStatusDot(dom["status-svm"], "error", "ไม่สามารถเชื่อมต่อ /api/health", dom["status-svm-sr"], "ออฟไลน์");
      setStatusDot(dom["status-faiss"], "error", "ไม่สามารถเชื่อมต่อ /api/health", dom["status-faiss-sr"], "ออฟไลน์");
      setStatusDot(dom["status-gemini"], "error", "ไม่สามารถเชื่อมต่อ /api/health", dom["status-gemini-sr"], "ออฟไลน์");
      nextIntervalMs = 8000;
      updateStatusSummary();
      if (manual) showToast("ไม่สามารถเชื่อมต่อเซิร์ฟเวอร์ได้");
    } finally {
      state.healthTimerId = window.setTimeout(() => pollHealth(false), nextIntervalMs);
    }
  }

  /* ------------------------------------------------------------------------
     Examples (GET /api/examples)
     ------------------------------------------------------------------------ */

  async function loadExamples() {
    try {
      const resp = await fetch("/api/examples", { cache: "no-store" });
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const data = await resp.json();
      state.examples = Array.isArray(data.examples) ? data.examples : [];

      if (dom["examples-status"]) {
        dom["examples-status"].classList.toggle("hidden", state.examples.length > 0);
        if (state.examples.length === 0) {
          dom["examples-status"].textContent = "ไม่มีตัวอย่างข้อความ";
        }
      }
      renderExamples();
    } catch {
      if (dom["examples-status"]) {
        dom["examples-status"].textContent = "ไม่สามารถโหลดตัวอย่างข้อความได้";
        dom["examples-status"].classList.remove("hidden");
      }
    }
  }

  function renderExamples() {
    const container = dom["examples-list"];
    if (!container) return;
    container.innerHTML = "";

    // Thai examples first; show a few and keep the rest behind one chip.
    const VISIBLE_EXAMPLES = 4;
    const ordered = state.examples
      .slice()
      .sort((a, b) => (a.lang === "EN" ? 1 : 0) - (b.lang === "EN" ? 1 : 0));
    const shown = state.showAllExamples ? ordered : ordered.slice(0, VISIBLE_EXAMPLES);

    for (const ex of shown) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "example-btn" + (state.selectedExampleId === ex.id ? " is-active" : "");
      const lang = ex.lang === "EN" ? "EN" : "TH";
      btn.innerHTML =
        escapeHtml(ex.title || "ตัวอย่าง") +
        '<span class="example-lang">' + escapeHtml(lang) + "</span>";

      btn.addEventListener("click", () => {
        state.selectedExampleId = ex.id;
        if (dom["post-input"]) {
          dom["post-input"].value = ex.text || "";
          updateCharCount();
          dom["post-input"].focus();
        }
        state.lastFailedMode = null;
        showInputError("");
        renderExamples();
      });

      container.appendChild(btn);
    }

    if (!state.showAllExamples && ordered.length > VISIBLE_EXAMPLES) {
      const more = document.createElement("button");
      more.type = "button";
      more.className = "example-btn example-more";
      more.textContent = "+" + (ordered.length - VISIBLE_EXAMPLES);
      more.title = "แสดงตัวอย่างทั้งหมด";
      more.addEventListener("click", () => {
        state.showAllExamples = true;
        renderExamples();
      });
      container.appendChild(more);
    }
  }

  /* ------------------------------------------------------------------------
     History (localStorage)
     ------------------------------------------------------------------------ */

  function loadHistory() {
    try {
      const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed.slice(0, MAX_HISTORY_ITEMS) : [];
    } catch {
      return [];
    }
  }

  function saveHistory() {
    try {
      localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(state.history.slice(0, MAX_HISTORY_ITEMS)));
    } catch {
      // Ignore storage failures
    }
  }

  function addHistoryItem(text, mode, result) {
    const entry = {
      id: Date.now() + "-" + Math.random().toString(36).slice(2, 7),
      text,
      mode,
      timestamp: new Date().toISOString(),
      result,
    };
    state.history = [entry, ...state.history].slice(0, MAX_HISTORY_ITEMS);
    saveHistory();
    renderHistory();
  }

  function renderHistory() {
    const list = dom["history-list"];
    const countEl = dom["history-count"];
    const clearBtn = dom["btn-clear-history"];

    if (countEl) countEl.textContent = String(state.history.length);
    if (clearBtn) clearBtn.classList.toggle("hidden", state.history.length === 0);
    if (!list) return;

    list.innerHTML = "";

    if (state.history.length === 0) {
      const empty = document.createElement("div");
      empty.className = "history-empty";
      empty.textContent = "ยังไม่มีประวัติการวิเคราะห์";
      list.appendChild(empty);
      return;
    }

    for (const item of state.history) {
      const tier = normalizeTier(item.result && item.result.severity);
      const meta = TIER_META[tier];

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "history-item";
      btn.innerHTML =
        '<span class="history-snippet">' + escapeHtml(item.text || "") + "</span>" +
        '<span class="history-meta">' +
        '<span class="tier-badge tier-badge-xs ' + meta.badgeClass + '">' + escapeHtml(tier) + "</span>" +
        "<span>" + escapeHtml(formatTime(item.timestamp)) + "</span>" +
        "</span>";

      btn.addEventListener("click", () => {
        cancelInFlightRequest({ restoreView: false });
        if (dom["post-input"]) {
          dom["post-input"].value = item.text || "";
          updateCharCount();
        }
        state.lastFailedMode = null;
        showInputError("");
        renderFullResult(item.result, item.mode);
      });

      list.appendChild(btn);
    }
  }

  /* ------------------------------------------------------------------------
     Request Cancellation & Stage Containers
     ------------------------------------------------------------------------ */

  function hideAllResultCards() {
    if (dom["severity-card"]) dom["severity-card"].classList.add("hidden");
    if (dom["insights-card"]) dom["insights-card"].classList.add("hidden");
    if (dom["emergency-section"]) dom["emergency-section"].classList.add("hidden");
    if (dom["advice-section"]) dom["advice-section"].classList.add("hidden");
    if (dom["docs-details"]) dom["docs-details"].classList.add("hidden");
    if (dom["upgrade-analyze-row"]) dom["upgrade-analyze-row"].classList.add("hidden");
    setPendingNote("");
  }

  function restoreIdleOrResultView() {
    setPendingNote("");
    if (state.currentResult) {
      renderFullResult(state.currentResult, state.currentMode || "analyze");
    } else {
      hideAllResultCards();
      if (dom["results-container"]) dom["results-container"].classList.add("hidden");
      if (dom["empty-state"]) dom["empty-state"].classList.remove("hidden");
      if (dom["pipeline-stepper"]) dom["pipeline-stepper"].classList.add("hidden");
      resetPipelineIdle();
    }
  }

  function cancelInFlightRequest(options = { restoreView: true }) {
    const hadInFlight = Boolean(state.abortController);
    state.activeRequestId += 1;

    if (state.abortController) {
      state.abortController.abort();
      state.abortController = null;
    }

    setPipelineProgress(0, false);
    setPendingNote("");
    if (options.restoreView) {
      restoreIdleOrResultView();
    }
    return hadInFlight;
  }

  /* ------------------------------------------------------------------------
     API Requests: Streaming /api/analyze/stream, Fallback /api/analyze, /api/classify
     ------------------------------------------------------------------------ */

  async function extractApiError(response) {
    try {
      const payload = await response.json();
      if (typeof payload.detail === "string") return payload.detail;
      if (Array.isArray(payload.detail) && payload.detail.length > 0) {
        return payload.detail.map((d) => d.msg || JSON.stringify(d)).join("; ");
      }
      if (typeof payload.error === "string") return payload.error;
    } catch {
      // Ignore parse error
    }
    return "เกิดข้อผิดพลาดจากเซิร์ฟเวอร์ (HTTP " + response.status + ")";
  }

  async function readSseStream(response, onEvent, isCancelled) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    function processBlock(block) {
      const lines = block.split(/\r?\n/);
      const dataParts = [];
      for (const line of lines) {
        if (line.startsWith("data:")) {
          dataParts.push(line.slice(5).trimStart());
        }
      }
      if (dataParts.length === 0) return;
      const payloadStr = dataParts.join("\n").trim();
      if (!payloadStr) return;
      let parsed;
      try {
        parsed = JSON.parse(payloadStr);
      } catch {
        // Ignore malformed chunk
        return;
      }
      onEvent(parsed);
    }

    try {
      while (true) {
        if (isCancelled()) {
          try {
            await reader.cancel();
          } catch {
            // Ignore cancel error
          }
          return;
        }

        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const blocks = buffer.split(/\r?\n\r?\n/);
        buffer = blocks.pop() || "";

        for (const block of blocks) {
          if (isCancelled()) return;
          processBlock(block);
        }
      }

      buffer += decoder.decode();
      if (buffer.trim() && !isCancelled()) {
        processBlock(buffer);
      }
    } finally {
      reader.releaseLock();
    }
  }

  async function runAnalyzeFallback(rawText, requestId, controller) {
    setPendingNote("กำลังวิเคราะห์ข้อความ ค้นหาคู่มือ และสรุปคำแนะนำ...");
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: rawText, k: DEFAULT_TOP_K }),
      signal: controller.signal,
    });

    if (!response.ok) {
      throw new Error(await extractApiError(response));
    }

    const data = await response.json();
    if (requestId !== state.activeRequestId || controller.signal.aborted) {
      return;
    }

    state.abortController = null;
    setPendingNote("");
    renderFullResult(data, "analyze");
    addHistoryItem(rawText, "analyze", data);
    pollHealth(false);
  }

  async function runAnalyzeStream(rawText, requestId, controller) {
    setStepState("svm", "active", "กำลังประเมิน...", "");
    setStepState("faiss", "idle", "รอ", "");
    setStepState("gemini", "idle", "รอ", "");
    setPipelineProgress(16, true);
    setPendingNote("กำลังประเมินระดับความรุนแรง...");

    const response = await fetch("/api/analyze/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ text: rawText, k: DEFAULT_TOP_K }),
      signal: controller.signal,
    });

    if (response.status === 404 || response.status === 405) {
      await runAnalyzeFallback(rawText, requestId, controller);
      return;
    }

    if (!response.ok) {
      throw new Error(await extractApiError(response));
    }

    if (!response.body || typeof response.body.getReader !== "function") {
      await runAnalyzeFallback(rawText, requestId, controller);
      return;
    }

    const assembled = {
      stage_timings: {},
    };
    let receivedDone = false;
    let receivedStreamError = false;
    let lastProgress = 16;

    const isCancelled = () => requestId !== state.activeRequestId || controller.signal.aborted;

    await readSseStream(
      response,
      (evt) => {
        if (isCancelled() || !evt || typeof evt !== "object") return;

        if (evt.stage === "svm") {
          assembled.svm_severity = evt.severity;
          assembled.severity = evt.severity;
          assembled.cleaned_text = evt.cleaned_text;
          assembled.decision_scores = evt.decision_scores;
          assembled.probabilities = evt.probabilities;
          assembled.matched_features = evt.matched_features || null;
          assembled.low_confidence = Boolean(evt.low_confidence);
          assembled.model_severity = evt.model_severity || evt.severity;
          assembled.rule_override = Boolean(evt.rule_override);
          assembled.matched_keywords = evt.matched_keywords || [];
          assembled.input_warnings = evt.input_warnings || [];
          assembled.severity_overridden = false;
          assembled.override_reason = "";
          assembled.nlp_insights = evt.nlp_insights || null;
          assembled.emergency_contacts = evt.emergency_contacts || [];
          assembled.latency_ms = evt.stage_ms;
          assembled.stage_timings.svm = evt.stage_ms;

          const isWarmingFaiss = state.healthState.faiss_loading === true;
          lastProgress = 50;
          setStepState("svm", "done", formatLatency(evt.stage_ms), "");
          setStepState("faiss", "active", isWarmingFaiss ? "กำลังโหลดดัชนี..." : "กำลังค้นหา...", "");
          setPipelineProgress(lastProgress, true);

          renderSeverityBlock(assembled, true, { isStreamingPending: true });
          renderInsightsCard(assembled.nlp_insights);
          renderEmergencyContacts(assembled.emergency_contacts);
          setPendingNote(
            isWarmingFaiss
              ? "กำลังเปิดคลังคู่มือครั้งแรกและค้นหา..."
              : "กำลังค้นหาคู่มือที่เกี่ยวข้อง..."
          );
        } else if (evt.stage === "faiss") {
          assembled.retrieved_docs = evt.retrieved_docs || [];
          assembled.faiss_ok = evt.faiss_ok !== false;
          assembled.faiss_error = evt.faiss_error || null;
          assembled.stage_timings.faiss = evt.stage_ms;

          lastProgress = 82;
          setStepState(
            "faiss",
            assembled.faiss_ok ? "done" : "warn",
            formatLatency(evt.stage_ms),
            assembled.faiss_error || ""
          );
          setStepState("gemini", "active", "กำลังสรุป...", "");
          setPipelineProgress(lastProgress, true);

          renderManualDocs(assembled.retrieved_docs);
          setPendingNote("กำลังสรุปสิ่งที่ควรทำ...");
        } else if (evt.stage === "done") {
          receivedDone = true;
          const prevContactsCount = Array.isArray(assembled.emergency_contacts)
            ? assembled.emergency_contacts.length
            : 0;

          assembled.svm_severity = evt.svm_severity || assembled.svm_severity || assembled.severity;
          if (evt.severity) {
            assembled.severity = evt.severity;
          }
          assembled.severity_overridden = Boolean(evt.severity_overridden);
          assembled.override_reason = String(evt.override_reason || "");
          if (evt.nlp_insights && typeof evt.nlp_insights === "object") {
            assembled.nlp_insights = evt.nlp_insights;
          }
          if (Array.isArray(evt.emergency_contacts)) {
            assembled.emergency_contacts = evt.emergency_contacts;
          }
          assembled.advice = evt.advice || "";
          assembled.advice_guard_notes = evt.advice_guard_notes || [];
          assembled.severity_guard_note = evt.severity_guard_note || null;
          assembled.pii_redacted = evt.pii_redacted || [];
          assembled.gemini_ok = evt.gemini_ok !== false;
          assembled.gemini_error = evt.gemini_error || null;
          assembled.latency_ms = typeof evt.latency_ms === "number" ? evt.latency_ms : assembled.latency_ms;
          assembled.stage_timings.done = evt.stage_ms;

          lastProgress = 100;
          setStepState(
            "gemini",
            assembled.gemini_ok ? "done" : "warn",
            formatLatency(evt.stage_ms),
            assembled.gemini_error || ""
          );
          setPipelineProgress(100, false);
          setPendingNote("");

          updateSeverityHeroHeader(assembled);
          renderSeverityNotices(assembled, { isAnalyze: true, isStreamingPending: false });
          renderInsightsCard(assembled.nlp_insights);

          const nextContactsCount = Array.isArray(assembled.emergency_contacts)
            ? assembled.emergency_contacts.length
            : 0;
          if (assembled.severity_overridden || nextContactsCount !== prevContactsCount) {
            renderEmergencyContacts(assembled.emergency_contacts);
          }

          renderAdviceBlock(assembled);
          if (
            !assembled.gemini_ok &&
            Array.isArray(assembled.retrieved_docs) &&
            assembled.retrieved_docs.length > 0 &&
            dom["docs-details"]
          ) {
            dom["docs-details"].open = true;
          }

          state.currentResult = assembled;
          state.currentMode = "analyze";
          addHistoryItem(rawText, "analyze", assembled);
          pollHealth(false);
        } else if (evt.stage === "error") {
          receivedStreamError = true;
          const detail = String(evt.detail || "เกิดข้อผิดพลาดระหว่างประมวลผล");
          for (const stepKey of ["svm", "faiss", "gemini"]) {
            const el = dom["step-" + stepKey];
            const cur = el ? el.getAttribute("data-state") : "";
            if (cur === "active" || cur === "idle") {
              setStepState(stepKey, "warn", "เกิดข้อผิดพลาด", detail);
            }
          }
          setPipelineProgress(lastProgress, false);
          setPendingNote("");
          state.lastFailedMode = "analyze";
          if (assembled.severity) {
            renderSeverityNotices(assembled, { isAnalyze: true, isStreamingPending: false });
          } else {
            restoreIdleOrResultView();
          }
          showInputError("เกิดข้อผิดพลาดระหว่างประมวลผล: " + detail, { showRetry: true });
        }
      },
      isCancelled
    );

    if (!isCancelled()) {
      state.abortController = null;
      setPendingNote("");

      if (receivedStreamError) {
        return;
      }

      if (!receivedDone) {
        // Premature SSE EOF: stop active spinners and surface explicit retryable error
        for (const stepKey of ["svm", "faiss", "gemini"]) {
          const el = dom["step-" + stepKey];
          const cur = el ? el.getAttribute("data-state") : "";
          if (cur === "active" || cur === "idle") {
            setStepState(stepKey, "warn", "ขาดการเชื่อมต่อ", "การเชื่อมต่อสตรีมถูกตัดก่อนเสร็จสมบูรณ์");
          }
        }
        setPipelineProgress(lastProgress, false);
        state.lastFailedMode = "analyze";
        if (assembled.severity) {
          renderSeverityNotices(assembled, { isAnalyze: true, isStreamingPending: false });
        } else {
          restoreIdleOrResultView();
        }
        showInputError("การเชื่อมต่อสตรีมถูกตัดก่อนได้รับผลลัพธ์ครบถ้วน — กรุณากดลองใหม่", { showRetry: true });
        return;
      }

      setPipelineProgress(100, false);
    }
  }

  async function runClassify(rawText, requestId, controller) {
    setStepState("svm", "active", "กำลังประเมิน...", "");
    setStepState("faiss", "skipped", "ข้าม", "ประเมินระดับอย่างเดียว");
    setStepState("gemini", "skipped", "ข้าม", "ประเมินระดับอย่างเดียว");
    setPipelineProgress(16, true);
    setPendingNote("กำลังประเมินระดับความรุนแรง...");

    const response = await fetch("/api/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: rawText }),
      signal: controller.signal,
    });

    if (!response.ok) {
      throw new Error(await extractApiError(response));
    }

    const data = await response.json();
    if (requestId !== state.activeRequestId || controller.signal.aborted) {
      return;
    }

    state.abortController = null;
    setPendingNote("");
    renderFullResult(data, "classify");
    addHistoryItem(rawText, "classify", data);
  }

  async function runRequest(mode) {
    const rawText = dom["post-input"] ? dom["post-input"].value.trim() : "";
    if (!rawText) {
      state.lastFailedMode = null;
      showInputError("กรุณาป้อนข้อความรายงานสถานการณ์ก่อนเริ่มวิเคราะห์");
      if (dom["post-input"]) dom["post-input"].focus();
      return;
    }

    if (rawText.length > MAX_TEXT_LENGTH) {
      state.lastFailedMode = null;
      showInputError(
        "ข้อความยาวเกิน " + MAX_TEXT_LENGTH.toLocaleString("th-TH") + " ตัวอักษร กรุณาย่อข้อความก่อนเริ่มวิเคราะห์"
      );
      if (dom["post-input"]) dom["post-input"].focus();
      return;
    }

    cancelInFlightRequest({ restoreView: false });
    const requestId = state.activeRequestId;
    const controller = new AbortController();
    state.abortController = controller;
    state.lastFailedMode = null;

    showInputError("");
    if (dom["empty-state"]) dom["empty-state"].classList.add("hidden");
    if (dom["pipeline-stepper"]) dom["pipeline-stepper"].classList.remove("hidden");
    if (dom["results-container"]) dom["results-container"].classList.remove("hidden");
    hideAllResultCards();

    try {
      if (mode === "classify") {
        await runClassify(rawText, requestId, controller);
      } else {
        await runAnalyzeStream(rawText, requestId, controller);
      }
    } catch (err) {
      if ((err && err.name === "AbortError") || requestId !== state.activeRequestId) {
        return;
      }

      state.abortController = null;
      state.lastFailedMode = mode;
      setPendingNote("");
      restoreIdleOrResultView();

      showInputError(
        err && err.message ? err.message : "ไม่สามารถเชื่อมต่อ API ได้ กรุณาลองใหม่อีกครั้ง",
        { showRetry: true }
      );
    }
  }

  /* ------------------------------------------------------------------------
     Result Rendering
     ------------------------------------------------------------------------ */

  function renderFullResult(data, mode) {
    if (!data) return;
    state.currentResult = data;
    state.currentMode = mode;

    if (dom["empty-state"]) dom["empty-state"].classList.add("hidden");
    if (dom["results-container"]) dom["results-container"].classList.remove("hidden");
    setPendingNote("");

    const isAnalyze = mode === "analyze" || Object.prototype.hasOwnProperty.call(data, "advice");
    syncStepperFromResult(data, isAnalyze ? "analyze" : "classify");

    renderSeverityBlock(data, isAnalyze);
    renderInsightsCard(data.nlp_insights);
    renderEmergencyContacts(data.emergency_contacts);

    if (isAnalyze) {
      renderAdviceBlock(data);
      renderManualDocs(data.retrieved_docs);
      if (
        data.gemini_ok === false &&
        Array.isArray(data.retrieved_docs) &&
        data.retrieved_docs.length > 0 &&
        dom["docs-details"]
      ) {
        dom["docs-details"].open = true;
      }
    } else {
      if (dom["advice-section"]) dom["advice-section"].classList.add("hidden");
      if (dom["docs-details"]) dom["docs-details"].classList.add("hidden");
    }
  }

  function renderInsightsCard(insights) {
    const card = dom["insights-card"];
    if (!card) return;
    if (!insights || typeof insights !== "object") {
      card.classList.add("hidden");
      return;
    }

    const srcPill = dom["insights-source-pill"];
    if (srcPill) {
      const isHybrid = insights.source === "hybrid";
      srcPill.textContent = isHybrid ? "ตรวจซ้ำด้วย Gemini แล้ว" : "วิเคราะห์เบื้องต้น (Local)";
      srcPill.classList.toggle("is-hybrid", isHybrid);
    }

    const sent = insights.sentiment || {};
    const sentEl = dom["insight-sentiment"];
    if (sentEl) {
      const label = String(sent.label || "Neutral");
      const thLabel = String(sent.th_label || label);
      const score = typeof sent.score === "number" ? " (" + (sent.score >= 0 ? "+" : "") + sent.score.toFixed(2) + ")" : "";
      sentEl.textContent = thLabel + score;
      sentEl.className = "insight-pill sent-" + label.toLowerCase();
    }

    const emo = insights.emotion || {};
    if (dom["insight-emotion"]) {
      dom["insight-emotion"].textContent = String(emo.th_label || emo.label || "—");
    }

    const intent = insights.intent || {};
    if (dom["insight-intent"]) {
      dom["insight-intent"].textContent = String(intent.th_label || intent.code || "—");
    }

    const dtype = insights.disaster_type || {};
    if (dom["insight-disaster"]) {
      dom["insight-disaster"].textContent = String(dtype.th_label || dtype.code || "—");
    }

    const panic = Math.max(0, Math.min(100, Number(emo.panic_score) || 0));
    if (dom["insight-panic-value"]) {
      dom["insight-panic-value"].textContent = panic + "%";
    }
    if (dom["insight-panic-bar"]) {
      dom["insight-panic-bar"].style.width = panic + "%";
      let panicClass = "panic-low";
      if (panic >= 70) panicClass = "panic-high";
      else if (panic >= 45) panicClass = "panic-mid";
      else if (panic >= 25) panicClass = "panic-mild";
      dom["insight-panic-bar"].className = "panic-fill " + panicClass;
    }

    const entEl = dom["insight-entities"];
    if (entEl) {
      const entities = insights.entities || {};
      const groups = [
        { key: "locations", prefix: "สถานที่" },
        { key: "vulnerable_groups", prefix: "กลุ่มเปราะบาง" },
        { key: "needs", prefix: "ความต้องการ" },
      ];
      const tags = [];
      for (const g of groups) {
        const vals = Array.isArray(entities[g.key]) ? entities[g.key] : [];
        for (const v of vals) {
          tags.push(
            '<span class="entity-tag"><strong>' +
              escapeHtml(g.prefix) +
              ":</strong> " +
              escapeHtml(v) +
              "</span>"
          );
        }
      }
      if (tags.length > 0) {
        entEl.innerHTML = tags.join("");
        entEl.classList.remove("hidden");
      } else {
        entEl.innerHTML = "";
        entEl.classList.add("hidden");
      }
    }

    revealElement(card);
  }

  function updateSeverityHeroHeader(data) {
    const tier = normalizeTier(data.severity);
    const meta = TIER_META[tier];

    if (dom["severity-badge"]) {
      dom["severity-badge"].className = "tier-badge " + meta.badgeClass;
      dom["severity-badge"].textContent = tier;
    }

    if (dom["severity-th-label"]) {
      dom["severity-th-label"].textContent = meta.thLabel;
    }

    if (dom["severity-card"]) {
      dom["severity-card"].setAttribute("data-tier", tier);
    }

    if (dom["latency-pill"]) {
      dom["latency-pill"].textContent = formatLatency(data.latency_ms);
    }

    if (dom["severity-explanation"]) {
      dom["severity-explanation"].textContent = meta.description;
    }
  }

  function renderSeverityNotices(data, options = {}) {
    const oovEl = dom["low-confidence-note"];
    const oovTextEl = dom["low-confidence-text"];
    const overrideEl = dom["severity-override-note"];
    const overrideTitleEl = dom["severity-override-title"];
    const overrideReasonEl = dom["severity-override-reason"];

    const verifiedTier = normalizeTier(data.severity);
    const svmTier = data.svm_severity ? normalizeTier(data.svm_severity) : verifiedTier;
    const isOverridden = Boolean(data.severity_overridden) && verifiedTier !== svmTier;

    if (overrideEl && overrideTitleEl && overrideReasonEl) {
      if (isOverridden) {
        overrideTitleEl.textContent = "ผู้ช่วยตรวจซ้ำและปรับระดับ: " + svmTier + " → " + verifiedTier;
        const reason = String(data.override_reason || "").trim();
        overrideReasonEl.textContent = reason;
        overrideReasonEl.classList.toggle("hidden", !reason);
        overrideEl.classList.remove("hidden");
      } else if (data.rule_override && data.model_severity && normalizeTier(data.model_severity) !== verifiedTier) {
        overrideTitleEl.textContent =
          "ยกระดับเพื่อความปลอดภัย: " + normalizeTier(data.model_severity) + " → " + verifiedTier;
        const kws = Array.isArray(data.matched_keywords) ? data.matched_keywords.slice(0, 5) : [];
        overrideReasonEl.textContent = kws.length ? "พบคำบ่งชี้อันตราย: " + kws.join(", ") : "";
        overrideReasonEl.classList.toggle("hidden", kws.length === 0);
        overrideEl.classList.remove("hidden");
      } else {
        overrideEl.classList.add("hidden");
        overrideTitleEl.textContent = "";
        overrideReasonEl.textContent = "";
      }
    }

    if (oovEl && oovTextEl) {
      if (data.low_confidence === true) {
        let suffix = "กด วิเคราะห์ เพื่อให้ผู้ช่วยตรวจซ้ำ";
        if (options.isStreamingPending) {
          suffix = "กำลังให้ผู้ช่วยตรวจซ้ำ...";
        } else if (isOverridden) {
          suffix = "ผู้ช่วยตรวจซ้ำและปรับระดับแล้ว";
        } else if (options.isAnalyze && data.gemini_ok !== false) {
          suffix = "ผู้ช่วยตรวจซ้ำแล้ว";
        }
        const inputWarnings = Array.isArray(data.input_warnings) ? data.input_warnings : [];
        oovTextEl.textContent =
          (inputWarnings.length ? inputWarnings.join(" · ") + " — " : "") +
          "ระบบไม่ค่อยมั่นใจกับข้อความนี้ — " + suffix;
        oovEl.classList.remove("hidden");
      } else {
        oovEl.classList.add("hidden");
        oovTextEl.textContent = "";
      }
    }
  }

  function findTopSvmTier(data) {
    const probs = data && data.probabilities && typeof data.probabilities === "object" ? data.probabilities : null;
    if (probs) {
      let bestTier = null;
      let bestVal = -Infinity;
      for (const tierName of TIER_ORDER) {
        const val = typeof probs[tierName] === "number" ? probs[tierName] : -Infinity;
        if (val > bestVal) {
          bestVal = val;
          bestTier = tierName;
        }
      }
      if (bestTier && bestVal > -Infinity) return bestTier;
    }
    return normalizeTier((data && (data.svm_severity || data.severity)) || "Low");
  }

  function renderSeverityBlock(data, isAnalyze, options = {}) {
    const topSvmTier = findTopSvmTier(data);

    updateSeverityHeroHeader(data);
    renderSeverityNotices(data, {
      isAnalyze,
      isStreamingPending: Boolean(options.isStreamingPending),
    });

    if (dom["upgrade-analyze-row"]) {
      dom["upgrade-analyze-row"].classList.toggle("hidden", isAnalyze);
    }

    const barsEl = dom["score-bars"];
    if (barsEl) {
      barsEl.innerHTML = "";
      const probs = data.probabilities && typeof data.probabilities === "object" ? data.probabilities : {};
      const barTargets = [];

      for (const tierName of TIER_ORDER) {
        const info = TIER_META[tierName];
        const raw = typeof probs[tierName] === "number" ? probs[tierName] : 0;
        const pct = (Math.max(0, Math.min(1, raw)) * 100).toFixed(1);

        const row = document.createElement("div");
        row.className = "score-row" + (tierName === topSvmTier ? " is-top" : "");
        row.innerHTML =
          '<span class="score-label">' + escapeHtml(tierName) + "</span>" +
          '<div class="score-track" role="progressbar" aria-label="' + escapeHtml(tierName) + '" aria-valuenow="' + pct + '" aria-valuemin="0" aria-valuemax="100">' +
          '<div class="score-bar ' + info.barClass + '" style="width: 0%"></div>' +
          "</div>" +
          '<span class="score-pct">' + pct + "%</span>";

        const fillEl = row.querySelector(".score-bar");
        if (fillEl) barTargets.push({ el: fillEl, pct });
        barsEl.appendChild(row);
      }

      // Trigger smooth bar width fill on next paint
      window.requestAnimationFrame(() => {
        for (const target of barTargets) {
          target.el.style.width = target.pct + "%";
        }
      });
    }

    revealElement(dom["severity-card"]);
  }

  function renderEmergencyContacts(contacts) {
    const section = dom["emergency-section"];
    const grid = dom["emergency-grid"];
    if (!section || !grid) return;

    const list = Array.isArray(contacts) ? contacts : [];
    if (list.length === 0) {
      section.classList.add("hidden");
      grid.innerHTML = "";
      return;
    }

    grid.innerHTML = "";

    for (const contact of list) {
      const number = String(contact.number || "").trim();
      const name = String(contact.name || "").trim();

      const tile = document.createElement("button");
      tile.type = "button";
      tile.className = "hotline-tile";
      tile.setAttribute("aria-label", "คัดลอกหมายเลข " + number + " " + name);
      tile.innerHTML =
        '<div class="hotline-info">' +
        '<div class="hotline-number">' + escapeHtml(number) + "</div>" +
        '<div class="hotline-name">' + escapeHtml(name) + "</div>" +
        "</div>" +
        '<span class="hotline-copy-state">คัดลอก</span>';

      tile.addEventListener("click", async () => {
        const ok = await copyToClipboard(number);
        const stateLabel = tile.querySelector(".hotline-copy-state");
        if (ok) {
          tile.classList.add("is-copied");
          if (stateLabel) stateLabel.textContent = "คัดลอกแล้ว";
          showToast("คัดลอกเบอร์ " + number + " แล้ว");
          window.setTimeout(() => {
            tile.classList.remove("is-copied");
            if (stateLabel) stateLabel.textContent = "คัดลอก";
          }, 1600);
        }
      });

      grid.appendChild(tile);
    }

    revealElement(section);
  }

  function renderAdviceBlock(data) {
    const section = dom["advice-section"];
    const warningEl = dom["gemini-warning"];
    const warningTitle = dom["gemini-warning-title"];
    const warningDetail = dom["gemini-warning-detail"];
    const retryAdviceBtn = dom["btn-retry-advice"];
    const copyBtn = dom["btn-copy-advice"];
    const contentEl = dom["advice-content"];
    if (!section || !contentEl) return;

    const geminiOk = data.gemini_ok !== false;
    if (warningEl && warningDetail) {
      if (!geminiOk) {
        const errRaw = String(data.gemini_error || "");
        const isRateLimit = /429|RESOURCE_EXHAUSTED|quota|rate\s*limit/i.test(errRaw);
        if (warningTitle) {
          warningTitle.textContent = isRateLimit
            ? "มีผู้ใช้งานมาก ผู้ช่วยสรุปคำแนะนำไม่ว่างชั่วคราว"
            : "สรุปคำแนะนำไม่ได้ในขณะนี้";
        }
        warningDetail.textContent = isRateLimit
          ? "รอสักครู่แล้วกดลองใหม่ ระดับความรุนแรง สายด่วน และข้อความจากคู่มือด้านล่างยังใช้ได้ตามปกติ"
          : "ระดับความรุนแรง สายด่วน และข้อความจากคู่มือด้านล่างยังใช้ได้ตามปกติ";
        warningEl.classList.remove("hidden");
        if (retryAdviceBtn) retryAdviceBtn.classList.remove("hidden");
      } else {
        const guardNotes = []
          .concat(Array.isArray(data.advice_guard_notes) ? data.advice_guard_notes : [])
          .concat(data.severity_guard_note ? [data.severity_guard_note] : [])
          .concat(
            Array.isArray(data.pii_redacted) && data.pii_redacted.length
              ? ["ซ่อน" + data.pii_redacted.join("/") + "ของคุณก่อนประมวลผล"]
              : []
          );
        if (guardNotes.length) {
          if (warningTitle) warningTitle.textContent = "ระบบตรวจความปลอดภัยของคำตอบแล้ว";
          warningDetail.textContent = guardNotes.join(" · ");
          warningEl.classList.remove("hidden");
        } else {
          warningEl.classList.add("hidden");
          warningDetail.textContent = "";
        }
        if (retryAdviceBtn) retryAdviceBtn.classList.add("hidden");
      }
    }

    state.currentAdviceRaw = String(data.advice || "");
    if (copyBtn) {
      copyBtn.classList.toggle("hidden", !state.currentAdviceRaw.trim());
    }
    contentEl.innerHTML = renderSafeMarkdown(state.currentAdviceRaw);
    revealElement(section);
  }

  function renderManualDocs(docs) {
    const detailsEl = dom["docs-details"];
    const countEl = dom["docs-count-badge"];
    const listEl = dom["docs-list"];
    if (!detailsEl || !listEl) return;

    const items = Array.isArray(docs) ? docs : [];
    detailsEl.open = false;

    if (countEl) countEl.textContent = String(items.length);
    listEl.innerHTML = "";

    if (items.length === 0) {
      const empty = document.createElement("p");
      empty.className = "muted-text";
      empty.textContent = "ไม่พบเอกสารอ้างอิง";
      listEl.appendChild(empty);
    } else {
      for (const doc of items) {
        const sourceRaw = String(doc.source || "คู่มือรับมือภัยพิบัติ");
        const filename = extractFilename(sourceRaw);
        const hasPage = doc.page !== null && doc.page !== undefined && doc.page !== "";
        const pageText = hasPage ? "หน้า " + String(doc.page) : "";
        const snippet = String(doc.content || "").trim();

        const entry = document.createElement("div");
        entry.className = "doc-entry";
        entry.innerHTML =
          '<div class="doc-head">' +
          '<span class="doc-source" title="' + escapeHtml(sourceRaw) + '">' + escapeHtml(filename) + "</span>" +
          (pageText ? '<span class="doc-page">' + escapeHtml(pageText) + "</span>" : "") +
          "</div>" +
          '<p class="doc-snippet">' + escapeHtml(snippet || "(ไม่มีข้อความตัวอย่าง)") + "</p>";

        listEl.appendChild(entry);
      }
    }

    revealElement(detailsEl);
  }

  /* ------------------------------------------------------------------------
     Events & Bootstrap
     ------------------------------------------------------------------------ */

  function updateCharCount() {
    if (!dom["post-input"] || !dom["char-count"]) return;
    const len = dom["post-input"].value.length;
    const el = dom["char-count"];
    el.textContent = len.toLocaleString("th-TH") + " / " + MAX_TEXT_LENGTH.toLocaleString("th-TH");
    el.classList.toggle("char-count-limit", len >= MAX_TEXT_LENGTH);
    el.classList.toggle("char-count-warn", len >= WARN_TEXT_THRESHOLD && len < MAX_TEXT_LENGTH);
  }

  function bindEvents() {
    if (dom["status-cluster"]) {
      dom["status-cluster"].addEventListener("click", () => pollHealth(true));
    }

    if (dom["post-input"]) {
      dom["post-input"].addEventListener("input", () => {
        updateCharCount();
        showInputError("");
      });

      dom["post-input"].addEventListener("keydown", (event) => {
        if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
          event.preventDefault();
          runRequest("analyze");
        }
      });
    }

    if (dom["btn-analyze"]) {
      dom["btn-analyze"].addEventListener("click", () => runRequest("analyze"));
    }

    if (dom["btn-classify"]) {
      dom["btn-classify"].addEventListener("click", () => runRequest("classify"));
    }

    if (dom["btn-upgrade-analyze"]) {
      dom["btn-upgrade-analyze"].addEventListener("click", () => runRequest("analyze"));
    }

    if (dom["btn-retry-request"]) {
      dom["btn-retry-request"].addEventListener("click", () => {
        runRequest(state.lastFailedMode || "analyze");
      });
    }

    if (dom["btn-retry-advice"]) {
      dom["btn-retry-advice"].addEventListener("click", () => {
        runRequest("analyze");
      });
    }

    if (dom["btn-clear"]) {
      dom["btn-clear"].addEventListener("click", () => {
        const cancelled = cancelInFlightRequest({ restoreView: true });
        if (dom["post-input"]) {
          dom["post-input"].value = "";
          updateCharCount();
          dom["post-input"].focus();
        }
        state.selectedExampleId = null;
        state.lastFailedMode = null;
        showInputError("");
        renderExamples();
        if (cancelled) showToast("ยกเลิกคำขอและล้างข้อความแล้ว");
      });
    }

    if (dom["btn-clear-history"]) {
      dom["btn-clear-history"].addEventListener("click", () => {
        state.history = [];
        saveHistory();
        renderHistory();
        showToast("ล้างประวัติทั้งหมดแล้ว");
      });
    }

    if (dom["btn-copy-advice"]) {
      dom["btn-copy-advice"].addEventListener("click", async () => {
        const textToCopy = state.currentAdviceRaw || (dom["advice-content"] ? dom["advice-content"].innerText : "");
        const ok = await copyToClipboard(textToCopy);
        if (ok) {
          dom["btn-copy-advice"].textContent = "คัดลอกแล้ว";
          showToast("คัดลอกคำแนะนำแล้ว");
          window.setTimeout(() => {
            dom["btn-copy-advice"].textContent = "คัดลอก";
          }, 1600);
        }
      });
    }
  }

  function init() {
    cacheDom();
    initTheme();
    bindEvents();
    updateCharCount();
    resetPipelineIdle();

    state.history = loadHistory();
    renderHistory();

    pollHealth(false);
    loadExamples();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
