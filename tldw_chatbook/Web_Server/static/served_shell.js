(() => {
  "use strict";

  const workbench = document.getElementById("served-workbench");
  const region = document.getElementById("served-canvas-region");
  const frame = document.getElementById("served-canvas-frame");
  const state = document.getElementById("served-canvas-state");
  const openButton = document.getElementById("served-open-canvas");
  const closeButton = document.getElementById("served-close-canvas");
  const restartButton = document.getElementById("terminal-restart");
  const terminal = document.getElementById("terminal");
  const terminalId = terminal?.dataset.terminalId;
  const canvasSessionUrl = terminalId
    ? `/canvas/api/session?terminal_id=${encodeURIComponent(terminalId)}`
    : "/canvas/api/session";
  let latest = null;
  let userClosed = false;
  let pollTimer = null;
  let canvasDisabled = false;
  let consecutiveFailures = 0;
  const BASE_POLL_MS = 1000;
  const MAX_BACKOFF_MS = 30000;
  const MAX_CONSECUTIVE_FAILURES = 6;

  function stopPolling() {
    if (pollTimer !== null) {
      window.clearTimeout(pollTimer);
      pollTimer = null;
    }
  }

  function schedulePoll(delayMs) {
    if (canvasDisabled || consecutiveFailures >= MAX_CONSECUTIVE_FAILURES) return;
    stopPolling();
    pollTimer = window.setTimeout(pollTick, delayMs);
  }

  function pollTick() {
    pollTimer = null;
    if (canvasDisabled || consecutiveFailures >= MAX_CONSECUTIVE_FAILURES) return;
    if (consecutiveFailures === 0) {
      schedulePoll(BASE_POLL_MS);
    }
    refreshCanvasState();
  }

  // The terminal websocket is always same-origin. The server-substituted
  // absolute URL (from public_url, default localhost) only matches the page
  // host when that default is right; loading the page via 127.0.0.1, a LAN
  // IP, or any other name crossed the session-cookie boundary and the
  // socket died at the handshake ("Terminal session ended"). textual.js
  // reads this attribute when it connects at window.onload, which always
  // runs after this deferred script, so the override wins.
  if (terminal) {
    terminal.dataset.sessionWebsocketUrl =
      (location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws";
  }

  // Each page gets its own readiness fence; reconnect never replays input.
  const Socket = window.WebSocket;
  let activeSocket = null;
  function AttachmentSocket(url, protocols) {
    const socket = protocols === undefined ? new Socket(url) : new Socket(url, protocols);
    if (new URL(url, location.href).pathname !== "/ws") return socket;
    activeSocket = socket;
    let generation = null;
    let ready = false;
    terminal?.setAttribute("aria-busy", "true");
    const send = socket.send.bind(socket);
    socket.send = (data) => {
      if (!ready && typeof data === "string") {
        let frame;
        try { frame = JSON.parse(data); } catch (_) { return; }
        if (Array.isArray(frame) && ["stdin", "focus", "blur"].includes(frame[0])) return;
      }
      send(data);
    };
    socket.addEventListener("message", (event) => {
      if (typeof event.data !== "string") return;
      let frame;
      try { frame = JSON.parse(event.data); } catch (_) { return; }
      if (!Array.isArray(frame) || !frame[1] || typeof frame[1] !== "object") return;
      if (frame[0] === "console_attachment_begin") {
        generation = frame[1].generation;
        ready = false;
      } else if (frame[0] === "console_attachment_ready" && generation === frame[1].generation) {
        ready = true;
        if (socket === activeSocket) terminal?.setAttribute("aria-busy", "false");
      }
    });
    socket.addEventListener("close", () => {
      ready = false;
      if (socket === activeSocket) terminal?.setAttribute("aria-busy", "true");
    });
    return socket;
  }
  Object.setPrototypeOf(AttachmentSocket, Socket);
  AttachmentSocket.prototype = Socket.prototype;
  window.WebSocket = AttachmentSocket;

  function setStatus(message) {
    if (state.textContent !== message) state.textContent = message;
  }

  function safeCanvasPath(value) {
    if (typeof value !== "string") return null;
    const url = new URL(value, location.origin);
    if (url.origin !== location.origin || !url.pathname.startsWith("/canvas/")) return null;
    return `${url.pathname}${url.search}${url.hash}`;
  }

  function showCanvas({focusControl = false} = {}) {
    if (!latest?.url) return;
    userClosed = false;
    if (frame.getAttribute("src") !== latest.url) frame.setAttribute("src", latest.url);
    region.hidden = false;
    workbench.classList.remove("terminal-only");
    openButton.hidden = true;
    closeButton.hidden = false;
    setStatus("Canvas connected");
    if (focusControl) closeButton.focus();
    window.dispatchEvent(new Event("resize"));
  }

  function hideCanvas({focusControl = false} = {}) {
    userClosed = true;
    region.hidden = true;
    workbench.classList.add("terminal-only");
    openButton.hidden = !latest?.url;
    closeButton.hidden = true;
    setStatus(latest?.url ? "Canvas hidden" : "Terminal only");
    if (focusControl && !openButton.hidden) openButton.focus();
    window.dispatchEvent(new Event("resize"));
  }

  function disableCanvas() {
    // Latch before anything else: an older refreshCanvasState() request may
    // still be in flight and resolve with a "ready" state AFTER the
    // disabling 404, and with the poll stopped nothing would correct the
    // state -- applyState must ignore it permanently (PR #2856 Qodo #5).
    canvasDisabled = true;
    latest = null;
    userClosed = false;
    // A 404 from /canvas/api/session means Canvas is unavailable at the
    // server (kill switch off): it cannot become ready again without a
    // server restart and page reload, so polling would only burn requests.
    stopPolling();
    frame.setAttribute("src", "about:blank");
    region.hidden = true;
    workbench.classList.add("terminal-only");
    openButton.hidden = true;
    closeButton.hidden = true;
    setStatus("Canvas disabled — restart Chatbook after re-enabling it");
    window.dispatchEvent(new Event("resize"));
  }

  function applyState(detail) {
    if (canvasDisabled) return;
    if (!detail || typeof detail !== "object") return;
    if (detail.status === "ready") {
      const url = safeCanvasPath(detail.url);
      if (!url) return;
      latest = {url, revision_id: detail.revision_id || ""};
      openButton.hidden = false;
      if (!userClosed) showCanvas();
      return;
    }
    if (detail.status === "terminal_only") {
      latest = null;
      userClosed = false;
      region.hidden = true;
      frame.removeAttribute("src");
      workbench.classList.add("terminal-only");
      openButton.hidden = true;
      closeButton.hidden = true;
      setStatus("Terminal only");
      return;
    }
    if (detail.status === "disconnected" || detail.status === "reconnecting") {
      region.hidden = true;
      workbench.classList.add("terminal-only");
      openButton.hidden = true;
      closeButton.hidden = true;
      setStatus("Canvas reconnecting");
      return;
    }
    if (!latest) {
      region.hidden = true;
      workbench.classList.add("terminal-only");
      openButton.hidden = true;
      closeButton.hidden = true;
      setStatus("Terminal only");
    }
  }

  async function refreshCanvasState() {
    if (canvasDisabled) return;
    try {
      const response = await fetch(canvasSessionUrl, {cache: "no-store"});
      if (response.status === 404) {
        disableCanvas();
        return;
      }
      if (!response.ok) throw new Error(`unavailable:${response.status}`);
      consecutiveFailures = 0;
      applyState(await response.json());
      if (!canvasDisabled && pollTimer === null) {
        schedulePoll(BASE_POLL_MS);
      }
    } catch (_) {
      if (canvasDisabled) return;
      consecutiveFailures += 1;
      applyState({status: latest ? "reconnecting" : "terminal_only"});
      if (consecutiveFailures >= MAX_CONSECUTIVE_FAILURES) {
        stopPolling();
      } else {
        const delay = Math.min(BASE_POLL_MS * (2 ** consecutiveFailures), MAX_BACKOFF_MS);
        schedulePoll(delay);
      }
    }
  }

  window.addEventListener("chatbook:canvas-state", (event) => applyState(event.detail));
  window.addEventListener("message", (event) => {
    if (
      event.origin === location.origin &&
      event.source === frame.contentWindow &&
      event.data?.type === "chatbook:canvas-close"
    ) {
      hideCanvas({focusControl: true});
    }
  });
  openButton.addEventListener("click", () => showCanvas({focusControl: true}));
  closeButton.addEventListener("click", () => hideCanvas({focusControl: true}));
  restartButton.addEventListener("click", () => location.reload());
  refreshCanvasState();
  schedulePoll(BASE_POLL_MS);
  window.addEventListener("pagehide", stopPolling, {once: true});
})();
