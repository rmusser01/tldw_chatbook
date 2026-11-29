// Chatbook mobile companion — /m (ADR-234 Phase 1b; reading surface
// Phase 2b).
//
// Vanilla, dependency-free client over the /api/v1/mobile REST table and
// the /api/v1/mobile/stream WebSocket. Every dynamic string is rendered
// via textContent/createElement — never innerHTML — so wire text is always
// inert. Wire shapes match the Task 4/5 contracts exactly; unknown error
// codes and frame types are shown/ignored, never fatal. The Phase-2b
// Library tab (notes + media) is read-only and refreshes on open only —
// it hooks into none of the polling/visibility logic below.
"use strict";

(() => {
  const API_BASE = "/api/v1/mobile";
  const STREAM_PATH = "/api/v1/mobile/stream";
  const CSRF_HEADER = "X-Chatbook-CSRF";
  const SYNC_INTERVAL_MS = 12000; // cross-surface completion sync (spec 4.4)
  const RECONNECT_BACKOFF_MS = [1000, 2000, 5000, 15000];
  const CLOSE_AUTH_EXPIRED = 4401;
  const DRAFT_PREFIX = "chatbook-mobile-draft:";

  const csrfMeta = document.querySelector('meta[name="chatbook-csrf"]');
  const csrfToken = csrfMeta ? csrfMeta.content : "";

  const $ = (id) => document.getElementById(id);
  const els = {
    views: {
      list: $("view-list"),
      chat: $("view-chat"),
      approvals: $("view-approvals"),
      library: $("view-library"),
      note: $("view-note"),
      item: $("view-item"),
    },
    backButton: $("back-button"),
    statusLine: $("status-line"),
    sessionList: $("session-list"),
    sessionsEmpty: $("sessions-empty"),
    sessionsMoreButton: $("sessions-more-button"),
    newChatButton: $("new-chat-button"),
    newChatForm: $("new-chat-form"),
    newChatTitle: $("new-chat-title"),
    chatTitle: $("chat-title"),
    transcript: $("transcript"),
    chatEmpty: $("chat-empty"),
    composer: $("composer"),
    composerInput: $("composer-input"),
    sendButton: $("send-button"),
    stopButton: $("stop-button"),
    approvalsButton: $("approvals-button"),
    approvalsBadge: $("approvals-badge"),
    approvalsList: $("approvals-list"),
    approvalsEmpty: $("approvals-empty"),
    tabBar: $("tab-bar"),
    tabChats: $("tab-chats"),
    tabLibrary: $("tab-library"),
    libraryNotesButton: $("library-notes-button"),
    libraryMediaButton: $("library-media-button"),
    notesList: $("notes-list"),
    notesEmpty: $("notes-empty"),
    notesMoreButton: $("notes-more-button"),
    mediaList: $("media-list"),
    mediaEmpty: $("media-empty"),
    mediaMoreButton: $("media-more-button"),
    noteTitle: $("note-title"),
    noteMeta: $("note-meta"),
    noteContent: $("note-content"),
    itemTitle: $("item-title"),
    itemMeta: $("item-meta"),
    itemTranscripts: $("item-transcripts"),
  };

  const state = {
    returnButton: null,
    openSessionId: null,
    viewRevision: 0,
    loadingHistory: false,
    pendingSends: new Map(), // session id -> in-flight POST and its draft revision
    messages: [], // wire messages of the open session, in order
    messageIds: new Set(),
    cursor: null,
    rowsById: new Map(), // message id -> rendered <li>
    optimisticUsers: [], // visible optimistic bubbles awaiting their persisted rows
    activeRuns: new Set(), // session ids with a run in flight
    approvals: [],
    ws: null,
    wsAttempt: 0,
    statusTimer: 0,
    activeTab: "list", // bottom-tab root: "list" (Chats) | "library"
    librarySection: "notes", // library sub-list: "notes" | "media"

  };

  // --- API helper — {"error": code} bodies become thrown codes            ---

  function sessionUrl(sessionId, suffix, query) {
    return (
      API_BASE +
      "/conversations/" +
      encodeURIComponent(sessionId) +
      suffix +
      (query || "")
    );
  }

  async function api(method, path, body) {
    const init = {
      method,
      credentials: "same-origin",
      headers: { [CSRF_HEADER]: csrfToken },
    };
    if (body !== undefined) {
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(body);
    }
    let response;
    try {
      response = await fetch(path, init);
    } catch (networkError) {
      throw apiError("network_error", "");
    }
    let data = null;
    try {
      data = await response.json();
    } catch (parseError) {
      data = null;
    }
    if (!response.ok) {
      const code = data && typeof data.error === "string" ? data.error : null;
      throw apiError(code || "http_" + response.status, refusalText(data, ""));
    }
    return data;
  }

  // What a failed API call throws (TASK-34100.5.3.2.4 code review M5): the
  // server's error code, which callers branch on, and apart from it the
  // sentence the server gave the user ("" when it gave none). A branch on
  // the code must never see a sentence.
  function apiError(code, reason) {
    return { code: code, reason: reason };
  }

  // What a refusal tells the user (TASK-34100.5.3.2.4): the server's reason
  // sentence when it sent one (a run_failed event's, or an error body's),
  // else the bare code.
  function refusalText(payload, code) {
    const reason =
      payload && typeof payload.reason === "string" ? payload.reason.trim() : "";
    return reason || code;
  }

  // ``error`` is a bare code, or an ``apiError``: shown by its reason when
  // the server gave one, else by its code.
  function showError(error) {
    const text =
      error && typeof error === "object" && typeof error.code === "string"
        ? refusalText(error, error.code)
        : error;
    els.statusLine.textContent = "Error: " + String(text);
    els.statusLine.hidden = false;
    clearTimeout(state.statusTimer);
    state.statusTimer = setTimeout(() => {
      els.statusLine.hidden = true;
    }, 6000);
  }

  // --- Views                                                              ---

  // The two bottom-tab roots: every other view (chat, approvals, note,
  // item) is a detail reached from one of them and returns via Back.
  const TAB_ROOTS = new Set(["list", "library"]);

  function showView(name) {
    state.viewRevision++;
    if (name !== "chat") state.openSessionId = null;
    clearTimeout(state.statusTimer);
    els.statusLine.hidden = true;
    for (const [key, section] of Object.entries(els.views)) {
      section.hidden = key !== name;
    }
    const atRoot = TAB_ROOTS.has(name);
    els.backButton.hidden = atRoot;
    els.tabBar.hidden = !atRoot;
    const chatsActive = state.activeTab === "list";
    els.tabChats.classList.toggle("tab-active", chatsActive);
    els.tabLibrary.classList.toggle("tab-active", !chatsActive);
    if (chatsActive) {
      els.tabChats.setAttribute("aria-current", "page");
      els.tabLibrary.removeAttribute("aria-current");
    } else {
      els.tabChats.removeAttribute("aria-current");
      els.tabLibrary.setAttribute("aria-current", "page");
    }
  }

  // --- Session list                                                       ---

  const lists = {
    chats: {
      path: "/conversations", element: els.sessionList, empty: els.sessionsEmpty,
      more: els.sessionsMoreButton, key: "id", render: renderSessionRow,
    },
    notes: {
      path: "/notes", element: els.notesList, empty: els.notesEmpty,
      more: els.notesMoreButton, key: "id", render: renderNoteRow,
    },
    media: {
      path: "/library", element: els.mediaList, empty: els.mediaEmpty,
      more: els.mediaMoreButton, key: "media_id", render: renderMediaRow,
    },
  };
  for (const list of Object.values(lists)) {
    Object.assign(list, {items: new Map(), page: 0, hasMore: false, loading: false, revision: 0});
  }

  function listVisible(list) {
    return !list.element.closest(".view").hidden && !list.element.hidden;
  }

  async function loadPage(list, reset) {
    if (!reset && (list.loading || (list.page > 0 && !list.hasMore))) return;
    const revision = ++list.revision;
    list.loading = true;
    list.more.disabled = true;
    let page = reset ? 1 : list.page + 1;
    // A refresh keeps the pages the user already opened. Commit them together
    // so a failed or superseded refresh leaves the previous list usable.
    const lastPage = reset ? Math.max(1, list.page) : page;
    const items = reset ? new Map() : new Map(list.items);
    let hasMore = false;
    try {
      for (;;) {
        const data = await api("GET", API_BASE + list.path + "?page=" + page);
        if (revision !== list.revision) return;
        for (const item of Array.isArray(data.items) ? data.items : []) {
          items.set(String(item[list.key]), item);
        }
        hasMore = Boolean(data.has_more);
        if (!hasMore || page >= lastPage) break;
        page++;
      }
      list.items = items;
      list.page = page;
      list.hasMore = hasMore;
      const focus = list.element.contains(document.activeElement) ? document.activeElement.id : null;
      const rows = document.createDocumentFragment();
      for (const item of items.values()) rows.append(list.render(item));
      list.element.replaceChildren(rows);
      if (focus && listVisible(list)) document.getElementById(focus)?.focus();
    } catch (error) {
      if (revision === list.revision && listVisible(list)) showError(error);
    } finally {
      if (revision === list.revision) {
        list.loading = false;
        list.more.disabled = false;
        list.more.hidden = !listVisible(list) || (list.page > 0 && !list.hasMore);
        list.empty.hidden = !listVisible(list) || !list.page || list.items.size > 0;
      }
    }
  }

  function refreshSessions() {
    return loadPage(lists.chats, true);
  }

  function rowButton(row, id, open) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "list-action";
    button.id = id;
    button.addEventListener("click", () => {
      state.returnButton = id;
      open();
      els.backButton.focus();
    });
    row.append(button);
    return button;
  }

  function renderSessionRow(session) {
    const row = document.createElement("li");
    row.dataset.sessionId = String(session.id);
    const button = rowButton(row, "session-" + session.id, () => openSession(String(session.id)));
    const title = document.createElement("span");
    title.className = "session-title";
    title.textContent = session.title || "Untitled chat";
    button.append(title);
    if (session.has_folder_tools) {
      const badge = document.createElement("span");
      badge.className = "folder-badge";
      badge.textContent = "folder tools";
      button.append(badge);
    }
    return row;
  }

  async function createSession(title) {
    let data;
    try {
      data = await api("POST", API_BASE + "/conversations", {
        title: title || undefined,
      });
    } catch (error) {
      showError(error);
      return;
    }
    els.newChatForm.hidden = true;
    els.newChatTitle.value = "";
    await refreshSessions();
    if (data && data.session && data.session.id) {
      openSession(String(data.session.id));
    }
  }

  // --- Transcript                                                         ---

  function toolNameOf(msg) {
    // Compact tool rows come from what the wire actually carries (verified
    // live: role "tool" rows whose content holds the call, e.g. "⚙ fs_list")
    // or optional tool metadata if a future wire adds it — never invented.
    if (typeof msg.tool_name === "string" && msg.tool_name) return msg.tool_name;
    if (msg.tool && typeof msg.tool.name === "string" && msg.tool.name) {
      return msg.tool.name;
    }
    if (msg.role === "tool" && typeof msg.content === "string") {
      return msg.content.replace(/^[⚙]\s*/, "").trim() || null;
    }
    return null;
  }

  function renderMessage(msg) {
    const li = document.createElement("li");
    const toolName = toolNameOf(msg);
    if (toolName) {
      li.className = "role-tool";
      li.textContent = "tool: " + toolName;
    } else {
      const role = typeof msg.role === "string" ? msg.role : "assistant";
      li.className = "role-" + (role === "user" ? "user" : "assistant");
      li.textContent = typeof msg.content === "string" ? msg.content : "";
      if (typeof msg.status === "string") {
        li.classList.add("status-" + msg.status.replace(/[^a-z_]/g, ""));
      }
    }
    state.rowsById.set(msg.id, li);
    return li;
  }

  function appendMessage(msg) {
    if (state.messageIds.has(msg.id)) {
      resyncTruncatedRow(msg);
      return;
    }
    // Reconcile an optimistic user bubble with its real wire row (the
    // non-blocking send persists the row a tick after its 202).
    if (msg.role === "user" && state.optimisticUsers[0]?.text === msg.content) {
      state.optimisticUsers.shift().row.remove();
    }
    state.messageIds.add(msg.id);
    state.messages.push(msg);
    els.transcript.append(renderMessage(msg));
    els.chatEmpty.hidden = true;
    scrollTranscript();
  }

  // Mid-stream reconnect resync (#3128 minor 5): a dropped stream can
  // leave the last bubble rendered from deltas that stopped early, and
  // the resync then re-delivers that KNOWN id with the full persisted
  // content. When the incoming content is LONGER than what is rendered,
  // update the stored message and the row's text in place — textContent
  // only, exactly like the live-delta path; a shorter or equal
  // re-delivery (an edit elsewhere) changes nothing here.
  function resyncTruncatedRow(msg) {
    const known = state.messages.find((message) => message.id === msg.id);
    if (!known) return;
    const content = typeof msg.content === "string" ? msg.content : "";
    const knownContent =
      typeof known.content === "string" ? known.content : "";
    if (content.length <= knownContent.length) return;
    known.content = msg.content;
    delete known.streamLength;
    const row = state.rowsById.get(msg.id);
    if (!row) return;
    const toolName = toolNameOf(msg);
    row.textContent = toolName ? "tool: " + toolName : content;
    scrollTranscript();
  }

  function appendOptimisticUser(text) {
    const li = document.createElement("li");
    li.className = "role-user";
    li.dataset.optimistic = "1";
    li.textContent = text;
    const bubble = {text, row: li};
    state.optimisticUsers.push(bubble);
    els.transcript.append(li);
    els.chatEmpty.hidden = true;
    scrollTranscript();
    return bubble;
  }

  function dropOptimisticUsers() {
    state.optimisticUsers = [];
    for (const row of els.transcript.querySelectorAll("li[data-optimistic]")) {
      row.remove();
    }
  }

  function scrollTranscript() {
    const region = els.transcript; // the transcript is the scroll container
    region.scrollTop = region.scrollHeight;
  }

  function mergeMessages(incoming) {
    for (const msg of incoming) appendMessage(msg);
    if (incoming.length > 0) {
      state.cursor = incoming[incoming.length - 1].id;
    }
  }

  async function loadTranscript(sessionId, revision) {
    let data;
    try {
      data = await api("GET", sessionUrl(sessionId, "/messages"));
    } catch (error) {
      if (state.viewRevision === revision) {
        state.loadingHistory = false;
        showError(error);
      }
      return;
    }
    if (state.viewRevision !== revision) return;
    state.loadingHistory = false;
    // A stream or send can arrive during the initial read. Put persisted
    // history first and reconcile any still-visible live bubbles with it.
    const live = state.messages;
    state.messages = [];
    state.messageIds.clear();
    state.rowsById.clear();
    els.transcript.replaceChildren();
    mergeMessages(Array.isArray(data.messages) ? data.messages : []);
    for (const message of live) appendMessage(message);
    for (const {row} of state.optimisticUsers) els.transcript.append(row);
    state.cursor = data.cursor || state.cursor;
    els.chatEmpty.hidden = els.transcript.children.length > 0;
    scrollTranscript();
  }

  async function syncOpenSession() {
    const sessionId = state.openSessionId;
    const revision = state.viewRevision;
    const cursor = state.cursor;
    if (!sessionId || state.loadingHistory) return;
    const query = cursor
      ? "?after=" + encodeURIComponent(cursor)
      : "";
    let data;
    try {
      data = await api("GET", sessionUrl(sessionId, "/messages", query));
    } catch (error) {
      if (state.viewRevision === revision && error?.code !== "invalid_cursor") showError(error);
      return; // a vanished cursor falls back to the next full load
    }
    if (state.viewRevision !== revision || state.cursor !== cursor) return;
    mergeMessages(Array.isArray(data.messages) ? data.messages : []);
    if (data.cursor) state.cursor = data.cursor;
  }

  function openSession(sessionId) {
    state.openSessionId = sessionId;
    state.loadingHistory = true;
    state.cursor = null;
    state.messages = [];
    state.messageIds.clear();
    state.rowsById.clear();
    state.optimisticUsers = [];
    els.transcript.replaceChildren();
    els.chatEmpty.hidden = true;
    els.chatTitle.textContent =
      lists.chats.items.get(sessionId)?.title ||
      "Chat";
    restoreDraft(sessionId);
    updateComposerState();
    showView("chat");
    loadTranscript(sessionId, state.viewRevision);
  }

  // --- Composer                                                           ---

  function draftKey(sessionId) {
    return DRAFT_PREFIX + sessionId;
  }

  function saveDraft() {
    const sessionId = state.openSessionId;
    if (!sessionId) return;
    const text = els.composerInput.value;
    if (text) sessionStorage.setItem(draftKey(sessionId), text);
    else sessionStorage.removeItem(draftKey(sessionId));
  }

  function restoreDraft(sessionId) {
    els.composerInput.value = sessionStorage.getItem(draftKey(sessionId)) || "";
    autoGrow();
  }

  function autoGrow() {
    const input = els.composerInput;
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 160) + "px";
  }

  function updateComposerState() {
    const runActive =
      state.openSessionId && state.activeRuns.has(state.openSessionId);
    els.sendButton.disabled = Boolean(runActive) || state.pendingSends.has(state.openSessionId);
    els.stopButton.hidden = !runActive;
  }

  async function sendDraft() {
    const sessionId = state.openSessionId;
    const draft = els.composerInput.value;
    const text = draft.trim();
    if (!sessionId || !text || state.activeRuns.has(sessionId) || state.pendingSends.has(sessionId)) return;
    const pending = {edited: false};
    state.pendingSends.set(sessionId, pending);
    const revision = state.viewRevision;
    const bubble = appendOptimisticUser(text);
    updateComposerState();
    try {
      await api("POST", sessionUrl(sessionId, "/messages"), { text });
    } catch (error) {
      if (state.viewRevision === revision) {
        bubble.row.remove();
        state.optimisticUsers = state.optimisticUsers.filter((entry) => entry !== bubble);
        els.chatEmpty.hidden = els.transcript.children.length > 0;
        showError(error);
      }
      return;
    } finally {
      state.pendingSends.delete(sessionId);
      if (state.openSessionId === sessionId) updateComposerState();
    }
    if (!pending.edited && sessionStorage.getItem(draftKey(sessionId)) === draft) {
      sessionStorage.removeItem(draftKey(sessionId));
      if (state.openSessionId === sessionId && els.composerInput.value === draft) {
        els.composerInput.value = "";
        autoGrow();
      }
    }
    if (state.openSessionId === sessionId) await syncOpenSession();
  }

  async function stopRun() {
    const sessionId = state.openSessionId;
    if (!sessionId) return;
    try {
      await api("POST", sessionUrl(sessionId, "/cancel"));
    } catch (error) {
      showError(error);
    }
  }

  // --- Library (Phase 2b, read-only)                                      ---

  // Notes + media browsing over the four reading GETs. Refresh happens on
  // open only (tab/section entry, Back); nothing here joins the polling,
  // visibility, or stream logic above. All rendering is textContent-only.

  function showTab(tab) {
    state.activeTab = tab;
    if (tab === "library") {
      showView("library");
      showLibrarySection(state.librarySection === "media" ? "media" : "notes");
    } else {
      showView("list");
      refreshSessions();
    }
  }

  function showLibrarySection(section) {
    state.librarySection = section;
    const notes = section === "notes";
    els.libraryNotesButton.setAttribute("aria-pressed", String(notes));
    els.libraryMediaButton.setAttribute("aria-pressed", String(!notes));
    els.notesList.hidden = !notes;
    els.mediaList.hidden = notes;
    // The loaders re-derive each section's empty note + Load-more state;
    // hide everything until their responses land.
    els.notesEmpty.hidden = true;
    els.mediaEmpty.hidden = true;
    els.notesMoreButton.hidden = true;
    els.mediaMoreButton.hidden = true;
    // Retire the old section's in-flight reply even if it is reopened.
    const inactive = notes ? lists.media : lists.notes;
    inactive.revision++;
    inactive.loading = false;
    loadPage(notes ? lists.notes : lists.media, true);
  }

  function renderNoteRow(note) {
    const row = document.createElement("li");
    row.dataset.noteId = String(note.id);
    const button = rowButton(row, "note-" + note.id, () => openNote(note));
    const title = document.createElement("span");
    title.className = "entry-title";
    title.textContent = note.title || "Untitled note";
    const preview = document.createElement("span");
    preview.className = "entry-preview";
    preview.textContent = typeof note.preview === "string" ? note.preview : "";
    button.append(title, preview);
    return row;
  }

  function renderMediaRow(item) {
    const row = document.createElement("li");
    row.dataset.mediaId = String(item.media_id);
    const button = rowButton(row, "media-" + item.media_id, () => openMediaItem(item));
    const title = document.createElement("span");
    title.className = "entry-title";
    title.textContent = item.title || "Untitled media";
    const type = document.createElement("span");
    type.className = "entry-type";
    type.textContent =
      typeof item.media_type === "string" && item.media_type
        ? item.media_type
        : "media";
    button.append(title, type);
    return row;
  }

  function detailMeta(fields, keys) {
    const parts = [];
    for (const key of keys) {
      const value = fields ? fields[key] : null;
      if (value !== null && value !== undefined && String(value) !== "") {
        parts.push(key.replace(/_/g, " ") + ": " + String(value));
      }
    }
    return parts.join(" · ");
  }

  async function openNote(note) {
    showView("note");
    const revision = state.viewRevision;
    els.noteTitle.textContent = note.title || "Untitled note";
    els.noteMeta.textContent = "";
    els.noteContent.textContent = "";
    let data;
    try {
      data = await api(
        "GET",
        API_BASE + "/notes/" + encodeURIComponent(String(note.id))
      );
    } catch (error) {
      if (state.viewRevision === revision) showError(error);
      return;
    }
    if (state.viewRevision !== revision) return;
    const detail = (data && data.note) || {};
    els.noteTitle.textContent = detail.title || note.title || "Untitled note";
    els.noteMeta.textContent = detailMeta(detail, [
      "created_at",
      "last_modified",
    ]);
    els.noteContent.textContent =
      typeof detail.content === "string" ? detail.content : "";
  }

  async function openMediaItem(item) {
    showView("item");
    const revision = state.viewRevision;
    els.itemTitle.textContent = item.title || "Untitled media";
    els.itemMeta.textContent = "";
    els.itemTranscripts.textContent = "";
    let data;
    try {
      data = await api(
        "GET",
        API_BASE + "/library/" + encodeURIComponent(String(item.media_id))
      );
    } catch (error) {
      if (state.viewRevision === revision) showError(error);
      return;
    }
    if (state.viewRevision !== revision) return;
    const detail = (data && data.item) || {};
    els.itemTitle.textContent = detail.title || item.title || "Untitled media";
    els.itemMeta.textContent = detailMeta(detail, [
      "media_type",
      "media_id",
      "ingestion_date",
      "last_modified",
    ]);
    const transcripts = Array.isArray(detail.transcripts)
      ? detail.transcripts
      : [];
    const texts = transcripts
      .map((entry) =>
        entry && typeof entry.transcription === "string"
          ? entry.transcription
          : ""
      )
      .filter(Boolean);
    if (texts.length > 0) {
      els.itemTranscripts.textContent = texts.join("\n\n—\n\n");
    } else {
      els.itemTranscripts.textContent =
        transcripts.length > 0
          ? "No transcript text available."
          : "No transcripts yet.";
    }
  }

  // --- Approvals                                                          ---

  async function refreshApprovals() {
    let data;
    try {
      data = await api("GET", API_BASE + "/approvals");
    } catch (error) {
      showError(error);
      return;
    }
    state.approvals = Array.isArray(data.approvals) ? data.approvals : [];
    renderApprovals();
  }

  function renderApprovals() {
    els.approvalsList.replaceChildren();
    for (const round of state.approvals) renderApprovalCard(round);
    els.approvalsEmpty.hidden = state.approvals.length > 0;
    els.approvalsBadge.hidden = state.approvals.length === 0;
    els.approvalsBadge.textContent = String(state.approvals.length);
  }

  function prettyArgs(arguments_) {
    try {
      return JSON.stringify(arguments_, null, 2);
    } catch (stringifyError) {
      return String(arguments_);
    }
  }

  function approvalDecisionKey(call) {
    if (typeof call.call_id === "string" && call.call_id) {
      return call.call_id;
    }
    return typeof call.llm_name === "string" ? call.llm_name : "";
  }

  function renderApprovalCard(round) {
    const card = document.createElement("li");
    // ADR-236: tag which surface owns the round — desktop-relayed (from a
    // served terminal session) or phone-initiated. The wire's surface
    // value only picks between fixed labels; anything else renders the RAW
    // value (explicit, never guessed), and it never becomes markup.
    const surface = document.createElement("span");
    surface.className = "approval-surface";
    surface.textContent =
      round.surface === "mobile"
        ? "phone"
        : round.surface === "desktop"
          ? "desktop"
          : String(round.surface);
    card.append(surface);
    const calls = Array.isArray(round.calls) ? round.calls : [];
    const keyCounts = new Map();
    for (const call of calls) {
      const key = approvalDecisionKey(call);
      if (key) keyCounts.set(key, (keyCounts.get(key) || 0) + 1);
    }
    const sharedGroupNumbers = new Map();
    for (const [key, count] of keyCounts) {
      if (count > 1) sharedGroupNumbers.set(key, sharedGroupNumbers.size + 1);
    }
    for (const call of calls) {
      const block = document.createElement("div");
      block.className = "approval-call";
      const name = document.createElement("p");
      name.className = "approval-name";
      name.textContent = "tool: " + (call.llm_name || "unknown tool");
      const args = document.createElement("pre");
      args.className = "approval-args";
      args.textContent = prettyArgs(call.arguments);
      const options = document.createElement("div");
      options.className = "approval-options";
      for (const option of call.options || []) {
        const button = document.createElement("button");
        button.type = "button";
        button.className =
          "option-button" + (option === "deny" ? " option-deny" : "");
        button.textContent = String(option);
        button.addEventListener("click", () =>
          decide(round, call, String(option), card)
        );
        options.append(button);
      }
      block.append(name, args);
      const key = approvalDecisionKey(call);
      const groupNumber = sharedGroupNumbers.get(key);
      if (groupNumber) {
        const count = keyCounts.get(key);
        const note = document.createElement("p");
        note.className = "approval-note";
        note.textContent =
          "Approval group " + groupNumber + " · This decision applies to all " +
          count + " calls marked group " + groupNumber + ".";
        block.append(note);
      }
      block.append(options);
      card.append(block);
    }
    if (!calls.length) {
      const empty = document.createElement("p");
      empty.className = "approval-note";
      empty.textContent = "Approval round with no calls.";
      card.append(empty);
    }
    els.approvalsList.append(card);
  }

  async function decide(round, call, option, card) {
    const callKey = approvalDecisionKey(call);
    if (!callKey) {
      showError("invalid_decisions");
      return;
    }
    const body = { decisions: { [callKey]: option } };
    // ADR-236: desktop rounds carry the owning child's id; sending it
    // addresses exactly that child even when two children collide on the
    // same child-local round_id. Phone rounds (no child_id) stay
    // unaddressed and keep the server's deterministic fallback routing.
    if (typeof round.child_id === "string" && round.child_id) {
      body.child_id = round.child_id;
    }
    let result;
    try {
      result = await api(
        "POST",
        API_BASE + "/approvals/" + encodeURIComponent(String(round.round_id)),
        body
      );
    } catch (error) {
      showError(error);
      return;
    }
    if (result && result.ok) {
      card.remove();
      await refreshApprovals();
    } else {
      const note = document.createElement("p");
      note.className = "approval-note";
      note.textContent = "Decision not delivered — the round may have expired.";
      card.append(note);
    }
  }

  // --- Live stream                                                        ---

  function streamUrl() {
    const scheme = location.protocol === "https:" ? "wss:" : "ws:";
    return scheme + "//" + location.host + STREAM_PATH;
  }

  function connectStream() {
    const socket = new WebSocket(streamUrl(), ["chatbook-v1", "csrf." + csrfToken]);
    state.ws = socket;
    socket.addEventListener("message", (frame) => {
      let event;
      try {
        event = JSON.parse(frame.data);
      } catch (parseError) {
        return;
      }
      if (event && event.type === "ping") {
        socket.send(JSON.stringify({ type: "pong" }));
        return;
      }
      handleEvent(event || {});
    });
    socket.addEventListener("open", () => {
      state.wsAttempt = 0;
      syncOpenSession(); // resync past anything missed while offline
      refreshApprovals();
    });
    socket.addEventListener("close", (close) => {
      if (state.ws !== socket) return;
      state.ws = null;
      if (close.code === CLOSE_AUTH_EXPIRED) {
        saveDraft();
        location.assign("/auth/login");
        return;
      }
      const delay = RECONNECT_BACKOFF_MS[
        Math.min(state.wsAttempt, RECONNECT_BACKOFF_MS.length - 1)
      ];
      state.wsAttempt += 1;
      setTimeout(connectStream, delay);
    });
    socket.addEventListener("error", () => {
      socket.close(); // the close handler owns the backoff/redirect policy
    });
  }

  function ensureStreamingAssistant(messageId) {
    const existing = state.messages.find((m) => m.id === messageId);
    if (existing) return existing;
    const placeholder = {
      id: messageId,
      role: "assistant",
      content: "",
      status: "streaming",
      created_at: null,
    };
    appendMessage(placeholder);
    return placeholder;
  }

  function setMessageRowClass(message) {
    const row = state.rowsById.get(message.id);
    if (row) {
      row.className =
        "role-assistant status-" +
        String(message.status).replace(/[^a-z_]/g, "");
    }
  }

  function handleEvent(event) {
    const sessionId = typeof event.session_id === "string" ? event.session_id : "";
    const payload = event.payload || {};
    switch (event.type) {
      case "run_started":
        state.activeRuns.add(sessionId);
        if (sessionId === state.openSessionId) updateComposerState();
        break;
      case "delta": {
        if (sessionId !== state.openSessionId) break; // live-render only the open chat
        const message = ensureStreamingAssistant(String(payload.message_id));
        const current = typeof message.content === "string" ? message.content : "";
        // The Python producer addresses Unicode code points.
        const offset = payload.offset;
        const text = typeof payload.text === "string" ? payload.text : "";
        const length = message.streamLength ?? Array.from(current).length;
        if (!Number.isSafeInteger(offset) || offset < 0 || offset > length) {
          syncOpenSession();
          break;
        }
        const end = offset + Array.from(text).length;
        if (offset === length) {
          message.content = current + text;
        } else {
          const points = Array.from(current);
          message.content = points.slice(0, offset).join("") + text + points.slice(end).join("");
        }
        message.streamLength = Math.max(length, end);
        const row = state.rowsById.get(message.id);
        if (row) row.textContent = message.content;
        scrollTranscript();
        break;
      }
      case "message_done": {
        if (sessionId !== state.openSessionId) break;
        const message = state.messages.find(
          (m) => m.id === String(payload.message_id)
        );
        if (message) {
          message.status = payload.status || "complete";
          setMessageRowClass(message);
        }
        break;
      }
      case "run_completed":
      case "run_failed":
        state.activeRuns.delete(sessionId);
        if (sessionId === state.openSessionId) updateComposerState();
        if (
          event.type === "run_failed" &&
          payload.status === "send_refused" &&
          sessionId === state.openSessionId
        ) {
          // The engine refused the turn after its 202: drop the optimistic
          // bubble (the resync below brings back what the engine kept, the
          // draft as a failed row and the refusal as a system row) and say
          // why (the engine's sentence, e.g. which provider is not ready),
          // not only that it failed.
          dropOptimisticUsers();
          showError(refusalText(payload, "send_refused"));
        }
        syncOpenSession(); // cross-surface completions land via this resync
        break;
      case "approval_requested":
        refreshApprovals();
        break;
      case "run_status":
        // ADR-236 desktop relay: a served terminal session's run
        // transition. Resync the open chat when the event is for it, and
        // always refresh the approvals inbox — a desktop run ending
        // clears its pending rounds there.
        if (sessionId === state.openSessionId) syncOpenSession();
        refreshApprovals();
        break;
      case "session_updated":
        refreshSessions();
        break;
      default:
        break; // unknown frame types are ignored, never fatal
    }
  }

  // --- Boot                                                               ---

  function wireUi() {
    els.backButton.addEventListener("click", () => {
      state.openSessionId = null;
      showTab(state.activeTab);
      if (state.returnButton) {
        document.getElementById(state.returnButton)?.focus();
        state.returnButton = null;
      }
    });
    els.tabChats.addEventListener("click", () => showTab("list"));
    els.tabLibrary.addEventListener("click", () => showTab("library"));
    els.libraryNotesButton.addEventListener("click", () =>
      showLibrarySection("notes")
    );
    els.libraryMediaButton.addEventListener("click", () =>
      showLibrarySection("media")
    );
    for (const list of Object.values(lists)) {
      list.more.addEventListener("click", () => loadPage(list, false));
    }
    els.newChatButton.addEventListener("click", () => {
      els.newChatForm.hidden = !els.newChatForm.hidden;
      if (!els.newChatForm.hidden) els.newChatTitle.focus();
    });
    els.newChatForm.addEventListener("submit", (submit) => {
      submit.preventDefault();
      createSession(els.newChatTitle.value.trim());
    });
    els.approvalsButton.addEventListener("click", () => {
      showView("approvals");
      refreshApprovals();
    });
    els.composer.addEventListener("submit", (submit) => {
      submit.preventDefault();
      sendDraft();
    });
    els.stopButton.addEventListener("click", stopRun);
    els.composerInput.addEventListener("input", () => {
      const pending = state.pendingSends.get(state.openSessionId);
      if (pending) pending.edited = true;
      autoGrow();
      saveDraft();
    });
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState !== "visible") return;
      refreshSessions();
      syncOpenSession();
      refreshApprovals();
    });
    window.setInterval(() => {
      if (document.visibilityState === "visible") syncOpenSession();
    }, SYNC_INTERVAL_MS);
  }

  wireUi();
  showView("list");
  refreshSessions();
  refreshApprovals();
  connectStream();
})();
