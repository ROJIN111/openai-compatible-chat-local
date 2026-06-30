const form = document.querySelector("#chat-form");
const input = document.querySelector("#message-input");
const sendButton = document.querySelector("#send-button");
const stopButton = document.querySelector("#stop-button");
const clearButton = document.querySelector("#clear-button");
const newSessionButton = document.querySelector("#new-session-button");
const forkButton = document.querySelector("#fork-button");
const traceButton = document.querySelector("#trace-button");
const closeTraceButton = document.querySelector("#close-trace-button");
const traceDialog = document.querySelector("#trace-dialog");
const traceList = document.querySelector("#trace-list");
const sessionList = document.querySelector("#session-list");
const sessionTitle = document.querySelector("#session-title");
const sessionProfile = document.querySelector("#session-profile");
const messagesEl = document.querySelector("#messages");

let messages = [];
let traces = [];
let selectedTraceIndex = 0;
let activeController = null;
let pendingMessage = null;
let sessions = [];
let activeSessionId = "default";

loadSessions();

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  if (activeController) {
    return;
  }

  const content = input.value.trim();
  if (!content) {
    return;
  }

  input.value = "";
  addMessage("user", content);
  messages.push({ role: "user", content });

  const trace = addTrace({
    request: {
      role: "user",
      content,
      messages: [...messages],
    },
    response: null,
    status: "pending",
    time: new Date().toISOString(),
  });

  activeController = new AbortController();
  pendingMessage = addMessage("assistant", "Thinking...");
  setBusy(true);

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages, sessionId: activeSessionId }),
      signal: activeController.signal,
    });

    const data = await response.json();
    if (!response.ok) {
      updateTrace(trace, {
        response: data.trace?.response || { status: response.status, body: data },
        upstreamRequest: data.trace?.request,
        status: "error",
      });
      throw new Error(data.error || "Request failed");
    }

    const reply = data.content || "(empty response)";
    pendingMessage.querySelector(".content").textContent = reply;
    messages.push({ role: "assistant", content: reply });
    updateActiveSessionPreview();
    updateTrace(trace, {
      response: data.trace?.response || { status: response.status, body: data.raw },
      upstreamRequest: data.trace?.request,
      status: "done",
    });
  } catch (error) {
    if (error.name === "AbortError") {
      pendingMessage.classList.add("stopped");
      pendingMessage.querySelector(".content").textContent = "Generation stopped.";
      updateTrace(trace, {
        response: { status: "aborted", body: "Generation stopped by user." },
        status: "aborted",
      });
    } else {
      pendingMessage.classList.add("error");
      pendingMessage.querySelector(".content").textContent = error.message;
      updateTrace(trace, {
        response: { status: "error", body: error.message },
        status: "error",
      });
    }
  } finally {
    activeController = null;
    pendingMessage = null;
    setBusy(false);
    input.focus();
  }
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

stopButton.addEventListener("click", () => {
  if (!activeController) {
    return;
  }

  stopButton.disabled = true;
  if (pendingMessage) {
    pendingMessage.querySelector(".content").textContent = "Stopping...";
  }
  activeController.abort();
});

clearButton.addEventListener("click", () => {
  if (activeController) {
    activeController.abort();
  }
  messages = [];
  traces = [];
  selectedTraceIndex = 0;
  messagesEl.innerHTML = '<div class="empty">Send a message to start.</div>';
  renderTraces();
  input.focus();
  clearActiveSession();
});

newSessionButton.addEventListener("click", async () => {
  await createSession();
});

forkButton.addEventListener("click", async () => {
  await forkSession();
});

traceButton.addEventListener("click", () => {
  renderTraces();
  traceDialog.showModal();
});

closeTraceButton.addEventListener("click", () => {
  traceDialog.close();
});

traceDialog.addEventListener("click", (event) => {
  if (event.target === traceDialog) {
    traceDialog.close();
  }
});

function addMessage(role, content) {
  const empty = messagesEl.querySelector(".empty");
  if (empty) {
    empty.remove();
  }

  const message = document.createElement("article");
  message.className = `message ${role}`;

  const roleEl = document.createElement("span");
  roleEl.className = "role";
  roleEl.textContent = role;

  const contentEl = document.createElement("div");
  contentEl.className = "content";
  contentEl.textContent = content;

  message.append(roleEl, contentEl);
  messagesEl.append(message);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return message;
}

function renderMessages() {
  if (!messages.length) {
    messagesEl.innerHTML = '<div class="empty">Send a message to start.</div>';
    return;
  }

  messagesEl.innerHTML = "";
  for (const message of messages) {
    addMessage(message.role, message.content);
  }
}

function setBusy(isBusy) {
  sendButton.disabled = isBusy;
  input.disabled = isBusy;
  stopButton.hidden = !isBusy;
  stopButton.disabled = false;
}

async function loadSessions() {
  try {
    const response = await fetch("/api/sessions");
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Failed to load sessions");
    }

    sessions = data.sessions || [];
    activeSessionId = data.activeSessionId || sessions[0]?.id || "default";
    const active = sessions.find((session) => session.id === activeSessionId) || sessions[0];
    applySession(active);
    renderSessions();
  } catch (error) {
    sessionList.innerHTML = `<div class="session-empty">${error.message}</div>`;
  }
}

async function createSession() {
  const response = await fetch("/api/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title: "New Chat" }),
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || "Failed to create session");
  }

  await loadSessions();
}

async function forkSession() {
  const response = await fetch("/api/sessions/fork", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      sessionId: activeSessionId,
      title: `${getActiveSession()?.title || "Chat"} fork`,
      messages,
    }),
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || "Failed to fork session");
  }

  await loadSessions();
}

function applySession(session) {
  if (!session) {
    return;
  }

  activeSessionId = session.id;
  messages = Array.isArray(session.messages) ? session.messages : [];
  traces = [];
  selectedTraceIndex = 0;
  sessionTitle.textContent = session.title || "New Chat";
  sessionProfile.textContent = buildSessionProfileLabel(session);
  renderMessages();
  renderTraces();
}

function renderSessions() {
  if (!sessions.length) {
    sessionList.innerHTML = '<div class="session-empty">No sessions.</div>';
    return;
  }

  sessionList.replaceChildren(...sessions.map((session) => {
    const item = document.createElement("button");
    item.className = "session-item";
    item.type = "button";
    item.setAttribute("aria-current", String(session.id === activeSessionId));
    item.addEventListener("click", () => {
      applySession(session);
      renderSessions();
      setActiveSession(session.id);
    });

    const title = document.createElement("strong");
    title.textContent = session.title || "New Chat";

    const meta = document.createElement("span");
    const fork = session.forkedFrom ? " fork" : "";
    const role = session.identity ? " role" : "";
    meta.textContent = `${session.turnCount || 0} turns${fork}${role}`;

    const last = document.createElement("small");
    last.textContent = session.lastUserMessage || formatTraceTime(session.updatedAt || session.createdAt);

    item.append(title, meta, last);
    return item;
  }));
}

function getActiveSession() {
  return sessions.find((session) => session.id === activeSessionId);
}

function updateActiveSessionPreview() {
  const session = getActiveSession();
  if (!session) {
    return;
  }

  const lastUser = [...messages].reverse().find((message) => message.role === "user");
  session.messages = [...messages];
  session.turnCount = messages.filter((message) => message.role === "user").length;
  session.lastUserMessage = lastUser?.content || "";
  session.updatedAt = new Date().toISOString();
  if (!session.title || session.title === "New Chat") {
    session.title = truncateLabel(session.lastUserMessage, 60) || "New Chat";
    sessionTitle.textContent = session.title;
  }
  renderSessions();
}

function buildSessionProfileLabel(session) {
  const identity = truncateLabel(session?.identity || "", 110);
  const factCount = session?.sessionFactCount || 0;
  if (!identity && !factCount) {
    return "Session persona: default assistant";
  }

  const pieces = [];
  if (identity) {
    pieces.push(`persona: ${identity}`);
  }
  if (factCount) {
    pieces.push(`${factCount} session notes`);
  }
  return `Session ${pieces.join(" | ")}`;
}

function truncateLabel(value, maxLength) {
  const text = String(value || "").replace(/\s+/g, " ").trim();
  if (text.length <= maxLength) {
    return text;
  }
  return `${text.slice(0, Math.max(0, maxLength - 3))}...`;
}

async function setActiveSession(sessionId) {
  await fetch("/api/sessions/active", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sessionId }),
  });
}

async function clearActiveSession() {
  await fetch("/api/sessions/clear", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sessionId: activeSessionId }),
  });
  await loadSessions();
}

function addTrace(trace) {
  traces.push(trace);
  selectedTraceIndex = traces.length - 1;
  renderTraces();
  return trace;
}

function updateTrace(trace, patch) {
  Object.assign(trace, patch);
  renderTraces();
}

function renderTraces() {
  if (!traces.length) {
    traceList.innerHTML = '<div class="trace-empty">No requests yet.</div>';
    return;
  }

  selectedTraceIndex = Math.min(selectedTraceIndex, traces.length - 1);
  traceList.replaceChildren(createTraceShell(traces[selectedTraceIndex]));
}

function createTraceShell(trace) {
  const shell = document.createElement("div");
  shell.className = "trace-shell";

  const rounds = document.createElement("nav");
  rounds.className = "trace-rounds";
  rounds.setAttribute("aria-label", "Trace rounds");

  traces.forEach((item, index) => {
    const button = document.createElement("button");
    button.className = `trace-round ${item.status}`;
    button.type = "button";
    button.setAttribute("aria-current", String(index === selectedTraceIndex));
    button.addEventListener("click", () => {
      selectedTraceIndex = index;
      renderTraces();
    });

    const title = document.createElement("strong");
    title.textContent = `Round ${index + 1}`;

    const status = document.createElement("span");
    status.textContent = item.status;

    const time = document.createElement("small");
    time.textContent = formatTraceTime(item.time);

    button.append(title, status, time);
    rounds.append(button);
  });

  const details = createTraceDetail(trace);
  shell.append(rounds, details);
  return shell;
}

function createTraceDetail(trace) {
  const details = document.createElement("section");
  details.className = `trace-detail ${trace.status}`;

  const header = document.createElement("div");
  header.className = "trace-detail-head";

  const title = document.createElement("h3");
  title.textContent = `Round ${selectedTraceIndex + 1} - ${trace.status}`;

  const time = document.createElement("div");
  time.className = "trace-time";
  time.textContent = trace.time;

  header.append(title, time);

  const request = createTraceBlock("User -> Model", {
    frontend: trace.request,
    upstream: trace.upstreamRequest || "Waiting for backend request...",
  });

  const response = createTraceBlock("Model -> User", trace.response || "Waiting for model response...");

  const pair = document.createElement("div");
  pair.className = "trace-pair";
  pair.append(request, response);

  details.append(header, pair);
  return details;
}

function createTraceBlock(title, value) {
  const block = document.createElement("div");
  block.className = "trace-block";

  const label = document.createElement("h4");
  label.textContent = title;

  const hint = document.createElement("div");
  hint.className = "trace-hint";
  hint.textContent = "Scroll horizontally to view long JSON lines.";

  const pre = document.createElement("pre");
  pre.tabIndex = 0;
  const code = document.createElement("code");
  code.textContent = typeof value === "string" ? value : JSON.stringify(value, null, 2);

  pre.append(code);
  block.append(label, hint, pre);
  return block;
}

function formatTraceTime(value) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}
