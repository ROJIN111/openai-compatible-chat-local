const http = require("node:http");
const fs = require("node:fs");
const fsp = require("node:fs/promises");
const path = require("node:path");
const { URL } = require("node:url");

loadEnvFile();

const PORT = Number(process.env.PORT || 3000);
const API_KEY = process.env.OPENAI_API_KEY;
const BASE_URL = (process.env.OPENAI_BASE_URL || "https://api.openai.com/v1").replace(/\/+$/, "");
const MODEL = process.env.OPENAI_MODEL || "gpt-4o-mini";
const RECENT_MESSAGE_LIMIT = Math.max(2, Number(process.env.RECENT_MESSAGE_LIMIT || 8));
const SUMMARY_MAX_CHARS = Math.max(500, Number(process.env.SUMMARY_MAX_CHARS || 2400));
const MEMORY_FACT_LIMIT = Math.max(5, Number(process.env.MEMORY_FACT_LIMIT || 60));
const SESSION_FACT_LIMIT = Math.max(5, Number(process.env.SESSION_FACT_LIMIT || 40));
const SESSION_IDENTITY_MAX_CHARS = Math.max(120, Number(process.env.SESSION_IDENTITY_MAX_CHARS || 900));
const RELEVANT_SNIPPET_LIMIT = Math.max(0, Number(process.env.RELEVANT_SNIPPET_LIMIT || 5));
const DUPLICATE_SIMILARITY_THRESHOLD = Math.min(0.98, Math.max(0.5, Number(process.env.DUPLICATE_SIMILARITY_THRESHOLD || 0.86)));
const ENABLE_DUPLICATE_RETRY = process.env.ENABLE_DUPLICATE_RETRY !== "false";

const PUBLIC_DIR = path.join(__dirname, "public");
const DATA_DIR = path.join(__dirname, "data");
const PERSONA_PATH = path.join(DATA_DIR, "persona.txt");
const MEMORY_PATH = path.join(DATA_DIR, "memory.json");
const SESSION_INDEX_PATH = path.join(DATA_DIR, "session-index.json");
const SESSIONS_DIR = path.join(DATA_DIR, "sessions");
const DEFAULT_SESSION_ID = "default";

const DEFAULT_PERSONA = [
  "You are a helpful, direct, context-aware assistant.",
  "Reply in the user's language unless they ask otherwise.",
  "Keep a stable persona: warm, concise, practical, and honest about uncertainty.",
  "Do not repeat previous answers. If a question was already answered, add only new information or briefly say it was already covered.",
].join("\n");

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
};

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, `http://${req.headers.host || "localhost"}`);

    if (req.method === "POST" && url.pathname === "/api/chat") {
      return await handleChat(req, res);
    }

    if (req.method === "GET" && url.pathname === "/api/sessions") {
      return await handleListSessions(res);
    }

    if (req.method === "POST" && url.pathname === "/api/sessions") {
      return await handleCreateSession(req, res);
    }

    if (req.method === "POST" && url.pathname === "/api/sessions/fork") {
      return await handleForkSession(req, res);
    }

    if (req.method === "POST" && url.pathname === "/api/sessions/active") {
      return await handleSetActiveSession(req, res);
    }

    if (req.method === "POST" && url.pathname === "/api/sessions/clear") {
      return await handleClearSession(req, res);
    }

    if (req.method === "GET") {
      return await serveStatic(url.pathname, res);
    }

    sendJson(res, 405, { error: "Method not allowed" });
  } catch (error) {
    const status = error.message === "Request body too large" ? 413 : 500;
    sendJson(res, status, { error: error.message || "Server error" });
  }
});

server.listen(PORT, () => {
  console.log(`Chat app: http://localhost:${PORT}`);
  console.log(`API base: ${BASE_URL}`);
  console.log(`Model: ${MODEL}`);
});

async function handleChat(req, res) {
  if (!API_KEY) {
    sendJson(res, 401, {
      error: "Missing OPENAI_API_KEY. Create .env from .env.example or set it before starting the server.",
    });
    return;
  }

  await ensureDataStore();

  const body = JSON.parse(await readBody(req) || "{}");
  const messages = Array.isArray(body.messages) ? normalizeMessages(body.messages) : [];
  const sessionId = sanitizeSessionId(body.sessionId || DEFAULT_SESSION_ID);

  if (!messages.length) {
    sendJson(res, 400, { error: "messages must be a non-empty array" });
    return;
  }

  const controller = new AbortController();
  res.on("close", () => {
    if (!res.writableEnded) {
      controller.abort();
    }
  });

  const currentUserContent = getLastUserContent(messages);
  const context = await buildContextMessages(messages, currentUserContent, sessionId);
  const basePayload = {
    model: body.model || MODEL,
    messages: context.messages,
    stream: false,
    tool_choice: "none",
    temperature: typeof body.temperature === "number" ? body.temperature : 0.7,
  };

  const attempts = [];
  let finalPayload = basePayload;
  let finalResult;
  try {
    finalResult = await callUpstream(basePayload, controller);
  } catch (error) {
    if (error.name === "AbortError") {
      return;
    }
    throw error;
  }
  attempts.push(summarizeAttempt("initial", basePayload, finalResult));

  if (controller.signal.aborted) {
    return;
  }

  const firstError = validateUpstreamResult(finalResult);
  if (firstError) {
    sendJson(res, firstError.status, {
      error: firstError.message,
      trace: buildTrace(buildTraceRequest(basePayload, context.meta), finalResult.status, finalResult.data || finalResult.text, {
        attempts,
      }),
      raw: finalResult.data,
    });
    return;
  }

  let content = finalResult.content;
  let duplicateCheck = await checkDuplicate(content, sessionId);

  if (ENABLE_DUPLICATE_RETRY && duplicateCheck.isDuplicate) {
    const retryPayload = {
      ...basePayload,
      temperature: Math.min(1, Math.max(0.7, basePayload.temperature + 0.15)),
      messages: addRetryInstruction(basePayload.messages, duplicateCheck),
    };
    let retryResult;
    try {
      retryResult = await callUpstream(retryPayload, controller);
    } catch (error) {
      if (error.name === "AbortError") {
        return;
      }
      throw error;
    }
    attempts.push(summarizeAttempt("duplicate-retry", retryPayload, retryResult));

    if (controller.signal.aborted) {
      return;
    }

    const retryError = validateUpstreamResult(retryResult);
    const retryDuplicateCheck = retryError ? null : await checkDuplicate(retryResult.content, sessionId);
    if (!retryError && (!retryDuplicateCheck.isDuplicate || retryDuplicateCheck.score < duplicateCheck.score)) {
      finalPayload = retryPayload;
      finalResult = retryResult;
      content = retryResult.content;
      duplicateCheck = {
        ...retryDuplicateCheck,
        retried: true,
        usedRetry: true,
        originalScore: duplicateCheck.score,
      };
    } else {
      duplicateCheck = {
        ...duplicateCheck,
        retried: true,
        usedRetry: false,
        retryError: retryError?.message || null,
        retryScore: retryDuplicateCheck?.score ?? null,
      };
    }
  }

  await persistTurn(sessionId, currentUserContent, content, {
    model: finalPayload.model,
    context: context.meta,
    duplicateCheck,
  });

  sendJson(res, 200, {
    content,
    trace: buildTrace(buildTraceRequest(finalPayload, context.meta), finalResult.status, finalResult.data, {
      attempts,
      duplicateCheck,
      storage: {
        personaPath: "data/persona.txt",
        memoryPath: "data/memory.json",
        sessionIndexPath: "data/session-index.json",
        sessionProfilePath: `data/sessions/${sessionId}/profile.json`,
        summaryPath: `data/sessions/${sessionId}/summary.json`,
        conversationPath: `data/sessions/${sessionId}/conversation.json`,
      },
      sessionId,
    }),
    raw: finalResult.data,
  });
}

async function handleListSessions(res) {
  await ensureDataStore();
  const index = await readSessionIndex();
  const sessions = await Promise.all(index.sessions.map(async (session) => {
    const conversation = await readJsonFile(getConversationPath(session.id), defaultConversation(session.id, session.title));
    const profile = normalizeSessionProfile(await readJsonFile(getProfilePath(session.id), defaultSessionProfile()));
    return {
      ...session,
      turnCount: Array.isArray(conversation.turns) ? conversation.turns.length : 0,
      identity: profile.identity || "",
      sessionFactCount: Array.isArray(profile.facts) ? profile.facts.length : 0,
      messages: turnsToMessages(conversation.turns || []),
    };
  }));

  sendJson(res, 200, {
    activeSessionId: index.activeSessionId || DEFAULT_SESSION_ID,
    sessions,
  });
}

async function handleCreateSession(req, res) {
  await ensureDataStore();
  const body = JSON.parse(await readBody(req) || "{}");
  const session = await createSession(body.title || "New Chat", [], null, defaultSessionProfile());
  await setActiveSession(session.id);
  sendJson(res, 200, {
    activeSessionId: session.id,
    session: {
      ...session,
      turnCount: 0,
      identity: "",
      sessionFactCount: 0,
      messages: [],
    },
  });
}

async function handleForkSession(req, res) {
  await ensureDataStore();
  const body = JSON.parse(await readBody(req) || "{}");
  const messages = Array.isArray(body.messages) ? normalizeMessages(body.messages) : [];
  const sourceSessionId = sanitizeSessionId(body.sessionId || DEFAULT_SESSION_ID);
  const title = body.title || "Forked Chat";
  const turns = messagesToTurns(messages);
  const sourceProfile = normalizeSessionProfile(await readJsonFile(getProfilePath(sourceSessionId), defaultSessionProfile()));
  const session = await createSession(title, turns, sourceSessionId, forkSessionProfile(sourceProfile));
  await setActiveSession(session.id);
  sendJson(res, 200, {
    activeSessionId: session.id,
    session: {
      ...session,
      turnCount: turns.length,
      identity: sourceProfile.identity || "",
      sessionFactCount: Array.isArray(sourceProfile.facts) ? sourceProfile.facts.length : 0,
      messages: turnsToMessages(turns),
    },
  });
}

async function handleSetActiveSession(req, res) {
  await ensureDataStore();
  const body = JSON.parse(await readBody(req) || "{}");
  const sessionId = sanitizeSessionId(body.sessionId || DEFAULT_SESSION_ID);
  await setActiveSession(sessionId);
  sendJson(res, 200, { activeSessionId: sessionId });
}

async function handleClearSession(req, res) {
  await ensureDataStore();
  const body = JSON.parse(await readBody(req) || "{}");
  const sessionId = sanitizeSessionId(body.sessionId || DEFAULT_SESSION_ID);
  const session = await getSession(sessionId);
  const now = new Date().toISOString();
  await writeJsonFile(getConversationPath(sessionId), {
    id: sessionId,
    title: session?.title || "New Chat",
    createdAt: session?.createdAt || now,
    updatedAt: now,
    turns: [],
  });
  await writeJsonFile(getSummaryPath(sessionId), defaultSummary());
  await writeJsonFile(getProfilePath(sessionId), defaultSessionProfile());
  await updateSessionMeta(sessionId, {
    updatedAt: now,
    lastUserMessage: "",
  });
  sendJson(res, 200, { sessionId });
}

async function callUpstream(payload, controller) {
  let response;
  try {
    response = await fetch(`${BASE_URL}/chat/completions`, {
      method: "POST",
      headers: {
        "Authorization": `Bearer ${API_KEY}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
  } catch (error) {
    if (error.name === "AbortError") {
      throw error;
    }
    throw error;
  }

  const text = await response.text();
  const data = parseJson(text);
  const content = data ? extractAssistantContent(data) : "";
  return {
    ok: response.ok,
    status: response.status,
    statusText: response.statusText,
    text,
    data,
    content,
  };
}

function validateUpstreamResult(result) {
  if (!result.ok) {
    return {
      status: result.status,
      message: result.data?.error?.message || result.text || result.statusText,
    };
  }

  if (!result.data) {
    return {
      status: 502,
      message: result.text
        ? "Upstream returned a non-JSON response. Check whether OPENAI_BASE_URL points to a chat completions API."
        : "Upstream returned an empty response. Check the API server logs or model name.",
    };
  }

  if (!result.content) {
    return {
      status: 502,
      message: "Upstream returned no assistant text in a recognized OpenAI-compatible response field.",
    };
  }

  return null;
}

async function buildContextMessages(frontendMessages, currentUserContent, sessionId) {
  const persona = await readTextFile(PERSONA_PATH, DEFAULT_PERSONA);
  const globalMemory = await readJsonFile(MEMORY_PATH, defaultMemory());
  const sessionProfile = normalizeSessionProfile(await readJsonFile(getProfilePath(sessionId), defaultSessionProfile()));
  sessionProfile.identity = extractSessionIdentity(currentUserContent, sessionProfile.identity);
  const currentSessionFact = extractSessionFact(currentUserContent);
  if (currentSessionFact) {
    sessionProfile.facts = Array.isArray(sessionProfile.facts) ? sessionProfile.facts : [];
    upsertFact(sessionProfile.facts, currentSessionFact, new Date().toISOString());
  }
  const summary = await readJsonFile(getSummaryPath(sessionId), defaultSummary());
  const conversation = await readJsonFile(getConversationPath(sessionId), defaultConversation(sessionId));

  const recent = frontendMessages.slice(-RECENT_MESSAGE_LIMIT);
  const relevantSnippets = findRelevantSnippets(conversation.turns || [], currentUserContent, RELEVANT_SNIPPET_LIMIT);
  const contextMessages = [
    {
      role: "system",
      content: [
        "Highest-priority assistant identity and behavior:",
        persona,
        "",
        "Identity rules:",
        "- You are the assistant speaking to the user in this chat.",
        "- Never confuse the user's identity with your identity.",
        "- If this session defines a role/persona, it is assigned to YOU, the assistant, not to a third character.",
        "- Do not introduce a separate character to satisfy the assistant persona.",
        "- Speak as that persona in first person when appropriate.",
        "- If global memory conflicts with this session profile or the latest user request, ignore global memory.",
      ].join("\n"),
    },
    {
      role: "system",
      content: buildSessionProfilePrompt(sessionProfile),
    },
    {
      role: "system",
      content: buildMemoryPrompt(globalMemory),
    },
    {
      role: "system",
      content: buildSummaryPrompt(summary),
    },
    {
      role: "system",
      content: buildRelevantPrompt(relevantSnippets),
    },
    {
      role: "system",
      content: [
        "Current response policy:",
        "- Answer the latest user request, not old requests.",
        "- If the latest user says 'you are ...' or gives a persona, bind that persona to the assistant immediately.",
        "- Do not narrate a new third role unless the user explicitly asks for a story with multiple characters.",
        "- Do not repeat previous assistant answers unless the user explicitly asks for a recap.",
        "- If old context is relevant, use it silently and provide only the new useful answer.",
      ].join("\n"),
    },
    {
      role: "system",
      content: buildRoleBindingPrompt(sessionProfile, currentUserContent),
    },
    ...recent,
  ].filter((message) => message.content && String(message.content).trim());

  return {
    messages: contextMessages,
    meta: {
      strategy: "persona-session-profile-global-memory-summary-relevant-recent",
      sessionId,
      fullMessageCount: frontendMessages.length,
      sentMessageCount: contextMessages.length,
      recentMessageLimit: RECENT_MESSAGE_LIMIT,
      recentMessageCount: recent.length,
      globalMemoryFactCount: Array.isArray(globalMemory.facts) ? globalMemory.facts.length : 0,
      sessionIdentity: sessionProfile.identity || "",
      sessionFactCount: Array.isArray(sessionProfile.facts) ? sessionProfile.facts.length : 0,
      summaryCoveredTurnCount: summary.coveredTurnCount || 0,
      relevantSnippetCount: relevantSnippets.length,
      relevantSnippets,
    },
  };
}

function buildSessionProfilePrompt(profile) {
  const facts = Array.isArray(profile.facts) ? profile.facts.slice(0, SESSION_FACT_LIMIT) : [];
  const lines = [
    "Current assistant-bound session profile. This is isolated to this conversation only.",
    "Use it to maintain YOUR current role/persona and local continuity.",
    "It has higher priority than global long-term memory.",
  ];

  if (profile.identity) {
    lines.push(`Assistant persona in this session: ${truncateText(profile.identity, SESSION_IDENTITY_MAX_CHARS)}`);
    lines.push("Interpret the persona above as: 'I, the assistant, am this persona.'");
    lines.push("Do not treat it as a third person, fictional bystander, narrator-only role, or another participant.");
  } else {
    lines.push("Assistant persona in this session: none set. Use the default assistant identity.");
  }

  if (facts.length) {
    lines.push("Session-local facts:");
    lines.push(...facts.map((fact, index) => `${index + 1}. ${fact.text}`));
  } else {
    lines.push("Session-local facts: none recorded yet.");
  }

  return lines.join("\n");
}

function buildRoleBindingPrompt(profile, currentUserContent) {
  const immediateIdentity = extractSessionIdentity(currentUserContent, "");
  const identity = immediateIdentity || profile.identity || "";

  if (!identity) {
    return "Role binding guard: no assistant persona is active; answer as the default assistant.";
  }

  return [
    "Role binding guard for the next assistant message:",
    `Active assistant persona: ${truncateText(identity, SESSION_IDENTITY_MAX_CHARS)}`,
    "The active persona is YOU, the assistant.",
    "When the user addresses 'you', they mean YOU, the assistant.",
    "Do not create or refer to an extra third character to carry this persona.",
    "Do not say 'the queen' as a separate person if the persona is queen; speak as 'I' when roleplaying is appropriate.",
    "Keep the user's latest request as the task, and keep the persona as your speaking style/identity.",
  ].join("\n");
}

function buildMemoryPrompt(memory) {
  const facts = Array.isArray(memory.facts) ? memory.facts.slice(0, MEMORY_FACT_LIMIT) : [];
  if (!facts.length) {
    return "Global long-term memory: no stable cross-session user facts recorded yet.";
  }

  return [
    "Global long-term memory. Treat these as stable cross-session user/project facts, not as session roleplay and not as requests to repeat:",
    ...facts.map((fact, index) => `${index + 1}. ${fact.text}`),
  ].join("\n");
}

function buildSummaryPrompt(summary) {
  if (!summary.text) {
    return "Conversation summary: no older summary yet.";
  }

  return [
    "Conversation summary. Use only for continuity; do not restate it unless asked:",
    summary.text,
  ].join("\n");
}

function buildRelevantPrompt(snippets) {
  if (!snippets.length) {
    return "Relevant older snippets: none found for the latest request.";
  }

  return [
    "Relevant older snippets. Use only if they help answer the latest request; avoid repeating them:",
    ...snippets.map((snippet, index) => [
      `${index + 1}. score=${snippet.score.toFixed(2)} time=${snippet.time}`,
      `USER: ${snippet.user}`,
      `ASSISTANT: ${snippet.assistant}`,
    ].join("\n")),
  ].join("\n\n");
}

function addRetryInstruction(messages, duplicateCheck) {
  const instruction = {
    role: "system",
    content: [
      "Duplicate retry instruction:",
      "The previous draft was too similar to an earlier assistant answer.",
      "Regenerate the answer with fresh wording and focus only on the latest user request.",
      "Do not reuse the earlier answer structure or opening.",
      `Similar old answer excerpt: ${truncateText(duplicateCheck.matchedText || "", 500)}`,
    ].join("\n"),
  };

  const lastUserIndex = findLastIndex(messages, (message) => message.role === "user");
  if (lastUserIndex === -1) {
    return [...messages, instruction];
  }

  return [
    ...messages.slice(0, lastUserIndex),
    instruction,
    ...messages.slice(lastUserIndex),
  ];
}

async function checkDuplicate(content, sessionId) {
  const conversation = await readJsonFile(getConversationPath(sessionId), defaultConversation(sessionId));
  const assistantTexts = (conversation.turns || [])
    .map((turn) => turn.assistant)
    .filter(Boolean)
    .slice(-30);

  let best = {
    isDuplicate: false,
    score: 0,
    matchedText: "",
    threshold: DUPLICATE_SIMILARITY_THRESHOLD,
  };

  for (const text of assistantTexts) {
    const score = similarity(content, text);
    if (score > best.score) {
      best = {
        isDuplicate: score >= DUPLICATE_SIMILARITY_THRESHOLD && normalizeText(content).length > 60,
        score,
        matchedText: truncateText(text, 800),
        threshold: DUPLICATE_SIMILARITY_THRESHOLD,
      };
    }
  }

  return best;
}

async function persistTurn(sessionId, userContent, assistantContent, meta) {
  const session = await getSession(sessionId);
  const conversation = await readJsonFile(getConversationPath(sessionId), defaultConversation(sessionId, session?.title));
  const now = new Date().toISOString();
  conversation.turns = Array.isArray(conversation.turns) ? conversation.turns : [];
  conversation.turns.push({
    id: `turn_${Date.now()}`,
    time: now,
    user: userContent,
    assistant: assistantContent,
    meta,
  });
  conversation.updatedAt = now;
  await writeJsonFile(getConversationPath(sessionId), conversation);
  await updateSessionMeta(sessionId, {
    updatedAt: now,
    title: session?.title || makeSessionTitle(userContent),
    lastUserMessage: truncateText(userContent, 120),
  });

  const sessionProfile = normalizeSessionProfile(await readJsonFile(getProfilePath(sessionId), defaultSessionProfile()));
  updateSessionProfile(sessionProfile, userContent, assistantContent, now);
  await writeJsonFile(getProfilePath(sessionId), sessionProfile);

  const globalMemory = await readJsonFile(MEMORY_PATH, defaultMemory());
  updateGlobalMemory(globalMemory, userContent, now);
  await writeJsonFile(MEMORY_PATH, globalMemory);

  const summary = buildConversationSummary(conversation.turns, SUMMARY_MAX_CHARS);
  await writeJsonFile(getSummaryPath(sessionId), summary);
}

function updateGlobalMemory(memory, userContent, now) {
  memory.facts = Array.isArray(memory.facts) ? memory.facts : [];
  const candidate = extractGlobalMemoryCandidate(userContent);
  if (!candidate) {
    memory.updatedAt = now;
    return;
  }

  const key = normalizeForCompare(candidate);
  const existing = memory.facts.find((fact) => fact.key === key);
  if (existing) {
    existing.lastSeenAt = now;
    existing.count = (existing.count || 1) + 1;
  } else {
    memory.facts.unshift({
      key,
      text: candidate,
      firstSeenAt: now,
      lastSeenAt: now,
      count: 1,
    });
  }

  memory.facts = memory.facts.slice(0, MEMORY_FACT_LIMIT);
  memory.updatedAt = now;
}

function extractGlobalMemoryCandidate(userContent) {
  const text = normalizeText(userContent);
  if (text.length < 6 || text.length > 260) {
    return "";
  }

  if (looksLikeSessionRoleplay(text)) {
    return "";
  }

  const lower = text.toLowerCase();
  const memorySignals = [
    "remember",
    "remember that",
    "prefer",
    "preference",
    "project",
    "this project",
    "i like",
    "i need",
    "call me",
    "always",
    "never",
  ];
  const cjkSignals = [
    "记住",
    "请记住",
    "以后都",
    "我的偏好",
    "我偏好",
    "我喜欢",
    "我希望",
    "我需要",
    "项目",
    "这个项目",
    "偏好",
    "需要",
    "叫我",
    "不要",
  ];

  if (!memorySignals.some((signal) => lower.includes(signal)) && !cjkSignals.some((signal) => text.includes(signal))) {
    return "";
  }

  return `User stated: ${truncateText(text, 220)}`;
}

function updateSessionProfile(profile, userContent, assistantContent, now) {
  profile.updatedAt = now;
  profile.identity = extractSessionIdentity(userContent, profile.identity);
  profile.facts = Array.isArray(profile.facts) ? profile.facts : [];

  const fact = extractSessionFact(userContent);
  if (fact) {
    upsertFact(profile.facts, fact, now);
    profile.facts = profile.facts.slice(0, SESSION_FACT_LIMIT);
  }

  profile.lastAssistantStyle = extractAssistantStyleHint(assistantContent);
}

function extractSessionIdentity(userContent, currentIdentity = "") {
  const text = normalizeText(userContent);
  if (text.length < 4 || text.length > 500) {
    return currentIdentity || "";
  }

  const lower = text.toLowerCase();
  const patterns = [
    /(?:现在开始|从现在开始|接下来|以后|当前|请|你现在|现在你)(?:.*?)(?:你是|扮演|作为|角色是|人设是)(.+)$/u,
    /(?:you are now|from now on you are|act as|roleplay as|your persona is)(.+)$/iu,
  ];

  for (const pattern of patterns) {
    const match = text.match(pattern);
    if (match?.[1]) {
      return truncateText(cleanIdentityText(cleanPersonaClause(match[1])), SESSION_IDENTITY_MAX_CHARS);
    }
  }

  const directSignals = ["你是", "扮演", "人设", "角色", "女王", "主人", "助手", "老师", "翻译", "you are", "act as"];
  if (directSignals.some((signal) => lower.includes(signal) || text.includes(signal))) {
    return truncateText(cleanIdentityText(cleanPersonaClause(text)), SESSION_IDENTITY_MAX_CHARS);
  }

  return currentIdentity || "";
}

function cleanIdentityText(value) {
  return normalizeText(value)
    .replace(/^(?:你是|你现在是|现在你是|请你扮演|扮演|作为|角色是|人设是|you are|act as)\s*/iu, "")
    .replace(/^[，,。:：\s]+/, "")
    .replace(/(?:。|\.|！|!|？|\?)?$/u, "")
    .trim();
}

function cleanPersonaClause(value) {
  const text = normalizeText(value);
  const separators = [
    "，开始",
    ", start",
    "并",
    "然后",
    "与我",
    "和我",
    "对我",
    "帮我",
    "给我",
    "开始",
  ];

  let end = text.length;
  for (const separator of separators) {
    const index = text.indexOf(separator);
    if (index > 0) {
      end = Math.min(end, index);
    }
  }

  return text.slice(0, end).trim() || text;
}

function extractSessionFact(userContent) {
  const text = normalizeText(userContent);
  if (text.length < 6 || text.length > 320) {
    return "";
  }

  const lower = text.toLowerCase();
  const localSignals = [
    "this chat",
    "in this conversation",
    "for this session",
    "当前会话",
    "这个会话",
    "这次对话",
    "本轮对话",
    "人设",
    "角色",
    "扮演",
  ];

  if (!localSignals.some((signal) => lower.includes(signal) || text.includes(signal))) {
    return "";
  }

  return `Session note: ${truncateText(text, 260)}`;
}

function looksLikeSessionRoleplay(text) {
  const lower = text.toLowerCase();
  const roleSignals = [
    "你现在是",
    "现在你是",
    "从现在开始",
    "扮演",
    "人设",
    "角色",
    "女王",
    "主人",
    "奴隶",
    "roleplay",
    "act as",
  ];

  return roleSignals.some((signal) => lower.includes(signal) || text.includes(signal));
}

function upsertFact(facts, text, now) {
  const key = normalizeForCompare(text);
  const existing = facts.find((fact) => fact.key === key);
  if (existing) {
    existing.lastSeenAt = now;
    existing.count = (existing.count || 1) + 1;
    return;
  }

  facts.unshift({
    key,
    text,
    firstSeenAt: now,
    lastSeenAt: now,
    count: 1,
  });
}

function extractAssistantStyleHint(assistantContent) {
  const text = normalizeText(assistantContent);
  if (!text) {
    return "";
  }
  return truncateText(text, 180);
}

function buildConversationSummary(turns, maxChars) {
  const now = new Date().toISOString();
  const olderTurns = turns.slice(0, Math.max(0, turns.length - Math.ceil(RECENT_MESSAGE_LIMIT / 2)));
  const lines = olderTurns.map((turn, index) => [
    `${index + 1}. ${turn.time || ""}`,
    `User: ${truncateText(normalizeText(turn.user), 220)}`,
    `Assistant: ${truncateText(normalizeText(turn.assistant), 260)}`,
  ].join("\n"));

  let text = lines.join("\n\n");
  if (text.length > maxChars) {
    text = `[Older conversation compressed. Showing the most recent summary tail.]\n${text.slice(-maxChars)}`;
  }

  return {
    updatedAt: now,
    coveredTurnCount: olderTurns.length,
    text,
  };
}

function findRelevantSnippets(turns, query, limit) {
  if (!limit || !query) {
    return [];
  }

  const queryTokens = tokenize(query);
  if (!queryTokens.size) {
    return [];
  }

  return (turns || [])
    .map((turn) => {
      const text = `${turn.user || ""}\n${turn.assistant || ""}`;
      const tokens = tokenize(text);
      const score = overlapScore(queryTokens, tokens);
      return {
        score,
        time: turn.time || "",
        user: truncateText(normalizeText(turn.user), 260),
        assistant: truncateText(normalizeText(turn.assistant), 320),
      };
    })
    .filter((snippet) => snippet.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, limit);
}

function overlapScore(queryTokens, textTokens) {
  if (!queryTokens.size || !textTokens.size) {
    return 0;
  }

  let matches = 0;
  for (const token of queryTokens) {
    if (textTokens.has(token)) {
      matches += 1;
    }
  }

  return matches / Math.sqrt(queryTokens.size * textTokens.size);
}

function similarity(a, b) {
  const aTokens = tokenize(a);
  const bTokens = tokenize(b);
  return overlapScore(aTokens, bTokens);
}

function tokenize(value) {
  const text = normalizeForCompare(value);
  const tokens = new Set();
  const words = text.match(/[a-z0-9]{2,}|[\u4e00-\u9fff]/g) || [];

  for (const word of words) {
    tokens.add(word);
  }

  const compactHan = (text.match(/[\u4e00-\u9fff]+/g) || []).join("");
  for (let i = 0; i < compactHan.length - 1; i += 1) {
    tokens.add(compactHan.slice(i, i + 2));
  }

  return tokens;
}

function summarizeAttempt(name, payload, result) {
  return {
    name,
    status: result.status,
    ok: result.ok,
    sentMessageCount: payload.messages.length,
    contentLength: result.content?.length || 0,
    responsePreview: truncateText(result.content || result.text || "", 1000),
  };
}

function buildTraceRequest(payload, contextMeta) {
  return {
    method: "POST",
    url: `${BASE_URL}/chat/completions`,
    headers: {
      "Authorization": "Bearer ***",
      "Content-Type": "application/json",
    },
    body: payload,
    context: contextMeta,
  };
}

function buildTrace(request, status, responseBody, extra = {}) {
  return {
    time: new Date().toISOString(),
    request,
    response: {
      status,
      body: responseBody,
    },
    ...extra,
  };
}

async function serveStatic(urlPath, res) {
  const pathname = urlPath === "/" ? "/index.html" : urlPath;
  const relativePath = decodeURIComponent(pathname).replace(/^\/+/, "");
  const filePath = path.normalize(path.join(PUBLIC_DIR, relativePath));

  if (filePath !== PUBLIC_DIR && !filePath.startsWith(PUBLIC_DIR + path.sep)) {
    sendText(res, 403, "Forbidden");
    return;
  }

  try {
    const content = await fsp.readFile(filePath);
    const type = MIME_TYPES[path.extname(filePath)] || "application/octet-stream";
    res.writeHead(200, {
      "Cache-Control": "no-store",
      "Content-Type": type,
    });
    res.end(content);
  } catch (error) {
    if (error.code === "ENOENT") {
      sendText(res, 404, "Not found");
      return;
    }
    throw error;
  }
}

async function ensureDataStore() {
  await fsp.mkdir(DATA_DIR, { recursive: true });
  await fsp.mkdir(SESSIONS_DIR, { recursive: true });
  await ensureTextFile(PERSONA_PATH, DEFAULT_PERSONA);
  await ensureJsonFile(MEMORY_PATH, defaultMemory());
  await migrateLegacySessionFiles();
  await ensureSessionIndex();
  await ensureAllSessionProfiles();
  await pruneGlobalMemory();
}

async function ensureTextFile(filePath, defaultText) {
  try {
    await fsp.access(filePath);
  } catch {
    await fsp.writeFile(filePath, defaultText, "utf8");
  }
}

async function ensureJsonFile(filePath, defaultValue) {
  try {
    await fsp.access(filePath);
  } catch {
    await writeJsonFile(filePath, defaultValue);
  }
}

async function migrateLegacySessionFiles() {
  const defaultDir = getSessionDir(DEFAULT_SESSION_ID);
  await fsp.mkdir(defaultDir, { recursive: true });

  const legacyConversationPath = path.join(DATA_DIR, "conversation.json");
  const legacySummaryPath = path.join(DATA_DIR, "summary.json");
  const defaultConversationPath = getConversationPath(DEFAULT_SESSION_ID);
  const defaultSummaryPath = getSummaryPath(DEFAULT_SESSION_ID);

  if (!(await pathExists(defaultConversationPath)) && await pathExists(legacyConversationPath)) {
    await fsp.copyFile(legacyConversationPath, defaultConversationPath);
  }

  if (!(await pathExists(defaultSummaryPath)) && await pathExists(legacySummaryPath)) {
    await fsp.copyFile(legacySummaryPath, defaultSummaryPath);
  }

  await ensureJsonFile(defaultConversationPath, defaultConversation(DEFAULT_SESSION_ID, "Default Chat"));
  await ensureJsonFile(defaultSummaryPath, defaultSummary());
  await ensureJsonFile(getProfilePath(DEFAULT_SESSION_ID), defaultSessionProfile());
}

async function ensureAllSessionProfiles() {
  const index = await readSessionIndex();
  for (const session of index.sessions) {
    await fsp.mkdir(getSessionDir(session.id), { recursive: true });
    await ensureJsonFile(getProfilePath(session.id), defaultSessionProfile());
  }
}

async function pruneGlobalMemory() {
  const memory = await readJsonFile(MEMORY_PATH, defaultMemory());
  const facts = Array.isArray(memory.facts) ? memory.facts : [];
  const filtered = facts.filter((fact) => {
    const text = normalizeText(fact.text);
    return text && !looksLikeSessionRoleplay(text);
  });

  if (filtered.length !== facts.length) {
    memory.facts = filtered.slice(0, MEMORY_FACT_LIMIT);
    memory.updatedAt = new Date().toISOString();
    await writeJsonFile(MEMORY_PATH, memory);
  }
}

async function ensureSessionIndex() {
  if (await pathExists(SESSION_INDEX_PATH)) {
    return;
  }

  const conversation = await readJsonFile(getConversationPath(DEFAULT_SESSION_ID), defaultConversation(DEFAULT_SESSION_ID, "Default Chat"));
  await writeJsonFile(SESSION_INDEX_PATH, {
    activeSessionId: DEFAULT_SESSION_ID,
    sessions: [{
      id: DEFAULT_SESSION_ID,
      title: "Default Chat",
      createdAt: conversation.createdAt || new Date().toISOString(),
      updatedAt: conversation.updatedAt || new Date().toISOString(),
      forkedFrom: null,
      lastUserMessage: "",
    }],
  });
}

async function readSessionIndex() {
  await ensureSessionIndex();
  const index = await readJsonFile(SESSION_INDEX_PATH, {
    activeSessionId: DEFAULT_SESSION_ID,
    sessions: [],
  });

  if (!Array.isArray(index.sessions) || !index.sessions.length) {
    index.sessions = [{
      id: DEFAULT_SESSION_ID,
      title: "Default Chat",
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      forkedFrom: null,
      lastUserMessage: "",
    }];
    index.activeSessionId = DEFAULT_SESSION_ID;
    await writeSessionIndex(index);
  }

  return index;
}

async function writeSessionIndex(index) {
  index.sessions.sort((a, b) => String(b.updatedAt || "").localeCompare(String(a.updatedAt || "")));
  await writeJsonFile(SESSION_INDEX_PATH, index);
}

async function setActiveSession(sessionId) {
  const index = await readSessionIndex();
  index.activeSessionId = sanitizeSessionId(sessionId);
  await writeSessionIndex(index);
}

async function getSession(sessionId) {
  const index = await readSessionIndex();
  return index.sessions.find((session) => session.id === sanitizeSessionId(sessionId));
}

async function updateSessionMeta(sessionId, patch) {
  const id = sanitizeSessionId(sessionId);
  const index = await readSessionIndex();
  const session = index.sessions.find((item) => item.id === id);
  if (session) {
    Object.assign(session, patch);
  }
  index.activeSessionId = id;
  await writeSessionIndex(index);
}

async function createSession(title, turns = [], forkedFrom = null, profile = defaultSessionProfile()) {
  const now = new Date().toISOString();
  const id = `session_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  const cleanTitle = truncateText(title || "New Chat", 80) || "New Chat";
  const sessionProfile = normalizeSessionProfile(profile);
  const session = {
    id,
    title: cleanTitle,
    createdAt: now,
    updatedAt: now,
    forkedFrom,
    lastUserMessage: turns.length ? truncateText(turns[turns.length - 1].user || "", 120) : "",
  };

  await fsp.mkdir(getSessionDir(id), { recursive: true });
  await writeJsonFile(getConversationPath(id), {
    id,
    title: cleanTitle,
    createdAt: now,
    updatedAt: now,
    turns,
  });
  await writeJsonFile(getSummaryPath(id), buildConversationSummary(turns, SUMMARY_MAX_CHARS));
  await writeJsonFile(getProfilePath(id), sessionProfile);

  const index = await readSessionIndex();
  index.sessions.unshift(session);
  index.activeSessionId = id;
  await writeSessionIndex(index);
  return session;
}

function getSessionDir(sessionId) {
  return path.join(SESSIONS_DIR, sanitizeSessionId(sessionId));
}

function getConversationPath(sessionId) {
  return path.join(getSessionDir(sessionId), "conversation.json");
}

function getSummaryPath(sessionId) {
  return path.join(getSessionDir(sessionId), "summary.json");
}

function getProfilePath(sessionId) {
  return path.join(getSessionDir(sessionId), "profile.json");
}

function sanitizeSessionId(value) {
  const id = String(value || DEFAULT_SESSION_ID).replace(/[^a-zA-Z0-9_-]/g, "");
  return id || DEFAULT_SESSION_ID;
}

async function pathExists(filePath) {
  try {
    await fsp.access(filePath);
    return true;
  } catch {
    return false;
  }
}

async function readTextFile(filePath, fallback) {
  try {
    return await fsp.readFile(filePath, "utf8");
  } catch {
    return fallback;
  }
}

async function readJsonFile(filePath, fallback) {
  try {
    return JSON.parse(await fsp.readFile(filePath, "utf8"));
  } catch {
    return fallback;
  }
}

async function writeJsonFile(filePath, value) {
  await fsp.mkdir(path.dirname(filePath), { recursive: true });
  await fsp.writeFile(filePath, `${JSON.stringify(value, null, 2)}\n`, "utf8");
}

function defaultMemory() {
  return {
    updatedAt: new Date().toISOString(),
    facts: [],
  };
}

function defaultSummary() {
  return {
    updatedAt: new Date().toISOString(),
    coveredTurnCount: 0,
    text: "",
  };
}

function defaultSessionProfile() {
  return {
    updatedAt: new Date().toISOString(),
    identity: "",
    facts: [],
    lastAssistantStyle: "",
  };
}

function normalizeSessionProfile(profile) {
  return {
    ...defaultSessionProfile(),
    ...profile,
    identity: truncateText(cleanIdentityText(cleanPersonaClause(profile?.identity || "")), SESSION_IDENTITY_MAX_CHARS),
    facts: Array.isArray(profile?.facts) ? profile.facts.slice(0, SESSION_FACT_LIMIT) : [],
  };
}

function forkSessionProfile(profile) {
  return {
    ...normalizeSessionProfile(profile),
    updatedAt: new Date().toISOString(),
  };
}

function defaultConversation(id = DEFAULT_SESSION_ID, title = "Default Chat") {
  return {
    id,
    title,
    createdAt: new Date().toISOString(),
    updatedAt: new Date().toISOString(),
    turns: [],
  };
}

function turnsToMessages(turns) {
  const messages = [];
  for (const turn of turns || []) {
    if (turn.user) {
      messages.push({ role: "user", content: turn.user });
    }
    if (turn.assistant) {
      messages.push({ role: "assistant", content: turn.assistant });
    }
  }
  return messages;
}

function messagesToTurns(messages) {
  const turns = [];
  let pendingUser = null;

  for (const message of messages) {
    if (message.role === "user") {
      if (pendingUser) {
        turns.push({
          id: `turn_${Date.now()}_${turns.length}`,
          time: new Date().toISOString(),
          user: pendingUser,
          assistant: "",
          meta: { forked: true },
        });
      }
      pendingUser = message.content;
      continue;
    }

    if (message.role === "assistant") {
      turns.push({
        id: `turn_${Date.now()}_${turns.length}`,
        time: new Date().toISOString(),
        user: pendingUser || "",
        assistant: message.content,
        meta: { forked: true },
      });
      pendingUser = null;
    }
  }

  if (pendingUser) {
    turns.push({
      id: `turn_${Date.now()}_${turns.length}`,
      time: new Date().toISOString(),
      user: pendingUser,
      assistant: "",
      meta: { forked: true },
    });
  }

  return turns;
}

function makeSessionTitle(userContent) {
  return truncateText(userContent || "New Chat", 60) || "New Chat";
}

async function readBody(req) {
  let body = "";
  for await (const chunk of req) {
    body += chunk;
    if (Buffer.byteLength(body) > 1024 * 1024) {
      throw new Error("Request body too large");
    }
  }
  return body;
}

function sendJson(res, status, payload) {
  res.writeHead(status, { "Content-Type": "application/json; charset=utf-8" });
  res.end(JSON.stringify(payload));
}

function sendText(res, status, text) {
  res.writeHead(status, { "Content-Type": "text/plain; charset=utf-8" });
  res.end(text);
}

function parseJson(text) {
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

function normalizeMessages(messages) {
  return messages
    .filter((message) => message && typeof message === "object")
    .map((message) => ({
      role: String(message.role || "user"),
      content: normalizeContent(message.content),
    }))
    .filter((message) => message.content);
}

function normalizeContent(value) {
  if (typeof value === "string") {
    return value;
  }

  if (Array.isArray(value)) {
    return value.map(normalizeContent).filter(Boolean).join("\n");
  }

  if (value && typeof value === "object") {
    return extractText(value) || JSON.stringify(value);
  }

  return String(value ?? "");
}

function getLastUserContent(messages) {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (messages[i].role === "user") {
      return messages[i].content;
    }
  }
  return messages[messages.length - 1]?.content || "";
}

function extractAssistantContent(data) {
  const choice = data?.choices?.[0];
  const message = choice?.message || {};
  const candidates = [
    message.content,
    message.reasoning_content,
    message.reasoning,
    message.refusal,
    message.tool_calls,
    message.function_call,
    choice?.text,
    choice?.delta?.content,
    choice?.delta?.tool_calls,
    data?.output_text,
    data?.content,
    data?.message?.content,
  ];

  for (const candidate of candidates) {
    const text = extractText(candidate);
    if (text) {
      return text;
    }
  }

  if (Array.isArray(data?.output)) {
    const text = data.output.map(extractText).filter(Boolean).join("\n").trim();
    if (text) {
      return text;
    }
  }

  const toolCalls = choice?.message?.tool_calls || choice?.delta?.tool_calls;
  if (Array.isArray(toolCalls) && toolCalls.length) {
    return [
      "The model requested a tool call, but this chat window does not execute tools yet.",
      ...toolCalls.map((call, index) => {
        const name = call.function?.name || call.name || `tool_${index + 1}`;
        const args = call.function?.arguments || call.arguments || "";
        return `${index + 1}. ${name}${args ? ` ${args}` : ""}`;
      }),
    ].join("\n");
  }

  if (choice?.message?.function_call) {
    const call = choice.message.function_call;
    return [
      "The model requested a function call, but this chat window does not execute functions yet.",
      `${call.name || "function"}${call.arguments ? ` ${call.arguments}` : ""}`,
    ].join("\n");
  }

  return "";
}

function extractText(value) {
  if (typeof value === "string") {
    return value.trim();
  }

  if (Array.isArray(value)) {
    return value.map(extractText).filter(Boolean).join("\n").trim();
  }

  if (value && typeof value === "object") {
    const candidates = [
      value.text,
      value.content,
      value.output_text,
      value.message?.content,
      value.function?.arguments,
      value.function?.name,
      value.name,
      value.arguments,
    ];

    for (const candidate of candidates) {
      const text = extractText(candidate);
      if (text) {
        return text;
      }
    }
  }

  return "";
}

function normalizeText(value) {
  const text = extractText(value) || String(value ?? "");
  return text.replace(/\s+/g, " ").trim();
}

function normalizeForCompare(value) {
  return normalizeText(value)
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\u4e00-\u9fff]+/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function truncateText(value, maxLength) {
  const text = normalizeText(value);
  if (text.length <= maxLength) {
    return text;
  }
  return `${text.slice(0, Math.max(0, maxLength - 3))}...`;
}
function findLastIndex(items, predicate) {
  for (let i = items.length - 1; i >= 0; i -= 1) {
    if (predicate(items[i], i)) {
      return i;
    }
  }
  return -1;
}

function loadEnvFile() {
  const envPath = path.join(__dirname, ".env");
  if (!fs.existsSync(envPath)) {
    return;
  }

  const lines = fs.readFileSync(envPath, "utf8").split(/\r?\n/);
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) {
      continue;
    }

    const separator = trimmed.indexOf("=");
    if (separator === -1) {
      continue;
    }

    const key = trimmed.slice(0, separator).trim();
    let value = trimmed.slice(separator + 1).trim();
    if ((value.startsWith("\"") && value.endsWith("\"")) || (value.startsWith("'") && value.endsWith("'"))) {
      value = value.slice(1, -1);
    }

    if (key && process.env[key] === undefined) {
      process.env[key] = value;
    }
  }
}
