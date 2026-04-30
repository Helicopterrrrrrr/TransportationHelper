const appShell = document.querySelector("#appShell");
const conversation = document.querySelector("#conversation");
const form = document.querySelector("#chatForm");
const input = document.querySelector("#questionInput");
const healthStatus = document.querySelector("#healthStatus");
const healthText = document.querySelector("#healthText");
const newChatButton = document.querySelector("#newChatButton");
const sendButton = form.querySelector("button");

const history = [];
let shouldAutoScroll = true;
let suppressScrollHandler = false;
let activeStreamingReply = false;

function isNearBottom() {
  const distanceFromBottom =
    document.documentElement.scrollHeight - window.innerHeight - window.scrollY;
  return distanceFromBottom < 96;
}

function updateAutoScrollPreference() {
  if (suppressScrollHandler) return;
  if (activeStreamingReply) {
    shouldAutoScroll = false;
    return;
  }
  shouldAutoScroll = isNearBottom();
}

function setChatMode(hasChat) {
  appShell.classList.toggle("has-chat", hasChat);
  appShell.classList.toggle("is-empty", !hasChat);
}

function scrollToBottom({ force = false } = {}) {
  if (!force && !shouldAutoScroll) return;
  requestAnimationFrame(() => {
    suppressScrollHandler = true;
    window.scrollTo({ top: document.documentElement.scrollHeight, behavior: "auto" });
    window.setTimeout(() => {
      suppressScrollHandler = false;
    }, 80);
  });
}

function escapeHtml(value) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function renderInlineMarkdown(text) {
  let html = escapeHtml(text);
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/\*([^*]+)\*/g, "<em>$1</em>");
  html = html.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    '<a href="$2" target="_blank" rel="noreferrer">$1</a>',
  );
  return html;
}

function renderMarkdown(markdown) {
  const lines = markdown.replace(/\r\n/g, "\n").split("\n");
  const html = [];
  let paragraph = [];
  let listType = null;
  let inCode = false;
  let codeLines = [];

  function flushParagraph() {
    if (paragraph.length === 0) return;
    html.push(`<p>${renderInlineMarkdown(paragraph.join(" "))}</p>`);
    paragraph = [];
  }

  function closeList() {
    if (!listType) return;
    html.push(`</${listType}>`);
    listType = null;
  }

  for (const rawLine of lines) {
    const line = rawLine.trimEnd();
    const trimmed = line.trim();

    if (trimmed.startsWith("```")) {
      if (inCode) {
        html.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
        codeLines = [];
        inCode = false;
      } else {
        flushParagraph();
        closeList();
        inCode = true;
      }
      continue;
    }

    if (inCode) {
      codeLines.push(line);
      continue;
    }

    if (!trimmed) {
      flushParagraph();
      closeList();
      continue;
    }

    const heading = trimmed.match(/^(#{1,3})\s+(.+)$/);
    if (heading) {
      flushParagraph();
      closeList();
      const level = heading[1].length;
      html.push(`<h${level}>${renderInlineMarkdown(heading[2])}</h${level}>`);
      continue;
    }

    const unordered = trimmed.match(/^[-*]\s+(.+)$/);
    if (unordered) {
      flushParagraph();
      if (listType !== "ul") {
        closeList();
        html.push("<ul>");
        listType = "ul";
      }
      html.push(`<li>${renderInlineMarkdown(unordered[1])}</li>`);
      continue;
    }

    const ordered = trimmed.match(/^\d+\.\s+(.+)$/);
    if (ordered) {
      flushParagraph();
      if (listType !== "ol") {
        closeList();
        html.push("<ol>");
        listType = "ol";
      }
      html.push(`<li>${renderInlineMarkdown(ordered[1])}</li>`);
      continue;
    }

    const quote = trimmed.match(/^>\s?(.+)$/);
    if (quote) {
      flushParagraph();
      closeList();
      html.push(`<blockquote>${renderInlineMarkdown(quote[1])}</blockquote>`);
      continue;
    }

    closeList();
    paragraph.push(trimmed);
  }

  if (inCode) html.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
  flushParagraph();
  closeList();
  return html.join("");
}

function appendMessage(role, content) {
  const article = document.createElement("article");
  article.className = `message ${role}`;
  const bubble = document.createElement("div");
  bubble.className = "bubble";

  if (role === "assistant") {
    const body = document.createElement("div");
    body.className = "markdown-body";
    body.innerHTML = renderMarkdown(content);
    bubble.appendChild(body);
  } else {
    bubble.textContent = content;
  }

  article.appendChild(bubble);
  conversation.appendChild(article);
  scrollToBottom({ force: role === "user" });
  return { article, bubble };
}

function appendStreamingMessage() {
  const article = document.createElement("article");
  article.className = "message assistant";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  const body = document.createElement("div");
  body.className = "markdown-body";
  body.innerHTML = '<span class="typing"><i></i><i></i><i></i></span>';
  bubble.appendChild(body);
  article.appendChild(bubble);
  conversation.appendChild(article);
  scrollToBottom();
  return { bubble, body };
}

function setBusy(isBusy) {
  sendButton.disabled = isBusy;
  input.disabled = isBusy;
  newChatButton.disabled = isBusy;
}

function autoResize() {
  input.style.height = "auto";
  const maxHeight = 190;
  const nextHeight = Math.min(input.scrollHeight, maxHeight);
  input.style.height = `${nextHeight}px`;
  input.style.overflowY = input.scrollHeight > maxHeight ? "auto" : "hidden";
}

function renderCitations(bubble, sources) {
  if (!sources || sources.length === 0) return;
  const seen = new Set();
  const names = sources
    .map((source) => source.title || source.source || "未知来源")
    .filter((name) => {
      if (seen.has(name)) return false;
      seen.add(name);
      return true;
    });
  if (names.length === 0) return;

  const box = document.createElement("div");
  box.className = "citation-box";
  for (const name of names) {
    const chip = document.createElement("span");
    chip.className = "citation-chip";
    chip.title = name;
    chip.textContent = name;
    box.appendChild(chip);
  }
  bubble.classList.add("has-citations");
  bubble.appendChild(box);
}

async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    const ready =
      data.api_key_configured &&
      data.chroma_dir_exists &&
      data.embedding_model_dir_exists &&
      (!data.warnings || data.warnings.length === 0);
    healthStatus.classList.toggle("ready", ready);
    healthStatus.classList.toggle("error", !ready);
    healthText.textContent = ready ? "就绪" : "待检查";
  } catch {
    healthStatus.classList.add("error");
    healthText.textContent = "离线";
  }
}

function parseStreamLine(line) {
  if (!line.trim()) return null;
  return JSON.parse(line);
}

async function submitQuestion(question) {
  setChatMode(true);
  shouldAutoScroll = true;
  activeStreamingReply = false;
  appendMessage("user", question);
  history.push({ role: "user", content: question });
  const { bubble, body } = appendStreamingMessage();
  activeStreamingReply = true;
  setBusy(true);

  let answer = "";
  let pending = "";

  try {
    const response = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        history: history.slice(-12),
      }),
    });
    if (!response.ok || !response.body) throw new Error("请求失败");

    const reader = response.body.getReader();
    const decoder = new TextDecoder();

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      pending += decoder.decode(value, { stream: true });
      const lines = pending.split("\n");
      pending = lines.pop() || "";

      for (const line of lines) {
        const event = parseStreamLine(line);
        if (!event) continue;
        if (event.type === "error") throw new Error(event.detail || "请求失败");
        if (event.type === "token") {
          answer += event.content || "";
          body.innerHTML = renderMarkdown(answer);
          scrollToBottom();
        }
        if (event.type === "done") {
          answer = event.answer || answer;
          body.innerHTML = renderMarkdown(answer);
          renderCitations(bubble, event.sources || []);
          scrollToBottom();
        }
      }
    }

    if (pending.trim()) {
      const event = parseStreamLine(pending);
      if (event?.type === "error") throw new Error(event.detail || "请求失败");
    }

    history.push({ role: "assistant", content: answer });
  } catch (error) {
    answer = `请求未完成：${error.message}`;
    body.innerHTML = renderMarkdown(answer);
  } finally {
    activeStreamingReply = false;
    setBusy(false);
    input.focus();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (!question) return;
  input.value = "";
  autoResize();
  submitQuestion(question);
});

newChatButton.addEventListener("click", () => {
  history.length = 0;
  conversation.replaceChildren();
  setChatMode(false);
  shouldAutoScroll = true;
  activeStreamingReply = false;
  input.value = "";
  autoResize();
  input.focus();
});

window.addEventListener("scroll", updateAutoScrollPreference, { passive: true });
window.addEventListener("wheel", updateAutoScrollPreference, { passive: true });
window.addEventListener("touchmove", updateAutoScrollPreference, { passive: true });

input.addEventListener("input", autoResize);
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

checkHealth();
autoResize();
setChatMode(false);
