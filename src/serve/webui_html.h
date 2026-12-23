#pragma once
// Modern Zero-CDN Bilingual (KO / EN) Browser WebUI for BlackwellXceed Unified Server (`vx serve`).
// Served on `GET /` (when `Accept` includes `text/html`) and unconditionally on `GET /ui` / `GET /index.html`.
// Split into <8 KB chunks to stay well under MSVC C2026 (16,380-byte raw string literal limit).
#include <string>
#include <string_view>

namespace vx::serve {

inline const std::string& webui_playground_html() {
  static const std::string html = []() {
    static constexpr std::string_view kPart1 = R"HTML(<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"/>
<title>BlackwellXceed WebUI</title>
<style>
:root{
  --bg:#0b0f17;--bg2:#101623;--panel:#131b2b;--panel2:#192338;--border:#24324c;
  --txt:#e6edf7;--muted:#8fa2bf;--acc:#38bdf8;--acc2:#2563eb;--ok:#22c55e;--warn:#f59e0b;--err:#ef4444;
  --code-bg:#0a0f19;--user-bg:#172554;--user-bd:#1e3a8a;--shadow:0 6px 24px rgba(0,0,0,.35);
}
[data-theme="light"]{
  --bg:#f4f7fb;--bg2:#eaf0f8;--panel:#ffffff;--panel2:#f1f5f9;--border:#d5dfed;
  --txt:#0f172a;--muted:#52637d;--acc:#0284c7;--acc2:#2563eb;--ok:#16a34a;--warn:#d97706;--err:#dc2626;
  --code-bg:#f8fafc;--user-bg:#dbeafe;--user-bd:#93c5fd;--shadow:0 4px 18px rgba(15,23,42,.08);
}
*{box-sizing:border-box}
html,body{margin:0;padding:0;height:100dvh;background:var(--bg);color:var(--txt);font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Noto Sans KR",sans-serif;overflow:hidden}
.app{display:flex;height:100dvh;width:100%}
.sidebar{width:260px;background:var(--panel);border-right:1px solid var(--border);display:flex;flex-direction:column;flex-shrink:0;transition:transform .2s ease}
.side-top{padding:12px;border-bottom:1px solid var(--border);display:flex;gap:8px;align-items:center}
.chat-list{flex:1;overflow-y:auto;padding:8px;display:flex;flex-direction:column;gap:4px}
.chat-item{display:flex;align-items:center;justify-content:space-between;gap:6px;padding:8px 10px;border-radius:8px;cursor:pointer;border:1px solid transparent;font-size:13px;color:var(--txt)}
.chat-item:hover{background:var(--panel2)}
.chat-item.active{background:var(--panel2);border-color:var(--acc)}
.chat-title{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.chat-del{background:none;border:none;color:var(--muted);padding:2px 5px;border-radius:4px;font-size:13px;cursor:pointer}
.chat-del:hover{color:var(--err);background:rgba(239,68,68,.12)}
.side-foot{padding:10px 12px;border-top:1px solid var(--border);display:flex;gap:6px;flex-wrap:wrap}
.main{flex:1;display:flex;flex-direction:column;min-width:0;height:100dvh}
header{padding:10px 16px;background:var(--panel);border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.hdr-left,.hdr-right{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.brand{font-weight:700;font-size:15px;letter-spacing:-.2px}
.pill{font-size:11.5px;padding:2px 9px;border-radius:999px;background:var(--panel2);border:1px solid var(--border);color:var(--acc);font-family:ui-monospace,Consolas,monospace;display:inline-flex;align-items:center;gap:5px}
.pill.ok{color:var(--ok)}
.pill.warn{color:var(--warn)}
.pill.err{color:var(--err)}
.dot{width:7px;height:7px;border-radius:50%;background:currentColor;display:inline-block}
.kv-bar{width:64px;height:6px;background:var(--bg);border-radius:999px;overflow:hidden;border:1px solid var(--border);display:inline-block;vertical-align:middle}
.kv-fill{height:100%;background:var(--acc);width:0%;transition:width .3s}
button{background:var(--acc2);color:#fff;border:none;border-radius:8px;padding:7px 12px;font-weight:600;cursor:pointer;font-size:12.5px;display:inline-flex;align-items:center;gap:5px}
button:hover{filter:brightness(1.08)}
button:disabled{opacity:.5;cursor:not-allowed}
button.sec{background:var(--panel2);color:var(--txt);border:1px solid var(--border)}
button.danger{background:var(--err);color:#fff}
button.icon-btn{padding:6px 9px;background:var(--panel2);color:var(--txt);border:1px solid var(--border)}
select,input[type=number],input[type=password],input[type=text]{background:var(--bg2);color:var(--txt);border:1px solid var(--border);border-radius:7px;padding:5px 8px;font-size:12.5px}
.body-wrap{flex:1;display:flex;min-height:0;position:relative}
#chat{flex:1;overflow-y:auto;padding:18px 20px;display:flex;flex-direction:column;gap:14px;max-width:960px;width:100%;margin:0 auto}
.empty{margin:auto;text-align:center;color:var(--muted);max-width:520px;padding:24px}
.empty h2{margin:0 0 8px;color:var(--txt);font-size:19px}
.msg{padding:13px 16px;border-radius:12px;border:1px solid var(--border);background:var(--panel);word-break:break-word;box-shadow:var(--shadow)}
.msg.user{align-self:flex-end;background:var(--user-bg);border-color:var(--user-bd);max-width:86%}
.msg.assistant{align-self:flex-start;width:100%}
.msg-head{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;font-size:11.5px;color:var(--muted)}
.msg-actions{display:flex;gap:4px;opacity:.75}
.msg:hover .msg-actions{opacity:1}
.msg-act{background:none;border:1px solid var(--border);color:var(--muted);padding:2px 7px;border-radius:5px;font-size:11px;cursor:pointer}
.msg-act:hover{color:var(--txt);border-color:var(--acc)}
.md p{margin:0 0 8px}.md p:last-child{margin-bottom:0}
.md h1,.md h2,.md h3{margin:10px 0 6px;line-height:1.3}.md h1{font-size:18px}.md h2{font-size:16px}.md h3{font-size:14.5px}
.md ul,.md ol{margin:4px 0 8px;padding-left:22px}
.md blockquote{margin:6px 0;padding:4px 12px;border-left:3px solid var(--acc);color:var(--muted);background:var(--bg2);border-radius:0 6px 6px 0}
.md code{background:var(--code-bg);border:1px solid var(--border);padding:1px 5px;border-radius:4px;font-family:ui-monospace,Consolas,monospace;font-size:12.5px}
.code-wrap{margin:8px 0;border:1px solid var(--border);border-radius:8px;overflow:hidden;background:var(--code-bg)}
.code-bar{display:flex;justify-content:space-between;align-items:center;padding:5px 10px;background:var(--panel2);border-bottom:1px solid var(--border);font-size:11.5px;color:var(--muted);font-family:ui-monospace,Consolas,monospace}
.code-wrap pre{margin:0;padding:10px 12px;overflow-x:auto;font:12.5px/1.5 ui-monospace,Consolas,monospace}
.code-wrap pre code{background:none;border:none;padding:0}
.md table{border-collapse:collapse;width:100%;margin:8px 0;font-size:12.5px}
.md th,.md td{border:1px solid var(--border);padding:5px 8px;text-align:left}
.md th{background:var(--panel2)}
details.think{margin-bottom:10px;border:1px solid var(--border);border-radius:8px;background:var(--bg2);padding:6px 10px}
details.think summary{cursor:pointer;font-size:12px;color:var(--muted);font-weight:600;user-select:none}
.think-body{margin-top:6px;font-size:12.5px;color:var(--muted);white-space:pre-wrap;border-top:1px dashed var(--border);padding-top:6px}
.toolcall{font-size:12px;color:var(--acc);background:var(--code-bg);border:1px solid var(--border);border-radius:7px;padding:8px 10px;margin-top:8px;font-family:ui-monospace,Consolas,monospace;white-space:pre-wrap}
.meta{margin-top:9px;padding-top:7px;border-top:1px dashed var(--border);font-size:11.5px;color:var(--muted);font-family:ui-monospace,Consolas,monospace;display:flex;gap:12px;flex-wrap:wrap}
.meta .hit{color:var(--ok);font-weight:600}
.img-strip{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:6px}
.img-thumb{position:relative;border:1px solid var(--border);border-radius:8px;overflow:hidden;width:64px;height:64px;background:var(--bg2)}
.img-thumb img{width:100%;height:100%;object-fit:cover;display:block}
.img-thumb button{position:absolute;top:2px;right:2px;padding:0 5px;font-size:11px;border-radius:999px;background:rgba(0,0,0,.75);color:#fff}
.msg-imgs{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px}
.msg-imgs img{max-height:160px;max-width:240px;border-radius:8px;border:1px solid var(--border)}
.settings{width:300px;background:var(--panel);border-left:1px solid var(--border);padding:14px;overflow-y:auto;display:none;flex-direction:column;gap:11px;flex-shrink:0}
.settings.open{display:flex}
.field{display:flex;flex-direction:column;gap:4px;font-size:12px;color:var(--muted)}
.field label{display:flex;justify-content:space-between;align-items:center}
.field textarea{background:var(--bg2);color:var(--txt);border:1px solid var(--border);border-radius:7px;padding:7px 9px;font:12px/1.45 ui-monospace,Consolas,monospace;min-height:66px;resize:vertical}
.field-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
footer{background:var(--panel);border-top:1px solid var(--border);padding:10px 16px}
.composer{max-width:960px;margin:0 auto;display:flex;flex-direction:column;gap:7px}
.comp-row{display:flex;gap:8px;align-items:flex-end}
#promptBox{flex:1;background:var(--bg2);color:var(--txt);border:1px solid var(--border);border-radius:10px;padding:10px 12px;font:inherit;resize:none;min-height:46px;max-height:200px}
#promptBox.dragover{border-color:var(--acc);box-shadow:0 0 0 2px rgba(56,189,248,.25)}
.banner{background:rgba(245,158,11,.15);border-bottom:1px solid var(--warn);color:var(--warn);padding:7px 16px;font-size:12.5px;display:none;text-align:center}
.banner.show{display:block}
.mobile-only{display:none}
@media(max-width:860px){
  .mobile-only{display:inline-flex}
  .sidebar{position:fixed;left:0;top:0;bottom:0;z-index:30;transform:translateX(-100%);box-shadow:var(--shadow)}
  .sidebar.open{transform:translateX(0)}
  .settings{position:fixed;right:0;top:0;bottom:0;z-index:30;box-shadow:var(--shadow)}
}
</style>
</head>
<body>
<div class="app">
  <aside class="sidebar" id="sidebar">
    <div class="side-top">
      <button id="newChatBtn" style="flex:1">+ New Chat</button>
      <button class="icon-btn mobile-only" id="closeSideBtn">&times;</button>
    </div>
    <div class="chat-list" id="chatList"></div>
    <div class="side-foot">
      <button class="sec" id="exportMdBtn" style="flex:1">Export .md</button>
      <button class="sec" id="exportJsonBtn" style="flex:1">Export .json</button>
    </div>
  </aside>
  <div class="main">
    <header>
      <div class="hdr-left">
        <button class="icon-btn mobile-only" id="menuBtn">&#9776;</button>
        <span class="brand">BlackwellXceed WebUI</span>
        <select id="modelSelect" title="Model"></select>
        <span class="pill" id="statusPill"><span class="dot"></span><span id="statusTxt">connecting...</span></span>
      </div>
      <div class="hdr-right">
        <span class="pill" id="kvPill" title="KV Pool"><span id="kvTxt">KV --</span> <span class="kv-bar"><span class="kv-fill" id="kvFill"></span></span></span>
        <button class="icon-btn" id="langBtn">KO/EN</button>
        <button class="icon-btn" id="themeBtn">Theme</button>
        <button class="icon-btn" id="settingsBtn">Settings</button>
      </div>
    </header>
    <div class="banner" id="loadBanner"></div>
    <div class="body-wrap">
      <main id="chat"></main>
      <aside class="settings" id="settingsPane">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <strong data-i18n="settings">Settings</strong>
          <button class="icon-btn" id="closeSettingsBtn">&times;</button>
        </div>
        <div class="field"><label data-i18n="systemPrompt">System Prompt</label><textarea id="sysPrompt" placeholder="You are a helpful assistant."></textarea></div>
        <div class="field-grid">
          <div class="field"><label>Temp</label><input id="temp" type="number" step="0.05" min="0" max="2" value="0.0"/></div>
          <div class="field"><label>Max Tokens</label><input id="maxTok" type="number" step="64" min="16" max="131072" value="4096"/></div>
          <div class="field"><label>Top-P</label><input id="topP" type="number" step="0.05" min="0.01" max="1" value="1.0"/></div>
          <div class="field"><label>Top-K</label><input id="topK" type="number" step="1" min="0" max="1000" value="0"/></div>
          <div class="field"><label>Min-P</label><input id="minP" type="number" step="0.01" min="0" max="0.99" value="0.0"/></div>
          <div class="field"><label>Repeat Pen.</label><input id="repPen" type="number" step="0.05" min="0.5" max="2.5" value="1.0"/></div>
          <div class="field"><label>Seed</label><input id="seedBox" type="number" placeholder="auto"/></div>
          <div class="field"><label>Reasoning</label>
            <select id="reasonSel">
              <option value="auto" selected>auto</option><option value="low">low</option>
              <option value="medium">medium</option><option value="high">high</option>
              <option value="xhigh">xhigh</option><option value="none">none</option>
            </select>
          </div>
        </div>
        <div class="field"><label>API Key (Bearer / x-api-key)</label><input id="apiKey" type="password" placeholder="optional"/></div>
        <div class="field"><label data-i18n="jsonSchema">JSON Schema (Structured Outputs)</label>
          <textarea id="schemaBox" placeholder='{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}'></textarea>
        </div>
      </aside>
    </div>
    <footer>
      <div class="composer">
        <div class="img-strip" id="imgStrip"></div>
        <div class="comp-row">
          <input id="imgFile" type="file" accept="image/*" multiple style="display:none"/>
          <button class="sec" id="attachBtn" title="Attach image">Img</button>
          <textarea id="promptBox" rows="1" placeholder="Send a message... (Enter to send, Shift+Enter newline, Ctrl+V paste image)"></textarea>
          <button id="sendBtn">Send</button>
        </div>
      </div>
    </footer>
  </div>
</div>
)HTML";

    static constexpr std::string_view kPart2 = R"HTML(<script>
const I18N = {
  en: {
    newChat: "+ New Chat", settings: "Settings", systemPrompt: "System Prompt",
    jsonSchema: "JSON Schema (Structured Outputs)", send: "Send", stop: "Stop",
    placeholder: "Message... (Enter to send, Shift+Enter newline, Ctrl+V paste image)",
    emptyTitle: "BlackwellXceed Unified Playground",
    emptyDesc: "Zero-dependency Blackwell CUDA inference UI with OpenAI / Responses / Anthropic / Ollama APIs, Radix KV prefix cache, Vision paste/drop, and Router Mode.",
    thinking: "Thinking", copy: "Copy", copied: "Copied", regen: "Regenerate", edit: "Edit",
    loadingModel: "Loading model weights into GPU VRAM...", ready: "ready", offline: "offline"
  },
  ko: {
    newChat: "+ 새 대화", settings: "설정", systemPrompt: "시스템 프롬프트",
    jsonSchema: "JSON Schema (구조화 출력)", send: "전송", stop: "중단",
    placeholder: "메시지 입력... (Enter 전송, Shift+Enter 줄바꿈, Ctrl+V 이미지 붙여넣기)",
    emptyTitle: "BlackwellXceed 통합 플레이그라운드",
    emptyDesc: "OpenAI / Responses / Anthropic / Ollama API, Radix KV 프리픽스 캐시, 비전 이미지 드래그·붙여넣기, 라우터 핫스왑을 지원하는 오프라인 WebUI입니다.",
    thinking: "추론 과정", copy: "복사", copied: "복사됨", regen: "재생성", edit: "편집",
    loadingModel: "GPU VRAM에 모델 가중치를 불러오는 중입니다...", ready: "준비됨", offline: "오프라인"
  }
};

const CHATS_KEY = "bx_chats";
const TOMB_KEY = "bx_deleted";
let lang = localStorage.getItem("bx_lang") || ((navigator.language || "").toLowerCase().startsWith("ko") ? "ko" : "en");
let theme = localStorage.getItem("bx_theme") || "dark";
let msgSeq = 0;
let storeLockTail = Promise.resolve();
function withStoreLock(fn){
  const run = async () => {
    if (typeof navigator !== "undefined" && navigator.locks && typeof navigator.locks.request === "function"){
      return await navigator.locks.request("bx_chat_store", async () => await fn());
    }
    return await fn();
  };
  const p = storeLockTail.then(run, run);
  storeLockTail = p.catch(() => {});
  return p;
}
function makeMsgId(){
  return "m_" + Date.now().toString(36) + "_" + (++msgSeq).toString(36) + "_" + Math.random().toString(36).slice(2, 6);
}
function isPersistableMsg(m){
  if (!m || typeof m !== "object" || m.draft) return false;
  if (m.role === "assistant" && msgScore(m) === 0) return false;
  return true;
}
function stripDraftsForStorage(chatList){
  return (chatList || []).map(c => ({
    id: c.id,
    title: c.title || "",
    messages: (c.messages || []).filter(isPersistableMsg).map(m => {
      const cp = Object.assign({}, m);
      delete cp.draft;
      delete cp.hiddenForRegen;
      return cp;
    }),
    rev: Number(c.rev) || 0,
    editEpoch: Number(c.editEpoch) || 0,
    regenEpoch: Number(c.regenEpoch) || 0,
    replacedMsgs: (c.replacedMsgs && typeof c.replacedMsgs === "object" && !Array.isArray(c.replacedMsgs))
      ? Object.assign({}, c.replacedMsgs) : {},
    updatedAt: Number(c.updatedAt) || 0
  }));
}
function normalizeMessage(m, fallbackIdx){
  if (!m || typeof m !== "object") return null;
  const now = Date.now();
  const id = (typeof m.id === "string" && m.id) ? m.id : ("m_leg_" + fallbackIdx);
  const out = {
    id,
    role: m.role === "assistant" ? "assistant" : "user",
    text: typeof m.text === "string" ? m.text : "",
    createdAt: Number(m.createdAt) || 0,
    updatedAt: Number(m.updatedAt) || Number(m.createdAt) || 0
  };
  if (m.draft) out.draft = true;
  if (m.hiddenForRegen) out.hiddenForRegen = true;
  if (typeof m.model === "string" && m.model) out.model = m.model;
  if (typeof m.replyTo === "string" && m.replyTo) out.replyTo = m.replyTo;
  if (Array.isArray(m.images) && m.images.length) out.images = m.images.slice();
  if (typeof m.reasoning === "string" && m.reasoning) out.reasoning = m.reasoning;
  if (typeof m.thinkSec === "number" && m.thinkSec > 0) out.thinkSec = m.thinkSec;
  if (Array.isArray(m.tool_calls) && m.tool_calls.length) out.tool_calls = m.tool_calls.slice();
  if (m.meta && typeof m.meta === "object") out.meta = Object.assign({}, m.meta);
  if (!out.createdAt) out.createdAt = now;
  return out;
}
function makeChat(){
  const now = Date.now();
  return { id: "c_" + now + "_" + Math.random().toString(36).slice(2, 7), title: "", messages: [], rev: 0, editEpoch: 0, regenEpoch: 0, replacedMsgs: {}, updatedAt: now };
}
function normalizeChat(c){
  if (!c || typeof c !== "object") return null;
  const id = (typeof c.id === "string" && c.id) ? c.id : ("c_" + Date.now() + "_" + Math.random().toString(36).slice(2, 7));
  const rawMsgs = Array.isArray(c.messages) ? c.messages : [];
  const msgs = [];
  for (let i = 0; i < rawMsgs.length; i++){
    const nm = normalizeMessage(rawMsgs[i], i);
    if (nm) msgs.push(nm);
  }
  const rep = (c.replacedMsgs && typeof c.replacedMsgs === "object" && !Array.isArray(c.replacedMsgs))
    ? Object.assign({}, c.replacedMsgs) : {};
  return {
    id,
    title: typeof c.title === "string" ? c.title : "",
    messages: msgs,
    rev: Number(c.rev) || (msgs.length ? 1 : 0),
    editEpoch: Number(c.editEpoch) || 0,
    regenEpoch: Number(c.regenEpoch) || 0,
    replacedMsgs: rep,
    updatedAt: Number(c.updatedAt) || 0
  };
}
function msgScore(m){
  return (m.text ? m.text.length : 0) + (m.reasoning ? m.reasoning.length : 0) +
    ((m.tool_calls && m.tool_calls.length) ? 10 : 0) + (m.meta ? 1 : 0);
}
function pickNewerMsg(a, b){
  const sa = msgScore(a), sb = msgScore(b);
  if (sb !== sa && (sa === 0 || sb === 0)) return sb > sa ? b : a;
  if ((b.updatedAt || 0) !== (a.updatedAt || 0)) return (b.updatedAt || 0) > (a.updatedAt || 0) ? b : a;
  return sb >= sa ? b : a;
}
function mergeChatPair(prev, cur){
  if ((cur.editEpoch || 0) !== (prev.editEpoch || 0)){
    return (cur.editEpoch || 0) > (prev.editEpoch || 0) ? cur : prev;
  }
  // P1-5 (R12): Per-message replacement tombstones (`replacedMsgs`) allow Regenerate to replace `A2` -> `A2_new`
  // WITHOUT bumping chat-wide `editEpoch`, so an earlier independent stream (`Q1 -> A1`) continues & merges cleanly!
  const mergedReplaced = Object.assign({}, prev.replacedMsgs || {}, cur.replacedMsgs || {});
  const isReplaced = id => Number(mergedReplaced[id]) > 0;
  const byMsgId = new Map();
  const ordered = [];
  for (const m of prev.messages){
    if (isReplaced(m.id)) continue;
    byMsgId.set(m.id, m);
    ordered.push(m.id);
  }
  const unseen = [];
  for (const m of cur.messages){
    if (isReplaced(m.id)) continue;
    const ex = byMsgId.get(m.id);
    if (ex){
      byMsgId.set(m.id, pickNewerMsg(ex, m));
    } else {
      byMsgId.set(m.id, m);
      unseen.push(m);
    }
  }
  for (const m of unseen){
    if (m.replyTo){
      const pi = ordered.indexOf(m.replyTo);
      if (pi !== -1){
        ordered.splice(pi + 1, 0, m.id);
        continue;
      }
    }
    ordered.push(m.id);
  }
  const mergedMsgs = ordered.map(id => byMsgId.get(id)).filter(Boolean);
  return {
    id: prev.id,
    title: cur.title || prev.title || "",
    messages: mergedMsgs,
    rev: Math.max(prev.rev || 0, cur.rev || 0),
    editEpoch: Math.max(prev.editEpoch || 0, cur.editEpoch || 0),
    regenEpoch: Math.max(prev.regenEpoch || 0, cur.regenEpoch || 0),
    replacedMsgs: mergedReplaced,
    updatedAt: Math.max(prev.updatedAt || 0, cur.updatedAt || 0)
  };
}
function readStoredState(){
  let arr = [], tombs = {};
  try {
    const raw = JSON.parse(localStorage.getItem(CHATS_KEY) || "[]");
    if (Array.isArray(raw)) {
      arr = raw.map(normalizeChat).filter(Boolean).map(c => {
        c.messages = c.messages.filter(isPersistableMsg);
        return c;
      });
    }
  } catch {}
  try {
    const rawT = JSON.parse(localStorage.getItem(TOMB_KEY) || "{}");
    if (rawT && typeof rawT === "object" && !Array.isArray(rawT)) tombs = rawT;
  } catch {}
  return { chats: arr, tombs };
}
function mergeChatStates(localChats, remoteChats, localTombs, remoteTombs){
  const tombs = Object.assign({}, remoteTombs || {}, localTombs || {});
  for (const id of Object.keys(remoteTombs || {})){
    tombs[id] = Math.max(Number(tombs[id]) || 0, Number(remoteTombs[id]) || 0);
  }
  const tombKeys = Object.keys(tombs);
  if (tombKeys.length > 500){
    tombKeys.sort((a, b) => (tombs[b] || 0) - (tombs[a] || 0));
    for (const oldId of tombKeys.slice(500)) delete tombs[oldId];
  }
  const byId = new Map();
  const ingest = list => {
    for (const raw of (list || [])){
      const c = normalizeChat(raw);
      if (!c) continue;
      if (Number(tombs[c.id]) > 0) continue;
      const prev = byId.get(c.id);
      byId.set(c.id, prev ? mergeChatPair(prev, c) : c);
    }
  };
  ingest(remoteChats);
  ingest(localChats);
  const merged = Array.from(byId.values()).sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
  if (!merged.length) merged.push(makeChat());
  return { chats: merged, tombs };
}
const initState = readStoredState();
let chats = initState.chats.length ? initState.chats : [makeChat()];
let deletedChats = initState.tombs;
const knownDeletedIds = new Set(Object.keys(deletedChats).filter(id => Number(deletedChats[id]) > 0));
let activeChatId = chats[0].id;
const chatDrafts = new Map();
const plainDraftIds = new Map();  // chatId -> unique draftId string
const activeReads = [];  // { seq, draftId, ownerKind: "plain"|"edit"|"orphan"|"recovered", chatId, editMsgId, cancelled }
const failedReadsByDraft = new Map();  // P1-2 (R16): draftId -> [{ seq, name }] preserving pre-submit FileReader failures!
let readSeq = 0;
let draftSeq = 0;
let failSeq = 0;
let savedPlainBeforeEdit = null;  // { chatId, draftId, text, images } — ONLY non-null while editingState != null
let draftChatId = "";
let orphanedDraft = null;  // { id, fromChatId, kind, text, images }
const recoveredDrafts = [];  // [{ id, fromChatId, kind, text, images }]
const parkedDrafts = new Map();  // draftId -> { id, chatId, kind, text, images } (R13 P1-4/P1-5)
// P1-3 (R15): Per-array selection-order sequence tracker so out-of-order FileReader completions ALWAYS preserve
// exact user selection order (`[A, B]`) across composer, chatDrafts, parkedDrafts, orphan, and recovered drafts!
const imgSeqMap = new WeakMap();
function getImgSeqs(arr){
  let s = imgSeqMap.get(arr);
  if (!s){ s = arr.map(() => 0); imgSeqMap.set(arr, s); }
  while (s.length > arr.length) s.pop();
  while (s.length < arr.length) s.push(0);
  return s;
}
function cloneImagesWithSeqs(arr){
  const copy = (arr || []).slice();
  const src = (arr && imgSeqMap.has(arr)) ? getImgSeqs(arr).slice() : copy.map(() => 0);
  imgSeqMap.set(copy, src);
  return copy;
}
function concatImagesWithSeqs(a, b){
  const aa = a || [], bb = b || [];
  const sa = imgSeqMap.has(aa) ? getImgSeqs(aa) : aa.map(() => 0);
  const sb = imgSeqMap.has(bb) ? getImgSeqs(bb) : bb.map(() => 0);
  const pairs = [];
  for (let i = 0; i < aa.length; i++) pairs.push({ url: aa[i], seq: sa[i] || 0, ord: pairs.length });
  for (let i = 0; i < bb.length; i++) pairs.push({ url: bb[i], seq: sb[i] || 0, ord: pairs.length });
  // P1-3 (R16): Always maintain strictly non-decreasing selection `seq` order across merges!
  pairs.sort((x, y) => (x.seq - y.seq) || (x.ord - y.ord));
  const out = pairs.map(p => p.url);
  imgSeqMap.set(out, pairs.map(p => p.seq));
  return out;
}
function insertImageBySeq(arr, seq, url){
  const seqs = getImgSeqs(arr);
  let pos = seqs.length;
  while (pos > 0 && seqs[pos - 1] > seq) pos--;
  arr.splice(pos, 0, url);
  seqs.splice(pos, 0, seq);
}
function removeImageAt(arr, idx){
  const seqs = getImgSeqs(arr);
  arr.splice(idx, 1);
  seqs.splice(idx, 1);
}
let pendingImages = [];
let editingState = null;  // { chatId, msgId, baseRev, editEpoch, tailMsgIds }
let abortCtrl = null;
let sendingPending = false;
let draftEpoch = 0;
let activeStream = null;  // { chatId, msgId, replyTo, editEpoch, replaceMsgId }
let renderedChatSnapshot = null;  // { chatId, editEpoch, msgIds } — immutable snapshot frozen inside renderChat()
let activeErrorMsg = "";
let serverInfo = { model: "", loaded: true, vision: false, max_context: 4096 };
let modelLoadState = new Map();

const $ = id => document.getElementById(id);
const chatEl = $("chat"), promptEl = $("promptBox"), sendBtn = $("sendBtn");

function t(k){ return (I18N[lang] || I18N.en)[k] || k; }
function findChatById(id){ return chats.find(c => c.id === id) || null; }
function activeChat(){ return findChatById(activeChatId) || chats[0]; }
function isChatDeleted(id){
  if (!id) return false;
  if (Number(deletedChats[id]) > 0) return true;
  const remote = readStoredState();
  return Number(remote.tombs[id]) > 0;
}
function touchChat(c){
  if (!c || Number(deletedChats[c.id]) > 0) return;
  c.rev = (Number(c.rev) || 0) + 1;
  c.updatedAt = Date.now();
}
function saveChatsSyncNow(){
  const remote = readStoredState();
  const merged = mergeChatStates(chats, remote.chats, deletedChats, remote.tombs);
  chats = merged.chats;
  deletedChats = merged.tombs;
  syncRemoteTombstones();
  if (!chats.some(c => c.id === activeChatId)) handleActiveChatRemotelyDeleted(activeChatId);
  try {
    localStorage.setItem(CHATS_KEY, JSON.stringify(stripDraftsForStorage(chats)));
    localStorage.setItem(TOMB_KEY, JSON.stringify(deletedChats));
  } catch (e) {
    const b = $("loadBanner");
    if (b) {
      activeErrorMsg = lang === "ko"
        ? "브라우저 저장 공간이 가득 찼습니다 — 오래된 대화를 내보내거나 삭제해 주세요."
        : "Browser storage is full — export or delete old chats to continue saving.";
      b.textContent = activeErrorMsg;
      b.classList.add("show");
    }
  }
}
function saveChats(mutator){
  return withStoreLock(() => {
    const remote = readStoredState();
    const pre = mergeChatStates(chats, remote.chats, deletedChats, remote.tombs);
    chats = pre.chats;
    deletedChats = pre.tombs;
    if (typeof mutator === "function") mutator();
    saveChatsSyncNow();
  });
}
)HTML";

    static constexpr std::string_view kPart2b = R"HTML(function applyI18n(){
  $("newChatBtn").textContent = t("newChat");
  $("settingsBtn").textContent = t("settings");
  $("promptBox").placeholder = t("placeholder");
  $("langBtn").textContent = lang === "ko" ? "EN" : "KO";
  $("themeBtn").textContent = theme === "dark" ? "Light" : "Dark";
  sendBtn.textContent = abortCtrl ? t("stop") : t("send");
  document.querySelectorAll("[data-i18n]").forEach(el => { el.textContent = t(el.dataset.i18n); });
  if (editingState) showEditMode(editingState.chatId, editingState.msgId, editingState.baseRev, editingState.editEpoch, editingState.tailMsgIds, editingState.draftId);
  if (orphanedDraft) renderOrphanBanner();
  if (recoveredDrafts.length) renderRecoveredBanner();
  renderChat();
}

function applyTheme(){
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("bx_theme", theme);
  $("themeBtn").textContent = theme === "dark" ? "Light" : "Dark";
}

function escHtml(s){
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

function renderMarkdown(src){
  if (!src) return { html: "", blocks: [] };
  const blocks = [];
  let text = String(src).replace(/\r\n/g, "\n");
  text = text.replace(/```([a-zA-Z0-9_+#.-]*)\n([\s\S]*?)```/g, (_, langTag, code) => {
    const idx = blocks.length;
    blocks.push({ lang: langTag || "code", code });
    return "\x00CODEBLOCK_" + idx + "\x00";
  });
  const lines = text.split("\n");
  let out = "", inUl = false, inOl = false, inTbl = false;
  const closeLists = () => {
    if (inUl) { out += "</ul>"; inUl = false; }
    if (inOl) { out += "</ol>"; inOl = false; }
    if (inTbl) { out += "</tbody></table>"; inTbl = false; }
  };
  const inlineFmt = s => {
    let h = escHtml(s);
    h = h.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    h = h.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    h = h.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
    return h;
  };
  for (let i = 0; i < lines.length; i++){
    const ln = lines[i];
    const cbM = ln.match(/^\x00CODEBLOCK_(\d+)\x00$/);
    if (cbM){
      closeLists();
      const b = blocks[Number(cbM[1])];
      out += `<div class="code-wrap"><div class="code-bar"><span>${escHtml(b.lang)}</span><button class="msg-act copy-code" data-idx="${cbM[1]}">${t("copy")}</button></div><pre><code>${escHtml(b.code)}</code></pre></div>`;
      continue;
    }
    if (/^\s*\|.*\|\s*$/.test(ln)){
      const cells = ln.trim().slice(1, -1).split("|").map(c => c.trim());
      if (!inTbl){
        closeLists();
        const nextLn = lines[i + 1] || "";
        const isHdr = /^\s*\|[\s:|-]+\|\s*$/.test(nextLn);
        out += "<table><thead><tr>" + cells.map(c => `<th>${inlineFmt(c)}</th>`).join("") + "</tr></thead><tbody>";
        inTbl = true;
        if (isHdr) i++;
        continue;
      }
      out += "<tr>" + cells.map(c => `<td>${inlineFmt(c)}</td>`).join("") + "</tr>";
      continue;
    }
    if (inTbl) closeLists();
    const hM = ln.match(/^(#{1,3})\s+(.*)$/);
    if (hM){ closeLists(); out += `<h${hM[1].length}>${inlineFmt(hM[2])}</h${hM[1].length}>`; continue; }
    const bqM = ln.match(/^>\s?(.*)$/);
    if (bqM){ closeLists(); out += `<blockquote>${inlineFmt(bqM[1])}</blockquote>`; continue; }
    const ulM = ln.match(/^\s*[-*]\s+(.*)$/);
    if (ulM){
      if (inOl){ out += "</ol>"; inOl = false; }
      if (!inUl){ out += "<ul>"; inUl = true; }
      out += `<li>${inlineFmt(ulM[1])}</li>`;
      continue;
    }
    const olM = ln.match(/^\s*\d+\.\s+(.*)$/);
    if (olM){
      if (inUl){ out += "</ul>"; inUl = false; }
      if (!inOl){ out += "<ol>"; inOl = true; }
      out += `<li>${inlineFmt(olM[1])}</li>`;
      continue;
    }
    if (!ln.trim()){ closeLists(); continue; }
    closeLists();
    out += `<p>${inlineFmt(ln)}</p>`;
  }
  closeLists();
  out = out.replace(/\x00CODEBLOCK_(\d+)\x00/g, (_, idx) => {
    const b = blocks[Number(idx)];
    return `<div class="code-wrap"><div class="code-bar"><span>${escHtml(b.lang)}</span><button class="msg-act copy-code" data-idx="${idx}">${t("copy")}</button></div><pre><code>${escHtml(b.code)}</code></pre></div>`;
  });
  return { html: out, blocks };
}

function wireCopyButtons(container, blocks){
  container.querySelectorAll(".copy-code").forEach(btn => {
    btn.onclick = () => {
      const b = blocks[Number(btn.dataset.idx)];
      if (!b) return;
      navigator.clipboard?.writeText(b.code).then(() => {
        btn.textContent = t("copied");
        setTimeout(() => btn.textContent = t("copy"), 1200);
      });
    };
  });
}
)HTML";

    static constexpr std::string_view kPart3 = R"HTML(function nextDraftId(){ return "d_" + (++draftSeq); }
function getPlainDraftId(cid){
  if (!cid) return "";
  let id = plainDraftIds.get(cid);
  if (!id){ id = nextDraftId(); plainDraftIds.set(cid, id); }
  return id;
}
function rotatePlainDraftId(cid){
  if (!cid) return "";
  const id = nextDraftId();
  plainDraftIds.set(cid, id);
  return id;
}
function hasPendingReadForDraft(did){
  return Boolean(did) && activeReads.some(r => !r.cancelled && r.draftId === did);
}
function recordFailedRead(did, seq, name){
  if (!did) return;
  let arr = failedReadsByDraft.get(did);
  if (!arr){ arr = []; failedReadsByDraft.set(did, arr); }
  arr.push({ failId: ++failSeq, seq, name: name || "image" });
}
function hasFailedReadForDraft(did, maxSeq = Infinity){
  const arr = did ? failedReadsByDraft.get(did) : null;
  return Boolean(arr && arr.some(x => x.seq <= maxSeq));
}
function clearFailedReadsForDraft(did){
  if (did) failedReadsByDraft.delete(did);
}
// P0-1 (R18): Claim at most ONE ALREADY-existing failed read of the same filename at the moment a NEW
// FileReader starts (excluding any failure already claimed by another in-flight read). Concurrent reads
// started in the same batch (`[image.png, image.png]`) have `replacesFailId = 0` and can NEVER clear a
// sibling read that fails after they started!
function claimFailedReadForRetry(did, name){
  if (!did || !name) return 0;
  const arr = failedReadsByDraft.get(did);
  if (!arr || !arr.length) return 0;
  const claimed = new Set();
  for (const r of activeReads){
    if (!r.cancelled && r.draftId === did && r.replacesFailId) claimed.add(r.replacesFailId);
  }
  for (const item of arr){
    if (item.name === name && !claimed.has(item.failId)) return item.failId;
  }
  return 0;
}
function clearFailedReadById(did, failId){
  if (!did || !failId) return false;
  const arr = failedReadsByDraft.get(did);
  if (!arr || !arr.length) return false;
  const rest = arr.filter(x => x.failId !== failId);
  if (rest.length === arr.length) return false;
  if (rest.length) failedReadsByDraft.set(did, rest);
  else failedReadsByDraft.delete(did);
  return true;
}
// P1-2 (R17): Single shared draft-presence predicate including `hasFailedReadForDraft(did)` so
// follow-up drafts carrying a failed image read are NEVER overwritten as "empty"!
function draftHasState(text, images, did, trimText = false){
  const hasTxt = trimText ? Boolean((text || "").trim()) : Boolean(text);
  return hasTxt || Boolean(images && images.length) ||
         hasPendingReadForDraft(did) || hasFailedReadForDraft(did);
}
function clearActiveErrorIfNoDraftAlert(){
  const curDid = orphanedDraft
    ? orphanedDraft.id
    : (editingState ? editingState.draftId : getPlainDraftId(activeChatId));
  if (!orphanedDraft && !hasFailedReadForDraft(curDid)){
    activeErrorMsg = "";
  }
}
function transferFailedReads(fromDid, toDid){
  if (!fromDid || !toDid || fromDid === toDid) return;
  const src = failedReadsByDraft.get(fromDid);
  if (!src || !src.length) return;
  failedReadsByDraft.delete(fromDid);
  let dst = failedReadsByDraft.get(toDid);
  if (!dst){ dst = []; failedReadsByDraft.set(toDid, dst); }
  for (const item of src) dst.push(item);
}
function cancelReadsFor(pred){
  for (const rec of activeReads){
    if (pred(rec)){
      rec.cancelled = true;
      if (typeof rec.finish === "function") rec.finish(true);
    }
  }
}
// P1-3: Only invalidate drafts & non-orphan/non-recovered reads for NEWLY detected remote tombstones!
function syncRemoteTombstones(){
  for (const cid of Object.keys(deletedChats)){
    if (Number(deletedChats[cid]) <= 0) continue;
    if (knownDeletedIds.has(cid)) continue;
    knownDeletedIds.add(cid);
    if (cid !== activeChatId && !(orphanedDraft && orphanedDraft.fromChatId === cid)){
      chatDrafts.delete(cid);
      clearFailedReadsForDraft(plainDraftIds.get(cid));
      plainDraftIds.delete(cid);
      cancelReadsFor(r => r.chatId === cid && r.ownerKind !== "orphan" && r.ownerKind !== "recovered" && r.ownerKind !== "parked");
    }
  }
}
// P0-3 + P1-1: Preserve secondary plain drafts (e.g. savedPlainBeforeEdit when deleted or conflicted during Edit)
// in `recoveredDrafts` under their own unique `draftId` so zero text or in-flight images are lost or cross-mixed!
function stashRecoveredDraft(entry){
  if (!entry || !entry.id) return false;
  if (!draftHasState(entry.text, entry.images, entry.id, true)) return false;
  for (const rec of activeReads){
    if (!rec.cancelled && rec.draftId === entry.id){
      rec.ownerKind = "recovered";
      rec.editMsgId = null;
    }
  }
  recoveredDrafts.push({
    id: entry.id,
    fromChatId: entry.fromChatId || "",
    kind: entry.kind || "plain",
    text: entry.text || "",
    images: cloneImagesWithSeqs(entry.images || [])
  });
  renderRecoveredBanner();
  return true;
}
function moveRecoveredDraftTo(did, targetId){
  if (!did || !targetId) return;
  const idx = recoveredDrafts.findIndex(e => e.id === did);
  if (idx === -1) return;
  const entry = recoveredDrafts[idx];
  const editingTarget = Boolean(editingState && editingState.chatId === targetId);
  const targetPlainId = (editingTarget && savedPlainBeforeEdit && savedPlainBeforeEdit.chatId === targetId && savedPlainBeforeEdit.draftId)
    ? savedPlainBeforeEdit.draftId
    : getPlainDraftId(targetId);
  let transferred = 0;
  for (const rec of activeReads){
    if (!rec.cancelled && rec.draftId === entry.id){
      rec.ownerKind = "plain";
      rec.chatId = targetId;
      rec.draftId = targetPlainId;
      rec.editMsgId = null;
      transferred++;
    }
  }
  transferFailedReads(entry.id, targetPlainId);
  recoveredDrafts.splice(idx, 1);
  if (editingTarget){
    // P0-4 (R9): Target chat is currently in Edit mode -> merge moved text, images & in-flight reads directly
    // into `savedPlainBeforeEdit` (and `chatDrafts`) so BOTH Cancel Edit and Submit Edit restore them intact!
    const baseText = (savedPlainBeforeEdit && savedPlainBeforeEdit.chatId === targetId) ? (savedPlainBeforeEdit.text || "") : "";
    const baseImgs = (savedPlainBeforeEdit && savedPlainBeforeEdit.chatId === targetId) ? (savedPlainBeforeEdit.images || []) : [];
    const parts = [];
    if (baseText) parts.push(baseText);
    if (entry.text) parts.push(entry.text);
    const mergedText = parts.join("\n\n");
    const mergedImgs = concatImagesWithSeqs(baseImgs, entry.images || []);
    plainDraftIds.set(targetId, targetPlainId);
    savedPlainBeforeEdit = { chatId: targetId, draftId: targetPlainId, text: mergedText, images: mergedImgs };
    if (mergedText || mergedImgs.length){
      chatDrafts.set(targetId, { text: mergedText, images: cloneImagesWithSeqs(mergedImgs) });
    }
  } else if (!orphanedDraft && !editingState && activeChatId === targetId){
    const parts = [];
    if (promptEl.value) parts.push(promptEl.value);
    if (entry.text) parts.push(entry.text);
    promptEl.value = parts.join("\n\n");
    pendingImages = concatImagesWithSeqs(pendingImages, entry.images || []);
    draftChatId = (promptEl.value || pendingImages.length || transferred > 0) ? targetId : "";
    if (promptEl.value || pendingImages.length){
      chatDrafts.set(targetId, { text: promptEl.value, images: cloneImagesWithSeqs(pendingImages) });
    }
    draftEpoch++;
    renderImageStrip();
  } else {
    const prev = chatDrafts.get(targetId);
    const parts = [];
    if (prev && prev.text) parts.push(prev.text);
    if (entry.text) parts.push(entry.text);
    const mergedImgs = concatImagesWithSeqs((prev && prev.images) || [], entry.images || []);
    if (parts.length || mergedImgs.length){
      chatDrafts.set(targetId, { text: parts.join("\n\n"), images: mergedImgs });
    }
  }
  renderRecoveredBanner();
}
function discardRecoveredDraft(did){
  const idx = recoveredDrafts.findIndex(e => e.id === did);
  if (idx !== -1) recoveredDrafts.splice(idx, 1);
  if (did){
    cancelReadsFor(r => r.draftId === did);
    clearFailedReadsForDraft(did);
  }
  renderRecoveredBanner();
}
function renderRecoveredBanner(){
  const existing = $("recoveredBanner");
  if (!recoveredDrafts.length){
    if (existing) existing.remove();
    return;
  }
  let rb = existing;
  if (!rb){
    rb = document.createElement("div");
    rb.id = "recoveredBanner";
    rb.style.cssText = "display:flex;flex-direction:column;gap:4px;padding:6px 10px;margin-bottom:6px;border-radius:8px;background:rgba(59,130,246,.14);border:1px solid rgba(59,130,246,.4);font-size:12px;";
    const anchor = $("orphanBanner") || promptEl;
    promptEl.parentNode.insertBefore(rb, anchor);
  }
  rb.innerHTML = "";
  for (const entry of recoveredDrafts){
    const row = document.createElement("div");
    row.className = "recovered-item";
    row.dataset.draftId = entry.id;
    row.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:8px;";
    const sp = document.createElement("span");
    const imgCnt = (entry.images || []).length;
    const preview = (entry.text || "").trim().slice(0, 32);
    sp.textContent = lang === "ko"
      ? `보존된 일반 초안${preview ? `: "${preview}"` : ""}${imgCnt ? ` (이미지 ${imgCnt})` : ""}`
      : `Preserved plain draft${preview ? `: "${preview}"` : ""}${imgCnt ? ` (${imgCnt} img)` : ""}`;
    const acts = document.createElement("span");
    acts.style.cssText = "display:flex;gap:6px;flex-shrink:0;";
    const mv = document.createElement("button");
    mv.className = "msg-act recovered-move-btn";
    mv.textContent = lang === "ko" ? "현재 대화로 이동" : "Move to current chat";
    mv.onclick = () => moveRecoveredDraftTo(entry.id, activeChat().id);
    const dc = document.createElement("button");
    dc.className = "msg-act recovered-discard-btn";
    dc.textContent = lang === "ko" ? "초안 폐기" : "Discard";
    dc.onclick = () => discardRecoveredDraft(entry.id);
    acts.appendChild(mv);
    acts.appendChild(dc);
    row.appendChild(sp);
    row.appendChild(acts);
    rb.appendChild(row);
  }
}
// P0-2 + P1-1: Single unified Edit-mode teardown helper — guarantees `savedPlainBeforeEdit` is ALWAYS
// finalized & cleared whenever `editingState` exits (never dangling after Edit conflict!).
)HTML";

    static constexpr std::string_view kPart3a = R"HTML(// P0-5 + P1-1 (R9): Synchronously reconcile a remote deletion found in localStorage before the `storage` event
// fires, so active drafts & in-flight `activeReads` are cleanly migrated to orphan/recovered owners without loss!
function syncRemoteDeleteIfNeeded(targetCid){
  if (!targetCid || !isChatDeleted(targetCid)) return false;
  const latestRemote = readStoredState();
  const latestMerged = mergeChatStates(chats, latestRemote.chats, deletedChats, latestRemote.tombs);
  chats = latestMerged.chats;
  deletedChats = latestMerged.tombs;
  syncRemoteTombstones();
  if (!chats.some(c => c.id === activeChatId)){
    handleActiveChatRemotelyDeleted(activeChatId);
    renderSidebar();
    renderChat();
    return true;
  }
  return false;
}
function exitEditMode(mode = "discard", maxCancelSeq = Infinity){
  const prevEd = editingState;
  const stashed = savedPlainBeforeEdit;
  editingState = null;
  savedPlainBeforeEdit = null;
  const eb = $("editBanner");
  if (eb) eb.remove();
  if (prevEd && prevEd.draftId){
    cancelReadsFor(r => r.draftId === prevEd.draftId && r.seq <= maxCancelSeq);
    clearFailedReadsForDraft(prevEd.draftId);
  }
  if (mode === "restore"){
    draftEpoch++;
    if (prevEd && prevEd.chatId && isChatDeleted(prevEd.chatId)){
      // P0-5 (R9): Target chat was remotely deleted before `storage` event arrived -> promote `stashed` plain
      // draft (text + images + in-flight reads) through unified remote-delete recovery instead of discarding it!
      const hasStashed = Boolean(stashed && draftHasState(stashed.text, stashed.images, stashed.draftId, true));
      if (hasStashed){
        if (stashed.draftId) plainDraftIds.set(prevEd.chatId, stashed.draftId);
        promptEl.value = stashed.text || "";
        pendingImages = cloneImagesWithSeqs(stashed.images || []);
        draftChatId = prevEd.chatId;
      } else {
        promptEl.value = "";
        pendingImages = [];
        draftChatId = "";
      }
      promptEl.style.height = "auto";
      renderImageStrip();
      syncRemoteDeleteIfNeeded(prevEd.chatId);
      return stashed;
    }
    if (stashed && stashed.chatId === activeChatId && !orphanedDraft && !isChatDeleted(activeChatId)){
      if (stashed.draftId) plainDraftIds.set(activeChatId, stashed.draftId);
      promptEl.value = stashed.text || "";
      pendingImages = cloneImagesWithSeqs(stashed.images || []);
      const hasRestored = draftHasState(promptEl.value, pendingImages, stashed.draftId, false);
      draftChatId = hasRestored ? activeChatId : "";
      if (promptEl.value || pendingImages.length){
        chatDrafts.set(activeChatId, { text: promptEl.value, images: cloneImagesWithSeqs(pendingImages) });
      } else {
        chatDrafts.delete(activeChatId);
      }
    } else if (!orphanedDraft){
      promptEl.value = "";
      pendingImages = [];
      draftChatId = "";
    }
    promptEl.style.height = "auto";
    renderImageStrip();
  } else if (mode === "conflict"){
    if (stashed && stashed.draftId){
      const rescued = stashRecoveredDraft({
        id: stashed.draftId, fromChatId: stashed.chatId, kind: "plain",
        text: stashed.text, images: stashed.images
      });
      if (rescued && plainDraftIds.get(stashed.chatId) === stashed.draftId){
        rotatePlainDraftId(stashed.chatId);
      }
    }
  }
  return stashed;
}
// P1-3 + P0-3: Scoped orphan cleanup — cancelling on Discard invalidates ONLY this orphan's own `draftId` reads,
// NEVER cancelling active chat Y's in-flight reads or separate recovered plain drafts!
function clearOrphanDraft(cancelOrphanReads = false){
  const prevOrphanId = orphanedDraft ? orphanedDraft.id : "";
  orphanedDraft = null;
  const ob = $("orphanBanner");
  if (ob) ob.remove();
  if (cancelOrphanReads){
    if (prevOrphanId){
      cancelReadsFor(r => r.draftId === prevOrphanId);
      clearFailedReadsForDraft(prevOrphanId);
    }
    draftEpoch++;
    promptEl.value = "";
    promptEl.style.height = "auto";
    pendingImages = [];
    draftChatId = "";
    renderImageStrip();
  }
}
function moveOrphanDraftTo(targetId){
  if (!targetId || !orphanedDraft) return;
  const movedDraftId = orphanedDraft.id;
  const orphanText = promptEl.value || "";
  const orphanImgs = cloneImagesWithSeqs(pendingImages);
  const prevTarget = chatDrafts.get(targetId);
  const targetPlainId = getPlainDraftId(targetId);
  // P0-3 + P1-3: Transfer ONLY in-flight reads explicitly owned by THIS moved orphan's `draftId`!
  let transferredPending = 0;
  for (const rec of activeReads){
    if (!rec.cancelled && rec.draftId === movedDraftId){
      rec.ownerKind = "plain";
      rec.chatId = targetId;
      rec.draftId = targetPlainId;
      rec.editMsgId = null;
      transferredPending++;
    }
  }
  transferFailedReads(movedDraftId, targetPlainId);
  clearOrphanDraft(false);
  if (prevTarget && (prevTarget.text || (prevTarget.images && prevTarget.images.length))){
    // P0-5 + P1-3: Preserve target chat's existing draft AND selection-order seqs cleanly!
    const parts = [];
    if (prevTarget.text) parts.push(prevTarget.text);
    if (orphanText) parts.push(orphanText);
    promptEl.value = parts.join("\n\n");
    pendingImages = concatImagesWithSeqs(prevTarget.images || [], orphanImgs);
    chatDrafts.set(targetId, { text: promptEl.value, images: cloneImagesWithSeqs(pendingImages) });
  } else {
    promptEl.value = orphanText;
    pendingImages = cloneImagesWithSeqs(orphanImgs);
    if (promptEl.value || pendingImages.length){
      chatDrafts.set(targetId, { text: promptEl.value, images: cloneImagesWithSeqs(pendingImages) });
    }
  }
  draftChatId = (promptEl.value || pendingImages.length || transferredPending > 0) ? targetId : "";
  draftEpoch++;
  clearActiveErrorIfNoDraftAlert();
  const b = $("loadBanner");
  if (b) b.classList.remove("show");
  renderImageStrip();
  renderOrphanBanner();
}
function handleActiveChatRemotelyDeleted(prevActive){
  const prevEd = editingState;
  const stashedPlain = savedPlainBeforeEdit;
  editingState = null;
  savedPlainBeforeEdit = null;
  const eb = $("editBanner");
  if (eb) eb.remove();
  if (prevActive){
    knownDeletedIds.add(prevActive);
    chatDrafts.delete(prevActive);
  }
  const orphanFrom = (orphanedDraft && orphanedDraft.fromChatId)
    || (prevEd && prevEd.chatId)
    || draftChatId
    || prevActive;
  if (orphanFrom) knownDeletedIds.add(orphanFrom);
  const activeDraftId = orphanedDraft
    ? orphanedDraft.id
    : (prevEd ? prevEd.draftId : getPlainDraftId(orphanFrom));
  const hasActiveRead = hasPendingReadForDraft(activeDraftId);
  const hasComposer = draftHasState(promptEl.value, pendingImages, activeDraftId, true);
  const hasStashedPlain = Boolean(
    stashedPlain && draftHasState(stashedPlain.text, stashedPlain.images, stashedPlain.draftId, true)
  );
  activeChatId = chats[0].id;
  if (hasComposer){
    // P0-3: Retarget ONLY reads owned by THIS active draft's `draftId` (never mixing plain reads into edit!).
    for (const rec of activeReads){
      if (!rec.cancelled && rec.draftId === activeDraftId){
        rec.ownerKind = "orphan";
        rec.editMsgId = null;
      }
    }
    orphanedDraft = {
      id: activeDraftId,
      fromChatId: orphanFrom,
      kind: prevEd ? "edit" : (orphanedDraft ? orphanedDraft.kind : "plain"),
      text: promptEl.value,
      images: cloneImagesWithSeqs(pendingImages)
    };
    draftChatId = orphanFrom;
    // P0-3: Preserve pre-edit plain draft (text + ready images + in-flight reads) separately under its own draftId!
    if (hasStashedPlain){
      stashRecoveredDraft({
        id: stashedPlain.draftId,
        fromChatId: stashedPlain.chatId || orphanFrom,
        kind: "plain",
        text: stashedPlain.text,
        images: stashedPlain.images
      });
    }
    activeErrorMsg = lang === "ko"
      ? "오류: 작성 중이던 대화가 다른 탭에서 삭제되었습니다. 초안을 현재 대화로 이동하거나 폐기할 때까지 전송이 차단됩니다."
      : "Error: The chat for your draft was deleted in another tab. Sending is blocked until you move the draft to the current chat or discard it.";
    const b = $("loadBanner");
    if (b){ b.textContent = activeErrorMsg; b.classList.add("show"); }
    renderOrphanBanner();
    renderRecoveredBanner();
  } else if (hasStashedPlain){
    for (const rec of activeReads){
      if (!rec.cancelled && rec.draftId === stashedPlain.draftId){
        rec.ownerKind = "orphan";
        rec.editMsgId = null;
      }
    }
    promptEl.value = stashedPlain.text || "";
    pendingImages = cloneImagesWithSeqs(stashedPlain.images || []);
    orphanedDraft = {
      id: stashedPlain.draftId,
      fromChatId: stashedPlain.chatId || orphanFrom,
      kind: "plain",
      text: promptEl.value,
      images: cloneImagesWithSeqs(pendingImages)
    };
    draftChatId = orphanedDraft.fromChatId;
    activeErrorMsg = lang === "ko"
      ? "오류: 작성 중이던 대화가 다른 탭에서 삭제되었습니다. 초안을 현재 대화로 이동하거나 폐기할 때까지 전송이 차단됩니다."
      : "Error: The chat for your draft was deleted in another tab. Sending is blocked until you move the draft to the current chat or discard it.";
    const b = $("loadBanner");
    if (b){ b.textContent = activeErrorMsg; b.classList.add("show"); }
    renderImageStrip();
    renderOrphanBanner();
  } else {
    if (activeDraftId){
      cancelReadsFor(r => r.draftId === activeDraftId);
      clearFailedReadsForDraft(activeDraftId);
    }
    if (stashedPlain && stashedPlain.draftId){
      cancelReadsFor(r => r.draftId === stashedPlain.draftId);
      clearFailedReadsForDraft(stashedPlain.draftId);
    }
    clearOrphanDraft(false);
    loadComposerDraftFor(activeChatId);
  }
  if (prevActive) plainDraftIds.delete(prevActive);
}
function renderOrphanBanner(){
  const existing = $("orphanBanner");
  if (!orphanedDraft){
    if (existing) existing.remove();
    return;
  }
  let ob = existing;
  if (!ob){
    ob = document.createElement("div");
    ob.id = "orphanBanner";
    ob.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:8px;padding:6px 10px;margin-bottom:6px;border-radius:8px;background:rgba(245,158,11,.18);border:1px solid rgba(245,158,11,.45);font-size:12px;";
    promptEl.parentNode.insertBefore(ob, promptEl);
  }
  ob.innerHTML = "";
  const sp = document.createElement("span");
  sp.textContent = lang === "ko"
    ? "원래 대화가 삭제되어 초안 전송이 차단되었습니다."
    : "Original chat was deleted — sending is blocked until you move or discard this draft.";
  const acts = document.createElement("span");
  acts.style.cssText = "display:flex;gap:6px;flex-shrink:0;";
  const mv = document.createElement("button");
  mv.id = "orphanMoveBtn";
  mv.className = "msg-act";
  mv.textContent = lang === "ko" ? "현재 대화로 이동" : "Move to current chat";
  mv.onclick = () => {
    moveOrphanDraftTo(activeChat().id);
  };
  const dc = document.createElement("button");
  dc.id = "orphanDiscardBtn";
  dc.className = "msg-act";
  dc.textContent = lang === "ko" ? "초안 폐기" : "Discard";
  dc.onclick = () => {
    clearOrphanDraft(true);
    clearActiveErrorIfNoDraftAlert();
    const b = $("loadBanner");
    if (b) b.classList.remove("show");
    // P0-5: Immediately restore the active chat's stored draft so switching away never wipes chatDrafts[activeChatId]!
    loadComposerDraftFor(activeChat().id);
  };
  acts.appendChild(mv);
  acts.appendChild(dc);
  ob.appendChild(sp);
  ob.appendChild(acts);
}
function showEditMode(chatId, msgId, baseRev, editEpoch, tailMsgIds, draftId){
  const ec = findChatById(chatId);
  const curIdx = ec ? ec.messages.findIndex(m => m.id === msgId) : -1;
  const pinnedTail = Array.isArray(tailMsgIds)
    ? tailMsgIds.slice()
    : (ec && curIdx >= 0 ? ec.messages.slice(curIdx + 1).filter(m => !m.draft).map(m => m.id) : []);
  const pinnedEpoch = (typeof editEpoch === "number" && Number.isFinite(editEpoch))
    ? editEpoch
    : (ec ? (Number(ec.editEpoch) || 0) : 0);
  const edDraftId = draftId || ((editingState && editingState.chatId === chatId && editingState.msgId === msgId) ? editingState.draftId : nextDraftId());
  editingState = { chatId, msgId, draftId: edDraftId, baseRev: Number(baseRev) || 0, editEpoch: pinnedEpoch, tailMsgIds: pinnedTail };
  let eb = $("editBanner");
  if (!eb) {
    eb = document.createElement("div");
    eb.id = "editBanner";
    eb.style.cssText = "display:flex;align-items:center;justify-content:space-between;padding:4px 10px;margin-bottom:6px;border-radius:8px;background:rgba(59,130,246,.14);font-size:12px;";
    promptEl.parentNode.insertBefore(eb, promptEl);
  }
  const numTag = curIdx >= 0 ? `#${curIdx + 1}` : "";
  const label = lang === "ko" ? `메시지 ${numTag} 편집 중 (전송 시 반영)` : `Editing message ${numTag} (applied on send)`;
  eb.innerHTML = `<span>${label}</span>`;
  const cb = document.createElement("button");
  cb.className = "msg-act";
  cb.textContent = lang === "ko" ? "취소" : "Cancel";
  cb.onclick = () => {
    exitEditMode("restore");
  };
  eb.appendChild(cb);
}
function saveComposerDraftFor(id){
  if (!id || orphanedDraft) return;
  if (promptEl.value || pendingImages.length){
    chatDrafts.set(id, { text: promptEl.value, images: cloneImagesWithSeqs(pendingImages) });
  } else {
    chatDrafts.delete(id);
  }
}
function loadComposerDraftFor(id){
  if (orphanedDraft) return;
  const d = chatDrafts.get(id);
  if (d && (d.text || (d.images && d.images.length))){
    promptEl.value = d.text || "";
    pendingImages = cloneImagesWithSeqs(d.images || []);
    draftChatId = id;
  } else {
    promptEl.value = "";
    pendingImages = [];
    draftChatId = "";
  }
  promptEl.style.height = "auto";
  renderImageStrip();
}

function renderSidebar(){
  const list = $("chatList");
  list.innerHTML = "";
  for (const c of chats){
    const item = document.createElement("div");
    item.className = "chat-item" + (c.id === activeChatId ? " active" : "");
    const title = document.createElement("span");
    title.className = "chat-title";
    title.textContent = c.title || (lang === "ko" ? "새 대화" : "New Chat");
    const del = document.createElement("button");
    del.className = "chat-del";
    del.innerHTML = "&times;";
    del.onclick = e => {
      e.stopPropagation();
      knownDeletedIds.add(c.id);
      chatDrafts.delete(c.id);
      clearFailedReadsForDraft(plainDraftIds.get(c.id));
      plainDraftIds.delete(c.id);
      cancelReadsFor(r => r.chatId === c.id && r.ownerKind !== "orphan" && r.ownerKind !== "recovered" && r.ownerKind !== "parked");
      const deletingEdited = Boolean(editingState && editingState.chatId === c.id);
      if (deletingEdited || c.id === activeChatId) {
        exitEditMode("discard");
      }
      deletedChats[c.id] = Date.now();
      chats = chats.filter(x => x.id !== c.id);
      if (!chats.length) chats.push(makeChat());
      if (activeChatId === c.id) {
        activeChatId = chats[0].id;
        loadComposerDraftFor(activeChatId);
      }
      saveChats(); renderSidebar(); renderChat();
    };
    item.onclick = () => {
      if (c.id !== activeChatId){
        if (!orphanedDraft && !editingState) saveComposerDraftFor(activeChatId);
        if (editingState){
          exitEditMode("discard");
        }
        draftEpoch++;
        activeChatId = c.id;
        loadComposerDraftFor(c.id);
      }
      $("sidebar").classList.remove("open");
      renderSidebar(); renderChat();
    };
    item.appendChild(title);
    item.appendChild(del);
    list.appendChild(item);
  }
}

)HTML";

    static constexpr std::string_view kPart3b = R"HTML(function buildMsgNode(msg, idx){
  const d = document.createElement("div");
  d.className = "msg " + msg.role;
  d.dataset.msgId = msg.id;
  const head = document.createElement("div");
  head.className = "msg-head";
  head.innerHTML = `<span>${msg.role === "user" ? (lang==="ko"?"사용자":"User") : (msg.model || serverInfo.model)}</span>`;
  const acts = document.createElement("div");
  acts.className = "msg-actions";
  const cpBtn = document.createElement("button");
  cpBtn.className = "msg-act";
  cpBtn.textContent = t("copy");
  cpBtn.onclick = () => {
    navigator.clipboard?.writeText(msg.text || "").then(() => {
      cpBtn.textContent = t("copied");
      setTimeout(() => cpBtn.textContent = t("copy"), 1200);
    });
  };
  acts.appendChild(cpBtn);
  if (msg.role === "user"){
    const edBtn = document.createElement("button");
    edBtn.className = "msg-act";
    edBtn.textContent = t("edit");
    edBtn.onclick = () => {
      if (abortCtrl || sendingPending) return;
      // P0-5 (R10): NEVER fall back to live `activeChat()` when `renderedChatSnapshot` is missing or points to
      // a different chat (e.g. async saveChats() switched activeChatId to Y while DOM still shows deleted chat X!).
      // Immediately re-render the real active chat and abort Edit!
      if (!renderedChatSnapshot || renderedChatSnapshot.chatId !== activeChatId){
        renderSidebar(); renderChat();
        return;
      }
      const snap = renderedChatSnapshot;
      const prevChatId = snap.chatId;
      const prevEpoch = snap.editEpoch;
      const prevIdx = snap.msgIds.indexOf(msg.id);
      if (prevIdx < 0){
        renderSidebar(); renderChat();
        return;
      }
      const prevTailIds = snap.msgIds.slice(prevIdx + 1);

      const latestRemote = readStoredState();
      const latestMerged = mergeChatStates(chats, latestRemote.chats, deletedChats, latestRemote.tombs);
      chats = latestMerged.chats;
      deletedChats = latestMerged.tombs;
      syncRemoteTombstones();
      if (!chats.some(c => c.id === prevChatId)){
        handleActiveChatRemotelyDeleted(prevChatId);
        renderSidebar(); renderChat();
        return;
      }
      // P0-4: Never clear or overwrite an active orphaned draft when clicking Edit; require explicit Move/Discard first!
      if (orphanedDraft){
        activeErrorMsg = lang === "ko"
          ? "오류: 삭제된 대화의 보호 초안이 남아 있습니다. 먼저 현재 대화로 이동하거나 폐기한 뒤 편집해 주세요."
          : "Error: A protected draft from a deleted chat is active. Move or discard it before editing a message.";
        const b = $("loadBanner");
        if (b){ b.textContent = activeErrorMsg; b.classList.add("show"); }
        renderOrphanBanner();
        return;
      }
      const ac = findChatById(prevChatId);
      const freshIdx = ac ? ac.messages.findIndex(m => m.id === msg.id) : -1;
      const prevTailSet = new Set(prevTailIds);
      const freshTailIds = (ac && freshIdx >= 0) ? ac.messages.slice(freshIdx + 1).filter(m => !m.draft).map(m => m.id) : [];
      const remoteChanged = !ac || freshIdx === -1 ||
        (Number(ac.editEpoch) || 0) !== prevEpoch ||
        freshTailIds.some(id => !prevTailSet.has(id));
      if (remoteChanged){
        activeErrorMsg = lang === "ko"
          ? "오류: 다른 탭에서 새 메시지가 추가되거나 대화가 변경되어 편집을 중단하고 최신 대화를 반영했습니다."
          : "Error: Chat changed in another tab before editing started; refreshed latest messages and preserved your draft.";
        const b = $("loadBanner");
        if (b){ b.textContent = activeErrorMsg; b.classList.add("show"); }
        renderSidebar(); renderChat();
        return;
      }
      if (!editingState){
        // P0-2 + P1-2: Treat the live composer (even when empty!) as the sole authoritative plain draft —
        // NEVER fall back to stale `chatDrafts` after image removal!
        const curText = promptEl.value || "";
        const curImgs = cloneImagesWithSeqs(pendingImages);
        const curPlainId = getPlainDraftId(ac.id);
        savedPlainBeforeEdit = { chatId: ac.id, draftId: curPlainId, text: curText, images: curImgs };
        if (curText || curImgs.length) chatDrafts.set(ac.id, { text: curText, images: cloneImagesWithSeqs(curImgs) });
        else chatDrafts.delete(ac.id);
      } else {
        // R6 P0-3: Switching Edit Msg 1 -> Msg 2 invalidates ONLY previous Edit-mode draftId reads!
        if (editingState.draftId){
        cancelReadsFor(r => r.draftId === editingState.draftId);
        clearFailedReadsForDraft(editingState.draftId);
      }
      }
      const newEditDraftId = nextDraftId();
      draftEpoch++;
      draftChatId = ac.id;
      promptEl.value = msg.text || "";
      pendingImages = cloneImagesWithSeqs(msg.images || []);
      renderImageStrip();
      showEditMode(ac.id, msg.id, Number(ac.rev) || 0, prevEpoch, prevTailIds, newEditDraftId);
      promptEl.focus();
    };
    acts.appendChild(edBtn);
  } else if (idx === activeChat().messages.length - 1 && !msg.draft){
    const rgBtn = document.createElement("button");
    rgBtn.className = "msg-act";
    rgBtn.textContent = t("regen");
    rgBtn.onclick = () => {
      if (abortCtrl || sendingPending) return;
      // P0-4 (R10) + P0-3 (R11): Pin rendered target chat, epoch, and tail position STRICTLY BEFORE
      // calling `exitEditMode("restore")` or merging storage! Mirror Edit's concurrency safety so unseen
      // follow-up turns (like Tab A's Q2) NEVER trigger regeneration on a stale A1!
      if (!renderedChatSnapshot || renderedChatSnapshot.chatId !== activeChatId){
        renderSidebar(); renderChat();
        return;
      }
      const snap = renderedChatSnapshot;
      const targetChatId = snap.chatId;
      const prevEpoch = snap.editEpoch;
      const targetReplaceMsgId = msg.id;
      const snapIdx = snap.msgIds.indexOf(targetReplaceMsgId);
      if (snapIdx < 0 || snapIdx !== snap.msgIds.length - 1){
        renderSidebar(); renderChat();
        return;
      }
      const preMergeChat = findChatById(targetChatId);
      let targetUserMsgId = msg.replyTo || "";
      if (!targetUserMsgId && preMergeChat){
        for (let k = snapIdx - 1; k >= 0; k--){
          const cand = preMergeChat.messages.find(m => m.id === snap.msgIds[k]);
          if (cand && cand.role === "user"){
            targetUserMsgId = cand.id;
            break;
          }
        }
      }
      if (editingState) exitEditMode("restore");
      const latestRemote = readStoredState();
      const latestMerged = mergeChatStates(chats, latestRemote.chats, deletedChats, latestRemote.tombs);
      chats = latestMerged.chats;
      deletedChats = latestMerged.tombs;
      syncRemoteTombstones();
      if (!chats.some(c => c.id === targetChatId) || isChatDeleted(targetChatId)){
        if (!chats.some(c => c.id === activeChatId)){
          handleActiveChatRemotelyDeleted(activeChatId);
        }
        renderSidebar(); renderChat();
        return;
      }
      if (activeChatId !== targetChatId){
        renderSidebar(); renderChat();
        return;
      }
      const liveTarget = findChatById(targetChatId);
      const nonDraft = liveTarget ? liveTarget.messages.filter(m => !m.draft) : [];
      const liveIdx = nonDraft.findIndex(m => m.id === targetReplaceMsgId);
      const isStillLast = (liveIdx !== -1 && liveIdx === nonDraft.length - 1);
      const epochChanged = !liveTarget || (Number(liveTarget.editEpoch) || 0) !== prevEpoch;
      if (!liveTarget || !isStillLast || epochChanged){
        activeErrorMsg = lang === "ko"
          ? "오류: 다른 탭에서 후속 메시지가 추가되거나 대화가 변경되어 재생성을 중단하고 최신 대화를 반영했습니다."
          : "Error: Chat changed in another tab before regeneration started; refreshed latest messages.";
        const b = $("loadBanner");
        if (b){ b.textContent = activeErrorMsg; b.classList.add("show"); }
        renderSidebar(); renderChat();
        return;
      }
      if (!targetUserMsgId){
        for (let k = liveIdx - 1; k >= 0; k--){
          if (nonDraft[k] && nonDraft[k].role === "user"){
            targetUserMsgId = nonDraft[k].id;
            break;
          }
        }
      }
      // P0-5: Non-destructive regenerate — keep existing good answer intact until complete replacement!
      runAssistantTurn(targetChatId, targetUserMsgId, { replaceMsgId: targetReplaceMsgId, expectedEditEpoch: prevEpoch });
    };
    acts.appendChild(rgBtn);
  }
  head.appendChild(acts);
  d.appendChild(head);

  if (msg.images && msg.images.length){
    const imRow = document.createElement("div");
    imRow.className = "msg-imgs";
    for (const src of msg.images){
      const img = document.createElement("img");
      img.src = src;
      imRow.appendChild(img);
    }
    d.appendChild(imRow);
  }

  let thinkDetails = null, thinkBody = null, thinkSum = null;
  if (msg.reasoning){
    thinkDetails = document.createElement("details");
    thinkDetails.className = "think";
    thinkSum = document.createElement("summary");
    thinkSum.textContent = t("thinking") + (msg.thinkSec ? ` (${msg.thinkSec.toFixed(1)}s)` : "");
    thinkBody = document.createElement("div");
    thinkBody.className = "think-body";
    thinkBody.textContent = msg.reasoning;
    thinkDetails.appendChild(thinkSum);
    thinkDetails.appendChild(thinkBody);
    d.appendChild(thinkDetails);
  }

  const body = document.createElement("div");
  body.className = "md";
  if (msg.role === "assistant"){
    const r = renderMarkdown(msg.text || "");
    body.innerHTML = r.html;
    wireCopyButtons(body, r.blocks);
  } else {
    body.style.whiteSpace = "pre-wrap";
    body.textContent = msg.text || "";
  }
  d.appendChild(body);

  if (msg.tool_calls && msg.tool_calls.length){
    for (const tc of msg.tool_calls){
      const tcEl = document.createElement("div");
      tcEl.className = "toolcall";
      tcEl.textContent = "tool_call: " + (tc.function ? tc.function.name + "(" + tc.function.arguments + ")" : JSON.stringify(tc));
      d.appendChild(tcEl);
    }
  }

  if (msg.meta){
    const m = document.createElement("div");
    m.className = "meta";
    m.innerHTML =
      `<span><b>${msg.meta.toks.toFixed(1)} tok/s</b></span>` +
      `<span>E[&tau;] = <b>${msg.meta.tau.toFixed(2)}</b></span>` +
      `<span>TTFT = <b>${msg.meta.ttft.toFixed(0)} ms</b></span>` +
      `<span class="${msg.meta.cached>0?'hit':''}">KV: <b>${msg.meta.cached}/${msg.meta.prompt}</b></span>`;
    d.appendChild(m);
  }
  return { wrap: d, body, thinkDetails, thinkBody, thinkSum };
}
)HTML";

    static constexpr std::string_view kPart3c = R"HTML(function renderChat(){
  chatEl.innerHTML = "";
  const c = activeChat();
  const visible = c.messages.filter(m => !m.hiddenForRegen);
  // P0-3 (R9): Freeze immutable snapshot of what is actually displayed on screen!
  renderedChatSnapshot = Object.freeze({
    chatId: c.id,
    editEpoch: Number(c.editEpoch) || 0,
    msgIds: Object.freeze(visible.filter(m => !m.draft).map(m => m.id))
  });
  if (!visible.length){
    chatEl.innerHTML = `<div class="empty"><h2>${t("emptyTitle")}</h2><p>${t("emptyDesc")}</p></div>`;
    return;
  }
  c.messages.forEach((m, i) => {
    if (!m.hiddenForRegen) chatEl.appendChild(buildMsgNode(m, i).wrap);
  });
  chatEl.scrollTop = chatEl.scrollHeight;
}

function renderImageStrip(){
  const strip = $("imgStrip");
  strip.innerHTML = "";
  pendingImages.forEach((url, i) => {
    const box = document.createElement("div");
    box.className = "img-thumb";
    const img = document.createElement("img");
    img.src = url;
    const rm = document.createElement("button");
    rm.innerHTML = "&times;";
    rm.onclick = () => {
      draftEpoch++;
      removeImageAt(pendingImages, i);
      if (orphanedDraft){
        orphanedDraft.images = cloneImagesWithSeqs(pendingImages);
        if (!draftHasState(promptEl.value, pendingImages, orphanedDraft.id, true)){
          clearOrphanDraft(false);
          loadComposerDraftFor(activeChat().id);
          return;
        }
      } else {
        if (!promptEl.value && !pendingImages.length) draftChatId = "";
        // P1-2: Sync image removal immediately to `chatDrafts` so removed images NEVER resurrect after Edit -> Cancel!
        if (!editingState) saveComposerDraftFor(activeChat().id);
      }
      renderImageStrip();
    };
    box.appendChild(img);
    box.appendChild(rm);
    strip.appendChild(box);
  });
}

function addImageFiles(files){
  // P0-3 + P1-1 + P1-3: Bind every async FileReader strictly to its originating `draftId` + `ownerKind`
  // (`plain` | `edit` | `orphan` | `recovered`) so Move/Discard/Edit-switch/Conflict NEVER cross-mix or drop reads!
  const ownerKind = orphanedDraft ? "orphan" : (editingState ? "edit" : "plain");
  const ownerChatId = ownerKind === "orphan"
    ? orphanedDraft.fromChatId
    : (ownerKind === "edit" ? editingState.chatId : activeChat().id);
  const ownerDraftId = ownerKind === "orphan"
    ? orphanedDraft.id
    : (ownerKind === "edit" ? editingState.draftId : getPlainDraftId(ownerChatId));
  const ownerEditMsgId = (ownerKind === "edit") ? editingState.msgId : null;
  for (const f of files){
    if (!f || !f.type.startsWith("image/")) continue;
    let resolveDone;
    const donePromise = new Promise(res => { resolveDone = res; });
    const fileName = f.name || "image";
    const replacesFailId = claimFailedReadForRetry(ownerDraftId, fileName);
    const rec = {
      seq: ++readSeq,
      draftId: ownerDraftId,
      ownerKind,
      chatId: ownerChatId,
      editMsgId: ownerEditMsgId,
      fileName,
      replacesFailId,
      cancelled: false,
      failed: false,
      _settled: false,
      done: donePromise,
      finish: (ok) => {
        if (rec._settled) return;
        rec._settled = true;
        if (!ok) rec.failed = true;
        resolveDone(ok);
      }
    };
    activeReads.push(rec);
    const r = new FileReader();
    const dropRead = () => {
      const idx = activeReads.indexOf(rec);
      if (idx !== -1) activeReads.splice(idx, 1);
    };
    const onReadFail = () => {
      dropRead();
      if (!rec.cancelled && rec.draftId){
        recordFailedRead(rec.draftId, rec.seq, rec.fileName);
        activeErrorMsg = lang === "ko"
          ? `오류: 첨부 이미지(${rec.fileName})를 읽는 중 실패했습니다. 다시 첨부하거나 확인 후 전송해 주세요.`
          : `Error: Failed to read attached image (${rec.fileName}). Please re-attach or confirm before sending.`;
        const b = $("loadBanner");
        if (b){ b.textContent = activeErrorMsg; b.classList.add("show"); }
      }
      rec.finish(false);
    };
    r.onerror = onReadFail;
    r.onabort = onReadFail;
    r.onload = () => {
      // P1-1 (R9): BEFORE removing `rec` from `activeReads`, check if `rec.chatId` was remotely deleted in
      // localStorage prior to the `storage` event! Synchronously running remote-delete evacuation while `rec`
      // is still in `activeReads` migrates its owner (`orphan` / `recovered`) so the loaded image is NEVER dropped!
      if (!rec.cancelled && (rec.ownerKind === "plain" || rec.ownerKind === "edit") &&
          rec.chatId && isChatDeleted(rec.chatId)){
        syncRemoteDeleteIfNeeded(rec.chatId);
      }
      dropRead();
      if (rec.cancelled || !rec.draftId){ rec.finish(true); return; }
      const url = r.result;
      if (typeof url !== "string" || !url){
        recordFailedRead(rec.draftId, rec.seq, rec.fileName);
        activeErrorMsg = lang === "ko"
          ? `오류: 첨부 이미지(${rec.fileName})를 읽는 중 실패했습니다. 다시 첨부하거나 확인 후 전송해 주세요.`
          : `Error: Failed to read attached image (${rec.fileName}). Please re-attach or confirm before sending.`;
        const b = $("loadBanner");
        if (b){ b.textContent = activeErrorMsg; b.classList.add("show"); }
        rec.finish(false);
        return;
      }
      if (rec.replacesFailId && clearFailedReadById(rec.draftId, rec.replacesFailId) &&
          !hasFailedReadForDraft(rec.draftId) && !orphanedDraft){
        const curDid = editingState ? editingState.draftId : getPlainDraftId(activeChatId);
        if (rec.draftId === curDid){
          activeErrorMsg = "";
          const b = $("loadBanner");
          if (b) b.classList.remove("show");
        }
      }
      if (rec.ownerKind === "parked"){
        const pd = parkedDrafts.get(rec.draftId);
        if (pd) insertImageBySeq(pd.images, rec.seq, url);
        rec.finish(true);
        return;
      }
      if (rec.ownerKind === "recovered"){
        const entry = recoveredDrafts.find(e => e.id === rec.draftId);
        if (entry){
          insertImageBySeq(entry.images, rec.seq, url);
          renderRecoveredBanner();
        }
        rec.finish(true);
        return;
      }
      if (rec.ownerKind === "orphan"){
        if (!orphanedDraft || orphanedDraft.id !== rec.draftId){ rec.finish(true); return; }
        draftEpoch++;
        insertImageBySeq(pendingImages, rec.seq, url);
        orphanedDraft.images = cloneImagesWithSeqs(pendingImages);
        renderImageStrip();
        rec.finish(true);
        return;
      }
      if (rec.ownerKind === "edit"){
        if (orphanedDraft || !editingState || activeChatId !== rec.chatId ||
            editingState.draftId !== rec.draftId || editingState.msgId !== rec.editMsgId){
          rec.finish(true);
          return;
        }
        draftEpoch++;
        insertImageBySeq(pendingImages, rec.seq, url);
        draftChatId = rec.chatId;
        renderImageStrip();
        rec.finish(true);
        return;
      }
      // rec.ownerKind === "plain"
      if (isChatDeleted(rec.chatId) || !findChatById(rec.chatId)){ rec.finish(true); return; }
      // P1-1: Route plain-draft late reads into `savedPlainBeforeEdit` ONLY while `editingState` is genuinely active
      // AND `draftId` matches!
      if (editingState && savedPlainBeforeEdit && savedPlainBeforeEdit.chatId === rec.chatId &&
          savedPlainBeforeEdit.draftId === rec.draftId){
        insertImageBySeq(savedPlainBeforeEdit.images, rec.seq, url);
        chatDrafts.set(rec.chatId, { text: savedPlainBeforeEdit.text, images: cloneImagesWithSeqs(savedPlainBeforeEdit.images) });
        rec.finish(true);
        return;
      }
      if (plainDraftIds.get(rec.chatId) && plainDraftIds.get(rec.chatId) !== rec.draftId){ rec.finish(true); return; }
      if (activeChatId === rec.chatId && !orphanedDraft && !editingState){
        draftEpoch++;
        insertImageBySeq(pendingImages, rec.seq, url);
        draftChatId = rec.chatId;
        renderImageStrip();
        saveComposerDraftFor(rec.chatId);
      } else {
        const cur = chatDrafts.get(rec.chatId) || { text: "", images: [] };
        cur.images = cloneImagesWithSeqs(cur.images || []);
        insertImageBySeq(cur.images, rec.seq, url);
        chatDrafts.set(rec.chatId, cur);
      }
      rec.finish(true);
    };
    r.readAsDataURL(f);
  }
}

function authHeaders(){
  const h = { "Content-Type": "application/json" };
  const k = ($("apiKey").value || "").trim();
  if (k) h["Authorization"] = "Bearer " + k;
  return h;
}
)HTML";

    static constexpr std::string_view kPart4 = R"HTML(async function pollStatus(){
  try {
    const r = await fetch("/health");
    const d = await r.json();
    const pill = $("statusPill"), txt = $("statusTxt"), banner = $("loadBanner");
    if (r.status === 503 || d.status === "loading" || d.status === "swapping"){
      pill.className = "pill warn";
      txt.textContent = d.status === "swapping" ? "swapping..." : "loading...";
      banner.textContent = t("loadingModel") + (d.model ? " (" + d.model + ")" : "");
      banner.classList.add("show");
      return;
    }
    if (activeErrorMsg){
      banner.textContent = activeErrorMsg;
      banner.classList.add("show");
    } else {
      banner.classList.remove("show");
    }
    serverInfo = d;
    pill.className = "pill ok";
    txt.textContent = d.loaded === false ? "idle" : ((d.drafter ? "Spec " : "") + (d.kv_mode || t("ready")));
    if (Number.isFinite(d.max_context) && d.max_context > 0) $("maxTok").max = String(d.max_context);
    if (Number.isFinite(d.default_max_tokens) && d.default_max_tokens > 0 && !$("maxTok").dataset.touched){
      const cap = (Number.isFinite(d.max_context) && d.max_context > 0)
        ? Math.min(d.default_max_tokens, Math.max(16, d.max_context - 64))
        : d.default_max_tokens;
      $("maxTok").value = String(cap);
    }
    $("attachBtn").style.display = (d.vision === false) ? "none" : "inline-flex";
    const ms = $("modelSelect");
    const mr = await fetch("/v1/models", { headers: authHeaders() });
    if (mr.ok){
      const md = await mr.json();
      modelLoadState = new Map();
      const curVal = ms.value || d.model;
      ms.innerHTML = "";
      for (const m of (md.data || [])){
        if (typeof m.loaded === "boolean") modelLoadState.set(m.id, m.loaded);
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = (m.loaded === true ? "* " : "") + m.id;
        if (m.id === curVal || (!curVal && m.loaded === true)) opt.selected = true;
        ms.appendChild(opt);
      }
      if (d.loaded === true && d.model) modelLoadState.set(d.model, true);
      if (!ms.options.length && d.model){
        const opt = document.createElement("option");
        opt.value = d.model; opt.textContent = d.model; ms.appendChild(opt);
      }
    }
    const sr = await fetch("/slots", { headers: authHeaders() });
    if (sr.ok){
      const sd = await sr.json();
      const kp = sd.kv_pool || {};
      const tot = kp.total_pages || 0;
      const used = (kp.active_pinned_pages || 0) + (kp.cached_evictable_pages || 0);
      const pct = tot > 0 ? Math.min(100, Math.round(used * 100 / tot)) : 0;
      const act = Array.isArray(sd) ? sd.filter(s => s.is_processing).length : ((sd.telemetry && sd.telemetry.active_slots) || 0);
      const mx = Array.isArray(sd) ? sd.length : (sd.max_slots || 1);
      $("kvTxt").textContent = `S:${act}/${mx} KV:${pct}%`;
      $("kvFill").style.width = pct + "%";
    }
  } catch {
    $("statusPill").className = "pill err";
    $("statusTxt").textContent = t("offline");
  }
}

async function ensureModelLoaded(modelId){
  if (!modelId) return true;
  const entryState = modelLoadState.get(modelId);
  const explicitlyUnloaded = (serverInfo.loaded === false) || (entryState === false);
  if (!explicitlyUnloaded) return true;
  const banner = $("loadBanner");
  banner.textContent = t("loadingModel") + " (" + modelId + ")";
  banner.classList.add("show");
  const r = await fetch("/v1/models/load", {
    method: "POST",
    headers: authHeaders(),
    body: JSON.stringify({ model: modelId }),
    signal: abortCtrl ? abortCtrl.signal : undefined
  });
  if (!r.ok){
    const errTxt = await r.text();
    activeErrorMsg = `HTTP ${r.status}: ${errTxt}`;
    banner.textContent = activeErrorMsg;
    banner.classList.add("show");
    throw new Error(`Failed to load model '${modelId}' (HTTP ${r.status}): ${errTxt}`);
  }
  clearActiveErrorIfNoDraftAlert();
  await pollStatus();
  return true;
}
)HTML";

    static constexpr std::string_view kPart4b = R"HTML(async function runAssistantTurn(targetChatId, replyToMsgId, opts){
  const chatId = targetChatId || activeChat().id;
  const startChat = findChatById(chatId);
  if (!startChat || isChatDeleted(chatId)) return;
  const replaceMsgId = (opts && typeof opts.replaceMsgId === "string") ? opts.replaceMsgId : "";
  const parentMsgId = replyToMsgId || "";
  const streamEditEpoch = (opts && typeof opts.expectedEditEpoch === "number" && Number.isFinite(opts.expectedEditEpoch))
    ? opts.expectedEditEpoch
    : (Number(startChat.editEpoch) || 0);
  clearActiveErrorIfNoDraftAlert();
  const apiMessages = [];
  const sys = ($("sysPrompt").value || "").trim();
  if (sys) apiMessages.push({ role: "system", content: sys });
  // P0-3 (R11): When regenerating `replaceMsgId`, truncate request context strictly BEFORE `replaceMsgId`
  // (up through the target user turn ONLY — NEVER including trailing messages after `replaceMsgId`!).
  for (const m of startChat.messages){
    if (m.draft) continue;
    if (replaceMsgId && m.id === replaceMsgId) break;
    if (m.role === "user" && m.images && m.images.length){
      const parts = m.images.map(u => ({ type: "image_url", image_url: { url: u } }));
      if (m.text) parts.push({ type: "text", text: m.text });
      apiMessages.push({ role: "user", content: parts });
    } else {
      const o = { role: m.role, content: m.text || "" };
      if (m.reasoning) o.reasoning_content = m.reasoning;
      if (m.tool_calls && m.tool_calls.length) o.tool_calls = m.tool_calls;
      apiMessages.push(o);
    }
  }

  const chosenModel = $("modelSelect").value || serverInfo.model || "default";
  const now = Date.now();
  const asstMsgId = makeMsgId();
  const aMsg = {
    id: asstMsgId,
    replyTo: parentMsgId,
    role: "assistant",
    model: chosenModel,
    text: "",
    reasoning: "",
    tool_calls: [],
    thinkSec: 0,
    meta: null,
    draft: true,
    createdAt: now,
    updatedAt: now
  };
  if (replaceMsgId){
    const oldM = startChat.messages.find(m => m.id === replaceMsgId);
    if (oldM) oldM.hiddenForRegen = true;
  }
  startChat.messages.push(aMsg);
  activeStream = { chatId, msgId: asstMsgId, replyTo: parentMsgId, editEpoch: streamEditEpoch, replaceMsgId };
  renderChat();
  const getLiveWrap = () => (activeChatId === chatId)
    ? chatEl.querySelector(`.msg.assistant[data-msg-id="${asstMsgId}"]`)
    : null;
  let thinkT0 = 0;
  let turnFailed = false, wasAborted = false, sawDone = false, sawFinishReason = false;
  let lastFinishReason = "";

  abortCtrl = new AbortController();
  sendBtn.textContent = t("stop");
  sendBtn.className = "danger";

  try {
    await ensureModelLoaded(chosenModel);
    const reqBody = {
      model: chosenModel,
      messages: apiMessages,
      stream: true,
      stream_options: { include_usage: true },
      temperature: parseFloat($("temp").value || "0"),
      top_p: parseFloat($("topP").value || "1"),
      top_k: parseInt($("topK").value || "0", 10),
      min_p: parseFloat($("minP").value || "0"),
      repeat_penalty: parseFloat($("repPen").value || "1"),
      reasoning_effort: $("reasonSel").value || "auto"
    };
    const parsedMaxTok = parseInt($("maxTok").value || "", 10);
    if (Number.isFinite(parsedMaxTok) && parsedMaxTok >= 1) reqBody.max_tokens = parsedMaxTok;
    const seedStr = ($("seedBox").value || "").trim();
    if (seedStr !== "") reqBody.seed = parseInt(seedStr, 10);
    const rawSchema = ($("schemaBox").value || "").trim();
    if (rawSchema){
      reqBody.response_format = { type: "json_schema", json_schema: { name: "custom", strict: true, schema: JSON.parse(rawSchema) } };
    }

    const resp = await fetch("/v1/chat/completions", {
      method: "POST", headers: authHeaders(), body: JSON.stringify(reqBody), signal: abortCtrl.signal
    });
    if (!resp.ok){
      throw new Error(`HTTP ${resp.status}: ` + await resp.text());
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "", finalMeta = null, finalUsage = null, renderTick = 0;
    const paintMd = () => {
      const w = getLiveWrap();
      const b = w ? w.querySelector(".md") : null;
      if (!b) return;
      const r = renderMarkdown(aMsg.text);
      b.innerHTML = r.html;
      wireCopyButtons(b, r.blocks);
      chatEl.scrollTop = chatEl.scrollHeight;
    };
    const processSseFrame = frame => {
      for (const line of frame.split("\n")){
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (payload === "[DONE]"){ sawDone = true; continue; }
        const ev = JSON.parse(payload);
        if (ev && ev.error){
          const em = (typeof ev.error === "object" && ev.error.message) ? ev.error.message : String(ev.error);
          throw new Error(em);
        }
        if (ev.choices && ev.choices.length){
          const ch0 = ev.choices[0];
          if (ch0.finish_reason !== undefined && ch0.finish_reason !== null && ch0.finish_reason !== ""){
            sawFinishReason = true;
            lastFinishReason = String(ch0.finish_reason);
          }
          const delta = ch0.delta || {};
          if (delta.reasoning_content){
            if (!thinkT0) thinkT0 = performance.now();
            aMsg.reasoning += delta.reasoning_content;
            aMsg.updatedAt = Date.now();
            aMsg.thinkSec = (performance.now() - thinkT0) / 1000;
            const w = getLiveWrap();
            const b = w ? w.querySelector(".md") : null;
            if (w && b){
              let td = w.querySelector("details.think");
              if (!td){
                td = document.createElement("details");
                td.className = "think";
                td.open = true;
                const ts = document.createElement("summary");
                const tb = document.createElement("div");
                tb.className = "think-body";
                td.appendChild(ts);
                td.appendChild(tb);
                w.insertBefore(td, b);
              }
              const ts = td.querySelector("summary");
              const tb = td.querySelector(".think-body");
              if (ts) ts.textContent = `${t("thinking")} (${aMsg.thinkSec.toFixed(1)}s)`;
              if (tb) tb.textContent = aMsg.reasoning;
            }
          }
          if (delta.content){
            const w = getLiveWrap();
            const td = w ? w.querySelector("details.think") : null;
            if (td && td.open && !aMsg.text) td.open = false;
            aMsg.text += delta.content;
            aMsg.updatedAt = Date.now();
            const nowT = performance.now();
            if (nowT - renderTick > 45){ renderTick = nowT; paintMd(); }
          }
          if (delta.tool_calls && delta.tool_calls.length){
            for (const tc of delta.tool_calls) aMsg.tool_calls.push(tc);
            aMsg.updatedAt = Date.now();
          }
        }
        if (ev.meta_info) finalMeta = ev.meta_info;
        if (ev.usage) finalUsage = ev.usage;
      }
    };
    while (true){
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true }).replace(/\r\n/g, "\n");
      let idx;
      while ((idx = buf.indexOf("\n\n")) !== -1){
        const frame = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 2);
        if (frame) processSseFrame(frame);
      }
    }
    const tailFrame = (buf + dec.decode()).replace(/\r\n/g, "\n").trim();
    if (tailFrame) processSseFrame(tailFrame);
    paintMd();
    if (finalMeta && finalUsage){
      const cached = (finalUsage.prompt_tokens_details && finalUsage.prompt_tokens_details.cached_tokens) || 0;
      aMsg.meta = { toks: finalMeta.decode_tok_per_s || 0, tau: finalMeta.spec_accept_length || 1, ttft: finalMeta.prefill_ms || 0, cached, prompt: finalUsage.prompt_tokens || 0 };
      aMsg.updatedAt = Date.now();
    }
  } catch (e){
    if (e && e.name === "AbortError"){
      wasAborted = true;
    } else {
      turnFailed = true;
      activeErrorMsg = `Error: ${(e && e.message) ? e.message : String(e)}`;
      const b = $("loadBanner");
      if (b){ b.textContent = activeErrorMsg; b.classList.add("show"); }
    }
  } finally {
    const supersededByRemote = Boolean(activeStream && activeStream.superseded);
    activeStream = null;
    try {
      const hasNonEmptyContent = Boolean(aMsg.text || aMsg.reasoning || (aMsg.tool_calls && aMsg.tool_calls.length));
      const hasVisibleAnswer = Boolean((aMsg.text && aMsg.text.trim()) || (aMsg.tool_calls && aMsg.tool_calls.length));
      const badFinishReason = (lastFinishReason === "error" || lastFinishReason === "content_filter");
      const reasoningOnlyNoAnswer = Boolean(aMsg.reasoning) && !hasVisibleAnswer;
      // R4 P0-6: Require visible answer (text or tool_calls) on Regenerate regardless of finish_reason ("stop" or "length").
      const canCommitRegen = !turnFailed && !wasAborted && !supersededByRemote && sawDone && sawFinishReason && !badFinishReason && hasVisibleAnswer;
      const shouldDrop = replaceMsgId
        ? !canCommitRegen
        : (turnFailed || !hasNonEmptyContent || (wasAborted && !hasNonEmptyContent));
      if (replaceMsgId && supersededByRemote){
        activeErrorMsg = lang === "ko"
          ? "오류: 재생성 중 다른 탭에서 후속 메시지가 추가되어 기존 답변을 유지했습니다."
          : "Error: Follow-up messages were added in another tab during regeneration; previous answer preserved.";
      } else if (replaceMsgId && !canCommitRegen && !turnFailed && !wasAborted){
        activeErrorMsg = reasoningOnlyNoAnswer
          ? (lang === "ko"
              ? "오류: 재생성이 추론만 출력하고 최종 답변을 생성하지 않아 기존 답변을 유지했습니다."
              : "Error: Regenerated response produced reasoning only without a final answer; previous answer preserved.")
          : (lang === "ko"
              ? "오류: 재생성 응답이 완료되지 않아 기존 답변을 유지했습니다."
              : "Error: Regenerated response did not complete cleanly; previous answer preserved.");
      }
      await saveChats(() => {
        const liveChat = findChatById(chatId);
        if (!liveChat) return;
        if (replaceMsgId){
          const oldM = liveChat.messages.find(m => m.id === replaceMsgId);
          if (oldM) delete oldM.hiddenForRegen;
        }
        const mi = liveChat.messages.findIndex(m => m.id === asstMsgId);
        const chatDeleted = isChatDeleted(chatId);
        const epochChanged = (Number(liveChat.editEpoch) || 0) !== streamEditEpoch;
        const parentMissing = Boolean(parentMsgId) && !liveChat.messages.some(m => m.id === parentMsgId);
        // P0-3 (R11): Re-verify inside the storage lock that `replaceMsgId` is STILL the last non-draft turn!
        // If another tab appended a follow-up question (`Q2`) mid-stream, discard without overwriting `A1` or bumping `editEpoch`!
        const nonDraftLive = liveChat.messages.filter(m => !m.draft);
        const liveReplaceIdx = replaceMsgId ? nonDraftLive.findIndex(m => m.id === replaceMsgId) : -1;
        const regenNotLast = Boolean(replaceMsgId) && (liveReplaceIdx === -1 || liveReplaceIdx !== nonDraftLive.length - 1);
        if (shouldDrop || chatDeleted || epochChanged || parentMissing || regenNotLast){
          // P0-4 / P0-5 / P1-3 / R11 P0-3: Discard failed, empty, or stale stream results without touching preserved history.
          if (mi !== -1) liveChat.messages.splice(mi, 1);
          if (replaceMsgId && regenNotLast && !shouldDrop && !chatDeleted && !activeErrorMsg){
            activeErrorMsg = lang === "ko"
              ? "오류: 재생성 중 다른 탭에서 후속 메시지가 추가되어 기존 답변을 유지했습니다."
              : "Error: Follow-up messages were added in another tab during regeneration; previous answer preserved.";
          }
          return;
        }
        delete aMsg.draft;
        aMsg.updatedAt = Date.now();
        if (replaceMsgId){
          if (mi !== -1) liveChat.messages.splice(mi, 1);
          const ri = liveChat.messages.findIndex(m => m.id === replaceMsgId);
          if (ri !== -1){
            liveChat.messages[ri] = aMsg;
            // P1-5 (R12): Record per-message replacement tombstone + regenEpoch instead of bumping history-truncating
            // `editEpoch`, so an earlier independent stream (`Q1 -> A1`) in another tab is NEVER aborted!
            if (!liveChat.replacedMsgs || typeof liveChat.replacedMsgs !== "object") liveChat.replacedMsgs = {};
            liveChat.replacedMsgs[replaceMsgId] = Date.now();
            liveChat.regenEpoch = (Number(liveChat.regenEpoch) || 0) + 1;
          } else {
            const pi = parentMsgId ? liveChat.messages.findIndex(m => m.id === parentMsgId) : -1;
            if (pi !== -1) liveChat.messages.splice(pi + 1, 0, aMsg);
            else liveChat.messages.push(aMsg);
          }
        } else if (mi !== -1){
          liveChat.messages[mi] = aMsg;
        } else {
          const pi = parentMsgId ? liveChat.messages.findIndex(m => m.id === parentMsgId) : -1;
          if (pi !== -1) liveChat.messages.splice(pi + 1, 0, aMsg);
          else liveChat.messages.push(aMsg);
        }
        touchChat(liveChat);
      });
      renderSidebar(); renderChat();
      if (activeErrorMsg){
        const b = $("loadBanner");
        if (b){ b.textContent = activeErrorMsg; b.classList.add("show"); }
      }
      pollStatus();
    } finally {
      abortCtrl = null;
      activeStream = null;
      sendBtn.textContent = t("send");
      sendBtn.className = "";
      promptEl.focus();
    }
  }
}
)HTML";

    static constexpr std::string_view kPart5 = R"HTML(async function sendOrStop(){
  if (abortCtrl){ abortCtrl.abort(); return; }
  if (sendingPending) return;
  const rawVal = promptEl.value;
  const text = rawVal.trim();
  const cId = activeChat().id;
  const preCheckDraftId = editingState ? editingState.draftId : getPlainDraftId(cId);
  if (!text && !pendingImages.length && !hasPendingReadForDraft(preCheckDraftId) && !hasFailedReadForDraft(preCheckDraftId)) return;
  // R4 P0-5: Block sending if composer draft belongs to a remotely deleted or different chat until user moves/discards it!
  if (orphanedDraft || (draftChatId && draftChatId !== cId)){
    activeErrorMsg = lang === "ko"
      ? "오류: 작성 중이던 대상 대화가 삭제되었거나 변경되어 전송을 차단했습니다. 초안을 현재 대화로 이동하거나 폐기해 주세요."
      : "Error: Draft belongs to a deleted or different chat; send blocked. Move draft to current chat or discard it.";
    const b = $("loadBanner");
    if (b){ b.textContent = activeErrorMsg; b.classList.add("show"); }
    renderOrphanBanner();
    return;
  }
  const imgs = cloneImagesWithSeqs(pendingImages);
  const edSnap = editingState ? Object.assign({}, editingState, { tailMsgIds: (editingState.tailMsgIds || []).slice() }) : null;
  const savedPlainSnap = edSnap ? savedPlainBeforeEdit : null;
  const submittedPlainDraftId = edSnap ? "" : getPlainDraftId(cId);
  const submittedDraftId = edSnap ? (edSnap.draftId || nextDraftId()) : (submittedPlainDraftId || nextDraftId());
  const submitReadSeq = readSeq;

  // P0-5 + P1-6 (R12) + P1-4 + P1-5 (R13) + P1-2 + P1-3 (R15): Atomically detach the submitted payload AND
  // pre-edit plain draft from the live composer BEFORE awaiting reads or Web Lock, parking both snapshots in
  // `parkedDrafts`. All in-flight reads belonging to `submittedDraftId` (`seq <= submitReadSeq`) are awaited
  // before lock acquisition (preserving exact selection order via `insertImageBySeq`!), while any follow-up
  // reads added after submit belong strictly to `followupDraftId`!
  const parkedSubmit = { id: submittedDraftId, chatId: cId, kind: edSnap ? "edit" : "plain", text: rawVal, images: cloneImagesWithSeqs(imgs) };
  parkedDrafts.set(submittedDraftId, parkedSubmit);
  const pendingSubmitReads = [];
  for (const rec of activeReads){
    if (!rec.cancelled && rec.draftId === submittedDraftId && rec.seq <= submitReadSeq){
      rec.ownerKind = "parked";
      rec.editMsgId = null;
      pendingSubmitReads.push(rec);
    }
  }
  let parkedPlain = null;
  if (savedPlainSnap){
    const plainId = savedPlainSnap.draftId || nextDraftId();
    parkedPlain = {
      id: plainId,
      chatId: savedPlainSnap.chatId || cId,
      kind: "plain",
      text: savedPlainSnap.text || "",
      images: cloneImagesWithSeqs(savedPlainSnap.images || [])
    };
    parkedDrafts.set(plainId, parkedPlain);
    for (const rec of activeReads){
      if (!rec.cancelled && rec.draftId === plainId){
        rec.ownerKind = "parked";
        rec.editMsgId = null;
      }
    }
  }
  if (edSnap){
    editingState = null;
    savedPlainBeforeEdit = null;
    const eb = $("editBanner");
    if (eb) eb.remove();
  }
  chatDrafts.delete(cId);
  const followupDraftId = rotatePlainDraftId(cId);
  promptEl.value = "";
  promptEl.style.height = "auto";
  pendingImages = [];
  draftChatId = "";
  renderImageStrip();
  draftEpoch++;
  const postDetachEpoch = draftEpoch;

  sendingPending = true;
  clearActiveErrorIfNoDraftAlert();
  const uMsgId = makeMsgId();
  let abortReason = "";
  try {
    if (edSnap && edSnap.chatId !== cId){
      abortReason = "edit_conflict";
    } else {
      // P1-2 (R15 + R16) + P0-1/P2 (R18): Wait for all in-flight reads of THIS submitted draft BEFORE checking
      // `hasFailedReadForDraft(submittedDraftId, submitReadSeq)`, so an in-flight replacement read that finishes
      // cleanly clears its claimed `replacesFailId` first while any unresolved or newly failed read blocks send!
      if (pendingSubmitReads.length && !isChatDeleted(cId)){
        await Promise.all(pendingSubmitReads.map(r => r.done));
      }
      if (!isChatDeleted(cId) &&
          (hasFailedReadForDraft(submittedDraftId, submitReadSeq) ||
           pendingSubmitReads.some(r => r.failed) || (!text && !parkedSubmit.images.length))){
        abortReason = "image_read_failed";
      }
      if (!abortReason){
        await saveChats(() => {
          // P0-5: Never fall back to activeChat() if captured cId was deleted before lock acquisition!
          if (Number(deletedChats[cId]) > 0){
            abortReason = "chat_deleted";
            return;
          }
          const c = findChatById(cId);
          if (!c){
            abortReason = "chat_deleted";
            return;
          }
          if (edSnap){
            if (edSnap.chatId !== c.id){
              abortReason = "edit_conflict";
              return;
            }
            // R3/R4 P0-4: Re-locate target by stable msgId AND verify no new follow-up messages arrived after msgId
            // (allowing earlier replies inserted BEFORE msgId while blocking truncation of Tab A's new [newQ, newA]).
            const editIdx = c.messages.findIndex(m => m.id === edSnap.msgId);
            if (editIdx === -1){
              abortReason = "edit_missing";
              return;
            }
            const epochChanged = (Number(c.editEpoch) || 0) !== (Number(edSnap.editEpoch) || 0);
            const tailSet = new Set(edSnap.tailMsgIds || []);
            const curTailIds = c.messages.slice(editIdx + 1).filter(m => !m.draft).map(m => m.id);
            const hasNewTailMsg = curTailIds.some(id => !tailSet.has(id));
            if (epochChanged || hasNewTailMsg){
              abortReason = "edit_tail_changed";
              return;
            }
            c.messages = c.messages.slice(0, editIdx);
            c.editEpoch = (Number(c.editEpoch) || 0) + 1;
            c.replacedMsgs = {};
          }
          if (!c.title) c.title = (text || "Image chat").slice(0, 34);
          const now = Date.now();
          // P1-2 + P1-3 (R14/R15): Commit `parkedSubmit.images` (all awaited pre-submit reads in exact selection order)!
          const commitImgs = parkedSubmit.images.slice();
          c.messages.push({ id: uMsgId, role: "user", text, images: commitImgs, createdAt: now, updatedAt: now });
          touchChat(c);
        });
      } else if (abortReason === "image_read_failed" && isChatDeleted(cId)){
        syncRemoteDeleteIfNeeded(cId);
      }
    }
    parkedDrafts.delete(submittedDraftId);
    if (parkedPlain) parkedDrafts.delete(parkedPlain.id);

    const storedFollowup = chatDrafts.get(cId);
    const hasFollowup =
      (activeChatId === cId && draftHasState(promptEl.value, pendingImages, followupDraftId, false)) ||
      Boolean(storedFollowup && draftHasState(storedFollowup.text, storedFollowup.images, followupDraftId, false)) ||
      hasPendingReadForDraft(followupDraftId) ||
      hasFailedReadForDraft(followupDraftId);
    const hasSavedPlain = Boolean(
      parkedPlain && draftHasState(parkedPlain.text, parkedPlain.images, parkedPlain.id, true)
    );
    if (abortReason){
      const recoveredSubmitImgs = cloneImagesWithSeqs(parkedSubmit.images);
      const deletedNow = (abortReason === "chat_deleted") || isChatDeleted(cId) || !findChatById(cId);
      const restoreEditInPlace = Boolean(
        abortReason === "image_read_failed" && edSnap && !deletedNow &&
        !hasFollowup && draftEpoch === postDetachEpoch && activeChatId === cId && !orphanedDraft
      );
      if (restoreEditInPlace){
        if (parkedPlain){
          plainDraftIds.set(cId, parkedPlain.id);
          for (const rec of activeReads){
            if (!rec.cancelled && rec.draftId === parkedPlain.id){
              rec.ownerKind = "plain";
              rec.chatId = parkedPlain.chatId || cId;
              rec.editMsgId = null;
            }
          }
          savedPlainBeforeEdit = {
            chatId: parkedPlain.chatId || cId,
            draftId: parkedPlain.id,
            text: parkedPlain.text || "",
            images: cloneImagesWithSeqs(parkedPlain.images || [])
          };
          if (savedPlainBeforeEdit.text || savedPlainBeforeEdit.images.length){
            chatDrafts.set(cId, { text: savedPlainBeforeEdit.text, images: cloneImagesWithSeqs(savedPlainBeforeEdit.images) });
          }
        }
        promptEl.value = rawVal;
        pendingImages = cloneImagesWithSeqs(recoveredSubmitImgs);
        for (const rec of activeReads){
          if (!rec.cancelled && rec.draftId === submittedDraftId){
            rec.ownerKind = "edit";
            rec.chatId = cId;
            rec.editMsgId = edSnap.msgId;
          }
        }
        draftChatId = cId;
        renderImageStrip();
        showEditMode(edSnap.chatId, edSnap.msgId, edSnap.baseRev, edSnap.editEpoch, edSnap.tailMsgIds, submittedDraftId);
      } else {
        if (hasSavedPlain){
          stashRecoveredDraft({
            id: parkedPlain.id,
            fromChatId: parkedPlain.chatId || cId,
            kind: "plain",
            text: parkedPlain.text,
            images: parkedPlain.images
          });
        } else if (parkedPlain){
          cancelReadsFor(r => r.draftId === parkedPlain.id);
        }
        if (deletedNow){
          if (!orphanedDraft && !hasFollowup && draftEpoch === postDetachEpoch){
            promptEl.value = rawVal;
            pendingImages = cloneImagesWithSeqs(recoveredSubmitImgs);
            for (const rec of activeReads){
              if (!rec.cancelled && rec.draftId === submittedDraftId){
                rec.ownerKind = "orphan";
                rec.editMsgId = null;
              }
            }
            renderImageStrip();
            orphanedDraft = { id: submittedDraftId, fromChatId: cId, kind: edSnap ? "edit" : "plain", text: rawVal, images: cloneImagesWithSeqs(recoveredSubmitImgs) };
            draftChatId = cId;
            renderOrphanBanner();
          } else {
            stashRecoveredDraft({
              id: submittedDraftId,
              fromChatId: cId,
              kind: edSnap ? "edit" : "plain",
              text: rawVal,
              images: recoveredSubmitImgs
            });
          }
        } else {
          if (!hasFollowup && draftEpoch === postDetachEpoch && activeChatId === cId && !orphanedDraft){
            promptEl.value = rawVal;
            pendingImages = cloneImagesWithSeqs(recoveredSubmitImgs);
            for (const rec of activeReads){
              if (!rec.cancelled && rec.draftId === submittedDraftId){
                rec.ownerKind = "plain";
                rec.chatId = cId;
                rec.draftId = followupDraftId;
                rec.editMsgId = null;
              }
            }
            draftChatId = (rawVal || recoveredSubmitImgs.length || hasPendingReadForDraft(followupDraftId)) ? activeChat().id : "";
            renderImageStrip();
            saveComposerDraftFor(activeChat().id);
          } else {
            stashRecoveredDraft({
              id: submittedDraftId,
              fromChatId: cId,
              kind: edSnap ? "edit" : "plain",
              text: rawVal,
              images: recoveredSubmitImgs
            });
          }
        }
      }
      if (abortReason === "image_read_failed"){
        clearFailedReadsForDraft(submittedDraftId);
        activeErrorMsg = lang === "ko"
          ? "오류: 첨부 이미지를 읽는 중 실패하여 전송을 중단했습니다. 입력 내용과 읽힌 이미지를 유지했습니다."
          : "Error: Failed to read an attached image; send aborted and your draft was preserved.";
      } else if (abortReason === "chat_deleted"){
        activeErrorMsg = lang === "ko"
          ? "오류: 대상 대화가 삭제되어 전송을 중단했습니다. 입력 내용을 유지했습니다."
          : "Error: Target chat was deleted; send aborted and your draft was preserved.";
      } else if (abortReason === "edit_tail_changed"){
        activeErrorMsg = lang === "ko"
          ? "오류: 편집 시작 이후 다른 탭에서 새 메시지가 추가되어 편집을 중단했습니다. 기존 대화와 입력 초안을 모두 보존했습니다."
          : "Error: New messages were added in another tab after editing started; edit aborted and both history and draft were preserved.";
      } else {
        activeErrorMsg = lang === "ko"
          ? "오류: 편집 대상 메시지가 다른 탭에서 변경/삭제되어 편집을 중단했습니다. 입력 내용을 유지했습니다."
          : "Error: Edited message was removed or changed in another tab; edit aborted and your draft was preserved.";
      }
      const b = $("loadBanner");
      if (b){ b.textContent = activeErrorMsg; b.classList.add("show"); }
      renderSidebar(); renderChat();
      return;
    }
    // Send succeeded — now cancel any unfinished pre-submit reads for the submitted draft so they cannot leak!
    cancelReadsFor(r => r.draftId === submittedDraftId && r.seq <= submitReadSeq);
    clearFailedReadsForDraft(submittedDraftId);
    if (edSnap && hasSavedPlain){
      if (!hasFollowup && draftEpoch === postDetachEpoch && activeChatId === cId && !orphanedDraft && !editingState && parkedPlain.chatId === cId){
        plainDraftIds.set(cId, parkedPlain.id);
        for (const rec of activeReads){
          if (!rec.cancelled && rec.draftId === parkedPlain.id){
            rec.ownerKind = "plain";
            rec.chatId = cId;
            rec.editMsgId = null;
          }
        }
        promptEl.value = parkedPlain.text || "";
        pendingImages = cloneImagesWithSeqs(parkedPlain.images || []);
        draftChatId = cId;
        if (promptEl.value || pendingImages.length) chatDrafts.set(cId, { text: promptEl.value, images: cloneImagesWithSeqs(pendingImages) });
        promptEl.style.height = "auto";
        renderImageStrip();
      } else {
        stashRecoveredDraft({
          id: parkedPlain.id,
          fromChatId: parkedPlain.chatId || cId,
          kind: "plain",
          text: parkedPlain.text,
          images: parkedPlain.images
        });
      }
    } else if (parkedPlain){
      cancelReadsFor(r => r.draftId === parkedPlain.id);
    }
    renderSidebar(); renderChat();
    const turnPromise = runAssistantTurn(cId, uMsgId);
    sendingPending = false;
    await turnPromise;
    return;
  } finally {
    parkedDrafts.delete(submittedDraftId);
    if (parkedPlain) parkedDrafts.delete(parkedPlain.id);
    sendingPending = false;
  }
}
)HTML";

    static constexpr std::string_view kPart5b = R"HTML(sendBtn.onclick = sendOrStop;
promptEl.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229){
    e.preventDefault();
    // P0-5 (R17): Ignore key auto-repeat on Enter so holding Enter after a read-failure abort NEVER
    // immediately fires a second send that drops the failed image or truncates edited history!
    if (e.repeat) return;
    sendOrStop();
  }
});
promptEl.addEventListener("input", () => {
  draftEpoch++;
  if (orphanedDraft){
    orphanedDraft.text = promptEl.value;
    if (!draftHasState(promptEl.value, pendingImages, orphanedDraft.id, true)){
      clearOrphanDraft(false);
      loadComposerDraftFor(activeChat().id);
      return;
    }
  } else {
    const curId = activeChat().id;
    if (!promptEl.value && !pendingImages.length){
      draftChatId = "";
      if (!editingState) saveComposerDraftFor(curId);
    } else if (!draftChatId || draftChatId === curId){
      draftChatId = curId;
      if (!editingState) saveComposerDraftFor(curId);
    } else if (isChatDeleted(draftChatId) || !findChatById(draftChatId)){
      // Defense-in-depth (P0-4): NEVER re-bind a deleted chat's draft onto the current chat on typing!
      const odId = getPlainDraftId(draftChatId);
      for (const rec of activeReads){
        if (!rec.cancelled && rec.draftId === odId){ rec.ownerKind = "orphan"; rec.editMsgId = null; }
      }
      orphanedDraft = { id: odId, fromChatId: draftChatId, kind: "plain", text: promptEl.value, images: cloneImagesWithSeqs(pendingImages) };
      renderOrphanBanner();
    }
  }
  promptEl.style.height = "auto";
  promptEl.style.height = Math.min(200, promptEl.scrollHeight) + "px";
});
promptEl.addEventListener("paste", e => {
  const items = (e.clipboardData && e.clipboardData.items) || [];
  const files = [];
  for (const it of items) if (it.type && it.type.startsWith("image/")) files.push(it.getAsFile());
  if (files.length){ addImageFiles(files); e.preventDefault(); }
});
promptEl.addEventListener("dragover", e => { e.preventDefault(); promptEl.classList.add("dragover"); });
promptEl.addEventListener("dragleave", () => promptEl.classList.remove("dragover"));
promptEl.addEventListener("drop", e => {
  e.preventDefault(); promptEl.classList.remove("dragover");
  if (e.dataTransfer && e.dataTransfer.files) addImageFiles(e.dataTransfer.files);
});
$("attachBtn").onclick = () => $("imgFile").click();
$("imgFile").onchange = e => { addImageFiles(e.target.files || []); e.target.value = ""; };
$("maxTok").onchange = () => { $("maxTok").dataset.touched = "1"; };
$("newChatBtn").onclick = () => {
  if (!orphanedDraft && !editingState) saveComposerDraftFor(activeChatId);
  if (editingState){
    exitEditMode("discard");
  }
  draftEpoch++;
  const nc = makeChat();
  touchChat(nc);
  chats.unshift(nc); activeChatId = nc.id;
  loadComposerDraftFor(nc.id);
  saveChats(); renderSidebar(); renderChat();
  $("sidebar").classList.remove("open");
};
$("exportMdBtn").onclick = () => {
  const c = activeChat();
  const md = c.messages.map(m => `### ${m.role.toUpperCase()}\n\n${m.reasoning ? "<details><summary>Thinking</summary>\n\n"+m.reasoning+"\n</details>\n\n" : ""}${m.text}\n`).join("\n---\n\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([md], { type: "text/markdown" }));
  a.download = (c.title || "chat").replace(/[^\w.-]+/g, "_") + ".md";
  a.click();
};
$("exportJsonBtn").onclick = () => {
  const c = activeChat();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(c, null, 2)], { type: "application/json" }));
  a.download = (c.title || "chat").replace(/[^\w.-]+/g, "_") + ".json";
  a.click();
};
$("langBtn").onclick = () => { lang = lang === "ko" ? "en" : "ko"; localStorage.setItem("bx_lang", lang); applyI18n(); renderSidebar(); };
$("themeBtn").onclick = () => { theme = theme === "dark" ? "light" : "dark"; applyTheme(); };
$("settingsBtn").onclick = () => $("settingsPane").classList.toggle("open");
$("closeSettingsBtn").onclick = () => $("settingsPane").classList.remove("open");
$("menuBtn").onclick = () => $("sidebar").classList.add("open");
$("closeSideBtn").onclick = () => $("sidebar").classList.remove("open");
$("modelSelect").onchange = async () => {
  const id = $("modelSelect").value;
  const st = modelLoadState.get(id);
  if (!id || (serverInfo.loaded !== false && st !== false && id === serverInfo.model)) return;
  clearActiveErrorIfNoDraftAlert();
  try {
    $("loadBanner").textContent = t("loadingModel") + " (" + id + ")";
    $("loadBanner").classList.add("show");
    const r = await fetch("/v1/models/load", { method: "POST", headers: authHeaders(), body: JSON.stringify({ model: id }) });
    if (!r.ok){
      activeErrorMsg = `HTTP ${r.status}: ` + await r.text();
      $("loadBanner").textContent = activeErrorMsg;
      $("loadBanner").classList.add("show");
      return;
    }
    await pollStatus();
  } catch {}
};

window.addEventListener("storage", e => {
  if (e.key !== CHATS_KEY && e.key !== TOMB_KEY && e.key !== null) return;
  const remote = readStoredState();
  const merged = mergeChatStates(chats, remote.chats, deletedChats, remote.tombs);
  chats = merged.chats;
  deletedChats = merged.tombs;
  if (activeStream && abortCtrl){
    const lc = findChatById(activeStream.chatId);
    const deleted = Number(deletedChats[activeStream.chatId]) > 0 || !lc;
    const epochChanged = lc && (Number(lc.editEpoch) || 0) !== activeStream.editEpoch;
    const parentMissing = lc && Boolean(activeStream.replyTo) && !lc.messages.some(m => m.id === activeStream.replyTo);
    const nonDraftStream = lc ? lc.messages.filter(m => !m.draft) : [];
    const regenSuperseded = Boolean(activeStream.replaceMsgId) &&
      (!lc || !nonDraftStream.length || nonDraftStream[nonDraftStream.length - 1].id !== activeStream.replaceMsgId);
    if (regenSuperseded) activeStream.superseded = true;
    if (deleted || epochChanged || parentMissing || regenSuperseded) abortCtrl.abort();
  }
  syncRemoteTombstones();
  if (!chats.some(c => c.id === activeChatId)){
    handleActiveChatRemotelyDeleted(activeChatId);
  }
  renderSidebar();
  if (!abortCtrl) renderChat();
});

applyTheme();
applyI18n();
renderSidebar();
pollStatus();
setInterval(pollStatus, 4000);
</script>
</body>
</html>
)HTML";

    std::string combined;
    combined.reserve(kPart1.size() + kPart2.size() + kPart2b.size() + kPart3.size() + kPart3a.size() + kPart3b.size() +
                     kPart3c.size() + kPart4.size() + kPart4b.size() + kPart5.size() + kPart5b.size());
    combined.append(kPart1);
    combined.append(kPart2);
    combined.append(kPart2b);
    combined.append(kPart3);
    combined.append(kPart3a);
    combined.append(kPart3b);
    combined.append(kPart3c);
    combined.append(kPart4);
    combined.append(kPart4b);
    combined.append(kPart5);
    combined.append(kPart5b);
    return combined;
  }();
  return html;
}

}  // namespace vx::serve
