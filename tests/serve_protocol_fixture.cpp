#include "core/env_registry.h"
#include "core/parse_util.h"
#include "serve/anthropic.h"
#include "serve/backend.h"
#include "serve/bundle_discovery.h"
#include "serve/chat_template.h"
#include "serve/cli.h"
#include "serve/grammar.h"
#include "serve/http_server.h"
#include "serve/ollama.h"
#include "serve/openai.h"
#include "serve/prefix_disk_cache.h"
#include "serve/sched.h"
#include "serve/selection_opts.h"
#include "serve/tokenizer.h"
#include "serve/webui_html.h"
#include "spec/dmtp_policy.h"
#include "spec/drafter_file.h"
#include "spec/prose.h"
#include "spec/sampler.h"
#include "vision/vision_model.h"
#include "ds41/ds41_sidecar_select.h"
#if defined(CX_ENABLE_DS41)
#include "ds41/vxds_format.h"
#endif

#include <httplib/httplib.h>
#include <nlohmann/json.hpp>
#if !defined(_WIN32)
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <source_location>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::ordered_json;

namespace {

int g_checks = 0;
void check(bool cond, const char* msg = "", std::source_location loc = std::source_location::current()) {
  ++g_checks;
  if (!cond) {
    std::cerr << "FAIL check #" << g_checks << " (" << loc.file_name() << ":" << loc.line() << ") " << msg << std::endl;
    throw std::runtime_error(std::string("check failed: ") + msg);
  }
}

vx::serve::VocabData make_test_vocab(const std::string& tmpl) {
  vx::serve::VocabData vd;
  vd.model = "gpt2";
  vd.pre = "qwen35";
  uint32_t extra = 0;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
    const uint32_t cp = printable ? b : (256 + extra++);
    std::string u8;
    if (cp < 0x80) {
      u8.push_back(static_cast<char>(cp));
    } else {
      u8.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      u8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    vd.tokens.push_back(std::move(u8));
    vd.types.push_back(vx::serve::kTokNormal);
  }
  auto add_sp = [&](const char* txt, vx::serve::TokenType tp) -> int32_t {
    const int32_t id = static_cast<int32_t>(vd.tokens.size());
    vd.tokens.emplace_back(txt);
    vd.types.push_back(tp);
    return id;
  };
  (void)add_sp("<|endoftext|>", vx::serve::kTokControl);
  (void)add_sp("<|im_start|>", vx::serve::kTokControl);
  const int32_t eos = add_sp("<|im_end|>", vx::serve::kTokControl);
  (void)add_sp("<think>", vx::serve::kTokUserDefined);
  (void)add_sp("</think>", vx::serve::kTokUserDefined);
  (void)add_sp("<tool_call>", vx::serve::kTokUserDefined);
  (void)add_sp("</tool_call>", vx::serve::kTokUserDefined);
  vd.eos = eos;
  vd.chat_template = tmpl;
  return vd;
}

// Deterministic scripted backend: emits an exact sequence of token IDs one token per decode step.
struct ScriptedBackend : vx::serve::Backend {
  vx::serve::BackendInfo bi;
  mutable std::mutex mu;
  std::vector<int32_t> script;
  std::vector<size_t> pos_by_slot;
  std::vector<size_t> script_idx;
  std::vector<bool> in_use;
  std::vector<int32_t> last_prompt;
  std::shared_ptr<const vx::spec::Grammar> last_grammar;
  vx::serve::BackendStats st;
  bool throw_fault = false;

  explicit ScriptedBackend(int32_t n_vocab, int32_t eos_id) {
    bi.name = "scripted-mock";
    bi.n_vocab = n_vocab;
    bi.eos = {eos_id};
    bi.max_slots = 4;
    bi.max_context = 4096;
    bi.max_rows = 8;
    bi.mode = "default";
    pos_by_slot.assign(4, 0);
    script_idx.assign(4, 0);
    in_use.assign(4, false);
  }

  void set_script(std::vector<int32_t> toks) {
    std::lock_guard lk(mu);
    script = std::move(toks);
  }

  const vx::serve::BackendInfo& info() const override { return bi; }

  int open() override {
    std::lock_guard lk(mu);
    for (int i = 0; i < bi.max_slots; ++i) {
      if (!in_use[static_cast<size_t>(i)]) {
        in_use[static_cast<size_t>(i)] = true;
        pos_by_slot[static_cast<size_t>(i)] = 0;
        script_idx[static_cast<size_t>(i)] = 0;
        return i;
      }
    }
    return -1;
  }

  void close(int slot) override {
    std::lock_guard lk(mu);
    if (slot >= 0 && slot < bi.max_slots) {
      in_use[static_cast<size_t>(slot)] = false;
      pos_by_slot[static_cast<size_t>(slot)] = 0;
      script_idx[static_cast<size_t>(slot)] = 0;
    }
  }

  int position(int slot) const override {
    std::lock_guard lk(mu);
    return (slot >= 0 && slot < static_cast<int>(pos_by_slot.size()))
               ? static_cast<int>(pos_by_slot[static_cast<size_t>(slot)])
               : 0;
  }

  void prefill(std::vector<vx::serve::PrefillItem>& items) override {
    std::lock_guard lk(mu);
    if (throw_fault) throw std::runtime_error("CUDA illegal memory access during prefill");
    for (auto& it : items) {
      last_prompt = it.tokens;
      pos_by_slot[static_cast<size_t>(it.slot)] += it.tokens.size();
      st.prefill_tokens += it.tokens.size();
      if (it.want_logits) {
        it.logits.assign(static_cast<size_t>(bi.n_vocab), -10.f);
        const int32_t first = script.empty() ? bi.eos[0] : script[0];
        script_idx[static_cast<size_t>(it.slot)] = script.empty() ? 0 : 1;
        if (first >= 0 && first < bi.n_vocab) it.logits[static_cast<size_t>(first)] = 20.f;
      }
    }
  }

  void decode(std::vector<vx::serve::DecodeItem>& items) override {
    std::lock_guard lk(mu);
    ++st.windows;
    for (auto& it : items) {
      ++st.decode_rows;
      if (it.cfg && it.cfg->grammar) last_grammar = it.cfg->grammar;
      pos_by_slot[static_cast<size_t>(it.slot)] += 1;
      size_t& idx = script_idx[static_cast<size_t>(it.slot)];
      const int32_t nxt = idx < script.size() ? script[idx++] : bi.eos[0];
      it.out = {nxt};
    }
  }

  vx::serve::BackendStats stats() const override {
    std::lock_guard lk(mu);
    return st;
  }
};

std::shared_ptr<const vx::serve::VocabTrie> make_trie(const vx::serve::Tokenizer& tok) {
  std::vector<std::string> bytes(static_cast<size_t>(tok.n_vocab()));
  std::vector<int32_t> specials;
  for (int32_t i = 0; i < tok.n_vocab(); ++i) {
    bytes[static_cast<size_t>(i)] = tok.token_bytes(i);
    if (tok.is_special(i) || tok.type(i) == vx::serve::kTokUnused) specials.push_back(i);
  }
  return vx::serve::build_vocab_trie(bytes, specials);
}

bool grammar_accepts_text(const vx::serve::Tokenizer& tok,
                          const std::shared_ptr<const vx::serve::VocabTrie>& trie,
                          const std::string& gbnf,
                          const std::string& text) {
  vx::serve::GrammarSpec gs;
  gs.gbnf = gbnf;
  gs.root = "root";
  gs.end_tokens = {tok.data().eos};
  auto g = vx::serve::make_grammar(gs, trie);
  auto st = g->start();
  const auto ids = tok.encode(text, true);
  std::vector<uint8_t> allow(static_cast<size_t>(tok.n_vocab()), 0);
  for (int32_t tid : ids) {
    g->allowed(st, allow);
    if (tid < 0 || static_cast<size_t>(tid) >= allow.size() || allow[static_cast<size_t>(tid)] == 0) return false;
    st = g->advance(st, tid);
  }
  g->allowed(st, allow);
  return allow[static_cast<size_t>(tok.data().eos)] != 0;
}

void test_think_without_prefill_and_budget() {
  // Template intentionally does NOT prefill <think>; model itself emits <think>...</think>
  static constexpr const char* kNoPrefillTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kNoPrefillTmpl));
  vx::serve::ChatTemplate tmpl(kNoPrefillTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);
  ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
  vx::serve::SchedConfig sc;
  sc.park_slots = 0;
  sc.max_snapshots = 0;
  vx::serve::Scheduler sched(backend, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "qwen4-35b-a3b";
  ac.thinking_default = true;
  ac.reuse = false;
  ac.share_system_prompt = false;
  ac.temperature = 0.f;
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  // 1) Model emits leading <think>plan</think>\nFinal answer -> cleanly split & reasoning_tokens > 0
  auto seq = tok.encode("<think>plan</think>\nFinal answer", true);
  seq.push_back(tok.data().eos);
  backend.set_script(seq);
  const std::string req_body = json{
      {"model", "qwen4-35b-a3b"},
      {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
      {"temperature", 0},
      {"stream", false},
  }.dump();
  auto res = api.chat(req_body);
  check(res.reply.status == 200, "think split status 200");
  const json j = json::parse(res.reply.body);
  check(j["choices"][0]["message"]["reasoning_content"] == "plan", "reasoning_content extracted without prefill");
  check(j["choices"][0]["message"]["content"] == "Final answer", "content cleaned of <think>");
  check(j["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 4,
        "reasoning_tokens counts bytes inside <think>");

  // 2) Reasoning budget cap forces </think> even when template did NOT prefill <think>
  auto long_think = tok.encode("<think>abcdefghij", true);
  long_think.push_back(tok.data().eos);
  backend.set_script(long_think);
  const std::string budget_body = json{
      {"model", "qwen4-35b-a3b"},
      {"messages", json::array({json{{"role", "user"}, {"content", "budget test"}}})},
      {"temperature", 0},
      {"reasoning_budget_tokens", 3},
      {"stream", false},
  }.dump();
  auto bres = api.chat(budget_body);
  check(bres.reply.status == 200, "budget status 200");
  const json bj = json::parse(bres.reply.body);
  check(bj["choices"][0]["message"]["reasoning_content"] == "ab", "reasoning stopped at budget via forced </think>");
  check(bj["choices"][0]["message"]["content"] == "defghij", "post-budget tokens routed to content");
  check(bj["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 3, "reasoning_tokens capped at 3");

  // 2b) Leading >= 6 whitespace tokens before <think> still track reasoning & enforce budget
  auto ws_think = tok.encode("\n\n\n\n\n\n<think>abcdefgh", true);
  ws_think.push_back(tok.data().eos);
  backend.set_script(ws_think);
  auto wres = api.chat(budget_body);
  check(wres.reply.status == 200, "leading-ws think status 200");
  const json wj = json::parse(wres.reply.body);
  check(wj["choices"][0]["message"]["reasoning_content"] == "ab", "leading >=6 ws before <think> still capped");
  check(wj["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 3, "leading-ws reasoning_tokens == 3");

  // 2c) Non-whitespace token before <think> must NOT enter reasoning or inject </think> under budget
  auto literal_think = tok.encode("Use <think>abcdefgh", true);
  literal_think.push_back(tok.data().eos);
  backend.set_script(literal_think);
  auto lres = api.chat(budget_body);
  check(lres.reply.status == 200, "literal <think> status 200");
  const json lj = json::parse(lres.reply.body);
  check(!lj["choices"][0]["message"].contains("reasoning_content"), "literal <think> after content is not reasoning");
  check(lj["choices"][0]["message"]["content"] == "Use <think>abcdefgh", "literal <think> content uncorrupted");
  check(lj["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 0, "literal <think> reasoning_tokens == 0");

  // 2d) response_format: json_object with <think> inside value is never hijacked by budget guard
  auto json_think = tok.encode(R"({"t":"<think>abcdef"})", true);
  json_think.push_back(tok.data().eos);
  backend.set_script(json_think);
  const std::string jf_body = json{
      {"model", "qwen4-35b-a3b"},
      {"messages", json::array({json{{"role", "user"}, {"content", "json"}}})},
      {"response_format", {{"type", "json_object"}}},
      {"reasoning_budget_tokens", 2},
      {"temperature", 0},
      {"stream", false},
  }.dump();
  auto jfres = api.chat(jf_body);
  check(jfres.reply.status == 200, "json_object <think> status 200");
  const json jfj = json::parse(jfres.reply.body);
  check(jfj["choices"][0]["message"]["content"] == R"({"t":"<think>abcdef"})", "json_object output uncorrupted");
  check(jfj["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 0, "json_object reasoning_tokens == 0");

  // 3) Unclosed <think> in an earlier assistant turn must NOT trigger reasoning_start on the new turn
  static constexpr const char* kMultiTurnTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
      "{% if message['role'] == 'assistant' %}<think>old{% endif %}"
      "{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::ChatTemplate mt_tmpl(kMultiTurnTmpl, "", "<|im_end|>");
  vx::serve::Api mt_api(sched, tok, &mt_tmpl, trie, ac);
  auto plain_seq = tok.encode("Plain reply", true);
  plain_seq.push_back(tok.data().eos);
  backend.set_script(plain_seq);
  const std::string mt_body = json{
      {"model", "qwen4-35b-a3b"},
      {"messages",
       json::array({json{{"role", "user"}, {"content", "q1"}},
                    json{{"role", "assistant"}, {"content", "a1"}},
                    json{{"role", "user"}, {"content", "q2"}}})},
      {"temperature", 0},
      {"stream", false},
  }.dump();
  auto mt_res = mt_api.chat(mt_body);
  check(mt_res.reply.status == 200, "multi-turn status 200");
  const json mtj = json::parse(mt_res.reply.body);
  check(!mtj["choices"][0]["message"].contains("reasoning_content"), "earlier unclosed <think> must not hijack new turn");
  check(mtj["choices"][0]["message"]["content"] == "Plain reply", "plain reply stays in content");

  sched.stop();
}

void test_streaming_tool_calls_json_fallback_and_gbnf() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);
  ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
  vx::serve::SchedConfig sc;
  sc.park_slots = 0;
  sc.max_snapshots = 0;
  vx::serve::Scheduler sched(backend, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "qwen4-35b-a3b";
  ac.thinking_default = false;
  ac.reuse = false;
  ac.share_system_prompt = false;
  ac.temperature = 0.f;
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  const json tools = json::array({json{
      {"type", "function"},
      {"function",
       {{"name", "write_file"},
        {"description", "Write a file"},
        {"parameters",
         {{"type", "object"},
          {"properties",
           {{"path", {{"type", "string"}}},
            {"content", {{"type", "string"}}},
            {"line_count", {{"type", "integer"}}}}},
          {"required", json::array({"path", "content"})}}}}}}});

  // 1) Verify tool_gbnf allows HTML/JSX/C++ \n< lines and enforces required parameters
  const std::string gbnf = api.render_tool_gbnf(tools.dump(), "write_file", false);
  const std::string html_call =
      "<tool_call>\n<function=write_file>\n"
      "<parameter=path>\napp.tsx\n</parameter>\n"
      "<parameter=content>\n<div>\n  <Button/>\n</div>\n</p>\n<<<<<<<\n\ntemplate<typename T>\n</parameter>\n"
      "<parameter=line_count>\n7\n</parameter>\n"
      "</function>\n</tool_call>";
  check(grammar_accepts_text(tok, trie, gbnf, html_call), "tool_gbnf accepts HTML/JSX/C++/conflict-marker \\n< lines");

  const std::string missing_req_call =
      "<tool_call>\n<function=write_file>\n"
      "<parameter=path>\napp.tsx\n</parameter>\n"
      "</function>\n</tool_call>";
  check(!grammar_accepts_text(tok, trie, gbnf, missing_req_call), "tool_gbnf rejects missing required parameter");

  // 2) Incremental SSE streaming of XML tool_call arguments matches non-streaming byte-for-byte
  auto xml_toks = tok.encode(html_call, true);
  xml_toks.push_back(tok.data().eos);
  backend.set_script(xml_toks);

  const json base_req = {
      {"model", "qwen4-35b-a3b"},
      {"messages", json::array({json{{"role", "user"}, {"content", "write app.tsx"}}})},
      {"tools", tools},
      {"temperature", 0},
  };
  json nonstream_req = base_req;
  nonstream_req["stream"] = false;
  auto ns_res = api.chat(nonstream_req.dump());
  check(ns_res.reply.status == 200, "non-stream tool call status 200");
  const json ns_j = json::parse(ns_res.reply.body);
  check(ns_j["choices"][0]["finish_reason"] == "tool_calls", "non-stream finish_reason tool_calls");
  const std::string ns_args = ns_j["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>();
  const json ns_args_obj = json::parse(ns_args);
  check(ns_args_obj["path"] == "app.tsx", "parsed path");
  check(ns_args_obj["content"] == "<div>\n  <Button/>\n</div>\n</p>\n<<<<<<<\n\ntemplate<typename T>",
        "parsed multi-line HTML/JSX content");
  check(ns_args_obj["line_count"] == 7, "parsed integer schema type");

  // Streaming version: verify multiple argument delta events arrive incrementally
  backend.set_script(xml_toks);
  json stream_req = base_req;
  stream_req["stream"] = true;
  auto st_res = api.chat(stream_req.dump());
  check(st_res.stream != nullptr, "stream tool call returns EventQueue");
  std::string streamed_name, streamed_id, streamed_args, streamed_finish;
  int arg_chunks = 0;
  for (;;) {
    std::string ev;
    bool to = false;
    if (!st_res.stream->pop(ev, 5000, to)) {
      check(!to, "stream timed out");
      break;
    }
    if (ev == "[DONE]") break;
    const json c = json::parse(ev);
    if (!c.contains("choices") || c["choices"].empty()) continue;
    const json& ch = c["choices"][0];
    if (ch.contains("finish_reason") && ch["finish_reason"].is_string())
      streamed_finish = ch["finish_reason"].get<std::string>();
    const json& dl = ch["delta"];
    if (dl.contains("tool_calls") && dl["tool_calls"].is_array() && !dl["tool_calls"].empty()) {
      const json& tc = dl["tool_calls"][0];
      if (tc.contains("id") && tc["id"].is_string()) streamed_id = tc["id"].get<std::string>();
      const json& fn = tc["function"];
      if (fn.contains("name") && fn["name"].is_string()) streamed_name = fn["name"].get<std::string>();
      if (fn.contains("arguments") && fn["arguments"].is_string() && !fn["arguments"].get<std::string>().empty()) {
        streamed_args += fn["arguments"].get<std::string>();
        ++arg_chunks;
      }
    }
  }
  check(!streamed_id.empty(), "streamed tool call id emitted");
  check(streamed_name == "write_file", "streamed tool call name emitted");
  check(arg_chunks >= 4, "tool call arguments streamed incrementally across multiple SSE chunks");
  check(streamed_args == ns_args, "concatenated streamed tool args match non-streaming byte-for-byte");
  check(streamed_finish == "tool_calls", "streamed finish_reason == tool_calls");

  // 3) Ollama /api/chat streaming reassembles incremental tool deltas into a valid JSON object
  backend.set_script(xml_toks);
  const std::string ol_req = json{
      {"model", "qwen4-35b-a3b"},
      {"messages", json::array({json{{"role", "user"}, {"content", "write"}}})},
      {"tools", tools},
      {"options", {{"temperature", 0}}},
      {"stream", true},
  }.dump();
  auto ol_res = vx::serve::ollama_chat(api, ol_req, "qwen4-35b-a3b");
  check(ol_res.stream != nullptr, "ollama streaming returns queue");
  json ol_tool_args;
  bool ol_saw_tool = false;
  bool ol_saw_done = false;
  for (;;) {
    std::string ev;
    bool to = false;
    if (!ol_res.stream->pop(ev, 5000, to)) {
      check(!to, "ollama stream timed out");
      break;
    }
    const std::string line = ol_res.line(ev);
    if (line.empty()) continue;
    const json lj = json::parse(line);
    if (lj.contains("message") && lj["message"].contains("tool_calls")) {
      ol_saw_tool = true;
      ol_tool_args = lj["message"]["tool_calls"][0]["function"]["arguments"];
    }
    if (lj.value("done", false)) ol_saw_done = true;
  }
  check(ol_saw_tool && ol_saw_done, "ollama streaming emitted reassembled tool_calls + done line");
  check(ol_tool_args.is_object() && ol_tool_args["path"] == "app.tsx" && ol_tool_args["line_count"] == 7,
        "ollama streaming tool arguments parsed as JSON object");

  // 4) JSON <tool_call>{"name":...,"arguments":...}</tool_call> fallback
  const std::string json_call = R"(<tool_call>{"name":"write_file","arguments":{"path":"b.py","content":"x=1","line_count":1}}</tool_call>)";
  auto json_toks = tok.encode(json_call, true);
  json_toks.push_back(tok.data().eos);
  backend.set_script(json_toks);
  auto jres = api.chat(nonstream_req.dump());
  check(jres.reply.status == 200, "JSON tool_call fallback status 200");
  const json jj = json::parse(jres.reply.body);
  check(jj["choices"][0]["finish_reason"] == "tool_calls", "JSON fallback finish_reason == tool_calls");
  check(jj["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "write_file", "JSON fallback name");
  const json jargs = json::parse(jj["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>());
  check(jargs["path"] == "b.py" && jargs["line_count"] == 1, "JSON fallback arguments");

  // 5) Omitted </tool_call> after </function> must NOT erase subsequent text or second tool call
  const std::string two_calls_omitted_close =
      "<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n"
      "Next:\n"
      "<tool_call>\n<function=write_file>\n<parameter=path>\nb.py\n</parameter>\n</function>\n</tool_call>";
  auto two_toks = tok.encode(two_calls_omitted_close, true);
  two_toks.push_back(tok.data().eos);
  backend.set_script(two_toks);
  auto two_res = api.chat(nonstream_req.dump());
  check(two_res.reply.status == 200, "omitted </tool_call> status 200");
  const json two_j = json::parse(two_res.reply.body);
  check(two_j["choices"][0]["message"]["tool_calls"].size() == 2, "both tool calls preserved when first omits </tool_call>");
  check(two_j["choices"][0]["message"]["content"] == "Next:", "intervening text preserved");

  // 6) Malformed <parameter=foo\n</function>\n</tool_call> does not swallow subsequent assistant content
  const std::string malformed_param =
      "<tool_call>\n<function=write_file>\n<parameter=path\n</function>\n</tool_call>\nRecovered text";
  auto mf_toks = tok.encode(malformed_param, true);
  mf_toks.push_back(tok.data().eos);
  backend.set_script(mf_toks);
  auto mf_res = api.chat(nonstream_req.dump());
  check(mf_res.reply.status == 200, "malformed <parameter= status 200");
  const json mf_j = json::parse(mf_res.reply.body);
  check(mf_j["choices"][0]["message"]["content"] == "Recovered text", "content after malformed parameter preserved");

  sched.stop();
}

void test_http_endpoints_and_metadata() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);
  ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
  vx::serve::SchedConfig sc;
  vx::serve::Scheduler sched(backend, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "qwen4-35b-a3b";
  ac.model_meta.size_bytes = 21'000'000'000ULL;
  ac.model_meta.n_layer = 40;
  ac.model_meta.n_embd = 2048;
  ac.model_meta.parameter_size = "35B";
  ac.model_meta.quantization_level = "FITQ";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  vx::serve::HttpConfig hc;
  hc.host = "127.0.0.1";
  hc.port = 0;
  hc.cors_allow_origin = "https://ui.example";
  vx::serve::HttpServer svr(api, hc);
  svr.start();

  httplib::Client cli("127.0.0.1", svr.port());
  {
    auto r = cli.Get("/");
    check(r && r->status == 200 && r->body == "Ollama is running", "GET / Ollama readiness");
  }
  {
    auto r = cli.Get("/v1/models/qwen4-35b-a3b");
    check(r && r->status == 200, "GET /v1/models/:id found");
    const json mj = json::parse(r->body);
    check(mj["id"] == "qwen4-35b-a3b" && mj["object"] == "model", "GET /v1/models/:id body");
  }
  {
    auto r = cli.Get("/v1/models/nonexistent-model");
    check(r && r->status == 404, "GET /v1/models/:id 404 for unknown model");
    const json ej = json::parse(r->body);
    check(ej["error"]["code"] == "model_not_found", "404 model_not_found code");
  }
  {
    auto r = cli.Get("/metrics");
    check(r && r->status == 200, "GET /metrics status 200");
    check(r->body.find("vx_up 1\n") != std::string::npos, "/metrics has vx_up 1");
    check(r->body.find("vx_requests_submitted_total ") != std::string::npos, "/metrics has submitted counter");
    check(r->body.find("vx_context_max_tokens 4096\n") != std::string::npos, "/metrics has context max tokens");
  }
  {
    httplib::Headers h = {{"Origin", "https://ui.example"}};
    auto r = cli.Options("/v1/chat/completions", h);
    check(r && r->status == 204, "CORS preflight 204");
    const std::string allow_hdrs = r->get_header_value("Access-Control-Allow-Headers");
    check(allow_hdrs.find("x-stainless-lang") != std::string::npos, "CORS allows OpenAI JS SDK x-stainless-*");
    check(allow_hdrs.find("x-api-key") != std::string::npos, "CORS allows x-api-key");
  }
  {
    auto r = cli.Post("/api/show", "{}", "application/json");
    check(r && r->status == 200, "POST /api/show 200");
    const json sj = json::parse(r->body);
    check(sj["model_info"]["qwen4exp.context_length"] == 4096, "/api/show exposes real context_length");
    check(sj["details"]["parameter_size"] == "35B", "/api/show exposes parameter_size");
    check(sj["details"]["quantization_level"] == "FITQ", "/api/show exposes quantization_level");
  }
  {
    auto r = cli.Get("/api/tags");
    check(r && r->status == 200, "GET /api/tags 200");
    const json tj = json::parse(r->body);
    check(tj["models"][0]["size"].get<uint64_t>() == 21'000'000'000ULL, "/api/tags exposes real size");
  }
  {
    auto r = cli.Get("/api/ps");
    check(r && r->status == 200, "GET /api/ps 200");
    const json pj = json::parse(r->body);
    check(pj["models"][0]["context_length"] == 4096, "/api/ps exposes context_length");
  }
  {
    // Trigger sticky backend fault: /health must return 503 while /metrics must STILL return 200 with vx_up 0
    {
      std::lock_guard lk(backend.mu);
      backend.throw_fault = true;
    }
    const std::string bad_req = json{
        {"model", "qwen4-35b-a3b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "boom"}}})},
        {"stream", false},
    }.dump();
    auto fr = api.chat(bad_req);
    check(fr.reply.status == 503, "faulted chat returns 503");
    auto hr = cli.Get("/health");
    check(hr && hr->status == 503, "/health returns 503 when faulted");
    auto mr = cli.Get("/metrics");
    check(mr && mr->status == 200, "/metrics still returns HTTP 200 when faulted so Prometheus ingests vx_up 0");
    check(mr->body.find("vx_up 0\n") != std::string::npos, "/metrics reports vx_up 0 when faulted");
  }

  sched.stop();
  svr.stop();
}

void test_dmtp_policy_host() {
  using namespace vx::spec::dflash2;
  // Qwen4 H=2048 defaults to attn_mix + {20, 24, 28, 32, 36}
  {
    TapConfigInputs in;
    in.hidden_size = 2048;
    in.target_body_layers = 40;
    const TapConfig tc = resolve_tap_config_from_inputs(in);
    check(tc.attn_mix, "Qwen4 H=2048 defaults to attn_mix");
    check((tc.layers == std::array<int, 5>{20, 24, 28, 32, 36}), "Qwen4 default tap layers");
    check(tc.slot_for_layer(28) == 2 && tc.is_last_tap_layer(36), "TapConfig lookup helpers");
  }
  // Flash-Next H=2560 defaults to hc4_mean + {5, 15, 25, 35, 45}
  {
    TapConfigInputs in;
    in.hidden_size = 2560;
    in.target_body_layers = 48;
    const TapConfig tc = resolve_tap_config_from_inputs(in);
    check(!tc.attn_mix, "Flash-Next H=2560 defaults to hc4_mean");
    check((tc.layers == std::array<int, 5>{5, 15, 25, 35, 45}), "Flash-Next default tap layers");
  }
  // Out-of-range layer (e.g. nextn layer 40 on 40-layer Qwen4) throws
  {
    TapConfigInputs in;
    in.hidden_size = 2048;
    in.target_body_layers = 40;
    in.env_tap_layers = "20,24,28,32,40";
    bool threw = false;
    try {
      (void)resolve_tap_config_from_inputs(in);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check(threw, "out-of-range tap layer rejected");
  }
  // Non-ascending tap layers rejected
  {
    TapConfigInputs in;
    in.hidden_size = 2048;
    in.target_body_layers = 40;
    in.env_tap_layers = "20,24,24,32,36";
    bool threw = false;
    try {
      (void)resolve_tap_config_from_inputs(in);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check(threw, "duplicate tap layer rejected");
  }
  // Discrete bucket-aware DMTP cutoff selects longer chain on high confidence and stops at EOS
  {
    DmtpBucketCostParams p;
    p.r2_ms = 11.0f;
    p.r4_ms = 13.5f;
    p.r8_ms = 17.0f;
    p.r16_ms = 24.0f;
    p.draft_wait_ms = 0.8;
    const std::array<int32_t, 6> hi_toks = {10, 11, 12, 13, 14, 15};
    const std::array<float, 6> hi_probs = {0.96f, 0.95f, 0.94f, 0.93f, 0.92f, 0.90f};
    const int n_hi = choose_dmtp_ext_len(p, 0.98f, hi_toks.data(), hi_probs.data(), 6, 999);
    check(n_hi == 6, "high-confidence chain fills R=8 bucket (6 ext tokens)");

    const std::array<float, 6> lo_probs = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
    const int n_lo = choose_dmtp_ext_len(p, 0.60f, hi_toks.data(), lo_probs.data(), 6, 999);
    check(n_lo == 0, "low-confidence continuation stops at 0 ext tokens");

    const std::array<int32_t, 6> eos_toks = {10, 999, 12, 13, 14, 15};
    const int n_eos = choose_dmtp_ext_len(p, 0.98f, eos_toks.data(), hi_probs.data(), 6, 999);
    check(n_eos <= 2, "EOS stops continuation early");

    // R=3 bucket awareness: when r3_ms is cheaper than r4_ms, moderate T2 / low T3 picks n_ext=1 (R=3)
    DmtpBucketCostParams p3 = p;
    p3.r2_ms = 6.10f;
    p3.r3_ms = 6.30f;
    p3.r4_ms = 8.50f;
    p3.r8_ms = 11.50f;
    p3.draft_wait_ms = 0.5;
    const std::array<float, 6> r3_probs = {0.75f, 0.15f, 0.10f, 0.10f, 0.10f, 0.10f};
    const int n_r3 = choose_dmtp_ext_len(p3, 0.90f, hi_toks.data(), r3_probs.data(), 6, 999);
    check(n_r3 == 1, "R=3 bucket selects 1 ext token without overpaying for R=4");
  }
  // Online EWMA tracker converges, respects env locks, ignores R=1, winsorizes spikes while converging on slow GPUs
  {
    DmtpBucketEwma ewma;
    ewma.init(6.5f, 7.0f, 7.5f, 10.5f, 14.5f, /*lock2=*/true, false, false, false, false);
    ewma.observe(1, 2.0);   // R=1 single-row window -> ignored
    ewma.observe(8, 22.0);  // >1.75x cold CUDA-graph capture spike on n=0 -> winsorized, not poisoning prior
    check(ewma.r_ms[3] < 10.9f, "EWMA damps cold CUDA-graph capture spike on first observation");
    for (int i = 0; i < 12; ++i) {
      ewma.observe(2, 4.0);   // env-locked -> must remain 6.5
      ewma.observe(3, 6.2);   // converges toward 6.2, monotonic floor clamps to 6.5 in fill_params
      ewma.observe(4, 7.1);
      ewma.observe(8, 9.2);
      ewma.observe(12, 11.2);
      ewma.observe(16, 13.0);
    }
    ewma.observe(8, 90.0);  // >2.5x outlier spike -> winsorized gently
    DmtpBucketCostParams fp;
    ewma.fill_params(fp);
    check(std::fabs(fp.r2_ms - 6.5f) < 1e-4f, "EWMA respects env-locked R=2");
    check(fp.r3_ms >= fp.r2_ms && fp.r4_ms >= fp.r3_ms && fp.r8_ms >= fp.r4_ms &&
          fp.r12_ms >= fp.r8_ms && fp.r16_ms >= fp.r12_ms,
          "EWMA fill_params enforces monotonicity across R=2..16 (incl. R=12)");
    check(fp.r8_ms < 10.5f, "EWMA converged R=8 below prior and damped 90ms outlier");
    check(fp.r12_ms < 12.2f && fp.r12_ms > 9.5f, "EWMA converged R=12 toward live 11.2ms");
    check(fp.r16_ms < 13.6f, "EWMA converged R=16 toward live 13.0ms");

    // Slow GPU / offload convergence: 2-sample confirmation converges rapidly without flat-clamp inversion
    DmtpBucketEwma slow_ewma;
    slow_ewma.init(6.4f, 6.75f, 7.1f, 9.3f, 13.5f);
    for (int i = 0; i < 60; ++i) slow_ewma.observe(8, 22.0);
    check(slow_ewma.r_ms[3] > 20.0f, "EWMA converges upward on genuinely slower GPUs");

    // Offload-aware adaptive verify depth: rapid 2-round convergence, proportional unobserved scaling,
    // selects shallow R<=4 on prose and deep R=16 on high-confidence structured prompts!
    DmtpBucketEwma off_ewma;
    off_ewma.init(6.2f, 6.5f, 6.75f, 8.4f, 12.2f);
    off_ewma.configure_offload(0.42);  // RTX 3060 12 GB 4.2bpw offload coverage
    check(off_ewma.offload_mode, "configure_offload(0.42) enables offload_mode");
    off_ewma.observe(4, 38.0, 4);
    off_ewma.observe(4, 36.0, 4);
    DmtpBucketCostParams ofp;
    off_ewma.fill_params(ofp);
    check(ofp.offload_mode && ofp.r4_ms > 30.0f && ofp.r8_ms > ofp.r4_ms * 1.4f && ofp.r16_ms > ofp.r8_ms * 1.4f,
          "Offload EWMA proportionally rescales unobserved R=8/R=16 instead of flat-clamping to R=4");
    check(eval_bucket_cost_ms(ofp, 6) > eval_bucket_cost_ms(ofp, 4) + 5.0 &&
          eval_bucket_cost_ms(ofp, 8) > eval_bucket_cost_ms(ofp, 6) + 5.0,
          "Offload cost model interpolates smoothly across live rows instead of flat bucket steps");
    ofp.cutoff_mode = 2;
    ofp.dmtp_bucket_cost = true;
    ofp.gamma = 1.2f;
    ofp.draft_wait_ms = 2.5;
    const std::array<int32_t, 14> toks14 = {1,2,3,4,5,6,7,8,9,10,11,12,13,14};
    const std::array<float, 14> prose_p = {0.72f, 0.58f, 0.45f, 0.35f, 0.25f, 0.20f, 0.15f, 0.12f, 0.10f, 0.08f, 0.08f, 0.08f, 0.08f, 0.08f};
    const std::array<float, 14> struct_p = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
    const int n_prose_off = choose_dmtp_ext_len(ofp, 0.80f, toks14.data(), prose_p.data(), 14, 999);
    const int n_struct_off = choose_dmtp_ext_len(ofp, 0.99f, toks14.data(), struct_p.data(), 14, 999);
    check(n_prose_off <= 3, "Offload adaptive policy picks shallow depth (<=R5) on low-confidence prose");
    check(n_struct_off >= 12, "Offload adaptive policy retains deep depth (R14..16) on high-confidence structured");

    // NaN probabilities must not poison cutoff or knapsack selection
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const std::array<int32_t, 3> nt = {10, 11, 12};
    const std::array<float, 3> np = {qnan, 0.9f, 0.9f};
    const int n_nan = choose_dmtp_ext_len(fp, qnan, nt.data(), np.data(), 3, 999);
    check(n_nan == 0, "NaN probabilities safely choose 0 extension tokens");
  }
  // Free-slot Top-2 tree branching fills unused slots in R=8 bucket without exceeding max_branches
  {
    const std::array<int32_t, 3> ext_t = {100, 101, 102};
    const std::array<float, 3> ext_p = {0.70f, 0.65f, 0.60f};
    const std::array<int32_t, 3> alt_t = {200, 101, 202};  // idx 1 duplicates ext_t[1] -> skipped
    const std::array<float, 3> alt_p = {0.25f, 0.30f, 0.20f};
    // used_rows = 2 + 3 = 5, bucket = 8 -> 3 free slots, 2 distinct valid alt branches
    const auto br = choose_dmtp_free_slot_branches(0.95f, ext_t.data(), ext_p.data(),
                                                   alt_t.data(), alt_p.data(),
                                                   3, /*verify_bucket_rows=*/8, /*max_branches=*/4,
                                                   1.0f, 0.04f, 999);
    check(br.size() == 2 && br[0].chain_ext_idx == 0 && br[0].token == 200 &&
          br[1].chain_ext_idx == 2 && br[1].token == 202,
          "free-slot Top-2 branches select non-duplicate high-EV siblings");
    const auto br_cap1 = choose_dmtp_free_slot_branches(0.95f, ext_t.data(), ext_p.data(),
                                                        alt_t.data(), alt_p.data(),
                                                        3, /*verify_bucket_rows=*/8, /*max_branches=*/1,
                                                        1.0f, 0.04f, 999);
    check(br_cap1.size() == 1 && br_cap1[0].chain_ext_idx == 0,
          "free-slot Top-2 branches respect max_branches cap and pick highest EV");
  }
  // Joint N=2 shared-bucket knapsack allocates rows to higher-confidence request without spilling R=8
  {
    DmtpBucketEwma bewma;
    bewma.init(6.1f, 6.4f, 6.8f, 9.5f, 16.0f);
    const std::array<int32_t, 4> t0 = {10, 11, 12, 13};
    const std::array<float, 4> p0 = {0.95f, 0.94f, 0.93f, 0.92f};  // high confidence
    const std::array<int32_t, 4> t1 = {20, 21, 22, 23};
    const std::array<float, 4> p1 = {0.20f, 0.15f, 0.10f, 0.10f};  // low confidence
    std::vector<DmtpBatchItemPolicy> items(2);
    items[0] = {0.96f, t0.data(), p0.data(), 4, 999, 1.0f};
    items[1] = {0.80f, t1.data(), p1.data(), 4, 999, 1.0f};
    const auto lens = choose_dmtp_batch_ext_lens(items, bewma, /*max_total_rows=*/8, 0.8, false, 2, 0.05f);
    check(lens.size() == 2 && lens[0] >= 3 && lens[0] > lens[1] && (4 + lens[0] + lens[1]) <= 8,
          "joint N=2 knapsack shifts shared R=8 budget toward high-confidence request");
  }
}

void test_parse_util_and_env_registry() {
  using namespace vx::cli;
  check(trim_ascii("  \t hello \r\n ") == "hello", "trim_ascii strips surrounding whitespace");
  check(trim_ascii("   ").empty(), "trim_ascii handles whitespace-only string");

  check(norm_bool01("1") == std::optional<std::string>("1"), "norm_bool01 1");
  check(norm_bool01("True") == std::optional<std::string>("1"), "norm_bool01 True");
  check(norm_bool01("ON") == std::optional<std::string>("1"), "norm_bool01 ON");
  check(norm_bool01("0") == std::optional<std::string>("0"), "norm_bool01 0");
  check(norm_bool01("false") == std::optional<std::string>("0"), "norm_bool01 false");
  check(norm_bool01("Off") == std::optional<std::string>("0"), "norm_bool01 Off");
  check(!norm_bool01("yes").has_value() && !norm_bool01("").has_value(), "norm_bool01 rejects invalid tokens");

  check(parse_strict_int(" -42 ", "--x") == -42, "parse_strict_int valid");
  check(parse_strict_i64(" 9000000000 ", "--x") == 9000000000LL, "parse_strict_i64 valid");
  check(parse_strict_u64(" 18446744073709551615 ", "--x") == std::numeric_limits<uint64_t>::max(), "parse_strict_u64 max");
  check(std::fabs(parse_strict_double(" 3.5 ", "--x") - 3.5) < 1e-9, "parse_strict_double valid");

  auto expect_throw = [](auto fn, const char* msg) {
    bool threw = false;
    try {
      (void)fn();
    } catch (const vx::Error&) {
      threw = true;
    }
    check(threw, msg);
  };
  expect_throw([] { return parse_strict_int("", "--x"); }, "parse_strict_int empty");
  expect_throw([] { return parse_strict_int("12abc", "--x"); }, "parse_strict_int trailing chars");
  expect_throw([] { return parse_strict_int("99999999999999999999", "--x"); }, "parse_strict_int overflow");
  expect_throw([] { return parse_strict_i64("7.5", "--x"); }, "parse_strict_i64 float trailing");
  expect_throw([] { return parse_strict_u64("-1", "--x"); }, "parse_strict_u64 negative");
  expect_throw([] { return parse_strict_u64("12x", "--x"); }, "parse_strict_u64 trailing");
  expect_throw([] { return parse_strict_double("nan", "--x"); }, "parse_strict_double NaN");
  expect_throw([] { return parse_strict_double("inf", "--x"); }, "parse_strict_double Inf");
  expect_throw([] { return parse_strict_double("1.2ms", "--x"); }, "parse_strict_double trailing");

  // Validate central public VX_* environment variable registry invariants
  std::set<std::string_view> seen;
  bool api_key_secret = false;
  for (const auto& ev : vx::kPublicEnvVars) {
    check(ev.name.rfind("VX_", 0) == 0, "env registry names must start with VX_");
    check(seen.insert(ev.name).second, "env registry names must be unique");
    check(!ev.category.empty() && !ev.summary.empty(), "env registry entries must have category and summary");
    if (ev.name == "VX_API_KEY") api_key_secret = ev.secret;
  }
  check(seen.size() == vx::kPublicEnvVars.size() && seen.size() >= 45, "env registry populated");
  check(api_key_secret, "VX_API_KEY must be marked secret for redaction");
}

void test_grammar_fast_helpers_exact_parity() {
  // Build a compact vocabulary covering ASCII, multi-byte UTF-8 (Korean), empty token, specials, and EOS.
  std::vector<std::string> vocab = {
      "<|im_end|>",       // 0: EOS (special)
      "<|trigger|>",      // 1: trigger (special)
      "",                 // 2: empty bytes
      "{",                // 3
      "}",                // 4
      "\"name\"",         // 5
      ":",                // 6
      "\"",               // 7
      "a",                // 8
      "b",                // 9
      ",",                // 10
      "\"n\"",            // 11
      "1",                // 12
      "23",               // 13
      " ",                // 14
      "\xED",             // 15: UTF-8 lead byte of '한' (ED 95 9C)
      "\x95",             // 16: UTF-8 mid continuation byte
      "\x9C",             // 17: UTF-8 final continuation byte
      "\xED\x95\x9C",     // 18: complete '한'
      "\xEA\xB0",         // 19: partial '가' (EA B0 80)
      "\x80",             // 20: final byte of '가'
      "<|lit|>",          // 21: special token referenced literally
      "x",                // 22
  };
  const int32_t V = static_cast<int32_t>(vocab.size());
  auto trie = vx::serve::build_vocab_trie(vocab, {0, 1, 21});

  auto verify_state_exact = [&](const vx::spec::Grammar& g, uint64_t st, const char* label) {
    // 1. Cold is_allowed() BEFORE allowed() populates the full mask cache
    std::vector<uint8_t> cold(static_cast<size_t>(V), 0);
    for (int32_t t = 0; t < V; ++t) cold[static_cast<size_t>(t)] = g.is_allowed(st, t) ? 1u : 0u;
    check(!g.is_allowed(st, -1) && !g.is_allowed(st, V), "is_allowed rejects out-of-range tokens");

    // 2. Compare against full allowed() bit-for-bit
    std::vector<uint8_t> ref;
    g.allowed(st, ref);
    check(static_cast<int32_t>(ref.size()) == V, label);
    int32_t ref_unique = -1, ref_cnt = 0;
    for (int32_t t = 0; t < V; ++t) {
      check(cold[static_cast<size_t>(t)] == ref[static_cast<size_t>(t)], label);
      if (ref[static_cast<size_t>(t)]) {
        ref_unique = t;
        ++ref_cnt;
      }
    }

    // 3. Warm is_allowed() after mask cache population
    for (int32_t t = 0; t < V; ++t) {
      check((g.is_allowed(st, t) ? 1u : 0u) == ref[static_cast<size_t>(t)], label);
    }

    // 4. Packed u32 bitmask copy parity (including tail-bit masking when V is not a multiple of 32)
    std::vector<uint32_t> u32(static_cast<size_t>((V + 31) / 32), 0xAAAAAAAAu);
    check(g.copy_allowed_u32(st, u32.data(), V), label);
    for (int32_t t = 0; t < V; ++t) {
      const uint8_t bit = static_cast<uint8_t>((u32[static_cast<size_t>(t >> 5)] >> (t & 31)) & 1u);
      check(bit == ref[static_cast<size_t>(t)], label);
    }
    if ((V & 31) != 0) {
      const uint32_t tail_mask = ~((1u << (V & 31)) - 1u);
      check((u32.back() & tail_mask) == 0u, "copy_allowed_u32 clears padding tail bits");
    }

    // 5. Unique-token fast check parity
    const int32_t got_unique = g.unique_allowed_token(st);
    check(got_unique == (ref_cnt == 1 ? ref_unique : -1), label);
  };

  // A. Strict JSON schema grammar walking ASCII + split UTF-8 Hangul + forced tokens + EOS
  {
    vx::serve::GrammarSpec gs;
    gs.gbnf = vx::serve::json_schema_to_gbnf(
        R"({"type":"object","properties":{"name":{"type":"string"},"n":{"type":"integer"}},"required":["name","n"],"additionalProperties":false})");
    gs.root = "root";
    gs.end_tokens = {0};
    auto g = vx::serve::make_grammar(gs, trie);
    uint64_t st = g->start();
    // Sequence: { "name" : " [ED] [95] [9C] a " , "n" : 1 23 }
    const std::vector<int32_t> seq = {3, 5, 6, 7, 15, 16, 17, 8, 7, 10, 11, 6, 12, 13, 4};
    for (int32_t tid : seq) {
      verify_state_exact(*g, st, "json schema state parity");
      check(g->is_allowed(st, tid), "sequence token allowed");
      st = g->advance(st, tid);
    }
    verify_state_exact(*g, st, "json schema terminal state parity");
    check(g->is_allowed(st, 0), "EOS allowed at JSON end");
    check(g->unique_allowed_token(st) == 0, "unique EOS at JSON end");
  }

  // B. Lazy grammar (kWaiting before trigger, then strict literal special + forced token)
  {
    vx::serve::GrammarSpec gs;
    gs.gbnf = "root ::= \"<|lit|>\" \"x\"";
    gs.root = "root";
    gs.trigger = 1;
    gs.end_tokens = {0};
    auto g = vx::serve::make_grammar(gs, trie);
    uint64_t st = g->start();
    verify_state_exact(*g, st, "lazy waiting state parity");
    st = g->advance(st, 1);
    verify_state_exact(*g, st, "lazy post-trigger literal special parity");
    check(g->unique_allowed_token(st) == 21, "unique special literal token");
    st = g->advance(st, 21);
    verify_state_exact(*g, st, "lazy post-special parity");
    check(g->unique_allowed_token(st) == 22, "unique 'x' token");
    st = g->advance(st, 22);
    verify_state_exact(*g, st, "lazy terminal state parity");
  }

  // C. Token-element grammar (<[id]> and !<[id]>)
  {
    vx::serve::GrammarSpec gs;
    gs.gbnf = "root ::= <[8]> !<[9]>";
    gs.root = "root";
    gs.end_tokens = {0};
    auto g = vx::serve::make_grammar(gs, trie);
    uint64_t st = g->start();
    verify_state_exact(*g, st, "token-elem <[8]> parity");
    check(g->unique_allowed_token(st) == 8, "unique <[8]> token");
    st = g->advance(st, 8);
    verify_state_exact(*g, st, "token-elem !<[9]> parity");
    check(!g->is_allowed(st, 9) && !g->is_allowed(st, 2) && g->is_allowed(st, 8), "!<[9]> excludes 9 and empty");
  }
}

void test_mode_presets_and_selection_opts() {
  using namespace vx::serve;
  using namespace vx::kern;

  // 1. --mode default: strictly lossless greedy relax=0.0 by default
  {
    const std::map<std::string, std::string> opts = {{"mode", "default"}};
    const Selection s = build_serve_selection(opts);
    check(s.mode == Mode::Default && !s.fast_preset && !s.lossless_preset, "default mode preset");
    float rr = -1.f, rp = -1.f;
    resolve_serve_relax_defaults(opts, s, rr, rp);
    check(rr == 0.0f && rp == -1.0f, "default mode keeps greedy speculative verification strictly lossless (relax=0)");
  }

  // 2. --mode fast: bundles pf_hi, pf_far, relax=0.30/0.10, individually overridable
  {
    const std::map<std::string, std::string> opts = {{"mode", "fast"}};
    const Selection s = build_serve_selection(opts);
    check(s.mode == Mode::Default && s.fast_preset && s.has_opt_in("pf_hi") &&
              s.has_opt_in("pf_far") && s.has_opt_in("relax"),
          "fast mode injects pf_hi, pf_far, relax opt-ins");
    float rr = 0.f, rp = -1.f;
    resolve_serve_relax_defaults(opts, s, rr, rp);
    check(std::fabs(rr - 0.30f) < 1e-5f && std::fabs(rp - 0.10f) < 1e-5f,
          "fast mode enables default greedy relax (0.30 / 0.10)");
  }
  {
    const std::map<std::string, std::string> opts = {{"mode", "fast"}, {"no-relax", "1"}, {"pf-far-topk", "0"}};
    const Selection s = build_serve_selection(opts);
    check(s.fast_preset && s.has_disable("relax") && s.has_disable("pf_far") && s.pf_far_topk == 0,
          "fast mode respects individual --no-relax and --pf-far-topk 0 overrides");
    float rr = -1.f, rp = -1.f;
    resolve_serve_relax_defaults(opts, s, rr, rp);
    check(rr == 0.0f && rp == -1.0f, "fast mode with --no-relax disables relax cleanly");
  }

  // 3. --mode lossless: Mode::Exact + lossless_preset=true (admits kcheck_compat lossless formats & dense2 on Ampere!)
  {
    const std::map<std::string, std::string> opts = {{"mode", "lossless"}};
    const Selection s = build_serve_selection(opts);
    check(s.mode == Mode::Exact && s.lossless_preset && !s.fast_preset && !s.has_disable("*/dense2", false),
          "lossless mode sets Exact + lossless_preset and preserves lossless dense2");
    float rr = -1.f, rp = -1.f;
    resolve_serve_relax_defaults(opts, s, rr, rp);
    check(rr == 0.0f, "lossless mode keeps relax=0");
  }

  // 4. --route-tau validation (allowed in default/fast, rejected in exact/lossless/reproducible)
  {
    const std::map<std::string, std::string> opts = {{"mode", "default"}, {"route-tau", "0.04"}};
    const Selection s = build_serve_selection(opts);
    check(std::fabs(s.route_tau - 0.04f) < 1e-5f && s.has_opt_in("route-tau"),
          "--route-tau auto-opts-in route-tau in default mode");
  }
  {
    bool threw = false;
    try {
      (void)build_serve_selection({{"mode", "lossless"}, {"route-tau", "0.04"}});
    } catch (const std::exception&) {
      threw = true;
    }
    check(threw, "--route-tau rejected in lossless mode");
  }
}

void test_v042_jump_forward_and_anthropic_api() {
  // 1) Grammar Jump-Forward (forced_tokens) over multi-token JSON Schema literal keys where unique_allowed_token() == -1
  {
    const std::vector<std::string> vocab = {
        "<|im_end|>",    // 0: special EOS
        "{",             // 1
        "\"",            // 2
        "g",             // 3: prefix of gpuIndex (forces unique_allowed_token == -1!)
        "gpu",           // 4: longest-match part 1
        "Index",         // 5: longest-match part 2
        "\":",           // 6
        " ",             // 7
        "0",             // 8
        "1",             // 9
        "}",             // 10
        ",",             // 11
    };
    auto trie = vx::serve::build_vocab_trie(vocab, {0});
    vx::serve::GrammarSpec gs;
    gs.gbnf = vx::serve::json_schema_to_gbnf(
        R"({"type":"object","properties":{"gpuIndex":{"type":"integer"}},"required":["gpuIndex"],"additionalProperties":false})");
    gs.root = "root";
    gs.end_tokens = {0};
    auto g = vx::serve::make_grammar(gs, trie);

    uint64_t st = g->start();
    // Advance '{' and '"' -> now grammar forces literal bytes `gpuIndex"`!
    st = g->advance(st, 1);  // '{'
    st = g->advance(st, 2);  // '"'
    // Because both "g" (3) and "gpu" (4) are valid prefixes, unique_allowed_token() returns -1,
    // yet forced_tokens() jumps the entire mandatory key + colon (`gpu` + `Index` + `":`) in O(1)!
    check(g->unique_allowed_token(st) == -1, "BPE prefix split causes unique_allowed_token == -1");
    const auto jf = g->forced_tokens(st, 8);
    check(jf.size() == 3 && jf[0] == 4 && jf[1] == 5 && jf[2] == 6,
          "forced_tokens jumps entire mandatory JSON key + colon ('gpu' + 'Index' + '\":')");
    for (int32_t ft : jf) {
      check(g->is_allowed(st, ft), "every jump-forward token is strictly allowed");
      st = g->advance(st, ft);
    }
    // After `":`, integer digits `[0-9]` / optional whitespace branch -> forced_tokens returns empty cleanly
    check(g->forced_tokens(st, 8).empty(), "forced_tokens returns empty at branching integer value state");
  }

  // 2) Anthropic /v1/messages (non-stream, SSE streaming with thinking+text+tool_use, count_tokens, error envelope, HTTP CORS)
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);
  ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
  vx::serve::SchedConfig sc;
  vx::serve::Scheduler sched(backend, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "qwen4-35b-a3b";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  vx::serve::HttpConfig hc;
  hc.host = "127.0.0.1";
  hc.port = 0;
  hc.cors_allow_origin = "https://ui.example";
  vx::serve::HttpServer svr(api, hc);
  svr.start();
  httplib::Client cli("127.0.0.1", svr.port());

  // 2a. CORS allows anthropic-version & anthropic-beta
  {
    httplib::Headers h = {{"Origin", "https://ui.example"}};
    auto r = cli.Options("/v1/messages", h);
    check(r && r->status == 204, "OPTIONS /v1/messages CORS 204");
    const std::string ah = r->get_header_value("Access-Control-Allow-Headers");
    check(ah.find("anthropic-version") != std::string::npos && ah.find("anthropic-beta") != std::string::npos,
          "CORS exposes anthropic-version & anthropic-beta");
  }

  // 2b. Missing max_tokens returns Anthropic error envelope
  {
    const std::string bad = json{{"model", "qwen4-35b-a3b"}, {"messages", {{{"role", "user"}, {"content", "hi"}}}}}.dump();
    auto r = cli.Post("/v1/messages", bad, "application/json");
    check(r && r->status == 400, "POST /v1/messages missing max_tokens -> 400");
    const json ej = json::parse(r->body);
    check(ej["type"] == "error" && ej["error"]["type"] == "invalid_request_error",
          "Anthropic error envelope format");
  }

  // 2c. POST /v1/messages/count_tokens
  {
    const std::string ct_body = json{
        {"model", "qwen4-35b-a3b"},
        {"system", json::array({json{{"type", "text"}, {"text", "You are helpful."}, {"cache_control", {{"type", "ephemeral"}}}}})},
        {"messages", json::array({json{{"role", "user"}, {"content", "hello world"}}})},
    }.dump();
    auto r = cli.Post("/v1/messages/count_tokens", ct_body, "application/json");
    check(r && r->status == 200, "POST /v1/messages/count_tokens -> 200");
    const json cj = json::parse(r->body);
    check(cj.contains("input_tokens") && cj["input_tokens"].get<int64_t>() > 0,
          "count_tokens returns positive input_tokens");
  }

  // 2d. Non-streaming /v1/messages with thinking + text + tool_use + multi-turn tool_result
  const json anth_tools = json::array({
      json{{"name", "write_file"},
           {"description", "Write file"},
           {"input_schema",
            {{"type", "object"},
             {"properties", {{"path", {{"type", "string"}}}, {"line_count", {{"type", "integer"}}}}},
             {"required", {"path"}}}}},
  });
  const std::string scripted =
      "<think>plan</think>Done!\n<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n<parameter=line_count>\n3\n</parameter>\n</function>\n</tool_call>";
  auto script_toks = tok.encode(scripted, true);
  script_toks.push_back(tok.data().eos);
  backend.set_script(script_toks);

  const json msg_req = {
      {"model", "qwen4-35b-a3b"},
      {"max_tokens", 256},
      {"system", json::array({json{{"type", "text"}, {"text", "Be concise."}, {"cache_control", {{"type", "ephemeral"}}}}})},
      {"messages",
       json::array({
           json{{"role", "user"}, {"content", "init"}},
           json{{"role", "assistant"},
                {"content",
                 json::array({json{{"type", "thinking"}, {"thinking", "ok"}},
                              json{{"type", "tool_use"}, {"id", "toolu_1"}, {"name", "write_file"}, {"input", {{"path", "x.py"}}}}})}},
           json{{"role", "user"},
                {"content",
                 json::array({json{{"type", "tool_result"}, {"tool_use_id", "toolu_1"}, {"content", "ok"}},
                              json{{"type", "text"}, {"text", "next"}}})}},
       })},
      {"tools", anth_tools},
      {"tool_choice", {{"type", "auto"}}},
      {"thinking", {{"type", "enabled"}, {"budget_tokens", 128}}},
      {"temperature", 0},
      {"stream", false},
  };
  {
    auto r = cli.Post("/v1/messages", msg_req.dump(), "application/json");
    check(r && r->status == 200, "POST /v1/messages non-stream -> 200");
    const json aj = json::parse(r->body);
    check(aj["type"] == "message" && aj["role"] == "assistant" && aj["stop_reason"] == "tool_use",
          "Anthropic non-stream type/role/stop_reason");
    check(aj["content"].size() == 3 &&
              aj["content"][0]["type"] == "thinking" && aj["content"][0]["thinking"] == "plan" &&
              aj["content"][1]["type"] == "text" && aj["content"][1]["text"] == "Done!" &&
              aj["content"][2]["type"] == "tool_use" && aj["content"][2]["name"] == "write_file" &&
              aj["content"][2]["input"]["path"] == "a.py" && aj["content"][2]["input"]["line_count"] == 3,
          "Anthropic non-stream thinking + text + tool_use blocks exact");
    check(aj["usage"]["input_tokens"].get<int64_t>() > 0 && aj["usage"]["output_tokens"].get<int64_t>() > 0,
          "Anthropic usage populated");
  }

  // 2e. Streaming SSE /v1/messages emits canonical Anthropic SSE lifecycle
  {
    backend.set_script(script_toks);
    json sreq = msg_req;
    sreq["stream"] = true;
    auto ar = vx::serve::anthropic_messages(api, sreq.dump(), "qwen4-35b-a3b");
    check(ar.stream != nullptr, "Anthropic streaming returns queue");
    std::string full_sse;
    for (;;) {
      std::string ev;
      bool to = false;
      if (!ar.stream->pop(ev, 5000, to)) {
        check(!to, "Anthropic stream timed out");
        break;
      }
      full_sse += ar.sse_chunk(ev);
      if (ev == "[DONE]") break;
    }
    check(full_sse.find("event: message_start\n") != std::string::npos, "SSE has message_start");
    check(full_sse.find("\"type\":\"thinking_delta\"") != std::string::npos, "SSE has thinking_delta");
    check(full_sse.find("\"type\":\"text_delta\"") != std::string::npos, "SSE has text_delta");
    check(full_sse.find("\"type\":\"tool_use\"") != std::string::npos, "SSE has tool_use block");
    check(full_sse.find("\"type\":\"input_json_delta\"") != std::string::npos, "SSE has input_json_delta");
    check(full_sse.find("event: content_block_stop\n") != std::string::npos, "SSE has content_block_stop");
    check(full_sse.find("event: message_delta\n") != std::string::npos && full_sse.find("\"stop_reason\":\"tool_use\"") != std::string::npos,
          "SSE has message_delta with stop_reason=tool_use");
    check(full_sse.find("event: message_stop\n") != std::string::npos, "SSE has message_stop");
  }

  // 2f. OpenAI API top_nsigma & xtc validation (valid 200 vs invalid 400)
  {
    auto ok_toks = tok.encode("hi", true);
    ok_toks.push_back(tok.data().eos);
    backend.set_script(ok_toks);
    const std::string ok_req = json{
        {"model", "qwen4-35b-a3b"},
        {"messages", {{{"role", "user"}, {"content", "hi"}}}},
        {"temperature", 0.9},
        {"top_nsigma", 1.2},
        {"xtc_probability", 0.5},
        {"xtc_threshold", 0.1},
        {"stream", false},
    }.dump();
    auto r_ok = api.chat(ok_req);
    check(r_ok.reply.status == 200, "OpenAI chat accepts valid top_nsigma + xtc");
    const std::string bad_xtc = json{
        {"model", "qwen4-35b-a3b"},
        {"messages", {{{"role", "user"}, {"content", "hi"}}}},
        {"temperature", 0.9},
        {"xtc_probability", 0.5},
        {"xtc_threshold", 0.9},
        {"stream", false},
    }.dump();
    auto r_bad = api.chat(bad_xtc);
    check(r_bad.reply.status == 400, "OpenAI chat rejects xtc_threshold > 0.5");
  }

  sched.stop();
  svr.stop();
}

void test_v050_m3_hicache_radix_l2_l3() {
  namespace fs = std::filesystem;
  const fs::path cache_dir = fs::temp_directory_path() / "vx_test_v050_m3_hicache";
  std::error_code ec;
  fs::remove_all(cache_dir, ec);

  struct SyncSink final : public vx::serve::Sink {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    vx::serve::Finish fin = vx::serve::Finish::None;
    vx::serve::Usage usage{};
    std::vector<int32_t> tokens;
    bool on_tokens(const int32_t* t, size_t n) override {
      tokens.insert(tokens.end(), t, t + n);
      return true;
    }
    void on_done(vx::serve::Finish f, const vx::serve::Usage& u, const std::string&) override {
      std::lock_guard lk(mu);
      fin = f;
      usage = u;
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
    }
  };

  auto run_one = [](vx::serve::Scheduler& sched, const std::vector<int32_t>& prompt, int max_tok = 4) {
    auto sink = std::make_shared<SyncSink>();
    vx::serve::GenRequest gr;
    gr.prompt = prompt;
    gr.max_tokens = max_tok;
    gr.sampler.temperature = 0.f;
    gr.seed = 42;
    gr.reuse = true;
    gr.sink = sink;
    sched.submit(std::move(gr));
    sink->wait();
    return sink;
  };

  // Build two distinct 128-token prompts (2 KV pages each at page_tokens=64).
  std::vector<int32_t> pA(128), pB(128), pC(128);
  for (int i = 0; i < 128; ++i) {
    pA[static_cast<size_t>(i)] = 10 + (i % 50);
    pB[static_cast<size_t>(i)] = 100 + (i % 50);
    pC[static_cast<size_t>(i)] = 200 + (i % 50);
  }

  // Phase 1: Tight VRAM KV pool (5 pages total, page_tokens=64) with L2 RAM + L3 NVMe enabled.
  // Running pA (2 pages), pB (2 pages), pC (2 pages) MUST trigger L1->L2 demotion to free VRAM pages,
  // then re-running pA MUST hit L2 Host RAM with 100% prefix reuse (0 prefill tokens) and exact same output!
  std::vector<int32_t> expected_out_A;
  {
    vx::serve::MockConfig mc;
    mc.n_vocab = 512;
    mc.eos = {1};
    mc.max_slots = 2;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 64;
    mc.kv_pool_pages = 5;  // Only 5 VRAM pages total -> forces L1->L2 demotion!
    mc.salt = 0x12345678ULL;
    auto backend = vx::serve::make_mock_backend(mc);

    vx::serve::SchedConfig sc;
    sc.park_slots = 0;  // Disable slot parking so every hit goes through Radix HiCache!
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.max_radix_nodes = 16;
    sc.hicache_ram_mb = 32;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;

    vx::serve::Scheduler sched(*backend, sc);

    auto rA1 = run_one(sched, pA, 4);
    check(rA1->done && rA1->fin == vx::serve::Finish::Length, "M3 phase1 pA1 finishes cleanly");
    check(rA1->usage.reused == 0, "M3 phase1 pA1 starts cold");
    expected_out_A = rA1->tokens;

    auto rB1 = run_one(sched, pB, 4);
    check(rB1->done && rB1->fin == vx::serve::Finish::Length, "M3 phase1 pB1 finishes cleanly");

    auto rC1 = run_one(sched, pC, 4);
    check(rC1->done && rC1->fin == vx::serve::Finish::Length, "M3 phase1 pC1 finishes cleanly under tight VRAM");

    const auto st_after_c = sched.stats();
    check(st_after_c.radix_demotions > 0, "M3 tight VRAM triggered L1->L2 Radix demotion");
    check(st_after_c.radix_disk_writes >= 3, "M3 write-through persisted checkpoints to L3 NVMe dir");

    // Re-run pA: must hit L2 Host RAM with 100% reused prefix and bit-exact output!
    auto rA2 = run_one(sched, pA, 4);
    check(rA2->done && rA2->fin == vx::serve::Finish::Length, "M3 phase1 pA2 finishes cleanly");
    check(rA2->usage.reused == 128, "M3 phase1 pA2 reused 100% of prompt from L2 RAM");
    check(rA2->tokens == expected_out_A, "M3 phase1 pA2 output matches cold run bit-exact");
    check(sched.stats().radix_l2_hits >= 1, "M3 recorded radix_l2_hits >= 1");

    sched.stop();
  }

  // Phase 2: Cold Server Restart Recovery! Fresh Backend + Scheduler pointing to the SAME cache_dir.
  // pA MUST hit L3 NVMe disk cache on the very first request with 0 prefill tokens and exact same output!
  {
    vx::serve::MockConfig mc;
    mc.n_vocab = 512;
    mc.eos = {1};
    mc.max_slots = 2;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 64;
    mc.kv_pool_pages = 8;
    mc.salt = 0x12345678ULL;  // Same compat_hash!
    auto backend = vx::serve::make_mock_backend(mc);

    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.hicache_ram_mb = 32;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;

    vx::serve::Scheduler sched(*backend, sc);

    auto rA_cold = run_one(sched, pA, 4);
    check(rA_cold->done && rA_cold->fin == vx::serve::Finish::Length, "M3 phase2 cold-restart pA finishes cleanly");
    check(rA_cold->usage.reused == 128, "M3 phase2 cold-restart pA reused 100% of prompt from L3 NVMe");
    check(rA_cold->tokens == expected_out_A, "M3 phase2 cold-restart pA output bit-exact with Phase 1");
    check(sched.stats().radix_l3_hits >= 1, "M3 phase2 recorded radix_l3_hits >= 1");
    check(sched.stats().prefill_tokens == 0, "M3 phase2 ran ZERO prompt prefill tokens on exact L3 hit");

    sched.stop();
  }

  // Phase 3: Compatibility Guard! Different model salt -> stale disk files must be safely ignored.
  {
    vx::serve::MockConfig mc;
    mc.n_vocab = 512;
    mc.eos = {1};
    mc.max_slots = 2;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 64;
    mc.kv_pool_pages = 8;
    mc.salt = 0x99999999ULL;  // Different compat_hash!
    auto backend = vx::serve::make_mock_backend(mc);

    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;

    vx::serve::Scheduler sched(*backend, sc);

    auto rA_diff = run_one(sched, pA, 4);
    check(rA_diff->done && rA_diff->fin == vx::serve::Finish::Length, "M3 phase3 mismatched compat_hash runs cleanly");
    check(rA_diff->usage.reused == 0 && sched.stats().radix_l3_hits == 0,
          "M3 phase3 mismatched compat_hash safely ignored stale L3 files");

    sched.stop();
  }

  fs::remove_all(cache_dir, ec);
}

void test_v050_m4_async_cpu_overlap() {
  struct SlowOverlapSink final : public vx::serve::Sink {
    bool allow_async = true;
    int cpu_ms_per_batch = 15;
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool saw_tokens_after_done = false;
    vx::serve::Finish fin = vx::serve::Finish::None;
    std::vector<int32_t> tokens;
    bool supports_async_delivery() const override { return allow_async; }
    bool on_tokens(const int32_t* t, size_t n) override {
      std::this_thread::sleep_for(std::chrono::milliseconds(cpu_ms_per_batch));
      std::lock_guard lk(mu);
      if (done) saw_tokens_after_done = true;
      tokens.insert(tokens.end(), t, t + n);
      return true;
    }
    void on_done(vx::serve::Finish f, const vx::serve::Usage&, const std::string&) override {
      std::lock_guard lk(mu);
      fin = f;
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
    }
  };

  auto run_mode = [](bool overlap_on, std::vector<int32_t>& out_toks, uint64_t& async_batches) -> double {
    vx::serve::MockConfig mc;
    mc.n_vocab = 256;
    mc.eos = {1};
    mc.max_slots = 2;
    mc.max_context = 256;
    mc.max_rows = 4;
    mc.window_ms = 15.0;  // 15 ms simulated GPU decode window
    mc.salt = 0x55AA55AAULL;
    auto backend = vx::serve::make_mock_backend(mc);

    vx::serve::SchedConfig sc;
    sc.async_overlap = overlap_on;
    sc.reproducible = false;
    vx::serve::Scheduler sched(*backend, sc);

    auto sink = std::make_shared<SlowOverlapSink>();
    sink->allow_async = true;
    sink->cpu_ms_per_batch = 15;

    vx::serve::GenRequest gr;
    gr.prompt = {10, 20, 30, 40, 50, 60, 70, 80};
    gr.max_tokens = 10;
    gr.sampler.temperature = 0.f;
    gr.seed = 77;
    gr.reuse = false;
    gr.sink = sink;

    const auto t0 = std::chrono::steady_clock::now();
    sched.submit(std::move(gr));
    sink->wait();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    check(sink->done && sink->fin == vx::serve::Finish::Length, "M4 request finishes cleanly");
    check(!sink->saw_tokens_after_done, "M4 strict FIFO guarantees on_tokens strictly precedes on_done");
    out_toks = sink->tokens;
    async_batches = sched.stats().async_deliver_batches;
    sched.stop();
    return ms;
  };

  std::vector<int32_t> toks_sync, toks_async;
  uint64_t b_sync = 0, b_async = 0;
  const double ms_sync = run_mode(false, toks_sync, b_sync);
  const double ms_async = run_mode(true, toks_async, b_async);

  check(toks_sync == toks_async && toks_sync.size() == 10, "M4 async overlap produces bit-exact identical tokens");
  check(b_sync == 0 && b_async == 10, "M4 async_deliver_batches tracks overlapped batches accurately");
  check(ms_async < ms_sync * 0.78, "M4 async CPU-GPU overlap measurably accelerates end-to-end latency");
}

void test_v050_m6_lora_and_model_hotswap() {
  // Custom mock backend with hot-scalable LoRA adapter table
  struct LoraMockBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    float adapter_scale = 1.0f;
    explicit LoraMockBackend(const vx::serve::MockConfig& mc) : inner(vx::serve::make_mock_backend(mc)) {}
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
    void decode(std::vector<vx::serve::DecodeItem>& items) override { inner->decode(items); }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
    std::vector<vx::serve::LoraAdapterState> lora_adapters_state() const override {
      return {vx::serve::LoraAdapterState{"coder_v1", "", adapter_scale, 16.0f, 12}};
    }
    std::string lora_json() const override {
      return std::string("{\"adapters\":[{\"index\":0,\"name\":\"coder_v1\",\"scale\":") +
             std::to_string(adapter_scale) + ",\"alpha\":16,\"tensors\":12}]}";
    }
    bool set_lora_scale(const std::string& name_or_idx, float scale) override {
      if (name_or_idx == "0" || name_or_idx == "coder_v1") {
        adapter_scale = scale;
        return true;
      }
      return false;
    }
  };

  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  vx::serve::MockConfig mcA;
  mcA.n_vocab = tok.n_vocab();
  mcA.eos = {tok.data().eos};
  mcA.max_slots = 4;
  mcA.max_context = 512;
  mcA.max_rows = 4;
  mcA.salt = 101;
  auto bA = std::make_unique<LoraMockBackend>(mcA);
  vx::serve::SchedConfig sc;
  auto sA = std::make_unique<vx::serve::Scheduler>(*bA, sc);
  vx::serve::ApiConfig acA;
  acA.model_id = "model-alpha-v1";
  auto apiA = std::make_unique<vx::serve::Api>(*sA, tok, &tmpl, trie, acA);

  // Model B holder allocated on live swap
  std::unique_ptr<LoraMockBackend> bB;
  std::unique_ptr<vx::serve::Scheduler> sB;
  std::unique_ptr<vx::serve::Api> apiB;

  vx::serve::HttpConfig hc;
  hc.host = "127.0.0.1";
  hc.port = 0;
  vx::serve::HttpServer svr(*apiA, hc);
  svr.set_swap_handler([&](const std::string& body, std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
    const json j = json::parse(body);
    const std::string next_id = j.value("model", "");
    if (next_id.empty()) return vx::serve::HttpReply{400, "application/json", R"({"error":"missing model"})"};
    publish(nullptr);
    sA->stop();
    vx::serve::MockConfig mcB = mcA;
    mcB.salt = 202;
    bB = std::make_unique<LoraMockBackend>(mcB);
    sB = std::make_unique<vx::serve::Scheduler>(*bB, sc);
    vx::serve::ApiConfig acB = acA;
    acB.model_id = next_id;
    apiB = std::make_unique<vx::serve::Api>(*sB, tok, &tmpl, trie, acB);
    publish(apiB.get());
    return vx::serve::HttpReply{200, "application/json", json{{"status", "swapped"}, {"model", next_id}}.dump()};
  });
  svr.start();

  httplib::Client cli("127.0.0.1", svr.port());

  // 1) Verify Model A active + GET /v1/lora + POST /v1/lora live hot-scale
  auto r_m1 = cli.Get("/v1/models");
  check(r_m1 && r_m1->status == 200 && json::parse(r_m1->body)["data"][0]["id"] == "model-alpha-v1",
        "M6 initial model is model-alpha-v1");

  auto r_l1 = cli.Get("/v1/lora");
  check(r_l1 && r_l1->status == 200 && json::parse(r_l1->body)["adapters"][0]["name"] == "coder_v1",
        "M6 GET /v1/lora returns loaded adapters");

  auto r_l2 = cli.Post("/v1/lora", R"({"name":"coder_v1","scale":0.25})", "application/json");
  check(r_l2 && r_l2->status == 200 && std::fabs(bA->adapter_scale - 0.25f) < 1e-5f,
        "M6 POST /v1/lora dynamically scales adapter at runtime");

  // 2) Live Model Hot-Swap on the SAME open HTTP port -> model-beta-v2!
  auto r_sw = cli.Post("/v1/models/swap", R"({"model":"model-beta-v2"})", "application/json");
  check(r_sw && r_sw->status == 200 && json::parse(r_sw->body)["status"] == "swapped",
        "M6 POST /v1/models/swap succeeds with 200 OK");

  auto r_m2 = cli.Get("/v1/models");
  check(r_m2 && r_m2->status == 200 && json::parse(r_m2->body)["data"][0]["id"] == "model-beta-v2",
        "M6 GET /v1/models reflects swapped model-beta-v2 on same port");

  auto r_chat = cli.Post("/v1/chat/completions",
                         R"({"model":"model-beta-v2","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0})",
                         "application/json");
  check(r_chat && r_chat->status == 200 && json::parse(r_chat->body)["model"] == "model-beta-v2",
        "M6 POST /v1/chat/completions serves cleanly from hot-swapped model-beta-v2");

  // P1 #4 regression: explicit dry_multiplier=0 and repetition_penalty=1.1 in JSON override server ApiConfig defaults cleanly.
  auto r_samp = cli.Post("/v1/chat/completions",
                         R"({"model":"model-beta-v2","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0,"repetition_penalty":1.1,"dry_multiplier":0.0})",
                         "application/json");
  check(r_samp && r_samp->status == 200,
        "POST /v1/chat/completions accepts explicit repetition_penalty and dry_multiplier=0.0");

  if (sB) sB->stop();
  svr.stop();
}

void test_pr48_p0_01_prefix_disk_cache_ownership() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "vx_test_pr48_p0_01_pfx_own";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir, ec);

  // Filename grammar checks
  uint64_t parsed_hex = 0;
  check(vx::serve::PrefixDiskCache::is_owned_cache_filename("vx_pfx_0123456789abcdef.vxp", &parsed_hex) &&
            parsed_hex == 0x0123456789abcdefULL,
        "P0-01: valid owned filename parses exact 64-bit hex hash");
  check(!vx::serve::PrefixDiskCache::is_owned_cache_filename("other.vxp"),
        "P0-01: rejects unrelated .vxp filename");
  check(!vx::serve::PrefixDiskCache::is_owned_cache_filename("vx_pfx_0123456789ABCDEF.vxp"),
        "P0-01: rejects uppercase hex filename");
  check(!vx::serve::PrefixDiskCache::is_owned_cache_filename("vx_pfx_0123456789abcde.vxp"),
        "P0-01: rejects short hex filename");
  check(!vx::serve::PrefixDiskCache::is_owned_cache_filename(".tmp_0123456789abcdef.vxp"),
        "P0-01: rejects temp filename");

  // Unrelated 2 MiB user file with .vxp extension
  const fs::path other_vxp = dir / "other.vxp";
  {
    std::ofstream out(other_vxp, std::ios::binary | std::ios::trunc);
    std::vector<char> payload(2u * 1024u * 1024u, 'U');
    out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    check(out.good(), "P0-01: created unrelated 2 MiB other.vxp");
  }

  // Collision file with exact vx_pfx_<hash>.vxp name for tokens_colliding, but invalid/non-cache header
  const std::vector<int32_t> tokens_colliding = {11, 22, 33, 44, 55, 66, 77, 88};
  const uint64_t th_coll = vx::serve::PrefixDiskCache::hash_tokens(tokens_colliding, vx::serve::PrefillPath::Existing);
  const std::string fake_content = "NOT_A_VOLTAXCEED_CACHE_FILE_DO_NOT_DELETE_OR_OVERWRITE";
  const fs::path fake_owned_name = dir / std::format("vx_pfx_{:016x}.vxp", th_coll);
  {
    std::ofstream out(fake_owned_name, std::ios::binary | std::ios::trunc);
    out.write(fake_content.data(), static_cast<std::streamsize>(fake_content.size()));
    check(out.good(), "P0-01: created unowned fake vx_pfx_<hex>.vxp");
  }

  // Tight cap (1024 bytes): would immediately delete other.vxp (2 MiB) & fake_owned_name if unguarded!
  vx::serve::PrefixDiskCache cache(dir.string(), 1024);
  check(!cache.verify_owned_cache_file(other_vxp), "P0-01: other.vxp fails ownership verification");
  check(!cache.verify_owned_cache_file(fake_owned_name), "P0-01: fake vx_pfx_<hex>.vxp fails ownership verification");

  // 1) save() colliding with an unowned file at the target path MUST refuse to overwrite/delete it
  const std::vector<uint8_t> small_blob(128, 0xAB);
  const std::string coll_res = cache.save(0xCAFEBABEULL, tokens_colliding, vx::serve::PrefillPath::Existing, {}, false, small_blob);
  check(coll_res.empty(), "P0-01: save() refuses to overwrite unowned file at target path");
  check(fs::exists(fake_owned_name, ec), "P0-01: unowned fake vx_pfx_<hex>.vxp still exists after colliding save()");
  {
    std::ifstream in(fake_owned_name, std::ios::binary);
    const std::string got((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    check(got == fake_content, "P0-01: unowned fake vx_pfx_<hex>.vxp content untouched");
  }

  // 2) Saving real cache entries triggers prune_lru(), which evicts ONLY old owned cache files, NEVER other.vxp or fake_owned_name
  const std::vector<int32_t> t1 = {1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<int32_t> t2 = {9, 10, 11, 12, 13, 14, 15, 16};
  const std::vector<uint8_t> blob600(600, 0x33);
  const std::string p1 = cache.save(0xCAFEBABEULL, t1, vx::serve::PrefillPath::Existing, {}, false, blob600);
  check(!p1.empty() && fs::exists(p1, ec), "P0-01: first owned cache file saved");
  check(cache.verify_owned_cache_file(p1), "P0-01: first owned cache file passes verify_owned_cache_file");

  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  const std::string p2 = cache.save(0xCAFEBABEULL, t2, vx::serve::PrefillPath::Existing, {}, false, blob600);
  check(!p2.empty() && fs::exists(p2, ec), "P0-01: second owned cache file saved");
  check(!fs::exists(p1, ec), "P0-01: prune_lru evicted older owned cache file exceeding 1024-byte cap");
  check(fs::exists(other_vxp, ec) && fs::file_size(other_vxp, ec) == 2u * 1024u * 1024u,
        "P0-01: prune_lru NEVER deleted unrelated 2 MiB other.vxp");
  check(fs::exists(fake_owned_name, ec) && fs::file_size(fake_owned_name, ec) == fake_content.size(),
        "P0-01: prune_lru NEVER deleted fake vx_pfx_<hex>.vxp with invalid header");

  // 3) scan() ignores both unowned files and returns only valid owned file p2
  const auto scanned = cache.scan(0xCAFEBABEULL);
  check(scanned.size() == 1 && scanned[0].tokens == t2, "P0-01: scan() returns only verified owned cache file");

  // 4) No leftover temp files from refused save()
  for (const auto& de : fs::directory_iterator(dir, ec)) {
    const std::string fn = de.path().filename().string();
    check(fn.rfind(".tmp_", 0) != 0, "P0-01: no leftover .tmp_* files after refused save");
  }

  fs::remove_all(dir, ec);
}

void test_pr48_p1_03_no_reuse_blocks_shared_prefix_and_lcp() {
  namespace fs = std::filesystem;
  const fs::path cache_dir = fs::temp_directory_path() / "vx_test_pr48_p1_03_noreuse";
  std::error_code ec;
  fs::remove_all(cache_dir, ec);

  struct DoneSink final : public vx::serve::Sink {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    vx::serve::Finish fin = vx::serve::Finish::None;
    vx::serve::Usage u{};
    bool on_tokens(const int32_t*, size_t) override { return true; }
    void on_done(vx::serve::Finish f, const vx::serve::Usage& us, const std::string&) override {
      std::lock_guard lk(mu);
      fin = f;
      u = us;
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
    }
  };

  vx::serve::MockConfig mc;
  mc.n_vocab = 512;
  mc.eos = {1};
  mc.max_slots = 4;
  mc.max_context = 512;
  mc.max_rows = 4;
  mc.page_tokens = 32;
  mc.kv_pool_pages = 32;
  mc.salt = 0x4803ULL;
  auto backend = vx::serve::make_mock_backend(mc);

  vx::serve::SchedConfig sc;
  sc.min_reuse_tokens = 16;
  sc.max_snapshots = 8;
  sc.park_slots = 2;
  sc.radix_cache = true;
  sc.hicache_ram_mb = 32;
  sc.prefix_cache_dir = cache_dir.string();
  sc.prefix_cache_max_gb = 1.0;

  vx::serve::Scheduler sched(*backend, sc);

  std::vector<int32_t> secret_prompt(96);
  for (int i = 0; i < 96; ++i) secret_prompt[static_cast<size_t>(i)] = 20 + i;

  auto s1 = std::make_shared<DoneSink>();
  {
    vx::serve::GenRequest req;
    req.prompt = secret_prompt;
    req.max_tokens = 4;
    req.sampler.temperature = 0.0f;
    req.seed = 1;
    req.reuse = false;
    req.shared_prefix = 64;
    req.sink = s1;
    sched.submit(std::move(req));
  }
  s1->wait();
  check(s1->done && s1->fin == vx::serve::Finish::Length, "P1-03: no-reuse request finishes cleanly");

  const auto st = sched.stats();
  check(st.radix_nodes == 0 && st.radix_disk_writes == 0 && st.snapshots == 0 && st.snapshots_held == 0 && st.parked == 0,
        "P1-03: reuse=false request with shared_prefix>0 creates ZERO radix nodes, ZERO snapshots, ZERO disk writes");

  size_t vxp_files = 0;
  if (fs::exists(cache_dir, ec)) {
    for (const auto& de : fs::directory_iterator(cache_dir, ec)) {
      if (de.path().extension() == ".vxp") ++vxp_files;
    }
  }
  check(vxp_files == 0, "P1-03: no .vxp files written to prefix_cache_dir for reuse=false request");

  {
    vx::serve::MockConfig mc2 = mc;
    mc2.window_ms = 20.0;
    auto b2 = vx::serve::make_mock_backend(mc2);
    vx::serve::SchedConfig sc2 = sc;
    sc2.prefix_cache_dir.clear();
    vx::serve::Scheduler sched2(*b2, sc2);

    std::vector<int32_t> p_no_reuse(96), p_reuse(96);
    for (int i = 0; i < 64; ++i) p_no_reuse[static_cast<size_t>(i)] = p_reuse[static_cast<size_t>(i)] = 30 + i;
    for (int i = 64; i < 96; ++i) {
      p_no_reuse[static_cast<size_t>(i)] = 200 + i;
      p_reuse[static_cast<size_t>(i)] = 300 + i;
    }
    auto sa = std::make_shared<DoneSink>();
    auto sb = std::make_shared<DoneSink>();
    {
      vx::serve::GenRequest rA;
      rA.prompt = p_no_reuse;
      rA.max_tokens = 6;
      rA.reuse = false;
      rA.shared_prefix = 0;
      rA.sink = sa;
      sched2.submit(std::move(rA));
    }
    {
      vx::serve::GenRequest rB;
      rB.prompt = p_reuse;
      rB.max_tokens = 2;
      rB.reuse = true;
      rB.shared_prefix = 0;
      rB.sink = sb;
      sched2.submit(std::move(rB));
    }
    sa->wait();
    sb->wait();
    std::vector<int32_t> p_probe = p_no_reuse;
    p_probe[64] = 450;
    auto sc_sink = std::make_shared<DoneSink>();
    {
      vx::serve::GenRequest rC;
      rC.prompt = p_probe;
      rC.max_tokens = 2;
      rC.reuse = true;
      rC.sink = sc_sink;
      sched2.submit(std::move(rC));
    }
    sc_sink->wait();
    check(sc_sink->done && sc_sink->u.reuse_kind != "shared",
          "P1-03: reuse=false request prompt was never snapshotted as shared LCP for another request");
    sched2.stop();
  }

  sched.stop();
  fs::remove_all(cache_dir, ec);
}

void test_pr48_p1_05_l3_promotion_respects_ram_cap() {
  namespace fs = std::filesystem;
  const fs::path cache_dir = fs::temp_directory_path() / "vx_test_pr48_p1_05_ramcap";
  std::error_code ec;
  fs::remove_all(cache_dir, ec);

  struct SizedHiCacheBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    uint64_t l2_bytes_per_prefix = 0;
    mutable std::mutex mu;
    std::set<vx::serve::PrefixId> l2_pids;
    SizedHiCacheBackend(const vx::serve::MockConfig& mc, uint64_t per_l2_bytes)
        : inner(vx::serve::make_mock_backend(mc)), l2_bytes_per_prefix(per_l2_bytes) {}
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
    void decode(std::vector<vx::serve::DecodeItem>& items) override { inner->decode(items); }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
    void set_kv_evict_callback(std::function<int(int)> cb) override { inner->set_kv_evict_callback(std::move(cb)); }
    int kv_free_pages() const override { return inner->kv_free_pages(); }
    int kv_total_pages() const override { return inner->kv_total_pages(); }
    int kv_pages_needed(int slot, size_t cur_len, size_t add_len) const override {
      return inner->kv_pages_needed(slot, cur_len, add_len);
    }
    vx::serve::PrefixId save_prefix(int slot) override { return inner->save_prefix(slot); }
    bool restore_prefix(vx::serve::PrefixId id, int slot) override { return inner->restore_prefix(id, slot); }
    void drop_prefix(vx::serve::PrefixId id) override {
      {
        std::lock_guard lk(mu);
        l2_pids.erase(id);
      }
      inner->drop_prefix(id);
    }
    int prefix_position(vx::serve::PrefixId id) const override { return inner->prefix_position(id); }
    uint64_t prefix_host_bytes(vx::serve::PrefixId id = -1) const override {
      std::lock_guard lk(mu);
      if (id < 0) return static_cast<uint64_t>(l2_pids.size()) * l2_bytes_per_prefix;
      return l2_pids.count(id) ? l2_bytes_per_prefix : 0ULL;
    }
    bool demote_prefix_to_ram(vx::serve::PrefixId id) override {
      const bool ok = inner->demote_prefix_to_ram(id);
      if (ok) {
        std::lock_guard lk(mu);
        l2_pids.insert(id);
      }
      return ok;
    }
    bool prefix_in_ram(vx::serve::PrefixId id) const override { return inner->prefix_in_ram(id); }
    uint64_t prefix_compat_hash() const override { return inner->prefix_compat_hash(); }
    std::vector<uint8_t> export_prefix_blob(vx::serve::PrefixId id) override { return inner->export_prefix_blob(id); }
    vx::serve::PrefixId import_prefix_blob(const uint8_t* data, size_t n) override {
      const auto id = inner->import_prefix_blob(data, n);
      if (id >= 0) {
        std::lock_guard lk(mu);
        l2_pids.insert(id);
      }
      return id;
    }
  };

  struct SyncSink final : public vx::serve::Sink {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    vx::serve::Finish fin = vx::serve::Finish::None;
    vx::serve::Usage u{};
    bool on_tokens(const int32_t*, size_t) override { return true; }
    void on_done(vx::serve::Finish f, const vx::serve::Usage& us, const std::string&) override {
      std::lock_guard lk(mu);
      fin = f;
      u = us;
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
    }
  };

  auto run_one = [](vx::serve::Scheduler& s, const std::vector<int32_t>& prompt) {
    auto sk = std::make_shared<SyncSink>();
    vx::serve::GenRequest gr;
    gr.prompt = prompt;
    gr.max_tokens = 2;
    gr.sampler.temperature = 0.0f;
    gr.seed = 7;
    gr.reuse = true;
    gr.sink = sk;
    s.submit(std::move(gr));
    sk->wait();
    return sk;
  };

  std::vector<int32_t> pA(64), pB(64), pC(64);
  for (int i = 0; i < 64; ++i) {
    pA[static_cast<size_t>(i)] = 10 + i;
    pB[static_cast<size_t>(i)] = 100 + i;
    pC[static_cast<size_t>(i)] = 200 + i;
  }

  vx::serve::MockConfig mc;
  mc.n_vocab = 512;
  mc.eos = {1};
  mc.max_slots = 2;
  mc.max_context = 256;
  mc.max_rows = 4;
  mc.page_tokens = 64;
  mc.kv_pool_pages = 8;
  mc.salt = 0x4805ULL;

  {
    SizedHiCacheBackend b(mc, 600ULL * 1024ULL);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.hicache_ram_mb = 16;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(b, sc);
    check(run_one(sched, pA)->done, "P1-05: seed pA");
    check(run_one(sched, pB)->done, "P1-05: seed pB");
    check(run_one(sched, pC)->done, "P1-05: seed pC");
    check(sched.stats().radix_disk_writes >= 3, "P1-05: persisted 3 L3 entries");
    sched.stop();
  }

  {
    SizedHiCacheBackend b(mc, 2ULL * 1024ULL * 1024ULL);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.hicache_ram_mb = 1;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(b, sc);
    auto r = run_one(sched, pA);
    check(r->done && r->u.reused == 64, "P1-05A: oversized L3 entry still restores cleanly");
    const auto st = sched.stats();
    check(st.radix_l3_hits >= 1, "P1-05A: recorded L3 hit");
    check(st.radix_l2_nodes == 0 && b.prefix_host_bytes() == 0,
          "P1-05A: oversized L3 checkpoint was NOT retained in L2 RAM (temp pid dropped)");
    sched.stop();
  }

  {
    SizedHiCacheBackend b(mc, 600ULL * 1024ULL);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.hicache_ram_mb = 1;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(b, sc);
    for (const auto* prm : {&pA, &pB, &pC}) {
      auto r = run_one(sched, *prm);
      check(r->done && r->u.reused == 64, "P1-05B: L3 hit restores cleanly");
      check(b.prefix_host_bytes() <= 1024ULL * 1024ULL,
            "P1-05B: L2 RAM usage stays strictly <= hicache_ram_mb (1 MiB) after every L3->L2 promotion");
    }
    const auto st = sched.stats();
    check(st.radix_l3_hits == 3, "P1-05B: all 3 cold prompts hit L3");
    check(st.radix_l2_nodes <= 1 && st.radix_l3_nodes >= 2,
          "P1-05B: trim_radix_cache demoted evicted L2 entries back to L3");
    sched.stop();
  }

  fs::remove_all(cache_dir, ec);
}

void test_pr48_p1_08_lora_conflict_while_active() {
  struct ActiveLoraBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    int32_t eos_id = 0;
    mutable std::mutex lora_mu;
    float adapter_scale = 1.0f;
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool in_decode = false;
    std::atomic<bool> allow_finish{false};
    ActiveLoraBackend(const vx::serve::MockConfig& mc, int32_t eos)
        : inner(vx::serve::make_mock_backend(mc)), eos_id(eos) {}
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
    void decode(std::vector<vx::serve::DecodeItem>& items) override {
      {
        std::lock_guard lk(gate_mu);
        in_decode = true;
      }
      gate_cv.notify_all();
      if (!allow_finish.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        for (auto& it : items) {
          it.out = {static_cast<int32_t>('a')};
        }
        return;
      }
      for (auto& it : items) {
        it.out = {eos_id};
      }
    }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
    std::vector<vx::serve::LoraAdapterState> lora_adapters_state() const override {
      std::lock_guard lk(lora_mu);
      return {vx::serve::LoraAdapterState{"coder_v1", "", adapter_scale, 16.0f, 4}};
    }
    std::string lora_json() const override {
      std::lock_guard lk(lora_mu);
      return std::string("{\"adapters\":[{\"index\":0,\"name\":\"coder_v1\",\"scale\":") +
             std::to_string(adapter_scale) + ",\"alpha\":16,\"tensors\":4}]}";
    }
    bool set_lora_scale(const std::string& name_or_idx, float scale) override {
      std::lock_guard lk(lora_mu);
      if (name_or_idx == "0" || name_or_idx == "coder_v1") {
        adapter_scale = scale;
        return true;
      }
      return false;
    }
  };

  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  vx::serve::MockConfig mc;
  mc.n_vocab = tok.n_vocab();
  mc.eos = {tok.data().eos};
  mc.max_slots = 4;
  mc.max_context = 512;
  mc.max_rows = 4;
  mc.salt = 4808;
  auto b = std::make_unique<ActiveLoraBackend>(mc, tok.data().eos);
  vx::serve::SchedConfig sc;
  vx::serve::Scheduler sched(*b, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "lora-busy-model";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  vx::serve::HttpConfig hc;
  hc.host = "127.0.0.1";
  hc.port = 0;
  vx::serve::HttpServer svr(api, hc);
  svr.start();

  std::thread req_th([&] {
    httplib::Client c_req("127.0.0.1", svr.port());
    auto r = c_req.Post("/v1/chat/completions",
                        R"({"model":"lora-busy-model","messages":[{"role":"user","content":"hello"}],"max_tokens":200,"temperature":0})",
                        "application/json");
    check(r && r->status == 200, "P1-08: active request completes cleanly after release");
  });

  {
    std::unique_lock lk(b->gate_mu);
    check(b->gate_cv.wait_for(lk, std::chrono::seconds(5), [&] { return b->in_decode; }),
          "P1-08: request entered active decode");
  }

  httplib::Client cli("127.0.0.1", svr.port());
  auto r_busy = cli.Post("/v1/lora", R"({"name":"coder_v1","scale":0.25})", "application/json");
  check(r_busy && r_busy->status == 409, "P1-08: POST /v1/lora returns 409 Conflict while request is active");

  b->allow_finish.store(true, std::memory_order_release);
  req_th.join();

  {
    std::lock_guard lk(b->lora_mu);
    check(std::fabs(b->adapter_scale - 1.0f) < 1e-6f, "P1-08: LoRA scale remained unchanged after 409 Conflict");
  }

  auto r_ok = cli.Post("/v1/lora", R"({"name":"coder_v1","scale":0.25})", "application/json");
  check(r_ok && r_ok->status == 200, "P1-08: POST /v1/lora succeeds with 200 once idle");
  {
    std::lock_guard lk(b->lora_mu);
    check(std::fabs(b->adapter_scale - 0.25f) < 1e-6f, "P1-08: LoRA scale updated cleanly once idle");
  }
  const auto r_get = cli.Get("/v1/lora");
  check(r_get && r_get->status == 200 && std::fabs(json::parse(r_get->body)["adapters"][0]["scale"].get<double>() - 0.25) < 1e-5,
        "P1-09: GET /v1/lora reflects updated cached snapshot");

  sched.stop();
  svr.stop();
}

void test_pr48_p1_12_draft_explicit_zero() {
  struct InspectDraftBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    std::atomic<int> max_seen_draft_nodes{0};
    explicit InspectDraftBackend(const vx::serve::MockConfig& mc) : inner(vx::serve::make_mock_backend(mc)) {}
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
    void decode(std::vector<vx::serve::DecodeItem>& items) override {
      for (const auto& it : items) {
        int cur = max_seen_draft_nodes.load();
        while (it.policy.max_nodes > cur && !max_seen_draft_nodes.compare_exchange_weak(cur, it.policy.max_nodes)) {}
      }
      inner->decode(items);
    }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
  };

  struct DoneSink final : public vx::serve::Sink {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool on_tokens(const int32_t*, size_t) override { return true; }
    void on_done(vx::serve::Finish, const vx::serve::Usage&, const std::string&) override {
      std::lock_guard lk(mu);
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(5), [&] { return done; });
    }
  };

  struct AllowAllGrammar final : public vx::spec::Grammar {
    int32_t v = 64;
    uint64_t start() const override { return 0; }
    void allowed(uint64_t, std::vector<uint8_t>& ok) const override { ok.assign(static_cast<size_t>(v), 1u); }
    uint64_t advance(uint64_t s, int32_t) const override { return s; }
  };

  vx::serve::MockConfig mc;
  mc.n_vocab = 64;
  mc.eos = {1};
  mc.max_slots = 2;
  mc.max_context = 128;
  mc.max_rows = 16;

  auto run_case = [&](bool draft_explicit, bool with_grammar) -> int {
    InspectDraftBackend b(mc);
    vx::serve::SchedConfig sc;
    sc.policy.max_nodes = 0;
    sc.policy.max_depth = 1;
    sc.draft_explicit = draft_explicit;
    sc.reproducible = false;
    vx::serve::Scheduler sched(b, sc);
    auto sk = std::make_shared<DoneSink>();
    vx::serve::GenRequest req;
    req.prompt = {5, 6, 7, 8};
    req.max_tokens = 4;
    req.draft_nodes = -1;
    if (with_grammar) req.sampler.grammar = std::make_shared<AllowAllGrammar>();
    req.sink = sk;
    sched.submit(std::move(req));
    sk->wait();
    check(sk->done, "P1-12: request completes");
    sched.stop();
    return b.max_seen_draft_nodes.load();
  };

  check(run_case(/*draft_explicit=*/true, /*with_grammar=*/false) == 0,
        "P1-12: explicit --draft 0 keeps draft_nodes == 0 without grammar (blocks suffix auto-draft)");
  check(run_case(/*draft_explicit=*/true, /*with_grammar=*/true) == 0,
        "P1-12: explicit --draft 0 keeps draft_nodes == 0 with grammar (blocks grammar-jump auto-draft)");
  check(run_case(/*draft_explicit=*/false, /*with_grammar=*/true) > 0,
        "P1-12: implicit max_nodes == 0 (no explicit --draft) still permits grammar-jump auto-draft");
}

void test_pr48_p1_15_anthropic_stream_input_and_cache_tokens() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  vx::serve::MockConfig mc;
  mc.n_vocab = tok.n_vocab();
  mc.eos = {tok.data().eos};
  mc.max_slots = 4;
  mc.max_context = 512;
  mc.max_rows = 4;
  mc.page_tokens = 16;
  mc.kv_pool_pages = 32;
  mc.salt = 4815;
  auto backend = vx::serve::make_mock_backend(mc);

  vx::serve::SchedConfig sc;
  sc.min_reuse_tokens = 8;
  sc.radix_cache = true;
  sc.park_slots = 0;
  sc.max_snapshots = 0;
  vx::serve::Scheduler sched(*backend, sc);

  vx::serve::ApiConfig ac;
  ac.model_id = "qwen4-35b-a3b";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  const json base_req = {
      {"model", "qwen4-35b-a3b"},
      {"max_tokens", 5},
      {"system", "You are a concise assistant that follows instructions carefully."},
      {"messages", json::array({json{{"role", "user"}, {"content", "Explain prefix caching briefly in one sentence."}}})},
      {"temperature", 0},
  };

  auto parse_anth_sse = [](const std::string& sse, json& msg_start_out, json& msg_delta_out, bool& saw_error) {
    msg_start_out = json();
    msg_delta_out = json();
    saw_error = false;
    size_t pos = 0;
    while (pos < sse.size()) {
      size_t end = sse.find("\n\n", pos);
      if (end == std::string::npos) end = sse.size();
      const std::string frame = sse.substr(pos, end - pos);
      pos = (end < sse.size()) ? (end + 2) : sse.size();
      std::string ev_name, data_str;
      size_t lp = 0;
      while (lp < frame.size()) {
        size_t le = frame.find('\n', lp);
        if (le == std::string::npos) le = frame.size();
        const std::string line = frame.substr(lp, le - lp);
        lp = (le < frame.size()) ? (le + 1) : frame.size();
        if (line.rfind("event: ", 0) == 0) ev_name = line.substr(7);
        else if (line.rfind("data: ", 0) == 0) data_str = line.substr(6);
      }
      if (ev_name == "message_start" && !data_str.empty()) msg_start_out = json::parse(data_str);
      else if (ev_name == "message_delta" && !data_str.empty()) msg_delta_out = json::parse(data_str);
      else if (ev_name == "error") saw_error = true;
    }
  };

  auto run_stream = [&](const json& req_j, json& ms, json& md, bool& saw_err) {
    auto ar = vx::serve::anthropic_messages(api, req_j.dump(), "qwen4-35b-a3b");
    check(ar.stream != nullptr, "P1-15: Anthropic stream created");
    std::string full_sse;
    for (;;) {
      std::string ev;
      bool to = false;
      if (!ar.stream->pop(ev, 5000, to)) {
        check(!to, "P1-15: Anthropic stream timed out");
        break;
      }
      full_sse += ar.sse_chunk(ev);
      if (ev == "[DONE]") break;
    }
    parse_anth_sse(full_sse, ms, md, saw_err);
  };

  json req_ns = base_req;
  req_ns["stream"] = false;
  auto ns_res = vx::serve::anthropic_messages(api, req_ns.dump(), "qwen4-35b-a3b");
  check(ns_res.reply.status == 200, "P1-15: non-streaming request succeeds");
  const json ns_j = json::parse(ns_res.reply.body);
  const int64_t expected_in = ns_j["usage"]["input_tokens"].get<int64_t>();
  check(expected_in > 0 && ns_j["usage"]["cache_read_input_tokens"].get<int64_t>() == 0,
        "P1-15: cold non-streaming reports full uncached input_tokens and 0 cache_read_input_tokens");

  {
    json req_cold = base_req;
    req_cold["messages"] = json::array({json{{"role", "user"}, {"content", "Cold prompt with different content."}}});
    req_cold["stream"] = true;
    req_cold["vx_reuse"] = false;
    json ct_req = req_cold;
    const auto ct_rep = vx::serve::anthropic_count_tokens(api, ct_req.dump(), "qwen4-35b-a3b");
    check(ct_rep.status == 200, "P1-15: count_tokens succeeds");
    const int64_t cold_in = json::parse(ct_rep.body)["input_tokens"].get<int64_t>();

    json ms, md;
    bool saw_err = false;
    run_stream(req_cold, ms, md, saw_err);
    check(!saw_err && ms.is_object() && md.is_object(), "P1-15: cold stream emits message_start and message_delta");
    check(ms["message"]["usage"]["input_tokens"].get<int64_t>() == cold_in && cold_in > 0,
          "P1-15: cold stream message_start reports exact non-zero input_tokens");
    check(ms["message"]["usage"]["cache_read_input_tokens"].get<int64_t>() == 0,
          "P1-15: cold stream message_start reports 0 cache_read_input_tokens");
    check(md["usage"]["input_tokens"].get<int64_t>() == cold_in &&
              md["usage"]["output_tokens"].get<int64_t>() > 0,
          "P1-15: cold stream message_delta reports exact input_tokens and output_tokens");
  }

  {
    // Warm non-streaming cache hit: input_tokens is uncached portion (0), cache_read_input_tokens is expected_in (no double-count).
    auto ns_warm = vx::serve::anthropic_messages(api, req_ns.dump(), "qwen4-35b-a3b");
    check(ns_warm.reply.status == 200, "P1-15: warm non-streaming request succeeds");
    const json nsw_j = json::parse(ns_warm.reply.body);
    check(nsw_j["usage"]["input_tokens"].get<int64_t>() == 0 &&
              nsw_j["usage"]["cache_read_input_tokens"].get<int64_t>() == expected_in,
          "P1-15: warm non-streaming separates uncached input_tokens (0) from cache_read_input_tokens");
  }

  {
    json req_warm = base_req;
    req_warm["stream"] = true;
    json ms, md;
    bool saw_err = false;
    run_stream(req_warm, ms, md, saw_err);
    check(!saw_err && ms.is_object() && md.is_object(), "P1-15: warm stream emits message_start and message_delta");
    check(ms["message"]["usage"]["input_tokens"].get<int64_t>() == 0,
          "P1-15: warm stream message_start separates uncached input_tokens (0) on full cache hit");
    check(ms["message"]["usage"]["cache_read_input_tokens"].get<int64_t>() == expected_in,
          "P1-15: warm stream message_start reports exact cache_read_input_tokens on cache hit");
    check(md["usage"]["input_tokens"].get<int64_t>() == 0 &&
              md["usage"]["cache_read_input_tokens"].get<int64_t>() == expected_in &&
              md["usage"]["output_tokens"].get<int64_t>() > 0,
          "P1-15: warm stream message_delta separates uncached input_tokens from cache_read_input_tokens");
  }

  {
    json req_huge = base_req;
    req_huge["stream"] = true;
    req_huge["messages"] = json::array({json{{"role", "user"}, {"content", std::string(1024, 'a')}}});
    json ms, md;
    bool saw_err = false;
    run_stream(req_huge, ms, md, saw_err);
    check(saw_err && ms.is_null(), "P1-15: admission error emits error event without spurious message_start");
  }

  sched.stop();
}

void test_pr48_r2_l1_to_l2_eviction_respects_ram_cap() {
  struct SizedPrefixBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    vx::serve::BackendInfo bi;
    uint64_t demoted_bytes_each = 2ULL << 20;
    std::map<vx::serve::PrefixId, bool> on_host_map;
    uint64_t peak_host_bytes = 0;
    explicit SizedPrefixBackend(const vx::serve::MockConfig& mc, uint64_t demoted_b, bool zero_kv_bpt = false)
        : inner(vx::serve::make_mock_backend(mc)), bi(inner->info()), demoted_bytes_each(demoted_b) {
      if (zero_kv_bpt) bi.kv_bytes_per_token = 0;
    }
    void update_peak() {
      const uint64_t cur = prefix_host_bytes(-1);
      if (cur > peak_host_bytes) peak_host_bytes = cur;
    }
    const vx::serve::BackendInfo& info() const override { return bi; }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
    void decode(std::vector<vx::serve::DecodeItem>& items) override { inner->decode(items); }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
    void set_kv_evict_callback(std::function<int(int)> cb) override { inner->set_kv_evict_callback(std::move(cb)); }
    int kv_total_pages() const override { return inner->kv_total_pages(); }
    int kv_free_pages() const override { return inner->kv_free_pages(); }
    int kv_pages_needed(int slot, size_t cur_len, size_t add_len) const override {
      return inner->kv_pages_needed(slot, cur_len, add_len);
    }
    vx::serve::PrefixId save_prefix(int slot) override {
      const auto id = inner->save_prefix(slot);
      if (id >= 0) {
        on_host_map[id] = false;
        update_peak();
      }
      return id;
    }
    bool restore_prefix(vx::serve::PrefixId id, int slot) override { return inner->restore_prefix(id, slot); }
    void drop_prefix(vx::serve::PrefixId id) override {
      on_host_map.erase(id);
      inner->drop_prefix(id);
      update_peak();
    }
    int prefix_position(vx::serve::PrefixId id) const override { return inner->prefix_position(id); }
    bool demote_prefix_to_ram(vx::serve::PrefixId id) override {
      const bool ok = inner->demote_prefix_to_ram(id);
      if (ok) {
        on_host_map[id] = true;
        update_peak();
      }
      return ok;
    }
    bool prefix_in_ram(vx::serve::PrefixId id) const override { return inner->prefix_in_ram(id); }
    uint64_t prefix_host_bytes(vx::serve::PrefixId id = -1) const override {
      if (id >= 0) {
        auto it = on_host_map.find(id);
        if (it == on_host_map.end()) return 0;
        return it->second ? demoted_bytes_each : 64ull;
      }
      uint64_t total = 0;
      for (const auto& [k, h] : on_host_map) {
        (void)k;
        total += h ? demoted_bytes_each : 64ull;
      }
      return total;
    }
    uint64_t prefix_demoted_bytes(vx::serve::PrefixId id) const override {
      return on_host_map.count(id) ? demoted_bytes_each : 0ull;
    }
  };

  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  {
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.eos_after = 2;
    mc.max_slots = 4;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 16;
    mc.kv_pool_pages = 8;
    mc.salt = 4824;
    auto b = std::make_unique<SizedPrefixBackend>(mc, 2ULL << 20);
    vx::serve::SchedConfig sc;
    sc.radix_cache = true;
    sc.min_reuse_tokens = 16;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.hicache_ram_mb = 1;
    vx::serve::Scheduler sched(*b, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "r2-ram-cap-a";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    json r1 = {{"model", "r2-ram-cap-a"},
               {"messages", json::array({{{"role", "user"}, {"content", std::string(70, 'A')}}})},
               {"max_tokens", 2},
               {"temperature", 0}};
    check(api.chat(r1.dump()).reply.status == 200, "R2 #4A: first request caches L1 radix prefix");
    json r2 = {{"model", "r2-ram-cap-a"},
               {"messages", json::array({{{"role", "user"}, {"content", std::string(80, 'B')}}})},
               {"max_tokens", 2},
               {"temperature", 0},
               {"vx_reuse", false}};
    check(api.chat(r2.dump()).reply.status == 200, "R2 #4A: second vx_reuse=false request forces VRAM eviction");
    const auto st = sched.stats();
    check(st.radix_l2_nodes == 0 && b->prefix_host_bytes() <= (1ULL << 20),
          "R2 #4A: oversized L1 checkpoint must not exceed 1 MiB RAM cap after VRAM-pressure eviction");
    sched.stop();
  }

  {
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.eos_after = 2;
    mc.max_slots = 4;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 16;
    mc.kv_pool_pages = 8;
    mc.salt = 4825;
    auto b = std::make_unique<SizedPrefixBackend>(mc, 600ULL << 10);
    vx::serve::SchedConfig sc;
    sc.radix_cache = true;
    sc.min_reuse_tokens = 16;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.hicache_ram_mb = 1;
    vx::serve::Scheduler sched(*b, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "r2-ram-cap-b";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    for (char ch : {'X', 'Y', 'Z'}) {
      json r = {{"model", "r2-ram-cap-b"},
                {"messages", json::array({{{"role", "user"}, {"content", std::string(72, ch)}}})},
                {"max_tokens", 2},
                {"temperature", 0},
                {"vx_reuse", ch != 'Z'}};
      check(api.chat(r.dump()).reply.status == 200, "R2 #4B: request succeeds under tight KV pool");
    }
    const auto st = sched.stats();
    check(st.radix_l2_nodes <= 1 && b->prefix_host_bytes() <= (1ULL << 20) && b->peak_host_bytes <= (1ULL << 20),
          "R2 #4B: repeated VRAM-pressure L1->L2 demotions must trim L2 and keep peak RAM <= 1 MiB");
    sched.stop();
  }

  {
    struct DoneSink final : public vx::serve::Sink {
      std::mutex mu;
      std::condition_variable cv;
      bool done = false;
      vx::serve::Finish fin = vx::serve::Finish::None;
      bool on_tokens(const int32_t*, size_t) override { return true; }
      void on_done(vx::serve::Finish f, const vx::serve::Usage&, const std::string&) override {
        std::lock_guard lk(mu);
        fin = f;
        done = true;
        cv.notify_all();
      }
      bool cancelled() const override { return false; }
      void wait() {
        std::unique_lock lk(mu);
        cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
      }
    };
    vx::serve::MockConfig mc;
    mc.n_vocab = 512;
    mc.eos = {1};
    mc.eos_after = 1;
    mc.max_slots = 4;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 16;
    mc.kv_pool_pages = 8;
    mc.salt = 4833;
    auto b = std::make_unique<SizedPrefixBackend>(mc, 600ULL << 10, /*zero_kv_bpt=*/true);
    vx::serve::SchedConfig sc;
    sc.radix_cache = true;
    sc.min_reuse_tokens = 16;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.hicache_ram_mb = 1;
    vx::serve::Scheduler sched(*b, sc);

    auto run_raw = [&](const std::vector<int32_t>& prompt, bool reuse) {
      auto sk = std::make_shared<DoneSink>();
      vx::serve::GenRequest gr;
      gr.prompt = prompt;
      gr.max_tokens = 1;
      gr.sampler.temperature = 0.0f;
      gr.seed = 9;
      gr.reuse = reuse;
      gr.sink = sk;
      sched.submit(std::move(gr));
      sk->wait();
      return sk;
    };

    for (int k = 0; k < 3; ++k) {
      std::vector<int32_t> p(32);
      for (int i = 0; i < 32; ++i) p[static_cast<size_t>(i)] = 20 + k * 100 + i;
      auto sk = run_raw(p, /*reuse=*/true);
      check(sk->done && sk->fin != vx::serve::Finish::Error, "R3 P1-03: seed L1 checkpoint succeeds");
    }
    const auto stats_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    auto st_pre = sched.stats();
    while (st_pre.radix_nodes < 3 && std::chrono::steady_clock::now() < stats_deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      st_pre = sched.stats();
    }
    check(st_pre.radix_nodes == 3 && st_pre.radix_l2_nodes == 0,
          "R3 P1-03: all 3 distinct 2-page checkpoints reside in L1 before single-call burst eviction");

    std::vector<int32_t> p_burst(112);
    for (int i = 0; i < 112; ++i) p_burst[static_cast<size_t>(i)] = 350 + (i % 100);
    auto sk_burst = run_raw(p_burst, /*reuse=*/false);
    check(sk_burst->done && sk_burst->fin != vx::serve::Finish::Error,
          "R3 P1-03: 112-token 7-page burst request succeeds after single-call multi-leaf eviction");
    const auto st_post = sched.stats();
    check(b->peak_host_bytes <= (1ULL << 20),
          "R3 P1-03: peak L2 RAM NEVER spiked above 1 MiB during single-call multi-leaf L1->L2 demotion");
    check(b->prefix_host_bytes() <= (1ULL << 20) && st_post.radix_l2_nodes <= 1 && st_post.radix_demotions >= 1,
          "R3 P1-03: final L2 RAM stays <= 1 MiB with <= 1 retained L2 checkpoint");
    sched.stop();
  }
}

void test_pr48_r2_atomic_lora_batch_and_multireplica() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  {
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.max_slots = 4;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.lora_adapters = {
        vx::serve::LoraAdapterState{"adapter_a", "", 1.0f, 16.0f, 8},
        vx::serve::LoraAdapterState{"adapter_b", "", 0.5f, 16.0f, 8},
    };
    auto b0 = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b0, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "r2-lora-a";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const auto rep = api.lora_update(R"({"adapters":[{"index":0,"scale":0},{"name":"missing","scale":1}]})");
    check(rep.status == 404, "R2 #9A: invalid second adapter in batch returns 404");
    const auto st = sched.lora_adapters_state();
    check(st.size() == 2 && std::fabs(st[0].scale - 1.0f) < 1e-6f && std::fabs(st[1].scale - 0.5f) < 1e-6f,
          "R2 #9A: adapter 0 scale remains 1.0 (zero partial mutation on failed multi-adapter batch)");
    const auto ok_rep = api.lora_update(R"({"adapters":[{"index":0,"scale":0.25},{"name":"adapter_b","scale":0.75}]})");
    check(ok_rep.status == 200, "R2 #9A: valid multi-adapter batch returns 200");
    const auto st2 = sched.lora_adapters_state();
    check(st2.size() == 2 && std::fabs(st2[0].scale - 0.25f) < 1e-6f && std::fabs(st2[1].scale - 0.75f) < 1e-6f,
          "R2 #9A: valid multi-adapter batch updates both adapters");
    sched.stop();
  }

  {
    std::atomic<bool> fail_rep1{true};
    vx::serve::MockConfig mc0;
    mc0.n_vocab = tok.n_vocab();
    mc0.eos = {tok.data().eos};
    mc0.max_slots = 4;
    mc0.max_context = 512;
    mc0.max_rows = 4;
    mc0.lora_adapters = {vx::serve::LoraAdapterState{"shared_lora", "", 1.0f, 16.0f, 6}};
    vx::serve::MockConfig mc1 = mc0;
    mc1.lora_scale_hook = [&](const std::string&, float) { return !fail_rep1.load(std::memory_order_acquire); };
    auto b0 = vx::serve::make_mock_backend(mc0);
    auto b1 = vx::serve::make_mock_backend(mc1);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b0, sc);
    sched.add_replica(*b1);

    const auto st = sched.set_lora_scales_batch({{"0", 0.0f}});
    check(st != vx::serve::LoraScaleStatus::Ok, "R2 #9B: replica 1 failure rejects batch");
    check(std::fabs(b0->lora_adapters_state()[0].scale - 1.0f) < 1e-6f &&
              std::fabs(b1->lora_adapters_state()[0].scale - 1.0f) < 1e-6f,
          "R2 #9B: replica 0 rolled back cleanly so both replicas retain scale=1.0");
    fail_rep1.store(false, std::memory_order_release);
    const auto st2 = sched.set_lora_scales_batch({{"shared_lora", 0.3f}});
    check(st2 == vx::serve::LoraScaleStatus::Ok &&
              std::fabs(b0->lora_adapters_state()[0].scale - 0.3f) < 1e-6f &&
              std::fabs(b1->lora_adapters_state()[0].scale - 0.3f) < 1e-6f,
          "R2 #9B: subsequent batch updates both replicas atomically to 0.3");
    sched.stop();
  }
}

void test_pr48_r2_ko_en_penalty_force_propagation() {
  check(vx::spec::is_embedded_drafter_spec("@embedded") && vx::spec::is_embedded_drafter_spec("embedded") &&
            !vx::spec::is_embedded_drafter_spec("mtp.vxd") && !vx::spec::is_embedded_drafter_spec(""),
        "R2 #1: is_embedded_drafter_spec distinguishes @embedded/embedded from file paths");

  struct ForceCaptureBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    float last_pf_ov = -99.f;
    bool last_pf_force = false;
    float last_lg_ov = -99.f;
    bool last_lg_force = false;
    explicit ForceCaptureBackend(const vx::serve::MockConfig& mc) : inner(vx::serve::make_mock_backend(mc)) {}
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override {
      for (const auto& it : items) {
        last_pf_ov = it.ko_en_penalty_override;
        last_pf_force = it.ko_en_penalty_force;
      }
      inner->prefill(items);
    }
    bool apply_first_token_lang_guard(int slot, const std::vector<int32_t>& prompt,
                                      bool has_grammar, std::vector<float>& logits,
                                      bool has_tools = false,
                                      float ko_en_penalty_override = -1.f,
                                      bool ko_en_penalty_force = false) override {
      last_lg_ov = ko_en_penalty_override;
      last_lg_force = ko_en_penalty_force;
      return inner->apply_first_token_lang_guard(slot, prompt, has_grammar, logits, has_tools,
                                                 ko_en_penalty_override, ko_en_penalty_force);
    }
    void decode(std::vector<vx::serve::DecodeItem>& items) override { inner->decode(items); }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
  };

  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);
  vx::serve::MockConfig mc;
  mc.n_vocab = tok.n_vocab();
  mc.eos = {tok.data().eos};
  mc.eos_after = 2;
  mc.max_slots = 4;
  mc.max_context = 512;
  mc.max_rows = 4;
  auto b = std::make_unique<ForceCaptureBackend>(mc);
  vx::serve::SchedConfig sc;
  sc.radix_cache = false;
  sc.park_slots = 0;
  sc.max_snapshots = 0;
  vx::serve::Scheduler sched(*b, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "r2-force-model";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  {
    json req = {{"model", "r2-force-model"},
                {"messages", json::array({{{"role", "user"}, {"content", "Hello world"}}})},
                {"max_tokens", 2},
                {"temperature", 0},
                {"vx_ko_en_penalty", "force:3.0"}};
    check(api.chat(req.dump()).reply.status == 200, "R2 #10: string vx_ko_en_penalty='force:3.0' succeeds");
    check(std::fabs(b->last_lg_ov - 3.0f) < 1e-5f && b->last_lg_force &&
              std::fabs(b->last_pf_ov - 3.0f) < 1e-5f && b->last_pf_force,
          "R2 #10: string 'force:3.0' propagates override=3.0 and force=true to prefill & first-token guard");
  }
  {
    b->last_lg_ov = -99.f;
    b->last_lg_force = false;
    json req = {{"model", "r2-force-model"},
                {"messages", json::array({{{"role", "user"}, {"content", "Hello again"}}})},
                {"max_tokens", 2},
                {"temperature", 0},
                {"vx_ko_en_penalty", 2.5},
                {"vx_ko_en_penalty_force", true}};
    check(api.chat(req.dump()).reply.status == 200, "R2 #10: numeric + vx_ko_en_penalty_force=true succeeds");
    check(std::fabs(b->last_lg_ov - 2.5f) < 1e-5f && b->last_lg_force && b->last_pf_force,
          "R2 #10: numeric + vx_ko_en_penalty_force=true propagates override=2.5 and force=true");
  }
  {
    json req = {{"model", "r2-force-model"},
                {"messages", json::array({{{"role", "user"}, {"content", "Hello plain"}}})},
                {"max_tokens", 2},
                {"temperature", 0},
                {"vx_ko_en_penalty", 2.5}};
    check(api.chat(req.dump()).reply.status == 200, "R2 #10: plain numeric vx_ko_en_penalty succeeds");
    check(std::fabs(b->last_lg_ov - 2.5f) < 1e-5f && !b->last_lg_force && !b->last_pf_force,
          "R2 #10: plain numeric vx_ko_en_penalty leaves force=false");
  }
  {
    json areq = {{"model", "r2-force-model"},
                 {"max_tokens", 2},
                 {"messages", json::array({{{"role", "user"}, {"content", "Hello anthropic"}}})},
                 {"vx_ko_en_penalty", 3.5},
                 {"vx_ko_en_penalty_force", true}};
    const auto ares = vx::serve::anthropic_messages(api, areq.dump(), "r2-force-model");
    check(ares.reply.status == 200 && std::fabs(b->last_lg_ov - 3.5f) < 1e-5f && b->last_lg_force,
          "R2 #10: Anthropic endpoint forwards vx_ko_en_penalty_force=true");
  }
  sched.stop();
}

void test_pr48_r3_sleep_lora_concurrent_request() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  std::mutex hook_mu;
  std::condition_variable hook_cv;
  bool rep1_in_hook = false;
  bool release_rep1 = false;

  vx::serve::MockConfig mc0;
  mc0.n_vocab = tok.n_vocab();
  mc0.eos = {tok.data().eos};
  mc0.eos_after = 2;
  mc0.max_slots = 4;
  mc0.max_context = 512;
  mc0.max_rows = 4;
  mc0.lora_adapters = {vx::serve::LoraAdapterState{"shared_lora", "", 1.0f, 16.0f, 6}};
  vx::serve::MockConfig mc1 = mc0;
  mc1.lora_scale_hook = [&](const std::string&, float) {
    std::unique_lock lk(hook_mu);
    rep1_in_hook = true;
    hook_cv.notify_all();
    hook_cv.wait_for(lk, std::chrono::seconds(5), [&] { return release_rep1; });
    return true;
  };

  auto b0 = vx::serve::make_mock_backend(mc0);
  auto b1 = vx::serve::make_mock_backend(mc1);
  vx::serve::SchedConfig sc;
  vx::serve::Scheduler sched(*b0, sc);
  sched.add_replica(*b1);
  vx::serve::ApiConfig ac;
  ac.model_id = "r3-sleep-lora";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  sched.request_sleep();
  const auto sleep_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!(b0->sleeping() && b1->sleeping()) && std::chrono::steady_clock::now() < sleep_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  check(b0->sleeping() && b1->sleeping(), "R3 P1-01: both replicas entered sleeping state");

  vx::serve::LoraScaleStatus lora_st = vx::serve::LoraScaleStatus::NotFound;
  std::thread lora_th([&] {
    lora_st = sched.set_lora_scales_batch({{"shared_lora", 0.4f}});
  });
  {
    std::unique_lock lk(hook_mu);
    check(hook_cv.wait_for(lk, std::chrono::seconds(5), [&] { return rep1_in_hook; }),
          "R3 P1-01: replica 1 entered LoRA scale hook while admission paused");
  }

  const auto mid_ads = sched.lora_adapters_state();
  check(mid_ads.size() == 1 && std::fabs(mid_ads[0].scale - 1.0f) < 1e-6f,
        "R3 P2-1: primary /v1/lora state stays at 1.0 until every replica commits");

  int chat_status = 0;
  std::thread chat_th([&] {
    json req = {{"model", "r3-sleep-lora"},
                {"messages", json::array({{{"role", "user"}, {"content", "wake up cleanly"}}})},
                {"max_tokens", 2},
                {"temperature", 0}};
    chat_status = api.chat(req.dump()).reply.status;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(60));

  {
    std::lock_guard lk(hook_mu);
    release_rep1 = true;
  }
  hook_cv.notify_all();
  lora_th.join();
  chat_th.join();

  check(lora_st == vx::serve::LoraScaleStatus::Ok, "R3 P1-01: concurrent LoRA batch succeeds");
  check(chat_status == 200, "R3 P1-01: request arriving while sleeping + LoRA paused wakes and returns 200 (not 503)");
  check(std::fabs(b0->lora_adapters_state()[0].scale - 0.4f) < 1e-6f &&
            std::fabs(b1->lora_adapters_state()[0].scale - 0.4f) < 1e-6f &&
            std::fabs(sched.lora_adapters_state()[0].scale - 0.4f) < 1e-6f,
        "R3 P1-01/P2-1: both replicas and published primary state converge to 0.4");

  sched.request_sleep();
  const auto sleep2_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!(b0->sleeping() && b1->sleeping()) && std::chrono::steady_clock::now() < sleep2_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  check(b0->sleeping() && b1->sleeping(), "R4 P1-01: both replicas re-entered sleeping state");
  {
    std::lock_guard lk(hook_mu);
    rep1_in_hook = false;
    release_rep1 = false;
  }
  vx::serve::LoraScaleStatus lora_st2 = vx::serve::LoraScaleStatus::NotFound;
  std::thread lora_th2([&] {
    lora_st2 = sched.set_lora_scales_batch({{"shared_lora", 0.7f}});
  });
  {
    std::unique_lock lk(hook_mu);
    check(hook_cv.wait_for(lk, std::chrono::seconds(5), [&] { return rep1_in_hook; }),
          "R4 P1-01: replica 1 entered second LoRA scale hook");
  }
  sched.request_wake();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  {
    std::lock_guard lk(hook_mu);
    release_rep1 = true;
  }
  hook_cv.notify_all();
  lora_th2.join();
  check(lora_st2 == vx::serve::LoraScaleStatus::Ok, "R4 P1-01: second concurrent LoRA batch succeeds");
  const auto wake_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while ((b0->sleeping() || b1->sleeping()) && std::chrono::steady_clock::now() < wake_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  check(!b0->sleeping() && !b1->sleeping(),
        "R4 P1-01: explicit request_wake() arriving during LoRA pause wakes BOTH replicas cleanly (never lost)");
  sched.stop();
}

void test_pr48_r3_lora_post_mutation_throw_and_fault_latch() {
  struct MutateThenThrowLoraBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    std::atomic<bool> throw_on_apply{false};
    std::atomic<bool> throw_on_rollback{false};
    std::atomic<int> prefill_calls{0};
    float original_scale = 1.0f;
    explicit MutateThenThrowLoraBackend(const vx::serve::MockConfig& mc)
        : inner(vx::serve::make_mock_backend(mc)) {}
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override {
      prefill_calls.fetch_add(1, std::memory_order_acq_rel);
      inner->prefill(items);
    }
    void decode(std::vector<vx::serve::DecodeItem>& items) override { inner->decode(items); }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
    std::vector<vx::serve::LoraAdapterState> lora_adapters_state() const override { return inner->lora_adapters_state(); }
    std::string lora_json() const override { return inner->lora_json(); }
    bool set_lora_scale(const std::string& name_or_idx, float scale) override {
      const bool is_rb = (std::fabs(scale - original_scale) < 1e-6f);
      if (is_rb && throw_on_rollback.load(std::memory_order_acquire)) {
        throw std::runtime_error("simulated rollback runtime_error");
      }
      const bool ok = inner->set_lora_scale(name_or_idx, scale);
      if (!is_rb && throw_on_apply.load(std::memory_order_acquire)) {
        throw std::runtime_error("simulated post-mutation runtime_error");
      }
      return ok;
    }
  };

  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  vx::serve::MockConfig mc;
  mc.n_vocab = tok.n_vocab();
  mc.eos = {tok.data().eos};
  mc.eos_after = 2;
  mc.max_slots = 4;
  mc.max_context = 512;
  mc.max_rows = 4;
  mc.lora_adapters = {vx::serve::LoraAdapterState{"shared_lora", "", 1.0f, 16.0f, 6}};

  {
    auto b0 = vx::serve::make_mock_backend(mc);
    auto b1 = std::make_unique<MutateThenThrowLoraBackend>(mc);
    b1->throw_on_apply.store(true, std::memory_order_release);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b0, sc);
    sched.add_replica(*b1);

    const auto st = sched.set_lora_scales_batch({{"shared_lora", 0.0f}});
    check(st == vx::serve::LoraScaleStatus::Faulted,
          "R3 P1-04A: post-mutation runtime_error returns Faulted status");
    check(std::fabs(b0->lora_adapters_state()[0].scale - 1.0f) < 1e-6f &&
              std::fabs(b1->lora_adapters_state()[0].scale - 1.0f) < 1e-6f &&
              std::fabs(sched.lora_adapters_state()[0].scale - 1.0f) < 1e-6f,
          "R3 P1-04A: BOTH replica 0 and failing replica 1 rolled back cleanly to 1.0");
    check(!sched.backend_faulted(),
          "R3 P1-04A: verified rollback keeps healthy replicas unfaulted");
    b1->throw_on_apply.store(false, std::memory_order_release);
    const auto st2 = sched.set_lora_scales_batch({{"shared_lora", 0.5f}});
    check(st2 == vx::serve::LoraScaleStatus::Ok &&
              std::fabs(b0->lora_adapters_state()[0].scale - 0.5f) < 1e-6f &&
              std::fabs(b1->lora_adapters_state()[0].scale - 0.5f) < 1e-6f,
          "R3 P1-04A: subsequent LoRA update succeeds atomically across both replicas");
    sched.stop();
  }

  {
    auto b = std::make_unique<MutateThenThrowLoraBackend>(mc);
    b->throw_on_apply.store(true, std::memory_order_release);
    b->throw_on_rollback.store(true, std::memory_order_release);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b, sc);

    const auto st = sched.set_lora_scales_batch({{"shared_lora", 0.0f}});
    check(st == vx::serve::LoraScaleStatus::Faulted && sched.backend_faulted(),
          "R3 P1-04B: unrecoverable rollback failure latches backend_faulted() even on plain runtime_error");
    sched.stop();
  }

  {
    auto b0 = vx::serve::make_mock_backend(mc);
    auto b1 = std::make_unique<MutateThenThrowLoraBackend>(mc);
    b1->throw_on_apply.store(true, std::memory_order_release);
    b1->throw_on_rollback.store(true, std::memory_order_release);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b0, sc);
    sched.add_replica(*b1);
    vx::serve::ApiConfig ac;
    ac.model_id = "r3-lora-isolate";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const auto st = sched.set_lora_scales_batch({{"shared_lora", 0.0f}});
    check(st == vx::serve::LoraScaleStatus::Faulted,
          "R3 P1-04C: multi-replica rollback failure returns Faulted");
    check(std::fabs(b0->lora_adapters_state()[0].scale - 1.0f) < 1e-6f,
          "R3 P1-04C: healthy replica 0 rolled back cleanly to 1.0");

    for (int i = 0; i < 6; ++i) {
      json req = {{"model", "r3-lora-isolate"},
                  {"messages", json::array({{{"role", "user"}, {"content", "hello " + std::to_string(i)}}})},
                  {"max_tokens", 2},
                  {"temperature", 0},
                  {"vx_reuse", false}};
      check(api.chat(req.dump()).reply.status == 200, "R3 P1-04C: healthy replica 0 serves request cleanly");
    }
    check(b1->prefill_calls.load(std::memory_order_acquire) == 0,
          "R3 P1-04C: fault-latched replica 1 received ZERO requests after rollback failure");
    sched.stop();
  }

  {
    auto b0 = std::make_unique<MutateThenThrowLoraBackend>(mc);
    auto b1 = std::make_unique<MutateThenThrowLoraBackend>(mc);
    b0->throw_on_apply.store(true, std::memory_order_release);
    b0->throw_on_rollback.store(true, std::memory_order_release);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b0, sc);
    sched.add_replica(*b1);
    vx::serve::ApiConfig ac;
    ac.model_id = "r4-primary-lora-fail";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const auto st = sched.set_lora_scales_batch({{"shared_lora", 0.0f}});
    check(st == vx::serve::LoraScaleStatus::Faulted,
          "R4 P1-03D: primary rollback failure returns Faulted");
    check(std::fabs(b1->lora_adapters_state()[0].scale - 1.0f) < 1e-6f,
          "R4 P1-03D: healthy replica 1 was never mutated and stays at 1.0");
    const auto pub_ads = sched.lora_adapters_state();
    const auto pub_j = json::parse(sched.lora_json());
    check(pub_ads.size() == 1 && std::fabs(pub_ads[0].scale - 1.0f) < 1e-6f &&
              std::fabs(pub_j["adapters"][0]["scale"].get<double>() - 1.0) < 1e-6,
          "R4 P1-03D: published primary lora_adapters_state()/lora_json() preserve clean 1.0 (NOT polluted with failed 0.0)");

    for (int i = 0; i < 6; ++i) {
      json req = {{"model", "r4-primary-lora-fail"},
                  {"messages", json::array({{{"role", "user"}, {"content", "primary fail " + std::to_string(i)}}})},
                  {"max_tokens", 2},
                  {"temperature", 0},
                  {"vx_reuse", false}};
      check(api.chat(req.dump()).reply.status == 200, "R4 P1-03D: healthy replica 1 serves cleanly");
    }
    check(b0->prefill_calls.load(std::memory_order_acquire) == 0 &&
              b1->prefill_calls.load(std::memory_order_acquire) == 6,
          "R4 P1-03D: fault-latched primary received 0 requests; healthy replica 1 served all 6");
    sched.stop();
  }

  {
    auto b0 = std::make_unique<MutateThenThrowLoraBackend>(mc);
    auto b1 = std::make_unique<MutateThenThrowLoraBackend>(mc);
    b0->throw_on_rollback.store(true, std::memory_order_release);
    b1->throw_on_apply.store(true, std::memory_order_release);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b0, sc);
    sched.add_replica(*b1);
    vx::serve::ApiConfig ac;
    ac.model_id = "r5-primary-comp-rb-fail";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const auto st = sched.set_lora_scales_batch({{"shared_lora", 0.0f}});
    check(st == vx::serve::LoraScaleStatus::Faulted,
          "R5 P1-2E: compensating primary rollback failure returns Faulted");
    check(std::fabs(b1->lora_adapters_state()[0].scale - 1.0f) < 1e-6f,
          "R5 P1-2E: healthy replica 1 rolled back cleanly to 1.0");
    const auto pub_ads = sched.lora_adapters_state();
    const auto pub_j = json::parse(sched.lora_json());
    check(pub_ads.size() == 1 && std::fabs(pub_ads[0].scale - 1.0f) < 1e-6f &&
              std::fabs(pub_j["adapters"][0]["scale"].get<double>() - 1.0) < 1e-6,
          "R5 P1-2E: published primary lora_adapters_state()/lora_json() stay at 1.0 (NEVER leak uncommitted 0.0)");

    for (int i = 0; i < 6; ++i) {
      json req = {{"model", "r5-primary-comp-rb-fail"},
                  {"messages", json::array({{{"role", "user"}, {"content", "comp fail " + std::to_string(i)}}})},
                  {"max_tokens", 2},
                  {"temperature", 0},
                  {"vx_reuse", false}};
      check(api.chat(req.dump()).reply.status == 200, "R5 P1-2E: healthy replica 1 serves cleanly");
    }
    check(b0->prefill_calls.load(std::memory_order_acquire) == 0 &&
              b1->prefill_calls.load(std::memory_order_acquire) == 6,
          "R5 P1-2E: fault-latched primary received 0 requests; healthy replica 1 served all 6");
    sched.stop();
  }
}

void test_pr48_r4_prefix_compat_hash_chunk_max() {
  namespace fs = std::filesystem;
  const fs::path cache_dir = fs::temp_directory_path() / "vx_test_pr48_r4_chunk_compat";
  std::error_code ec;
  fs::remove_all(cache_dir, ec);
  struct DirCleanup {
    fs::path p;
    ~DirCleanup() { std::error_code e; fs::remove_all(p, e); }
  } guard{cache_dir};

  struct DoneSink final : public vx::serve::Sink {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    vx::serve::Finish fin = vx::serve::Finish::None;
    vx::serve::Usage u{};
    bool on_tokens(const int32_t*, size_t) override { return true; }
    void on_done(vx::serve::Finish f, const vx::serve::Usage& us, const std::string&) override {
      std::lock_guard lk(mu);
      fin = f;
      u = us;
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
    }
  };

  vx::serve::MockConfig mc;
  mc.n_vocab = 512;
  mc.eos = {1};
  mc.eos_after = 2;
  mc.max_slots = 2;
  mc.max_context = 512;
  mc.max_rows = 4;
  mc.page_tokens = 32;
  mc.kv_pool_pages = 16;
  mc.salt = 0x4842ULL;

  std::vector<int32_t> prompt(96);
  for (int i = 0; i < 96; ++i) prompt[static_cast<size_t>(i)] = 15 + i;

  uint64_t hash_4096 = 0;
  uint64_t hash_1024 = 0;

  {
    auto b = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.prefill_chunk_max = 4096;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(*b, sc);
    hash_4096 = sched.prefix_compat_hash();
    auto sk = std::make_shared<DoneSink>();
    vx::serve::GenRequest gr;
    gr.prompt = prompt;
    gr.max_tokens = 2;
    gr.reuse = true;
    gr.sink = sk;
    sched.submit(std::move(gr));
    sk->wait();
    check(sk->done && sk->fin != vx::serve::Finish::Error && sched.stats().radix_disk_writes >= 1,
          "R4 P1-02A: saved L3 checkpoint under prefill_chunk_max=4096");
    sched.stop();
  }

  {
    auto b = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.prefill_chunk_max = 4096;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(*b, sc);
    check(sched.prefix_compat_hash() == hash_4096,
          "R4 P1-02A: matching chunk_max=4096 reproduces identical prefix_compat_hash()");
    auto sk = std::make_shared<DoneSink>();
    vx::serve::GenRequest gr;
    gr.prompt = prompt;
    gr.max_tokens = 2;
    gr.reuse = true;
    gr.sink = sk;
    sched.submit(std::move(gr));
    sk->wait();
    check(sk->done && sk->u.reused == 96 && sched.stats().radix_l3_hits >= 1,
          "R4 P1-02A: matching chunk_max=4096 hits L3 checkpoint cleanly");
    sched.stop();
  }

  {
    auto b = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.prefill_chunk_max = 1024;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(*b, sc);
    hash_1024 = sched.prefix_compat_hash();
    check(hash_4096 != 0 && hash_1024 != 0 && hash_4096 != hash_1024,
          "R4 P1-02A: Scheduler::prefix_compat_hash() differs between chunk_max=4096 and chunk_max=1024");
    auto sk = std::make_shared<DoneSink>();
    vx::serve::GenRequest gr;
    gr.prompt = prompt;
    gr.max_tokens = 2;
    gr.reuse = true;
    gr.sink = sk;
    sched.submit(std::move(gr));
    sk->wait();
    check(sk->done && sk->u.reused == 0 && sched.stats().radix_l3_hits == 0,
          "R4 P1-02A: restart with chunk_max=1024 rejected chunk_max=4096 L3 checkpoint");
    sched.stop();
  }
}

void test_pr48_r5_exact_prompt_reuse_only_for_pf_far() {
  namespace fs = std::filesystem;
  const fs::path cache_dir = fs::temp_directory_path() / "vx_test_pr48_r5_pf_far_exact_reuse";
  std::error_code ec;
  fs::remove_all(cache_dir, ec);
  struct DirCleanup {
    fs::path p;
    ~DirCleanup() { std::error_code e; fs::remove_all(p, e); }
  } guard{cache_dir};

  struct CollectSink final : public vx::serve::Sink {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    vx::serve::Finish fin = vx::serve::Finish::None;
    vx::serve::Usage u{};
    std::vector<int32_t> out_toks;
    bool on_tokens(const int32_t* t, size_t n) override {
      std::lock_guard lk(mu);
      out_toks.insert(out_toks.end(), t, t + n);
      return true;
    }
    void on_done(vx::serve::Finish f, const vx::serve::Usage& us, const std::string&) override {
      std::lock_guard lk(mu);
      fin = f;
      u = us;
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
    }
  };

  vx::serve::MockConfig mc;
  mc.n_vocab = 512;
  mc.eos = {1};
  mc.eos_after = 2;
  mc.max_slots = 4;
  mc.max_context = 1024;
  mc.max_rows = 4;
  mc.page_tokens = 32;
  mc.kv_pool_pages = 64;
  mc.salt = 0x4851ULL;
  mc.exact_prompt_reuse_only = true;

  std::vector<int32_t> p_a(256);
  for (int i = 0; i < 256; ++i) p_a[static_cast<size_t>(i)] = 20 + (i % 100);

  std::vector<int32_t> p_b(p_a.begin(), p_a.begin() + 64);
  for (int i = 0; i < 32; ++i) p_b.push_back(250 + i);

  std::vector<int32_t> p_c = p_a;
  for (int i = 0; i < 64; ++i) p_c.push_back(300 + i);

  auto submit_one = [](vx::serve::Scheduler& sched, const std::vector<int32_t>& prompt, int shared_pfx = 0) {
    auto sk = std::make_shared<CollectSink>();
    vx::serve::GenRequest gr;
    gr.prompt = prompt;
    gr.max_tokens = 2;
    gr.reuse = true;
    gr.shared_prefix = shared_pfx;
    gr.sink = sk;
    sched.submit(std::move(gr));
    sk->wait();
    return sk;
  };

  std::vector<int32_t> gen_a;
  {
    auto b = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 2;
    sc.max_snapshots = 4;
    sc.radix_cache = true;
    sc.min_reuse_tokens = 32;
    sc.prefill_chunk_max = 64;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(*b, sc);

    auto r_a = submit_one(sched, p_a, /*shared_pfx=*/64);
    check(r_a->done && r_a->fin != vx::serve::Finish::Error && r_a->u.reused == 0,
          "R5 P1-1: cold chunked prompt A completes cleanly");
    gen_a = r_a->out_toks;
    const auto st_a_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    auto st_a = sched.stats();
    while (st_a.radix_nodes < 1 && std::chrono::steady_clock::now() < st_a_deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      st_a = sched.stats();
    }
    check(st_a.radix_nodes == 1 && st_a.parked == 0,
          "R5 P1-1: only 1 full-prompt radix node saved (0 intermediate chunk nodes, 0 shared partial nodes, 0 parked slots)");

    auto r_b = submit_one(sched, p_b);
    check(r_b->done && r_b->u.reused == 0,
          "R5 P1-1: shorter prompt B sharing prefix with A gets ZERO partial reuse");

    auto r_c = submit_one(sched, p_c);
    check(r_c->done && r_c->u.reused == 0,
          "R5 P1-1: longer prompt C extending A gets ZERO prefix reuse");

    auto r_a2 = submit_one(sched, p_a);
    check(r_a2->done && r_a2->u.reused == 256 && r_a2->out_toks == gen_a,
          "R5 P1-1: exact full-prompt repeat A' hits cache (reused == 256)");

    std::vector<int32_t> p_d = p_a;
    p_d.insert(p_d.end(), gen_a.begin(), gen_a.end());
    auto r_d = submit_one(sched, p_d);
    check(r_d->done && r_d->u.reused == 0,
          "R5 P1-1: post-decode continuation prompt D gets ZERO reuse (no parked post-decode state)");

    sched.stop();
  }

  {
    auto b = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 2;
    sc.max_snapshots = 4;
    sc.radix_cache = true;
    sc.min_reuse_tokens = 32;
    sc.prefill_chunk_max = 64;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(*b, sc);

    std::vector<int32_t> p_b_novel(p_a.begin(), p_a.begin() + 64);
    for (int i = 0; i < 32; ++i) p_b_novel.push_back(400 + i);
    auto r_bn = submit_one(sched, p_b_novel);
    check(r_bn->done && r_bn->u.reused == 0 && sched.stats().radix_l3_hits == 0,
          "R5 P1-1: cold restart rejects partial prefix L3 reuse for different-length prompt");

    auto r_a_l3 = submit_one(sched, p_a);
    check(r_a_l3->done && r_a_l3->u.reused == 256 && sched.stats().radix_l3_hits >= 1,
          "R5 P1-1: cold restart hits L3 cleanly for exact full-prompt match A");
    sched.stop();
  }
}

std::string to_gpt2_byte_alphabet(std::string_view raw) {
  std::array<uint32_t, 256> alpha{};
  uint32_t extra = 0;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
    alpha[b] = printable ? b : (256u + extra++);
  }
  std::string out;
  for (unsigned char ch : raw) {
    const uint32_t cp = alpha[ch];
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }
  return out;
}

vx::serve::VocabData make_mistral_test_vocab(const std::string& pre, const std::string& tmpl, bool add_bos = true) {
  vx::serve::VocabData vd;
  vd.model = "gpt2";
  vd.pre = pre;
  vd.add_bos = add_bos;
  for (uint32_t b = 0; b < 256; ++b) {
    const char ch = static_cast<char>(b);
    vd.tokens.push_back(to_gpt2_byte_alphabet(std::string_view(&ch, 1)));
    vd.types.push_back(vx::serve::kTokNormal);
  }
  auto add_norm = [&](std::string_view raw) -> int32_t {
    const int32_t id = static_cast<int32_t>(vd.tokens.size());
    vd.tokens.push_back(to_gpt2_byte_alphabet(raw));
    vd.types.push_back(vx::serve::kTokNormal);
    return id;
  };
  auto add_sp = [&](const char* txt, vx::serve::TokenType tp) -> int32_t {
    const int32_t id = static_cast<int32_t>(vd.tokens.size());
    vd.tokens.emplace_back(txt);
    vd.types.push_back(tp);
    return id;
  };
  (void)add_norm("Hello");
  (void)add_norm(" world");
  (void)add_norm("123");
  (void)add_norm("456");
  (void)add_norm("789");
  (void)add_norm("\xEC\x84\x9C\xEC\x9A\xB8\xEC\x8B\x9C");  // "서울시"
  vd.bos = add_sp("<s>", vx::serve::kTokControl);
  vd.eos = add_sp("</s>", vx::serve::kTokControl);
  (void)add_sp("[INST]", vx::serve::kTokControl);
  (void)add_sp("[/INST]", vx::serve::kTokControl);
  (void)add_sp("[SYSTEM_PROMPT]", vx::serve::kTokControl);
  (void)add_sp("[/SYSTEM_PROMPT]", vx::serve::kTokControl);
  (void)add_sp("[THINK]", vx::serve::kTokControl);
  (void)add_sp("[/THINK]", vx::serve::kTokControl);
  (void)add_sp("[TOOL_CALLS]", vx::serve::kTokControl);
  (void)add_sp("[CALL_ID]", vx::serve::kTokControl);
  (void)add_sp("[ARGS]", vx::serve::kTokControl);
  (void)add_sp("[TOOL_RESULTS]", vx::serve::kTokControl);
  (void)add_sp("[/TOOL_RESULTS]", vx::serve::kTokControl);
  vd.chat_template = tmpl;
  return vd;
}

void test_mistral5_tekken_and_serve_protocol() {
  using vs = std::vector<std::string>;
  // 1) Tekken v15 (tekken-num3 & tekken) pre-split, ignore_merges, special tokens
  {
    vx::serve::Tokenizer tok3(make_mistral_test_vocab("tekken-num3", "", true));
    check(tok3.pre_split("HTTPRequest") == vs{"HTTPRequest"}, "tekken-num3: HTTPRequest stays one piece");
    check(tok3.pre_split("camelCase") == vs{"camel", "Case"}, "tekken-num3: camelCase splits before Upper");
    check(tok3.pre_split("HTTP") == vs{"HTTP"}, "tekken-num3: ALLCAPS via Alt 2");
    check(tok3.pre_split(" HTTPRequest") == vs{" HTTPRequest"}, "tekken-num3: leading space + HTTPRequest");
    check(tok3.pre_split("!ABC") == vs{"!ABC"}, "tekken-num3: leading punct + ALLCAPS via Alt 2");
    check(tok3.pre_split("aB") == vs{"a", "B"}, "tekken-num3: lower then upper");
    check(tok3.pre_split("\xEC\x84\x9C\xEC\x9A\xB8\xEC\x8B\x9C") == vs{"\xEC\x84\x9C\xEC\x9A\xB8\xEC\x8B\x9C"},
          "tekken-num3: Hangul Lo run stays together");
    check(tok3.pre_split("\xEC\x84\x9C" "A") == vs{"\xEC\x84\x9C", "A"},
          "tekken-num3: Lo followed by Lu backtracks U* cleanly");
    check(tok3.pre_split("Stra\xC3\x9F" "e") == vs{"Stra\xC3\x9F" "e"},
          "tekken-num3: German ss (kExtraLower) stays in word");
    check(tok3.pre_split("1") == vs{"1"}, "tekken-num3: 1 digit");
    check(tok3.pre_split("12") == vs{"12"}, "tekken-num3: 2 digits");
    check(tok3.pre_split("123") == vs{"123"}, "tekken-num3: 3 digits");
    check(tok3.pre_split("1234") == vs{"1", "234"}, "tekken-num3: 4 digits right-aligned");
    check(tok3.pre_split("12345") == vs{"12", "345"}, "tekken-num3: 5 digits right-aligned");
    check(tok3.pre_split("123456") == vs{"123", "456"}, "tekken-num3: 6 digits right-aligned");
    check(tok3.pre_split("1234567") == vs{"1", "234", "567"}, "tekken-num3: 7 digits right-aligned");
    check(tok3.pre_split("1234567890") == vs{"1", "234", "567", "890"}, "tekken-num3: 10 digits right-aligned");
    check(tok3.pre_split(" /foo") == vs{" /", "foo"}, "tekken-num3: leading space + slash + word");
    check(tok3.pre_split("://\n") == vs{"://\n"}, "tekken-num3: punct + trailing newline");
    check(tok3.pre_split("!\n//\n") == vs{"!\n//\n"}, "tekken-num3: punct + mixed newline/slash tail");

    vx::serve::Tokenizer tok1(make_mistral_test_vocab("tekken", "", true));
    check(tok1.pre_split("1234567") == vs{"1", "2", "3", "4", "5", "6", "7"},
          "tekken: single-digit splitting when num3=false");

    const auto ids_hw = tok3.encode("Hello world", false);
    check(ids_hw.size() == 2 && tok3.decode(ids_hw) == "Hello world",
          "tekken-num3: ignore_merges matches whole normal tokens directly");
    const auto ids_ko = tok3.encode("\xEC\x84\x9C\xEC\x9A\xB8\xEC\x8B\x9C", false);
    check(ids_ko.size() == 1 && tok3.decode(ids_ko) == "\xEC\x84\x9C\xEC\x9A\xB8\xEC\x8B\x9C",
          "tekken-num3: ignore_merges matches whole UTF-8 Hangul normal token");

    const auto ids_sp = tok3.encode("<s>[INST]Hello[/INST][THINK][TOOL_CALLS]", true);
    check(ids_sp.size() == 6 && ids_sp[0] == tok3.find("<s>") && ids_sp[1] == tok3.find("[INST]") &&
              ids_sp[3] == tok3.find("[/INST]") && ids_sp[4] == tok3.find("[THINK]") &&
              ids_sp[5] == tok3.find("[TOOL_CALLS]"),
          "tekken-num3: Mistral v15 control tokens encode to exact special ids");
  }

  // 1b) Tekken without tokenizer.ggml.merges runs exact rank-based BPE (lower normal token ID merges first)
  {
    auto make_rank_vocab = [](std::initializer_list<std::pair<std::string, vx::serve::TokenType>> lead_specials,
                              std::initializer_list<std::string> extra_normal) {
      vx::serve::VocabData vd;
      vd.model = "gpt2";
      vd.pre = "tekken-num3";
      vd.add_bos = false;
      for (const auto& [txt, tp] : lead_specials) {
        vd.tokens.push_back(txt);
        vd.types.push_back(tp);
      }
      for (uint32_t b = 0; b < 256; ++b) {
        const char ch = static_cast<char>(b);
        vd.tokens.push_back(to_gpt2_byte_alphabet(std::string_view(&ch, 1)));
        vd.types.push_back(vx::serve::kTokNormal);
      }
      for (const auto& raw : extra_normal) {
        vd.tokens.push_back(to_gpt2_byte_alphabet(raw));
        vd.types.push_back(vx::serve::kTokNormal);
      }
      return vd;
    };

    {
      vx::serve::Tokenizer tr(make_rank_vocab({}, {"whole", "ab"}));
      const int32_t id_whole = tr.find(to_gpt2_byte_alphabet("whole"));
      const int32_t id_ab = tr.find(to_gpt2_byte_alphabet("ab"));
      const int32_t id_c = tr.find(to_gpt2_byte_alphabet("c"));
      check(tr.encode("whole", false) == std::vector<int32_t>{id_whole},
            "tekken rank-BPE: whole-piece match");
      const auto ids_abc = tr.encode("abc", false);
      check(ids_abc == std::vector<int32_t>({id_ab, id_c}) && tr.decode(ids_abc) == "abc",
            "tekken rank-BPE: partial merge abc -> [ab, c] instead of raw bytes");
    }

    {
      vx::serve::Tokenizer tr_ab(make_rank_vocab({}, {"ab", "bc"}));
      const auto ids_ab = tr_ab.encode("abc", false);
      check(ids_ab == std::vector<int32_t>({tr_ab.find("ab"), tr_ab.find("c")}) && tr_ab.decode(ids_ab) == "abc",
            "tekken rank-BPE: lower rank ab merges before bc");

      vx::serve::Tokenizer tr_bc(make_rank_vocab({}, {"bc", "ab"}));
      const auto ids_bc = tr_bc.encode("abc", false);
      check(ids_bc == std::vector<int32_t>({tr_bc.find("a"), tr_bc.find("bc")}) && tr_bc.decode(ids_bc) == "abc",
            "tekken rank-BPE: lower rank bc merges before ab");

      vx::serve::Tokenizer tr_chain(make_rank_vocab({}, {"ab", "cd", "bc"}));
      const auto ids_abab = tr_chain.encode("abab", false);
      check(ids_abab == std::vector<int32_t>({tr_chain.find("ab"), tr_chain.find("ab")}),
            "tekken rank-BPE: leftmost tie-breaking merges ab+ab");
      const auto ids_abcd = tr_chain.encode("abcd", false);
      check(ids_abcd == std::vector<int32_t>({tr_chain.find("ab"), tr_chain.find("cd")}),
            "tekken rank-BPE: rank order ab < cd < bc yields [ab, cd]");
    }

    {
      const std::string kSeoul = "\xEC\x84\x9C\xEC\x9A\xB8";
      const std::string kSi = "\xEC\x8B\x9C";
      const std::string kSeoulFull = "\xEC\x84\x9C\xEC\x9A\xB8\xED\x8A\xB9\xEB\xB3\x84\xEC\x8B\x9C";
      const std::string kEacute = "\xC3\xA9";
      vx::serve::Tokenizer tr_utf8(make_rank_vocab(
          {},
          {
              std::string("\xEC\x84"), std::string("\xEC\x84\x9C"),
              std::string("\xEC\x9A"), std::string("\xEC\x9A\xB8"),
              kSeoul,
              std::string("\xEC\x8B"), kSi,
              "ca", "caf", kEacute,
          }));
      const int32_t id_seoul = tr_utf8.find(to_gpt2_byte_alphabet(kSeoul));
      const int32_t id_si = tr_utf8.find(to_gpt2_byte_alphabet(kSi));
      const auto ids_ko = tr_utf8.encode(kSeoulFull, false);
      check(ids_ko.size() == 8 && ids_ko.front() == id_seoul && ids_ko.back() == id_si &&
                tr_utf8.decode(ids_ko) == kSeoulFull,
            "tekken rank-BPE: multi-byte UTF-8 Hangul partial merge");
      const auto ids_cafe = tr_utf8.encode(std::string("caf") + kEacute, false);
      check(ids_cafe == std::vector<int32_t>({tr_utf8.find(to_gpt2_byte_alphabet("caf")),
                                              tr_utf8.find(to_gpt2_byte_alphabet(kEacute))}) &&
                tr_utf8.decode(ids_cafe) == std::string("caf") + kEacute,
            "tekken rank-BPE: multi-byte UTF-8 cafe partial merge");
    }

    {
      vx::serve::Tokenizer tr_ctrl(make_rank_vocab({{"xy", vx::serve::kTokControl}}, {"yz"}));
      const auto ids_xyz = tr_ctrl.encode("xyz", false);
      const int32_t id_ctrl_xy = tr_ctrl.find("xy");
      const int32_t id_x = tr_ctrl.find("x");
      const int32_t id_yz = tr_ctrl.find("yz");
      check(id_ctrl_xy == 0 && ids_xyz == std::vector<int32_t>({id_x, id_yz}) && tr_ctrl.decode(ids_xyz) == "xyz",
            "tekken rank-BPE: low-ID control token is never merged during normal BPE");
    }

    {
      vx::serve::Tokenizer tr_heap(make_rank_vocab({}, {"ab", "abab"}));
      std::string long_w;
      for (int i = 0; i < 45; ++i) long_w += "ab";
      const auto ids_long = tr_heap.encode(long_w, false);
      const int32_t id_ab = tr_heap.find("ab");
      const int32_t id_abab = tr_heap.find("abab");
      std::vector<int32_t> expected(22, id_abab);
      expected.push_back(id_ab);
      check(ids_long == expected && tr_heap.decode(ids_long) == long_w,
            "tekken rank-BPE: heap path (>64 bytes) matches exact lowest-rank leftmost merges");
    }
  }

  // 2) Mistral v15 ChatTemplate + add_bos (no double-BOS) + [THINK] + multi-call [TOOL_CALLS] (non-stream & stream) + GBNF + logprobs
  static constexpr const char* kMistralTmpl =
      "{{- bos_token }}"
      "{% for message in messages %}"
      "{% if message['role'] == 'system' %}[SYSTEM_PROMPT]{{ message['content'] }}[/SYSTEM_PROMPT]"
      "{% elif message['role'] == 'user' %}[INST]{{ message['content'] }}[/INST]"
      "{% elif message['role'] == 'assistant' %}{{ message['content'] }}{{ eos_token }}"
      "{% endif %}"
      "{% endfor %}";
  vx::serve::Tokenizer tok(make_mistral_test_vocab("tekken-num3", kMistralTmpl, true));
  vx::serve::ChatTemplate tmpl(kMistralTmpl, "<s>", "</s>");
  auto trie = make_trie(tok);

  struct PromptCaptureBackend final : vx::serve::Backend {
    ScriptedBackend inner;
    mutable std::mutex cap_mu;
    std::vector<int32_t> last_prompt;
    std::shared_ptr<const vx::spec::Grammar> last_grammar;
    explicit PromptCaptureBackend(int32_t nv, int32_t eos_id) : inner(nv, eos_id) {}
    const vx::serve::BackendInfo& info() const override { return inner.info(); }
    int open() override { return inner.open(); }
    void close(int slot) override { inner.close(slot); }
    int position(int slot) const override { return inner.position(slot); }
    void clear_grammar() {
      std::lock_guard lk(cap_mu);
      last_grammar.reset();
    }
    std::shared_ptr<const vx::spec::Grammar> grammar_copy() const {
      std::lock_guard lk(cap_mu);
      return last_grammar;
    }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override {
      if (!items.empty()) last_prompt = items[0].tokens;
      inner.prefill(items);
    }
    void decode(std::vector<vx::serve::DecodeItem>& items) override {
      if (!items.empty() && items[0].cfg) {
        std::lock_guard lk(cap_mu);
        last_grammar = items[0].cfg->grammar;
      }
      inner.decode(items);
    }
    vx::serve::BackendStats stats() const override { return inner.stats(); }
  };

  PromptCaptureBackend backend(tok.n_vocab(), tok.data().eos);
  vx::serve::SchedConfig sc;
  sc.park_slots = 0;
  sc.max_snapshots = 0;
  vx::serve::Scheduler sched(backend, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "mistral5-nano-95b";
  ac.thinking_default = true;
  ac.reuse = false;
  ac.share_system_prompt = false;
  ac.temperature = 0.f;
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  const json tools = json::array({
      json{{"type", "function"},
           {"function", {{"name", "fn"}, {"parameters", {{"type", "object"}, {"properties", {{"x", {{"type", "integer"}}}}}}}}}},
      json{{"type", "function"},
           {"function", {{"name", "fn2"}, {"parameters", {{"type", "object"}, {"properties", {{"y", {{"type", "integer"}}}}}}}}}},
  });

  // 2a) Non-streaming: [THINK]...[/THINK] + content + multi-call [TOOL_CALLS] + single BOS check
  {
    const std::string reply_text =
        "[THINK]plan step[/THINK]Calling tools."
        "[TOOL_CALLS]fn[CALL_ID]abc[ARGS]{\"x\":1}"
        "[TOOL_CALLS]fn2[ARGS]{\"y\":2}";
    auto seq = tok.encode(reply_text, true);
    seq.push_back(tok.data().eos);
    backend.inner.set_script(seq);

    const std::string req = json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"tools", tools},
        {"temperature", 0},
        {"stream", false},
    }.dump();
    auto res = api.chat(req);
    check(res.reply.status == 200, "mistral5 chat status 200");
    check(backend.last_prompt.size() >= 2 && backend.last_prompt[0] == tok.data().bos &&
              backend.last_prompt[1] != tok.data().bos,
          "mistral5 chat: no double-BOS when template emits bos_token");
    const json j = json::parse(res.reply.body);
    const json& ch0 = j["choices"][0];
    check(ch0["finish_reason"] == "tool_calls", "mistral5 chat: finish_reason == tool_calls");
    check(ch0["message"]["reasoning_content"] == "plan step", "mistral5 chat: [THINK] extracted to reasoning_content");
    check(ch0["message"]["content"] == "Calling tools.", "mistral5 chat: content extracted cleanly");
    check(ch0["message"]["tool_calls"].is_array() && ch0["message"]["tool_calls"].size() == 2,
          "mistral5 chat: 2 consecutive [TOOL_CALLS] parsed");
    check(ch0["message"]["tool_calls"][0]["id"] == "abc" &&
              ch0["message"]["tool_calls"][0]["function"]["name"] == "fn" &&
              ch0["message"]["tool_calls"][0]["function"]["arguments"] == "{\"x\":1}",
          "mistral5 chat: first tool call preserves [CALL_ID] and JSON args");
    check(ch0["message"]["tool_calls"][1]["id"].get<std::string>().rfind("call_", 0) == 0 &&
              ch0["message"]["tool_calls"][1]["function"]["name"] == "fn2" &&
              ch0["message"]["tool_calls"][1]["function"]["arguments"] == "{\"y\":2}",
          "mistral5 chat: second tool call without [CALL_ID] gets generated id and JSON args");
  }

  // 2b) Streaming: incremental [THINK], content, and nested/escaped multi-call [TOOL_CALLS] deltas
  {
    const std::string reply_text =
        "[THINK]stream think[/THINK]"
        "[TOOL_CALLS]fn[CALL_ID]cid99[ARGS]{\"msg\":\"a } \\\" [TOOL_CALLS] b\",\"x\":1}"
        "[TOOL_CALLS]fn2[ARGS]{\"y\":2}";
    auto seq = tok.encode(reply_text, true);
    seq.push_back(tok.data().eos);
    backend.inner.set_script(seq);

    const std::string req = json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"tools", tools},
        {"temperature", 0},
        {"stream", true},
    }.dump();
    auto res = api.chat(req);
    check(res.stream != nullptr, "mistral5 streaming chat opens EventQueue");
    std::string acc_reason, acc_content;
    std::vector<std::string> tc_ids(2), tc_names(2), tc_args(2);
    int arg_delta_events = 0;
    std::string fin_reason;
    for (;;) {
      std::string ev;
      bool timed_out = false;
      if (!res.stream->pop(ev, 5000, timed_out)) break;
      if (ev == "[DONE]") break;
      const json cj = json::parse(ev);
      if (!cj.contains("choices") || cj["choices"].empty()) continue;
      const json& c0 = cj["choices"][0];
      if (c0.contains("finish_reason") && c0["finish_reason"].is_string()) fin_reason = c0["finish_reason"].get<std::string>();
      const json& d = c0["delta"];
      if (d.contains("reasoning_content") && d["reasoning_content"].is_string()) acc_reason += d["reasoning_content"].get<std::string>();
      if (d.contains("content") && d["content"].is_string()) acc_content += d["content"].get<std::string>();
      if (d.contains("tool_calls") && d["tool_calls"].is_array()) {
        for (const auto& tcd : d["tool_calls"]) {
          const int idx = tcd["index"].get<int>();
          check(idx == 0 || idx == 1, "mistral5 stream: tool call index in range");
          if (tcd.contains("id") && tcd["id"].is_string()) tc_ids[static_cast<size_t>(idx)] = tcd["id"].get<std::string>();
          if (tcd.contains("function") && tcd["function"].is_object()) {
            const auto& f = tcd["function"];
            if (f.contains("name") && f["name"].is_string()) tc_names[static_cast<size_t>(idx)] = f["name"].get<std::string>();
            if (f.contains("arguments") && f["arguments"].is_string()) {
              const std::string ad = f["arguments"].get<std::string>();
              if (!ad.empty()) {
                ++arg_delta_events;
                tc_args[static_cast<size_t>(idx)] += ad;
              }
            }
          }
        }
      }
    }
    check(acc_reason == "stream think", "mistral5 stream: reasoning_content reconstructed");
    check(acc_content.empty(), "mistral5 stream: no spurious whitespace content around tool calls");
    check(fin_reason == "tool_calls", "mistral5 stream: finish_reason == tool_calls");
    check(arg_delta_events > 2, "mistral5 stream: JSON arguments streamed incrementally across multiple deltas");
    check(tc_ids[0] == "cid99" && tc_names[0] == "fn" &&
              tc_args[0] == "{\"msg\":\"a } \\\" [TOOL_CALLS] b\",\"x\":1}",
          "mistral5 stream: call 0 escaped braces/quotes reconstructed intact");
    check(tc_ids[1].rfind("call_", 0) == 0 && tc_names[1] == "fn2" && tc_args[1] == "{\"y\":2}",
          "mistral5 stream: call 1 reconstructed intact");
  }

  // 2c) Raw /v1/completions prepends BOS when add_bos=true, and still rejects empty prompt with 400
  {
    auto seq = tok.encode(" world", false);
    seq.push_back(tok.data().eos);
    backend.inner.set_script(seq);
    auto r_cmpl = api.completions(json{{"model", "mistral5-nano-95b"}, {"prompt", "Hello"}, {"temperature", 0}}.dump());
    check(r_cmpl.reply.status == 200, "mistral5 completions status 200");
    check(backend.last_prompt.size() == 2 && backend.last_prompt[0] == tok.data().bos &&
              backend.last_prompt[1] == tok.find("Hello"),
          "mistral5 completions: add_bos prepends single BOS on raw string prompt");
    auto r_empty = api.completions(json{{"model", "mistral5-nano-95b"}, {"prompt", ""}, {"temperature", 0}}.dump());
    check(r_empty.reply.status == 400, "mistral5 completions: empty string prompt still rejected with 400");
  }

  // 2d) Template-prefilled [THINK] after [/INST] vs earlier-turn [THINK]
  {
    static constexpr const char* kPrefillThinkTmpl =
        "{% for message in messages %}"
        "{% if message['role'] == 'user' %}[INST]{{ message['content'] }}[/INST]"
        "{% elif message['role'] == 'assistant' %}[THINK]old[/THINK]{{ message['content'] }}</s>"
        "{% endif %}"
        "{% endfor %}[THINK]";
    vx::serve::ChatTemplate pt(kPrefillThinkTmpl, "<s>", "</s>");
    vx::serve::Api api_pt(sched, tok, &pt, trie, ac);
    auto seq = tok.encode("prefilled thought[/THINK]Final", true);
    seq.push_back(tok.data().eos);
    backend.inner.set_script(seq);
    auto res = api_pt.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"temperature", 0},
    }.dump());
    check(res.reply.status == 200, "mistral5 prefilled [THINK] status 200");
    check(!backend.last_prompt.empty() && backend.last_prompt[0] == tok.data().bos,
          "mistral5 chat without template bos_token still gets single BOS via add_bos");
    const json j = json::parse(res.reply.body);
    check(j["choices"][0]["message"]["reasoning_content"] == "prefilled thought" &&
              j["choices"][0]["message"]["content"] == "Final",
          "mistral5 prefilled [THINK] after [/INST] splits reasoning/content");
  }

  // 2e) Mistral v15 tool_gbnf validation (parallel=true and single function only="fn", parallel=false)
  {
    const std::string g_par = api.render_tool_gbnf(tools.dump(), "", true);
    check(grammar_accepts_text(tok, trie, g_par, "[TOOL_CALLS]fn[CALL_ID]abc[ARGS]{\"x\":1}[TOOL_CALLS]fn2[ARGS]{\"y\":2}"),
          "mistral5 tool_gbnf(parallel=true): accepts multi-call with and without [CALL_ID]");
    check(!grammar_accepts_text(tok, trie, g_par, "[TOOL_CALLS]fn[ARGS]{\"a\":[1,true,null,\"ok\"]}"),
          "mistral5 tool_gbnf(parallel=true): rejects undeclared property for schema-constrained fn");
    check(!grammar_accepts_text(tok, trie, g_par, "[TOOL_CALLS]fn[ARGS]{\"x\":\"wrong\"}"),
          "mistral5 tool_gbnf(parallel=true): rejects wrong property type for fn");
    check(!grammar_accepts_text(tok, trie, g_par, "[TOOL_CALLS]undeclared[ARGS]{\"x\":1}"),
          "mistral5 tool_gbnf(parallel=true): rejects undeclared function name");
    check(!grammar_accepts_text(tok, trie, g_par, "[TOOL_CALLS]fn[ARGS]{bad}"),
          "mistral5 tool_gbnf(parallel=true): rejects malformed JSON args");

    const json any_tools = json::array({
        json{{"type", "function"}, {"function", {{"name", "fn_any"}, {"parameters", {{"type", "object"}}}}}},
    });
    const std::string g_any = api.render_tool_gbnf(any_tools.dump(), "", true);
    check(grammar_accepts_text(tok, trie, g_any, "[TOOL_CALLS]fn_any[ARGS]{\"a\":[1,true,null,\"ok\"]}"),
          "mistral5 tool_gbnf: unconstrained object schema accepts rich JSON args");

    const std::string g_one = api.render_tool_gbnf(tools.dump(), "fn", false);
    check(grammar_accepts_text(tok, trie, g_one, "[TOOL_CALLS]fn[CALL_ID]cid_1[ARGS]{\"x\":1}"),
          "mistral5 tool_gbnf(only=fn, parallel=false): accepts fn");
    check(!grammar_accepts_text(tok, trie, g_one, "[TOOL_CALLS]fn2[ARGS]{\"y\":2}"),
          "mistral5 tool_gbnf(only=fn, parallel=false): rejects other function");
    check(!grammar_accepts_text(tok, trie, g_one, "[TOOL_CALLS]fn[ARGS]{\"x\":1}[TOOL_CALLS]fn[ARGS]{\"x\":2}"),
          "mistral5 tool_gbnf(only=fn, parallel=false): rejects second call when parallel=false");
  }

  // 2f) Mistral forced tool calling enforces declared parameters JSON Schema & strict:true validation
  {
    const json strict_tools = json::array({
        json{{"type", "function"},
             {"function",
              {{"name", "fn"},
               {"strict", true},
               {"parameters",
                {{"type", "object"},
                 {"properties", {{"x", {{"type", "integer"}}}}},
                 {"required", json::array({"x"})},
                 {"additionalProperties", false}}}}}},
    });
    const std::string g_strict = api.render_tool_gbnf(strict_tools.dump(), "", true);
    check(!grammar_accepts_text(tok, trie, g_strict, "[TOOL_CALLS]fn[ARGS]{}"),
          "mistral5 strict tool_gbnf: rejects missing required field x");
    check(!grammar_accepts_text(tok, trie, g_strict, "[TOOL_CALLS]fn[ARGS]{\"x\":\"wrong\"}"),
          "mistral5 strict tool_gbnf: rejects string for integer field x");
    check(grammar_accepts_text(tok, trie, g_strict, "[TOOL_CALLS]fn[ARGS]{\"x\":42}"),
          "mistral5 strict tool_gbnf: accepts valid integer x=42");

    {
      auto seq = tok.encode("[TOOL_CALLS]fn[ARGS]{\"x\":42}", true);
      seq.push_back(tok.data().eos);
      backend.inner.set_script(seq);
      auto res = api.chat(json{
          {"model", "mistral5-nano-95b"},
          {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
          {"tools", strict_tools},
          {"tool_choice", "required"},
          {"temperature", 0},
          {"enable_thinking", false},
      }.dump());
      check(res.reply.status == 200, "mistral5 strict required tool_choice chat returns 200");
      const json j = json::parse(res.reply.body);
      check(j["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == "{\"x\":42}",
            "mistral5 strict required tool_choice returns exact schema-valid arguments");
    }

    {
      const json ref_tools = json::array({
          json{{"type", "function"},
               {"function",
                {{"name", "fn_int"},
                 {"strict", true},
                 {"parameters",
                  {{"type", "object"},
                   {"$defs", {{"Item", {{"type", "integer"}}}}},
                   {"properties", {{"v", {{"$ref", "#/$defs/Item"}}}}},
                   {"required", json::array({"v"})},
                   {"additionalProperties", false}}}}}},
          json{{"type", "function"},
               {"function",
                {{"name", "fn_str"},
                 {"strict", true},
                 {"parameters",
                  {{"type", "object"},
                   {"$defs", {{"Item", {{"type", "string"}}}}},
                   {"properties", {{"v", {{"$ref", "#/$defs/Item"}}}}},
                   {"required", json::array({"v"})},
                   {"additionalProperties", false}}}}}},
      });
      const std::string g_refs = api.render_tool_gbnf(ref_tools.dump(), "", true);
      check(grammar_accepts_text(tok, trie, g_refs, "[TOOL_CALLS]fn_int[ARGS]{\"v\":7}[TOOL_CALLS]fn_str[ARGS]{\"v\":\"hi\"}"),
            "mistral5 tool_gbnf: isolated per-function $defs/$ref schemas accept matching types");
      check(!grammar_accepts_text(tok, trie, g_refs, "[TOOL_CALLS]fn_int[ARGS]{\"v\":\"hi\"}"),
            "mistral5 tool_gbnf: fn_int rejects string even when fn_str defines $defs/Item as string");
      check(!grammar_accepts_text(tok, trie, g_refs, "[TOOL_CALLS]fn_str[ARGS]{\"v\":7}"),
            "mistral5 tool_gbnf: fn_str rejects integer even when fn_int defines $defs/Item as integer");
    }

    {
      const json bad_strict_tools = json::array({
          json{{"type", "function"},
               {"function",
                {{"name", "bad_fn"},
                 {"strict", true},
                 {"parameters", {{"type", "object"}, {"not", {{"type", "string"}}}}}}}},
      });
      for (const char* tc : {"required", "auto"}) {
        auto res = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", bad_strict_tools},
            {"tool_choice", tc},
            {"temperature", 0},
        }.dump());
        const std::string msg =
            std::string("mistral5 strict unsupported schema rejected with 400 under tool_choice=") + tc;
        check(res.reply.status == 400, msg.c_str());
      }
    }

    // 2f-ii) tool_choice="auto" (and omitted) with strict:true installs lazy grammar triggered on [TOOL_CALLS]
    {
      auto captured_grammar_accepts = [&](const std::shared_ptr<const vx::spec::Grammar>& g,
                                          const std::string& text) -> bool {
        if (!g) return false;
        auto st = g->start();
        const auto ids = tok.encode(text, true);
        std::vector<uint8_t> allow(static_cast<size_t>(tok.n_vocab()), 0);
        for (int32_t tid : ids) {
          g->allowed(st, allow);
          if (tid < 0 || static_cast<size_t>(tid) >= allow.size() || allow[static_cast<size_t>(tid)] == 0) return false;
          st = g->advance(st, tid);
        }
        g->allowed(st, allow);
        return allow[static_cast<size_t>(tok.data().eos)] != 0;
      };

      // Plain text reply succeeds without tool calls AND DecodeItem received the active lazy strict grammar
      backend.clear_grammar();
      {
        auto seq = tok.encode("Hello", false);
        seq.push_back(tok.data().eos);
        backend.inner.set_script(seq);
      }
      auto res_plain = api.chat(json{
          {"model", "mistral5-nano-95b"},
          {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
          {"tools", strict_tools},
          {"tool_choice", "auto"},
          {"temperature", 0},
          {"enable_thinking", false},
      }.dump());
      check(res_plain.reply.status == 200, "mistral5 strict auto: plain text reply returns 200");
      const json j_plain = json::parse(res_plain.reply.body);
      check(!j_plain["choices"][0]["message"].contains("tool_calls") &&
                j_plain["choices"][0]["message"]["content"] == "Hello",
            "mistral5 strict auto: plain text reply preserves content without tool_calls");
      const auto g_auto = backend.grammar_copy();
      check(g_auto != nullptr, "mistral5 strict auto: DecodeItem receives non-null lazy grammar");
      check(captured_grammar_accepts(g_auto, "Hello"),
            "mistral5 strict auto: lazy grammar permits plain text before [TOOL_CALLS]");
      check(captured_grammar_accepts(g_auto, "[TOOL_CALLS]fn[ARGS]{\"x\":42}"),
            "mistral5 strict auto: lazy grammar accepts valid strict tool call");
      check(captured_grammar_accepts(g_auto, "[THINK]ok[/THINK][TOOL_CALLS]fn[ARGS]{\"x\":42}"),
            "mistral5 strict auto: lazy grammar permits [THINK] before valid strict tool call");
      check(!captured_grammar_accepts(g_auto, "[TOOL_CALLS]fn[ARGS]{\"x\":\"wrong\"}"),
            "mistral5 strict auto: lazy grammar rejects wrong argument type after [TOOL_CALLS]");
      check(!captured_grammar_accepts(g_auto, "[TOOL_CALLS]fn[ARGS]{}"),
            "mistral5 strict auto: lazy grammar rejects missing required field after [TOOL_CALLS]");
      check(!captured_grammar_accepts(g_auto, "[THINK]ok[/THINK][TOOL_CALLS]fn[ARGS]{\"x\":\"bad\"}"),
            "mistral5 strict auto: lazy grammar rejects invalid strict tool call after [THINK]");

      // Valid tool call with omitted tool_choice returns 200 with exact schema-valid arguments
      {
        auto seq = tok.encode("[TOOL_CALLS]fn[ARGS]{\"x\":42}", true);
        seq.push_back(tok.data().eos);
        backend.inner.set_script(seq);
      }
      auto res_call = api.chat(json{
          {"model", "mistral5-nano-95b"},
          {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
          {"tools", strict_tools},
          {"temperature", 0},
          {"enable_thinking", false},
      }.dump());
      check(res_call.reply.status == 200, "mistral5 strict omitted tool_choice: valid tool call returns 200");
      const json j_call = json::parse(res_call.reply.body);
      check(j_call["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == "{\"x\":42}",
            "mistral5 strict omitted tool_choice: returns exact schema-valid arguments");

      // Combining response_format with strict tools under tool_choice="auto" now builds a composite union GBNF (v0.8.0),
      // while tool_choice="required" + response_format remains HTTP 400.
      {
        auto seq_j = tok.encode("{\"ok\":true}", true);
        seq_j.push_back(tok.data().eos);
        backend.inner.set_script(seq_j);
        auto res_rf = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "auto"},
            {"response_format", {{"type", "json_object"}}},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_rf.reply.status == 200, "mistral5 strict auto + response_format=json_object accepted with composite union GBNF");
        check(backend.inner.last_grammar != nullptr, "mistral5 composite union grammar attached");
        auto gr_accepts = [&](const std::string& s) {
          auto st = backend.inner.last_grammar->start();
          std::vector<uint8_t> allow(static_cast<size_t>(tok.n_vocab()), 0);
          for (int32_t tid : tok.encode(s, true)) {
            backend.inner.last_grammar->allowed(st, allow);
            if (tid < 0 || static_cast<size_t>(tid) >= allow.size() || !allow[static_cast<size_t>(tid)]) return false;
            st = backend.inner.last_grammar->advance(st, tid);
          }
          backend.inner.last_grammar->allowed(st, allow);
          return allow[static_cast<size_t>(tok.data().eos)] != 0;
        };
        check(gr_accepts("{\"ok\":true}"), "mistral5 composite union GBNF accepts valid JSON object");
        check(gr_accepts("[TOOL_CALLS]fn[ARGS]{\"x\":42}"), "mistral5 composite union GBNF accepts valid strict tool call");
        check(!gr_accepts("plain text not json"), "mistral5 composite union GBNF rejects plain text");
        check(!gr_accepts("[TOOL_CALLS]fn[ARGS]{\"x\":\"bad\"}"), "mistral5 composite union GBNF rejects schema-invalid tool call");

        auto res_rf_req = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "required"},
            {"response_format", {{"type", "json_object"}}},
            {"temperature", 0},
        }.dump());
        check(res_rf_req.reply.status == 400, "mistral5 strict required + response_format=json_object still rejected with 400");
      }

      for (const char* tc : {"auto", "required"}) {
        auto res_stop = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", tc},
            {"stop", json::array({"}"})},
            {"temperature", 0},
        }.dump());
        check(res_stop.reply.status == 400, "mistral5 strict tool_choice + stop sequence rejected with 400");
      }

      // Multi-token plain ASCII "[TOOL_CALLS]..." (WITHOUT single control token ID) must NOT be parsed as tool_calls
      {
        auto seq = tok.encode("[TOOL_CALLS]fn[ARGS]{\"x\":\"wrong\"}", /*parse_special=*/false);
        seq.push_back(tok.data().eos);
        backend.inner.set_script(seq);
        auto res_ascii = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "auto"},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_ascii.reply.status == 200, "mistral5 strict auto: multi-token ASCII [TOOL_CALLS] returns 200");
        const json ja = json::parse(res_ascii.reply.body);
        check(!ja["choices"][0]["message"].contains("tool_calls") &&
                  ja["choices"][0]["finish_reason"] == "stop",
              "mistral5 strict auto: multi-token ASCII [TOOL_CALLS] stays plain content without tool_calls");
      }

      // Truncated strict tool call (unclosed JSON, e.g. max_tokens) must NOT emit partial tool_calls (non-stream & stream)
      {
        auto seq = tok.encode("[TOOL_CALLS]fn[ARGS]{\"x\":42", /*parse_special=*/true);
        seq.push_back(tok.data().eos);
        backend.inner.set_script(seq);
        auto res_tr = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "auto"},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_tr.reply.status == 200, "mistral5 strict auto: truncated call non-stream returns 200");
        const json jtr = json::parse(res_tr.reply.body);
        check(!jtr["choices"][0]["message"].contains("tool_calls") &&
                  jtr["choices"][0]["finish_reason"] != "tool_calls",
              "mistral5 strict auto: truncated JSON never finalizes as tool_calls (non-stream)");

        backend.inner.set_script(seq);
        auto res_tr_s = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "auto"},
            {"stream", true},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_tr_s.stream != nullptr, "mistral5 strict auto: truncated call stream opens");
        bool saw_tc_delta = false;
        std::string fin_tr;
        for (;;) {
          std::string ev;
          bool timed_out = false;
          if (!res_tr_s.stream->pop(ev, 5000, timed_out)) break;
          if (ev == "[DONE]") break;
          const json cj = json::parse(ev);
          const json& ch = cj["choices"][0];
          if (ch["delta"].contains("tool_calls")) saw_tc_delta = true;
          if (!ch["finish_reason"].is_null()) fin_tr = ch["finish_reason"].get<std::string>();
        }
        check(!saw_tc_delta && fin_tr != "tool_calls",
              "mistral5 strict auto: truncated JSON never streams tool_calls delta or finish_reason=tool_calls");
      }

      // Complete strict auto tool call in streaming mode emits tool_calls delta + finish_reason="tool_calls"
      {
        auto seq = tok.encode("[TOOL_CALLS]fn[ARGS]{\"x\":42}", /*parse_special=*/true);
        seq.push_back(tok.data().eos);
        backend.inner.set_script(seq);
        auto res_ok_s = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "auto"},
            {"stream", true},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_ok_s.stream != nullptr, "mistral5 strict auto: valid call stream opens");
        std::string streamed_args, fin_ok;
        for (;;) {
          std::string ev;
          bool timed_out = false;
          if (!res_ok_s.stream->pop(ev, 5000, timed_out)) break;
          if (ev == "[DONE]") break;
          const json cj = json::parse(ev);
          const json& ch = cj["choices"][0];
          if (ch["delta"].contains("tool_calls")) {
            for (const auto& tcd : ch["delta"]["tool_calls"]) {
              if (tcd.contains("function") && tcd["function"].contains("arguments"))
                streamed_args += tcd["function"]["arguments"].get<std::string>();
            }
          }
          if (!ch["finish_reason"].is_null()) fin_ok = ch["finish_reason"].get<std::string>();
        }
        check(streamed_args == "{\"x\":42}" && fin_ok == "tool_calls",
              "mistral5 strict auto: valid streaming call emits complete arguments and finish_reason=tool_calls");
      }

      // v0.8.0: Qwen4 dialect supports lazy strict:true under tool_choice="auto" when <tool_call> trigger token exists,
      // and rejects with HTTP 400 when the trigger token is absent from vocabulary.
      static constexpr const char* kQwenTmpl =
          "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
      vx::serve::Tokenizer qtok(make_test_vocab(kQwenTmpl));
      vx::serve::ChatTemplate qtmpl(kQwenTmpl, "", "<|im_end|>");
      auto qtrie = make_trie(qtok);
      ScriptedBackend qbackend(qtok.n_vocab(), qtok.data().eos);
      vx::serve::SchedConfig qsc;
      qsc.park_slots = 0;
      qsc.max_snapshots = 0;
      vx::serve::Scheduler qsched(qbackend, qsc);
      vx::serve::ApiConfig qac;
      qac.model_id = "qwen4-test";
      qac.reuse = false;
      vx::serve::Api qapi(qsched, qtok, &qtmpl, qtrie, qac);
      {
        auto q_auto_seq = qtok.encode("<tool_call>\n<function=fn>\n<parameter=x>\n42\n</parameter>\n</function>\n</tool_call>", true);
        q_auto_seq.push_back(qtok.data().eos);
        qbackend.set_script(q_auto_seq);
        auto res_q = qapi.chat(json{
            {"model", "qwen4-test"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "auto"},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_q.reply.status == 200, "qwen4 dialect supports lazy strict:true under tool_choice=auto (200)");
        const json jq = json::parse(res_q.reply.body);
        check(jq["choices"][0]["finish_reason"] == "tool_calls" &&
                  jq["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == "{\"x\":42}",
              "qwen4 lazy strict auto parses schema-valid tool call");
      }
      {
        auto vd_notrig = make_test_vocab(kQwenTmpl);
        for (auto& t : vd_notrig.tokens) {
          if (t == "<tool_call>") t = "<unused_tc>";
        }
        vx::serve::Tokenizer nt_tok(std::move(vd_notrig));
        auto nt_trie = make_trie(nt_tok);
        ScriptedBackend nt_be(nt_tok.n_vocab(), nt_tok.data().eos);
        vx::serve::Scheduler nt_sc(nt_be, qsc);
        vx::serve::Api nt_api(nt_sc, nt_tok, &qtmpl, nt_trie, qac);
        auto res_nt = nt_api.chat(json{
            {"model", "qwen4-test"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "auto"},
            {"temperature", 0},
        }.dump());
        check(res_nt.reply.status == 400, "strict:true under tool_choice=auto returns 400 when trigger token is missing");
        nt_sc.stop();
      }

      // Qwen4 strict required streaming must hold back deltas until complete call (no partial tool_calls on truncation)
      {
        auto q_trunc = qtok.encode("<tool_call>\n<function=fn>\n<parameter=x>\n42", true);
        q_trunc.push_back(qtok.data().eos);
        qbackend.set_script(q_trunc);
        auto rq_ns = qapi.chat(json{
            {"model", "qwen4-test"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "required"},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(rq_ns.reply.status == 200, "qwen4 strict required truncated non-stream returns 200");
        const json jq_ns = json::parse(rq_ns.reply.body);
        check(!jq_ns["choices"][0]["message"].contains("tool_calls"),
              "qwen4 strict required truncated non-stream omits incomplete tool_calls");

        qbackend.set_script(q_trunc);
        auto rq_st = qapi.chat(json{
            {"model", "qwen4-test"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "required"},
            {"stream", true},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(rq_st.stream != nullptr, "qwen4 strict required truncated stream opens");
        bool q_saw_tc = false;
        std::string q_fin;
        for (;;) {
          std::string ev;
          bool to = false;
          if (!rq_st.stream->pop(ev, 5000, to)) break;
          if (ev == "[DONE]") break;
          const json cj = json::parse(ev);
          const json& ch = cj["choices"][0];
          if (ch["delta"].contains("tool_calls")) q_saw_tc = true;
          if (!ch["finish_reason"].is_null()) q_fin = ch["finish_reason"].get<std::string>();
        }
        check(!q_saw_tc && q_fin != "tool_calls",
              "qwen4 strict required truncated stream emits zero partial tool_calls deltas");

        auto q_ok = qtok.encode("<tool_call>\n<function=fn>\n<parameter=x>\n42\n</parameter>\n</function>\n</tool_call>", true);
        q_ok.push_back(qtok.data().eos);
        qbackend.set_script(q_ok);
        auto rq_ok = qapi.chat(json{
            {"model", "qwen4-test"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "required"},
            {"stream", true},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(rq_ok.stream != nullptr, "qwen4 strict required complete stream opens");
        std::string q_args, q_ok_fin;
        for (;;) {
          std::string ev;
          bool to = false;
          if (!rq_ok.stream->pop(ev, 5000, to)) break;
          if (ev == "[DONE]") break;
          const json cj = json::parse(ev);
          const json& ch = cj["choices"][0];
          if (ch["delta"].contains("tool_calls")) {
            for (const auto& tcd : ch["delta"]["tool_calls"]) {
              if (tcd.contains("function") && tcd["function"].contains("arguments"))
                q_args += tcd["function"]["arguments"].get<std::string>();
            }
          }
          if (!ch["finish_reason"].is_null()) q_ok_fin = ch["finish_reason"].get<std::string>();
        }
        check(q_args == "{\"x\":42}" && q_ok_fin == "tool_calls",
              "qwen4 strict required complete stream emits full arguments and finish_reason=tool_calls");
      }
      qsched.stop();

      // Selecting a non-strict function B when sibling A is strict:true must allow stop sequences (no false 400)
      {
        const json mixed_tools = json::array({
            strict_tools[0],
            json{{"type", "function"},
                 {"function",
                  {{"name", "fn_non_strict"},
                   {"strict", false},
                   {"parameters", {{"type", "object"}, {"properties", {{"y", {{"type", "string"}}}}}}}}}},
        });
        auto seq_b = tok.encode("[TOOL_CALLS]fn_non_strict[ARGS]{\"y\":\"ok\"}", true);
        seq_b.push_back(tok.data().eos);
        backend.inner.set_script(seq_b);
        auto res_b = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", mixed_tools},
            {"tool_choice", {{"type", "function"}, {"function", {{"name", "fn_non_strict"}}}}},
            {"stop", json::array({"END"})},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_b.reply.status == 200,
              "selecting non-strict function B with stop sequence succeeds even when sibling A is strict:true");

        auto res_a = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", mixed_tools},
            {"tool_choice", {{"type", "function"}, {"function", {{"name", "fn"}}}}},
            {"stop", json::array({"END"})},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_a.reply.status == 400,
              "selecting strict function A with stop sequence is still rejected with 400");
      }

      // Prefilled [THINK] + strict tool_choice="required": multi-token ASCII "[/THINK][TOOL_CALLS]..." must NOT exit reasoning
      {
        static constexpr const char* kPrefillThinkTmpl =
            "{{- bos_token }}"
            "{% for message in messages %}"
            "{% if message['role'] == 'user' %}[INST]{{ message['content'] }}[/INST]"
            "{% elif message['role'] == 'assistant' %}{{ message['content'] }}{{ eos_token }}"
            "{% endif %}"
            "{% endfor %}"
            "{% if add_generation_prompt %}[THINK]{% endif %}";
        vx::serve::Tokenizer ptok(make_mistral_test_vocab("tekken-num3", kPrefillThinkTmpl, true));
        vx::serve::ChatTemplate ptmpl(kPrefillThinkTmpl, "<s>", "</s>");
        auto ptrie = make_trie(ptok);
        ScriptedBackend pbackend(ptok.n_vocab(), ptok.data().eos);
        vx::serve::SchedConfig psc;
        psc.park_slots = 0;
        psc.max_snapshots = 0;
        vx::serve::Scheduler psched(pbackend, psc);
        vx::serve::ApiConfig pac;
        pac.model_id = "mistral5-think";
        pac.thinking_default = true;
        pac.reuse = false;
        vx::serve::Api papi(psched, ptok, &ptmpl, ptrie, pac);

        // Multi-token ASCII (parse_special=false) does NOT trigger think_end token ID -> stays in reasoning, zero tool_calls
        auto bad_seq = ptok.encode("[/THINK][TOOL_CALLS]fn[ARGS]{\"x\":\"wrong\"}", /*parse_special=*/false);
        bad_seq.push_back(ptok.data().eos);
        pbackend.set_script(bad_seq);
        auto res_spoof = papi.chat(json{
            {"model", "mistral5-think"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "required"},
            {"temperature", 0},
        }.dump());
        check(res_spoof.reply.status == 200, "prefilled [THINK] strict required ASCII spoof returns 200");
        const json jsp = json::parse(res_spoof.reply.body);
        check(!jsp["choices"][0]["message"].contains("tool_calls") &&
                  jsp["choices"][0]["finish_reason"] != "tool_calls",
              "prefilled [THINK] strict required ignores multi-token ASCII [/THINK] and registers zero tool_calls");

        // Real single control token [/THINK] triggers grammar + reasoning end -> valid strict tool call emitted
        auto good_seq = ptok.encode("thought[/THINK][TOOL_CALLS]fn[ARGS]{\"x\":42}", /*parse_special=*/true);
        good_seq.push_back(ptok.data().eos);
        pbackend.set_script(good_seq);
        auto res_ok_th = papi.chat(json{
            {"model", "mistral5-think"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "required"},
            {"temperature", 0},
        }.dump());
        check(res_ok_th.reply.status == 200, "prefilled [THINK] strict required real [/THINK] token returns 200");
        const json jok = json::parse(res_ok_th.reply.body);
        check(jok["choices"][0]["message"]["reasoning_content"] == "thought" &&
                  jok["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == "{\"x\":42}" &&
                  jok["choices"][0]["finish_reason"] == "tool_calls",
              "prefilled [THINK] strict required real [/THINK] token parses reasoning + schema-valid tool_calls");
        psched.stop();
      }
    }
  }

  // 2g) AmpereXceed logprobs parity on Mistral 5 chat endpoint & HTTP 400 on vision image without vision backend
  {
    auto seq = tok.encode("Hello", false);
    seq.push_back(tok.data().eos);
    backend.inner.set_script(seq);
    auto res_lp = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"temperature", 0},
        {"logprobs", true},
        {"top_logprobs", 2},
    }.dump());
    check(res_lp.reply.status == 200, "mistral5 chat with logprobs returns 200");
    const json jlp = json::parse(res_lp.reply.body);
    check(jlp["choices"][0].contains("logprobs") && jlp["choices"][0]["logprobs"]["content"].is_array() &&
              !jlp["choices"][0]["logprobs"]["content"].empty(),
          "mistral5 chat emits OpenAI logprobs payload cleanly");

    auto res_img = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"},
                                       {"content", json::array({json{{"type", "image_url"},
                                                                     {"image_url", {{"url", "data:image/png;base64,AAAA"}}}}})}}})},
        {"temperature", 0},
    }.dump());
    check(res_img.reply.status == 400, "mistral5 chat rejects image_url cleanly with 400 when vision backend is absent");

    // Per-request vx_ko_en_penalty rejected with HTTP 400 when backend sets supports_ko_en_penalty=false
    backend.inner.bi.supports_ko_en_penalty = false;
    auto res_kp_force = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"vx_ko_en_penalty", "force:3.0"},
        {"temperature", 0},
    }.dump());
    check(res_kp_force.reply.status == 400, "mistral5 chat rejects active vx_ko_en_penalty='force:3.0' with 400");
    auto res_kp_num = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"vx_ko_en_penalty", 1.5},
        {"temperature", 0},
    }.dump());
    check(res_kp_num.reply.status == 400, "mistral5 chat rejects active vx_ko_en_penalty=1.5 with 400");
    auto res_kp_flag = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"vx_ko_en_penalty_force", true},
        {"temperature", 0},
    }.dump());
    check(res_kp_flag.reply.status == 400, "mistral5 chat rejects vx_ko_en_penalty_force=true with 400");
    backend.inner.set_script(seq);
    auto res_kp_zero = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"vx_ko_en_penalty", 0.0},
        {"temperature", 0},
    }.dump());
    check(res_kp_zero.reply.status == 200, "mistral5 chat allows disabled vx_ko_en_penalty=0.0");
    backend.inner.set_script(seq);
    auto res_kp_str0 = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"vx_ko_en_penalty", "0.0"},
        {"temperature", 0},
    }.dump());
    check(res_kp_str0.reply.status == 200, "mistral5 chat allows disabled vx_ko_en_penalty='0.0'");
  }

  sched.stop();

  // 3) Reproducible mode batch invariance: stochastic (T > 0) requests stay on plain 1-token decode
  //    even when explicit --draft 1 is configured and concurrency exceeds max_rows.
  {
    struct InspectReproBackend final : public vx::serve::Backend {
      std::unique_ptr<vx::serve::Backend> inner;
      std::atomic<int> max_seen_draft_nodes{0};
      explicit InspectReproBackend(const vx::serve::MockConfig& mc) : inner(vx::serve::make_mock_backend(mc)) {}
      const vx::serve::BackendInfo& info() const override { return inner->info(); }
      int open() override { return inner->open(); }
      void close(int slot) override { inner->close(slot); }
      int position(int slot) const override { return inner->position(slot); }
      void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
      void decode(std::vector<vx::serve::DecodeItem>& items) override {
        for (const auto& it : items) {
          int cur = max_seen_draft_nodes.load();
          while (it.policy.max_nodes > cur && !max_seen_draft_nodes.compare_exchange_weak(cur, it.policy.max_nodes)) {}
        }
        inner->decode(items);
      }
      vx::serve::BackendStats stats() const override { return inner->stats(); }
    };
    struct CollectSink final : public vx::serve::Sink {
      std::mutex mu;
      std::condition_variable cv;
      bool done = false;
      std::vector<int32_t> tokens;
      bool on_tokens(const int32_t* t, size_t n) override {
        std::lock_guard lk(mu);
        tokens.insert(tokens.end(), t, t + n);
        return true;
      }
      void on_done(vx::serve::Finish, const vx::serve::Usage&, const std::string&) override {
        std::lock_guard lk(mu);
        done = true;
        cv.notify_all();
      }
      bool cancelled() const override { return false; }
      void wait() {
        std::unique_lock lk(mu);
        cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
      }
    };

    auto run_batch = [&](int n_req, int& max_draft_seen) -> std::vector<int32_t> {
      vx::serve::MockConfig mc;
      mc.n_vocab = 64;
      mc.eos = {1};
      mc.max_slots = 6;
      mc.max_context = 128;
      mc.max_rows = 4;
      mc.salt = 2026;
      InspectReproBackend rb(mc);
      vx::serve::SchedConfig rsc;
      rsc.reproducible = true;
      rsc.draft_explicit = true;
      rsc.policy.max_nodes = 1;
      rsc.policy.max_depth = 1;
      rsc.park_slots = 0;
      rsc.max_snapshots = 0;
      vx::serve::Scheduler rsched(rb, rsc);
      std::vector<std::shared_ptr<CollectSink>> sinks;
      for (int i = 0; i < n_req; ++i) {
        auto sk = std::make_shared<CollectSink>();
        vx::serve::GenRequest req;
        req.prompt = {5, 6, 7, 8};
        req.max_tokens = 12;
        req.draft_nodes = 1;
        req.sampler.temperature = 0.7f;
        req.seed = 3;
        req.reuse = false;
        req.sink = sk;
        sinks.push_back(sk);
        rsched.submit(std::move(req));
      }
      for (auto& sk : sinks) {
        sk->wait();
        check(sk->done, "reproducible stochastic batch: request completed");
      }
      max_draft_seen = rb.max_seen_draft_nodes.load();
      std::vector<int32_t> first_toks = sinks[0]->tokens;
      for (int i = 1; i < n_req; ++i) {
        check(sinks[i]->tokens == first_toks, "reproducible stochastic batch: all identical peers match bit-identically");
      }
      rsched.stop();
      return first_toks;
    };

    int d1 = -1, d5 = -1;
    const auto out_n1 = run_batch(1, d1);
    const auto out_n5 = run_batch(5, d5);
    check(d1 == 0 && d5 == 0,
          "reproducible stochastic batch: explicit --draft 1 stays on plain 1-token decode (max_nodes==0) for N=1 and N=5");
    check(out_n1 == out_n5 && !out_n1.empty(),
          "reproducible stochastic batch: N=1 and N=5 (max_rows=4, T=0.7, seed=3) produce bit-identical tokens");
  }
}

void test_configurable_http_limits() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);
  ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
  vx::serve::SchedConfig sc;
  vx::serve::Scheduler sched(backend, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "test-model";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  vx::serve::HttpConfig hc;
  check(hc.write_timeout_s == 600 && hc.payload_max_mib == 64,
        "HttpConfig defaults preserve 600s write timeout and 64 MiB payload limit");
  hc.host = "127.0.0.1";
  hc.port = 0;
  hc.write_timeout_s = 1200;
  hc.payload_max_mib = 1;
  vx::serve::HttpServer svr(api, hc);
  svr.start();

  httplib::Client cli("127.0.0.1", svr.port());
  {
    auto ok = cli.Get("/");
    check(ok && ok->status == 200, "HttpServer starts and responds with custom write_timeout_s/payload_max_mib");
  }
  {
    std::string big_body(static_cast<size_t>(1u << 20) + 1024u, 'x');
    auto r = cli.Post("/v1/chat/completions", big_body, "application/json");
    check(r && r->status == 413, "HttpServer rejects request exceeding configured payload_max_mib (1 MiB) with 413");
  }
  svr.stop();
  sched.stop();
}

void test_v061_cross_audit_regressions() {
  // 1) [P1-A1] ProseTable::from_tokens recognizes Mistral 5 [THINK]/[/THINK] and JSON braces for FITQ models
  {
    const std::vector<std::string> toks = {"hello", "[THINK]", "[/THINK]", "{", "}", "world"};
    auto pt = vx::spec::ProseTable::from_tokens(
        toks.size(),
        [&](size_t i) -> std::string_view { return toks[i]; },
        [&](size_t i) -> bool { return i == 1 || i == 2; });
    check(pt != nullptr && pt->think_tag[1] == 1 && pt->think_tag[2] == 2 && pt->br[3] == 1 && pt->br[4] == -1,
          "v0.6.1 P1-A1: ProseTable::from_tokens classifies [THINK]/[/THINK] and JSON braces");
    vx::spec::ProseState ps(pt);
    ps.push(1);  // [THINK]
    check(ps.domain(false) == vx::spec::RelaxDomain::Reasoning &&
              vx::spec::domain_relax_threshold(ps.domain(false), 0.30f, 0.10f) == 0.f,
          "v0.6.1 P1-A1: inside [THINK] forces strictly lossless Reasoning domain (R=0)");
    ps.push(2);  // [/THINK]
    ps.push(3);  // {
    check(ps.domain(false) == vx::spec::RelaxDomain::Json &&
              vx::spec::domain_relax_threshold(ps.domain(false), 0.30f, 0.10f) == 0.f,
          "v0.6.1 P1-A1: inside JSON braces forces strictly lossless Json domain (R=0)");
  }

  // 2) [P1-A2] Lazy [TOOL_CALLS] GBNF stays dormant inside [THINK]...[/THINK] and activates only after [/THINK]
  {
    const std::vector<std::string> gtoks = {"<eos>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "{", "}", "\"", "a", ":", "1"};
    auto gtrie = vx::serve::build_vocab_trie(gtoks, {0, 1, 2, 3});
    vx::serve::GrammarSpec spec;
    spec.gbnf = "root ::= \"{\" \"\\\"a\\\"\" \":\" \"1\" \"}\"";
    spec.trigger = 3;         // [TOOL_CALLS]
    spec.think_open = 1;      // [THINK]
    spec.think_close = 2;     // [/THINK]
    spec.start_in_think = true;
    spec.end_tokens = {0};
    auto g = vx::serve::make_grammar(spec, gtrie);
    uint64_t st = g->start();
    // Emit [TOOL_CALLS] inside [THINK]: must stay waiting-in-think and still allow [/THINK]
    st = g->advance(st, 3);
    std::vector<uint8_t> mask;
    g->allowed(st, mask);
    check(mask.size() == gtoks.size() && mask[2] == 1 && mask[7] == 1,
          "v0.6.1 P1-A2: [TOOL_CALLS] inside [THINK] does not prematurely activate strict grammar");
    // Emit [/THINK], then [TOOL_CALLS]: now strict grammar activates and requires '{' (token 4)
    st = g->advance(st, 2);
    st = g->advance(st, 3);
    g->allowed(st, mask);
    check(mask.size() == gtoks.size() && mask[4] == 1 && mask[7] == 0,
          "v0.6.1 P1-A2: [TOOL_CALLS] after [/THINK] activates strict grammar");
  }

  // 3) [P1-A5 / P1-A7] tool_choice:"none" omits tools, empty arguments:"" replays cleanly, Ollama keeps tool_calls[].id
  {
    static constexpr const char* kTmpl =
        "{% for m in messages %}{{ m['role'] }}:{{ m['content'] }}"
        "{% if m.get('tool_calls') %}{% for tc in m['tool_calls'] %}[TC:{{ tc['id'] }}:{{ tc['function']['name'] }}:{{ tc['function']['arguments'] }}]{% endfor %}{% endif %}\n"
        "{% endfor %}{% if tools %}TOOLS_PRESENT{% endif %}";
    vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
    vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
    auto trie = make_trie(tok);
    ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(backend, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "m-test";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    // 3a) tool_choice: "none" must not inject tools into the rendered template
    const std::string req_none =
        R"({"model":"m-test","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"tool_choice":"none","max_tokens":2,"temperature":0})";
    auto r_none = api.chat(req_none);
    check(!r_none.stream && r_none.reply.status == 200, "v0.6.1 P1-A5: tool_choice=none returns 200");
    const std::string rendered_none = tok.decode(backend.last_prompt);
    check(rendered_none.find("TOOLS_PRESENT") == std::string::npos,
          "v0.6.1 P1-A5: tool_choice=none suppresses tool definitions in rendered prompt");

    // 3b) Assistant message with empty string arguments "" is accepted (normalized to "{}")
    const std::string req_empty_args =
        R"({"model":"m-test","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_custom_42","type":"function","function":{"name":"ping","arguments":""}}]},{"role":"tool","tool_call_id":"call_custom_42","content":"ok"}],"max_tokens":2,"temperature":0})";
    auto r_ea = api.chat(req_empty_args);
    check(!r_ea.stream && r_ea.reply.status == 200,
          "v0.6.1 P1-A7: multi-turn assistant tool_call with empty arguments string succeeds");

    // 3c) Ollama chat preserves existing tool_calls[].id on multi-turn replay
    const std::string req_oll =
        R"({"model":"m-test","stream":false,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"","tool_calls":[{"id":"orig_id_99","function":{"name":"ping","arguments":{}}}]},{"role":"tool","tool_call_id":"orig_id_99","content":"ok"}]})";
    auto r_oll = vx::serve::ollama_chat(api, req_oll, "m-test");
    check(!r_oll.stream && r_oll.reply.status == 200, "v0.6.1 P1-A7: Ollama multi-turn with tool_calls[].id returns 200");
    const std::string rendered_oll = tok.decode(backend.last_prompt);
    check(rendered_oll.find("orig_id_99") != std::string::npos,
          "v0.6.1 P1-A7: Ollama chat preserves existing tool_calls[].id instead of overwriting with call_0");

    // 3d) [P0-4] HttpServer::begin_shutdown + JSON-escaped swap exception
    vx::serve::HttpConfig hc;
    hc.host = "127.0.0.1";
    hc.port = 0;
    vx::serve::HttpServer svr(api, hc);
    svr.set_swap_handler([](const std::string&, std::function<void(vx::serve::Api*)>) -> vx::serve::HttpReply {
      throw std::runtime_error("quoted \"err\"\nline2");
    });
    svr.start();
    httplib::Client cli("127.0.0.1", svr.port());
    auto r_sw_err = cli.Post("/v1/models/swap", R"({"model":"x"})", "application/json");
    check(r_sw_err && r_sw_err->status == 500, "v0.6.1 P0-4/P1-C7: swap throw returns 500");
    bool valid_err_json = false;
    try {
      const json ej = json::parse(r_sw_err->body);
      valid_err_json = ej.contains("error") && ej["error"]["message"].get<std::string>().find("quoted \"err\"") != std::string::npos;
    } catch (...) {}
    check(valid_err_json, "v0.6.1 P0-4/P1-C7: swap exception message is properly JSON-escaped");
    svr.begin_shutdown([&]() { sched.stop(); });
    svr.stop();
  }

  // 4) [P1-C8] Sampler O(W) penalties with penalty_last_n=-1 & restrict_to zero-mass guard (no NaN)
  {
    vx::spec::SamplerConfig sc;
    sc.repeat_penalty = 1.25f;
    sc.presence_penalty = 0.2f;
    sc.frequency_penalty = 0.1f;
    sc.penalty_last_n = -1;
    sc.dry_multiplier = 0.8f;
    sc.dry_base = 1.75f;
    sc.dry_allowed_length = 2;
    vx::spec::SamplerState st;
    st.base = std::make_shared<std::vector<int32_t>>();
    st.base->reserve(4096);
    for (int i = 0; i < 4096; ++i) st.base->push_back(i % 256);
    st.nbase = st.base->size();
    std::vector<float> z(512, 2.0f);
    vx::spec::apply_mask_and_penalties(z, sc, st);
    // Token 0 appears 16 times in [0..4095]: 2.0/1.25 - 16*0.1 - 0.2 = -0.2 (plus DRY if suffix repeats)
    check(std::isfinite(z[0]) && z[0] < z[300] && std::fabs(z[300] - 2.0f) < 1e-6f,
          "v0.6.1 P1-C8: O(W) repeat/frequency/presence/DRY penalties compute finite exact deltas");

    vx::spec::Dist d;
    d.tok = {1, 2};
    d.p = {0.5, 0.5};
    std::vector<uint8_t> keep(10, 0);
    const vx::spec::Dist empty_r = vx::spec::restrict_to(d, keep);
    check(empty_r.empty(), "v0.6.1 P1-C8: restrict_to with zero kept mass returns empty Dist without NaN");
  }

  // 5) [Codex R1-P1 #2] XML tool-call parser preserves inner `</function>` / `</tool_call>` payloads
  //    in non-streaming, chunked SSE streaming, non-string JSON params, and strict mode, while still
  //    recovering genuine missing `</parameter>` at EOF or before a subsequent `<tool_call>`.
  {
    static constexpr const char* kTmpl =
        "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
    vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
    auto trie = make_trie(tok);
    ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(backend, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "qwen4-xml-test";
    ac.thinking_default = false;
    ac.reuse = false;
    ac.share_system_prompt = false;
    ac.temperature = 0.f;
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const json tools = json::array({json{
        {"type", "function"},
        {"function",
         {{"name", "write_file"},
          {"description", "Write a file"},
          {"parameters",
           {{"type", "object"},
            {"properties",
             {{"body", {{"type", "string"}}},
              {"path", {{"type", "string"}}},
              {"meta", {{"type", "object"}}},
              {"count", {{"type", "integer"}}}}},
            {"required", json::array({"body"})}}}}}}});

    // 5a) Valid XML containing inner `<function>run</function>` followed by another parameter (non-streaming + SSE streaming)
    const std::string xml_with_fn =
        "<tool_call>\n<function=write_file>\n"
        "<parameter=body>\n<root><function>run</function></root>\n</parameter>\n"
        "<parameter=path>\na.xml\n</parameter>\n"
        "<parameter=meta>\n{\"xml\":\"<function>run</function>\"}\n</parameter>\n"
        "</function>\n</tool_call>";
    auto toks_5a = tok.encode(xml_with_fn, true);
    toks_5a.push_back(tok.data().eos);

    const json req_ns = {
        {"model", "qwen4-xml-test"},
        {"messages", json::array({json{{"role", "user"}, {"content", "write xml"}}})},
        {"tools", tools},
        {"temperature", 0},
        {"stream", false},
    };
    backend.set_script(toks_5a);
    auto res_ns = api.chat(req_ns.dump());
    check(res_ns.reply.status == 200, "R1-P1 #2: non-stream XML with inner </function> status 200");
    const json j_ns = json::parse(res_ns.reply.body);
    check(j_ns["choices"][0]["finish_reason"] == "tool_calls", "R1-P1 #2: non-stream finish_reason tool_calls");
    const json args_ns = json::parse(j_ns["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>());
    check(args_ns["body"] == "<root><function>run</function></root>",
          "R1-P1 #2: non-stream preserves inner </function> inside string parameter");
    check(args_ns["path"] == "a.xml", "R1-P1 #2: non-stream preserves subsequent parameter after inner </function>");
    check(args_ns["meta"]["xml"] == "<function>run</function>",
          "R1-P1 #2: non-stream preserves inner </function> inside non-string JSON parameter");

    // 1-byte-per-token incremental SSE streaming check (make_test_vocab tokenizes byte-by-byte)
    backend.set_script(toks_5a);
    json req_st = req_ns;
    req_st["stream"] = true;
    auto res_st = api.chat(req_st.dump());
    check(res_st.stream != nullptr, "R1-P1 #2: stream returns EventQueue");
    std::string st_args;
    for (;;) {
      std::string ev;
      bool to = false;
      if (!res_st.stream->pop(ev, 5000, to)) { check(!to, "R1-P1 #2: stream timed out"); break; }
      if (ev == "[DONE]") break;
      const json c = json::parse(ev);
      if (!c.contains("choices") || c["choices"].empty()) continue;
      const json& dl = c["choices"][0]["delta"];
      if (dl.contains("tool_calls") && dl["tool_calls"].is_array() && !dl["tool_calls"].empty()) {
        const json& fn = dl["tool_calls"][0]["function"];
        if (fn.contains("arguments") && fn["arguments"].is_string()) st_args += fn["arguments"].get<std::string>();
      }
    }
    const json args_st = json::parse(st_args);
    check(args_st == args_ns, "R1-P1 #2: byte-chunked SSE streaming matches non-streaming XML payload identically");

    // 5b) Nested `<tool_call><function=a></function></tool_call>` inside `<parameter=body>...</parameter>`
    const std::string xml_nested_tc =
        "<tool_call>\n<function=write_file>\n"
        "<parameter=body>\nExample:\n<tool_call><function=a></function></tool_call>\nEnd.\n</parameter>\n"
        "</function>\n</tool_call>";
    auto toks_5b = tok.encode(xml_nested_tc, true);
    toks_5b.push_back(tok.data().eos);
    backend.set_script(toks_5b);
    auto res_5b = api.chat(req_ns.dump());
    check(res_5b.reply.status == 200, "R1-P1 #2: nested <tool_call>...</tool_call> inside param status 200");
    const json args_5b = json::parse(
        json::parse(res_5b.reply.body)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>());
    check(args_5b["body"] == "Example:\n<tool_call><function=a></function></tool_call>\nEnd.",
          "R1-P1 #2: nested </function></tool_call> inside valid parameter preserved verbatim");

    // 5c) Missing `</parameter>` before `</function></tool_call>` at EOS recovers cleanly in non-strict mode
    const std::string xml_missing_close =
        "<tool_call>\n<function=write_file>\n"
        "<parameter=body>\nhello world\n</function>\n</tool_call>";
    auto toks_5c = tok.encode(xml_missing_close, true);
    toks_5c.push_back(tok.data().eos);
    backend.set_script(toks_5c);
    auto res_5c = api.chat(req_ns.dump());
    check(res_5c.reply.status == 200, "R1-P1 #2: missing </parameter> at EOS status 200");
    const json args_5c = json::parse(
        json::parse(res_5c.reply.body)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>());
    check(args_5c["body"] == "hello world", "R1-P1 #2: missing </parameter> at EOS strips trailing </function></tool_call>");

    // 5d) Missing `</parameter>` between two consecutive tool calls recovers BOTH calls cleanly
    const std::string xml_two_calls =
        "<tool_call>\n<function=write_file>\n<parameter=body>\nfirst\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=write_file>\n<parameter=body>\nsecond\n</parameter>\n</function>\n</tool_call>";
    auto toks_5d = tok.encode(xml_two_calls, true);
    toks_5d.push_back(tok.data().eos);
    backend.set_script(toks_5d);
    auto res_5d = api.chat(req_ns.dump());
    const json tcs_5d = json::parse(res_5d.reply.body)["choices"][0]["message"]["tool_calls"];
    check(tcs_5d.is_array() && tcs_5d.size() == 2 &&
              json::parse(tcs_5d[0]["function"]["arguments"].get<std::string>())["body"] == "first" &&
              json::parse(tcs_5d[1]["function"]["arguments"].get<std::string>())["body"] == "second",
          "R1-P1 #2: missing </parameter> before next <tool_call> recovers both calls cleanly");

    // 5e) Strict mode preserves inner </function> when </parameter> is present, and drops missing </parameter>
    json strict_tools = tools;
    strict_tools[0]["function"]["strict"] = true;
    json req_strict = req_ns;
    req_strict["tools"] = strict_tools;
    req_strict["tool_choice"] = "required";
    backend.set_script(toks_5a);
    auto res_5e_ok = api.chat(req_strict.dump());
    check(res_5e_ok.reply.status == 200, "R1-P1 #2: strict tool mode valid XML status 200");
    const json args_5e = json::parse(
        json::parse(res_5e_ok.reply.body)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>());
    check(args_5e["body"] == "<root><function>run</function></root>",
          "R1-P1 #2: strict tool mode preserves inner </function> inside valid </parameter>");

    backend.set_script(toks_5c);
    auto res_5e_drop = api.chat(req_strict.dump());
    check(res_5e_drop.reply.status == 200, "R1-P1 #2: strict missing </parameter> returns 200 without crashing");
    const json j_5e_drop = json::parse(res_5e_drop.reply.body);
    check(!j_5e_drop["choices"][0]["message"].contains("tool_calls") &&
              j_5e_drop["choices"][0]["finish_reason"] != "tool_calls",
          "R1-P1 #2: strict mode drops tool call with missing </parameter> instead of recovering");

    // 5f) Non-string parameter with missing </parameter> at EOS recovers cleanly in non-strict mode
    const std::string xml_nonstring_eof =
        "<tool_call>\n<function=write_file>\n<parameter=count>\n7\n</function>\n</tool_call>";
    auto toks_5f = tok.encode(xml_nonstring_eof, true);
    toks_5f.push_back(tok.data().eos);
    backend.set_script(toks_5f);
    auto res_5f = api.chat(req_ns.dump());
    const json args_5f = json::parse(
        json::parse(res_5f.reply.body)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>());
    check(args_5f["count"] == 7, "R1-P1 #2: non-string parameter with missing </parameter> recovers cleanly at EOS");

    sched.stop();
  }

  // 6) [Codex R1-P1 #3] Plain-text requests with identical system prompt populate shared_prefix & reuse snapshots
  {
    static constexpr const char* kTmpl =
        "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
    vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
    auto trie = make_trie(tok);
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.max_slots = 4;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.salt = 0x6103ULL;
    auto backend = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.radix_cache = false;
    sc.park_slots = 0;
    sc.max_snapshots = 4;
    sc.min_reuse_tokens = 4;
    vx::serve::Scheduler sched(*backend, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "plain-reuse-test";
    ac.thinking_default = false;
    ac.reuse = true;
    ac.share_system_prompt = true;
    ac.temperature = 0.f;
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const std::string sys_text = "You are a concise system assistant following fixed policy rules.";
    const std::string r1_body = json{
        {"model", "plain-reuse-test"},
        {"messages", json::array({json{{"role", "system"}, {"content", sys_text}},
                                  json{{"role", "user"}, {"content", "alpha question"}}})},
        {"max_tokens", 2},
        {"temperature", 0},
        {"stream", false},
    }.dump();
    const std::string r2_body = json{
        {"model", "plain-reuse-test"},
        {"messages", json::array({json{{"role", "system"}, {"content", sys_text}},
                                  json{{"role", "user"}, {"content", "beta completely different"}}})},
        {"max_tokens", 2},
        {"temperature", 0},
        {"stream", false},
    }.dump();
    auto r1 = api.chat(r1_body);
    check(r1.reply.status == 200, "R1-P1 #3: first plain-text chat succeeds");
    check(sched.stats().snapshots >= 1,
          "R1-P1 #3: first plain-text request snapshots shared system prompt (img_pfx empty regression)");
    auto r2 = api.chat(r2_body);
    check(r2.reply.status == 200, "R1-P1 #3: second plain-text chat succeeds");
    check(r2.reused_tokens && r2.reused_tokens->load() > 0,
          "R1-P1 #3: second plain-text request reuses shared system prompt tokens");
    sched.stop();
  }

  // 7) [Codex R1-P1 #4 & #5] validate_swap_path accepts FITQ model directories & enforces --swap-dir containment
  {
    namespace fs = std::filesystem;
    const fs::path base = fs::temp_directory_path() / "vx_test_v061_swap_path";
    const fs::path root = base / "allowed";
    const fs::path outside = base / "outside";
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(root / "fitq_ok", ec);
    fs::create_directories(root / "fitq_empty", ec);
    fs::create_directories(root / "fitq_two", ec);
    fs::create_directories(root / "dflash_ok", ec);
    fs::create_directories(root / "dflash_incomplete", ec);
    fs::create_directories(outside / "fitq_out", ec);
    fs::create_directories(outside / "dflash_out", ec);

    auto touch = [](const fs::path& p) {
      std::ofstream f(p, std::ios::binary | std::ios::trunc);
      f << "FITQ";
    };
    touch(root / "model.gguf");
    touch(root / "fitq_ok" / "model.fitq");
    touch(root / "fitq_two" / "a.fitq");
    touch(root / "fitq_two" / "b.fitq");
    touch(root / "dflash_ok" / "config.json");
    touch(root / "dflash_ok" / "model.safetensors");
    touch(root / "dflash_incomplete" / "config.json");
    touch(outside / "escape.gguf");
    touch(outside / "fitq_out" / "model.fitq");
    touch(outside / "dflash_out" / "config.json");
    touch(outside / "dflash_out" / "model.safetensors");

    std::string err;
    check(vx::serve::validate_swap_path((root / "model.gguf").string(), "model", root, true, true, err),
          "R1-P1 #4: regular GGUF inside --swap-dir accepted");
    check(vx::serve::validate_swap_path((root / "fitq_ok").string(), "model", root, true, true, err),
          "R1-P1 #4: FITQ model directory inside --swap-dir accepted for model");
    check(vx::serve::validate_swap_path((root / "fitq_ok").string(), "model", {}, true, true, err),
          "R1-P1 #4: FITQ model directory accepted without --swap-dir");
    check(!vx::serve::validate_swap_path((root / "fitq_ok").string(), "lora", root, true, false, err),
          "R1-P1 #4: FITQ directory rejected for lora (regular file only)");
    check(!vx::serve::validate_swap_path((root / "fitq_ok").string(), "drafter", {}, true, false, err),
          "R1-P1 #4: FITQ directory rejected for drafter (regular file only)");
    check(!vx::serve::validate_swap_path((root / "fitq_empty").string(), "model", root, true, true, err),
          "R1-P1 #4: empty directory rejected for model");
    check(!vx::serve::validate_swap_path((root / "fitq_two").string(), "model", root, true, true, err),
          "R1-P1 #4: ambiguous 2-.fitq directory rejected for model");
    check(!vx::serve::validate_swap_path((outside / "escape.gguf").string(), "model", root, true, true, err) &&
              err.find("escapes") != std::string::npos,
          "R1-P1 #5: outside GGUF rejected by --swap-dir");
    check(!vx::serve::validate_swap_path((outside / "fitq_out").string(), "model", root, true, true, err) &&
              err.find("escapes") != std::string::npos,
          "R1-P1 #5: outside FITQ directory rejected by --swap-dir");
    // [Codex R2 P1-4] Official HF SafeTensors DFlash directory swap validation + --swap-dir containment
    check(vx::serve::validate_swap_path((root / "dflash_ok").string(), "drafter", root, true, false, err, true),
          "R2-P1 #4: HF SafeTensors DFlash directory inside --swap-dir accepted for drafter");
    check(vx::serve::validate_swap_path((root / "dflash_ok").string(), "drafter", {}, true, false, err, true),
          "R2-P1 #4: HF SafeTensors DFlash directory accepted for drafter without --swap-dir");
    check(!vx::serve::validate_swap_path((root / "dflash_incomplete").string(), "drafter", root, true, false, err, true),
          "R2-P1 #4: directory missing model.safetensors rejected for drafter");
    check(!vx::serve::validate_swap_path((root / "fitq_ok").string(), "drafter", root, true, false, err, true),
          "R2-P1 #4: FITQ directory without config.json+model.safetensors rejected for drafter");
    check(!vx::serve::validate_swap_path((outside / "dflash_out").string(), "drafter", root, true, false, err, true) &&
              err.find("escapes") != std::string::npos,
          "R2-P1 #4: outside HF SafeTensors DFlash directory rejected by --swap-dir");

    fs::remove_all(base, ec);
  }

  // 8) [Codex R1-P1 #6] publish(nullptr) drains in-flight POST /v1/lora before swap snapshots prev_lora
  {
    struct SlowLoraBackend final : public vx::serve::Backend {
      std::unique_ptr<vx::serve::Backend> inner;
      std::atomic<float> scale{1.0f};
      std::mutex gate_mu;
      std::condition_variable gate_cv;
      bool lora_entered = false;
      bool allow_lora_finish = false;
      explicit SlowLoraBackend(const vx::serve::MockConfig& mc) : inner(vx::serve::make_mock_backend(mc)) {}
      const vx::serve::BackendInfo& info() const override { return inner->info(); }
      int open() override { return inner->open(); }
      void close(int slot) override { inner->close(slot); }
      int position(int slot) const override { return inner->position(slot); }
      void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
      void decode(std::vector<vx::serve::DecodeItem>& items) override { inner->decode(items); }
      vx::serve::BackendStats stats() const override { return inner->stats(); }
      std::vector<vx::serve::LoraAdapterState> lora_adapters_state() const override {
        return {vx::serve::LoraAdapterState{"a0", "", scale.load(), 16.0f, 4}};
      }
      std::string lora_json() const override { return R"({"adapters":[{"index":0,"name":"a0"}]})"; }
      bool set_lora_scale(const std::string& id, float s) override {
        if (id != "0" && id != "a0") return false;
        {
          std::unique_lock lk(gate_mu);
          lora_entered = true;
          gate_cv.notify_all();
          gate_cv.wait_for(lk, std::chrono::seconds(5), [&] { return allow_lora_finish; });
        }
        scale.store(s);
        return true;
      }
    };

    static constexpr const char* kTmpl =
        "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
    vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
    auto trie = make_trie(tok);
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.max_slots = 2;
    mc.max_context = 128;
    mc.max_rows = 2;
    mc.salt = 0x6106ULL;
    SlowLoraBackend backend(mc);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(backend, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "lora-race-test";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    vx::serve::HttpConfig hc;
    hc.host = "127.0.0.1";
    hc.port = 0;
    vx::serve::HttpServer svr(api, hc);
    float snap_after_drain = -1.f;
    svr.set_swap_handler([&](const std::string&, std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
      publish(nullptr);
      const auto st = sched.lora_adapters_state();
      if (!st.empty()) snap_after_drain = st[0].scale;
      publish(&api);
      return vx::serve::HttpReply{500, "application/json", R"({"error":{"message":"simulated rollback"}})"};
    });
    svr.start();

    std::atomic<int> lora_status{0};
    std::thread t_lora([&] {
      httplib::Client c("127.0.0.1", svr.port());
      auto r = c.Post("/v1/lora", R"({"name":"a0","scale":0.5})", "application/json");
      if (r) lora_status.store(r->status);
    });
    {
      std::unique_lock lk(backend.gate_mu);
      backend.gate_cv.wait_for(lk, std::chrono::seconds(5), [&] { return backend.lora_entered; });
    }
    std::atomic<int> swap_status{0};
    std::thread t_swap([&] {
      httplib::Client c("127.0.0.1", svr.port());
      auto r = c.Post("/v1/models/swap", R"({"model":"x"})", "application/json");
      if (r) swap_status.store(r->status);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    {
      std::lock_guard lk(backend.gate_mu);
      backend.allow_lora_finish = true;
      backend.gate_cv.notify_all();
    }
    t_lora.join();
    t_swap.join();
    check(lora_status.load() == 200 && swap_status.load() == 500,
          "R1-P1 #6: concurrent POST /v1/lora (200) and failing swap (500) both complete");
    check(std::fabs(snap_after_drain - 0.5f) < 1e-5f,
          "R1-P1 #6: prev_lora snapshot after publish(nullptr) observes completed POST /v1/lora scale 0.5");

    svr.stop();
    sched.stop();
  }
}

void test_v070_gemma4_spm_and_serve_protocol() {
  static constexpr const char* kG4Tmpl =
      "{{- bos_token }}"
      "{% for message in messages %}"
      "<|turn>{{ message['role'] }}\n{{ message['content'] }}<turn|>\n"
      "{% endfor %}"
      "{% if add_generation_prompt %}<|turn>model\n{% endif %}";

  auto make_g4_vocab = [&](bool use_scores_only) {
    vx::serve::VocabData vd;
    vd.model = "llama";
    vd.pre = "gemma4";
    vd.add_bos = true;
    vd.add_space_prefix = false;  // Gemma 4 uses prepend_scheme="never" (▁ only for actual spaces)
    auto add_tok = [&](std::string s, vx::serve::TokenType tp, float score = -10.0f) -> int32_t {
      const int32_t id = static_cast<int32_t>(vd.tokens.size());
      vd.tokens.push_back(std::move(s));
      vd.types.push_back(tp);
      vd.scores.push_back(score);
      return id;
    };
    vd.pad = add_tok("<pad>", vx::serve::kTokControl);
    vd.eos = add_tok("<eos>", vx::serve::kTokControl);
    vd.bos = add_tok("<bos>", vx::serve::kTokControl);
    (void)add_tok("<unk>", vx::serve::kTokUnknown);
    (void)add_tok("<|turn>", vx::serve::kTokControl);
    (void)add_tok("<turn|>", vx::serve::kTokControl);
    (void)add_tok("<|channel>", vx::serve::kTokControl);
    (void)add_tok("<channel|>", vx::serve::kTokControl);
    (void)add_tok("<|tool_call>", vx::serve::kTokControl);
    (void)add_tok("<tool_call|>", vx::serve::kTokControl);
    (void)add_tok("<|tool_response>", vx::serve::kTokControl);
    (void)add_tok("<|\"|>", vx::serve::kTokControl);
    // 256 hex byte fallback tokens <0x00>..<0xFF>
    for (int b = 0; b < 256; ++b) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
      (void)add_tok(buf, vx::serve::kTokByte, -100.0f);
    }
    // Metaspace ▁ (E2 96 81) and printable ASCII chars
    const std::string meta = "\xE2\x96\x81";
    (void)add_tok(meta, vx::serve::kTokNormal, -5.0f);
    for (int c = 0x21; c <= 0x7E; ++c) {
      (void)add_tok(std::string(1, static_cast<char>(c)), vx::serve::kTokNormal, -5.0f);
    }
    (void)add_tok("\n", vx::serve::kTokNormal, -5.0f);
    // Merged SPM pieces
    (void)add_tok("he", vx::serve::kTokNormal, -2.0f);
    (void)add_tok("ll", vx::serve::kTokNormal, -2.0f);
    (void)add_tok("hell", vx::serve::kTokNormal, -1.5f);
    (void)add_tok("hello", vx::serve::kTokNormal, -1.0f);
    (void)add_tok(meta + "world", vx::serve::kTokNormal, -1.0f);
    (void)add_tok("th", vx::serve::kTokNormal, -2.0f);
    (void)add_tok("ou", vx::serve::kTokNormal, -2.0f);
    (void)add_tok("gh", vx::serve::kTokNormal, -2.0f);
    (void)add_tok("thou", vx::serve::kTokNormal, -1.5f);
    (void)add_tok("though", vx::serve::kTokNormal, -1.2f);
    (void)add_tok("thought", vx::serve::kTokNormal, -1.0f);
    if (!use_scores_only) {
      vd.merges = {
          "h e",
          "l l",
          "he ll",
          "hell o",
          "t h",
          "o u",
          "g h",
          "th ou",
          "thou gh",
          "though t",
      };
      vd.scores.clear();
    }
    vd.chat_template = kG4Tmpl;
    return vd;
  };

  // 1) SPM-BPE merges round-trip (ASCII + metaspace + <0xNN> Korean UTF-8 byte fallback + special tokens)
  {
    vx::serve::Tokenizer tok(make_g4_vocab(false));
    const std::string ko_s = "hello \xED\x95\x9C\xEA\xB8\x80!";
    const auto ids = tok.encode(ko_s, false);
    check(!ids.empty(), "gemma4 SPM encodes ASCII + Korean UTF-8 byte fallback");
    check(tok.decode(ids) == ko_s, "gemma4 SPM round-trips ASCII + Korean UTF-8 exactly");

    // add_space_prefix must apply ONLY at segment 0, never after special tokens (<|turn>model\n)
    const std::string sp_s = "<|turn>model\nhello<turn|>";
    const auto sp_ids = tok.encode(sp_s, true);
    check(tok.decode(sp_ids) == sp_s,
          "gemma4 SPM preserves special tokens without injecting stray leading spaces after <|turn>");

    // ProseTable::from_tokens recognizes <|channel> / <channel|> as lossless Reasoning markers
    const auto pt = vx::spec::ProseTable::from_tokens(
        static_cast<size_t>(tok.n_vocab()),
        [&](size_t i) -> std::string_view { return tok.token_bytes(static_cast<int32_t>(i)); },
        [&](size_t i) -> bool { return tok.is_special(static_cast<int32_t>(i)); });
    const int32_t ch_open_id = tok.find("<|channel>");
    const int32_t ch_close_id = tok.find("<channel|>");
    check(pt && ch_open_id >= 0 && ch_close_id >= 0 &&
              pt->think_tag[static_cast<size_t>(ch_open_id)] == 1 &&
              pt->think_tag[static_cast<size_t>(ch_close_id)] == 2,
          "gemma4 ProseTable::from_tokens detects <|channel> and <channel|> reasoning delimiters");
  }

  // 2) Scores-only SPM fallback when tokenizer.ggml.merges is absent
  {
    vx::serve::Tokenizer tok(make_g4_vocab(true));
    const auto ids = tok.encode("hello", false);
    check(tok.decode(ids) == "hello", "gemma4 scores-only SPM encodes and decodes cleanly");
  }

  // 3) HF tokenizer.json loader for Gemma 4 Metaspace + BPE + added_tokens
  {
    namespace fs = std::filesystem;
    const fs::path tj_p = fs::temp_directory_path() / "vx_test_g4_tokenizer.json";
    {
      std::ofstream f(tj_p, std::ios::binary | std::ios::trunc);
      f << R"({
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
        "added_tokens": [
          {"id": 0, "content": "<pad>", "special": true},
          {"id": 1, "content": "<eos>", "special": true},
          {"id": 2, "content": "<bos>", "special": true},
          {"id": 4, "content": "<turn|>", "special": true}
        ],
        "model": {
          "type": "BPE",
          "vocab": {
            "<pad>": 0, "<eos>": 1, "<bos>": 2, "\u2581": 3, "<turn|>": 4,
            "h": 5, "i": 6, "\u2581h": 7, "\u2581hi": 8
          },
          "merges": [["\u2581", "h"], ["\u2581h", "i"]]
        }
      })";
    }
    const auto vd = vx::serve::load_vocab_hf_tokenizer_json(tj_p);
    check(vd.pre == "gemma4" && vd.bos == 2 && vd.eos == 1 && vd.tokens.size() == 9 && vd.merges.size() == 2,
          "load_vocab_hf_tokenizer_json parses Gemma 4 Metaspace BPE & added_tokens");
    vx::serve::Tokenizer htok(vd);
    const auto ids = htok.encode("hi", false);
    check(ids.size() == 1 && ids[0] == 8 && htok.decode(ids) == " hi",
          "HF tokenizer.json Metaspace prepend_scheme=always encodes 'hi' to single ▁hi token 8");
    const auto after_sp = htok.encode("<turn|>hi", true);
    check(after_sp.size() == 3 && after_sp[0] == 4 && htok.decode(after_sp) == "<turn|>hi",
          "HF tokenizer.json add_space_prefix applies only at segment 0, never after special tokens");
    std::error_code ec;
    fs::remove(tj_p, ec);
  }

  // 4) OpenAI Gemma 4 Serving Dialect: <|channel>thought\n...<channel|> + <|tool_call>call:NAME{...}<tool_call|>
  {
    vx::serve::Tokenizer tok(make_g4_vocab(false));
    vx::serve::ChatTemplate tmpl(kG4Tmpl, "<bos>", "<turn|>");
    auto trie = make_trie(tok);
    ScriptedBackend backend(tok.n_vocab(), 5);  // <turn|> = id 5
    const int32_t g4_tr_eos = tok.find("<|tool_response>");
    check(g4_tr_eos >= 0, "gemma4 test vocab contains <|tool_response>");
    backend.bi.eos = {tok.data().eos, 5, g4_tr_eos};
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(backend, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "gemma4-26b-a4b";
    ac.thinking_default = true;
    ac.reuse = false;
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const json tools = json::array({
        json{{"type", "function"},
             {"function",
              {{"name", "get_weather"},
               {"description", "Weather lookup"},
               {"parameters",
                {{"type", "object"},
                 {"properties",
                  {{"city", {{"type", "string"}}},
                   {"days", {{"type", "integer"}}},
                   {"metric", {{"type", "boolean"}}},
                   {"tags", {{"type", "array"}}},
                   {"meta", {{"type", "object"}}}}},
                 {"required", {"city"}}}}}}},
    });

    const std::string scripted =
        "<|channel>thought\nplan step 1<channel|>Checking!\n"
        "<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>,days:3,metric:true,"
        "tags:[<|\"|>a<|\"|>,<|\"|>b<|\"|>],meta:{unit:<|\"|>C<|\"|>}}<tool_call|>";
    auto script_toks = tok.encode(scripted, true);
    script_toks.push_back(5);  // <turn|>

    // 4a. Non-streaming thinking + Gemma 4 DSL tool call
    backend.set_script(script_toks);
    const json req_ns = {
        {"model", "gemma4-26b-a4b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Seoul weather?"}}})},
        {"tools", tools},
        {"tool_choice", "auto"},
        {"temperature", 0},
        {"stream", false},
    };
    auto res_ns = api.chat(req_ns.dump());
    check(res_ns.reply.status == 200, "gemma4 non-stream chat returns 200");
    const json j_ns = json::parse(res_ns.reply.body);
    check(j_ns["choices"][0]["finish_reason"] == "tool_calls", "gemma4 non-stream finish_reason=tool_calls");
    check(j_ns["choices"][0]["message"]["reasoning_content"] == "plan step 1",
          "gemma4 non-stream extracts <|channel>thought\\n...<channel|> into reasoning_content");
    check(j_ns["choices"][0]["message"]["content"] == "Checking!",
          "gemma4 non-stream extracts visible content cleanly");
    const json& tc0 = j_ns["choices"][0]["message"]["tool_calls"][0];
    check(tc0["function"]["name"] == "get_weather", "gemma4 non-stream parses tool function name");
    const json args0 = json::parse(tc0["function"]["arguments"].get<std::string>());
    check(args0["city"] == "Seoul" && args0["days"] == 3 && args0["metric"] == true &&
              args0["tags"].size() == 2 && args0["tags"][0] == "a" && args0["tags"][1] == "b" &&
              args0["meta"]["unit"] == "C",
          "gemma4 non-stream parses nested strings, numbers, bools, arrays, and objects from call:NAME{...}");

    // 4b. Token-by-token SSE streaming parity
    backend.set_script(script_toks);
    json req_st = req_ns;
    req_st["stream"] = true;
    auto res_st = api.chat(req_st.dump());
    check(res_st.stream != nullptr, "gemma4 stream opens EventQueue");
    std::string st_reason, st_content, st_name, st_args, st_fin;
    for (;;) {
      std::string ev;
      bool to = false;
      if (!res_st.stream->pop(ev, 5000, to)) { check(!to, "gemma4 stream timed out"); break; }
      if (ev == "[DONE]") break;
      const json c = json::parse(ev);
      if (!c.contains("choices") || c["choices"].empty()) continue;
      const json& ch = c["choices"][0];
      const json& dl = ch["delta"];
      if (dl.contains("reasoning_content") && dl["reasoning_content"].is_string())
        st_reason += dl["reasoning_content"].get<std::string>();
      if (dl.contains("content") && dl["content"].is_string())
        st_content += dl["content"].get<std::string>();
      if (dl.contains("tool_calls") && dl["tool_calls"].is_array() && !dl["tool_calls"].empty()) {
        const json& fn = dl["tool_calls"][0]["function"];
        if (fn.contains("name") && fn["name"].is_string()) st_name += fn["name"].get<std::string>();
        if (fn.contains("arguments") && fn["arguments"].is_string()) st_args += fn["arguments"].get<std::string>();
      }
      if (!ch["finish_reason"].is_null()) st_fin = ch["finish_reason"].get<std::string>();
    }
    check(st_reason == "plan step 1" && st_name == "get_weather" && st_fin == "tool_calls" &&
              json::parse(st_args) == args0,
          "gemma4 SSE streaming matches non-streaming reasoning + tool_calls identically");

    // 4c. reasoning_budget_tokens closes <|channel>thought automatically with <channel|>
    auto long_think = tok.encode("<|channel>thought\nabcdefghijklmnopqrstuvwxyz", true);
    long_think.push_back(5);
    backend.set_script(long_think);
    json req_bud = {
        {"model", "gemma4-26b-a4b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
        {"reasoning_budget_tokens", 4},
        {"max_tokens", 16},
        {"temperature", 0},
        {"stream", false},
    };
    auto res_bud = api.chat(req_bud.dump());
    check(res_bud.reply.status == 200, "gemma4 reasoning_budget_tokens request returns 200");
    const json j_bud = json::parse(res_bud.reply.body);
    check(j_bud["choices"][0]["message"].contains("reasoning_content") &&
              j_bud["choices"][0]["message"]["reasoning_content"] == "ab" &&
              j_bud["choices"][0]["message"]["content"].is_string() &&
              !j_bud["choices"][0]["message"]["content"].get<std::string>().empty(),
          "gemma4 reasoning_budget_tokens injects <channel|> and transitions to visible content");

    // 4d. Even reasoning_budget_tokens=1 preserves the "thought" channel header before injecting <channel|>
    backend.set_script(long_think);
    req_bud["reasoning_budget_tokens"] = 1;
    auto res_bud1 = api.chat(req_bud.dump());
    check(res_bud1.reply.status == 200, "gemma4 reasoning_budget_tokens=1 returns 200");
    const json j_bud1 = json::parse(res_bud1.reply.body);
    check(j_bud1["choices"][0]["message"]["content"].is_string() &&
              j_bud1["choices"][0]["message"]["content"].get<std::string>().find("<|channel>") == std::string::npos &&
              !j_bud1["choices"][0]["message"]["content"].get<std::string>().empty(),
          "gemma4 reasoning_budget_tokens=1 does not leak <|channel> into visible content");

    // 4e. [Codex R1 #7] <|tool_response> terminates Gemma 4 tool generation in both non-stream & SSE stream with zero trailing leak
    {
      auto tr_toks = tok.encode("<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>}<tool_call|><|tool_response>LEAKED_AFTER_TR", true);
      tr_toks.push_back(5);
      backend.set_script(tr_toks);
      auto res_tr = api.chat(req_ns.dump());
      check(res_tr.reply.status == 200, "gemma4 <|tool_response> EOS non-stream returns 200");
      const json j_tr = json::parse(res_tr.reply.body);
      const auto& msg_tr = j_tr["choices"][0]["message"];
      check(j_tr["choices"][0]["finish_reason"] == "tool_calls" &&
                msg_tr["tool_calls"].size() == 1 &&
                msg_tr["tool_calls"][0]["function"]["name"] == "get_weather" &&
                (msg_tr["content"].is_null() || msg_tr["content"].get<std::string>().find("LEAKED_AFTER_TR") == std::string::npos),
            "gemma4 <|tool_response> stops non-stream cleanly with finish_reason=tool_calls and no trailing text");

      backend.set_script(tr_toks);
      json req_tr_st = req_ns;
      req_tr_st["stream"] = true;
      auto res_tr_st = api.chat(req_tr_st.dump());
      check(res_tr_st.stream != nullptr, "gemma4 <|tool_response> SSE stream opens EventQueue");
      std::string tr_content, tr_name, tr_fin;
      for (;;) {
        std::string ev;
        bool to = false;
        if (!res_tr_st.stream->pop(ev, 5000, to)) { check(!to, "gemma4 <|tool_response> stream timed out"); break; }
        if (ev == "[DONE]") break;
        const json c = json::parse(ev);
        if (!c.contains("choices") || c["choices"].empty()) continue;
        const json& ch = c["choices"][0];
        const json& dl = ch["delta"];
        if (dl.contains("content") && dl["content"].is_string()) tr_content += dl["content"].get<std::string>();
        if (dl.contains("tool_calls") && dl["tool_calls"].is_array() && !dl["tool_calls"].empty()) {
          const json& fn = dl["tool_calls"][0]["function"];
          if (fn.contains("name") && fn["name"].is_string()) tr_name += fn["name"].get<std::string>();
        }
        if (!ch["finish_reason"].is_null()) tr_fin = ch["finish_reason"].get<std::string>();
      }
      check(tr_fin == "tool_calls" && tr_name == "get_weather" && tr_content.find("LEAKED_AFTER_TR") == std::string::npos,
            "gemma4 <|tool_response> stops SSE stream cleanly with finish_reason=tool_calls and no trailing leak");
    }

    // 4f. [Codex R1 #8] strict:true Gemma 4 per-function schema GBNF + runtime validation + unsupported schema HTTP 400
    {
      const json strict_tools = json::array({
          json{{"type", "function"},
               {"function",
                {{"name", "get_weather"},
                 {"strict", true},
                 {"parameters",
                  {{"type", "object"},
                   {"properties",
                    {{"city", {{"type", "string"}}},
                     {"days", {{"type", "integer"}}},
                     {"unit", {{"type", "string"}, {"enum", {"C", "F"}}}}}},
                   {"required", {"city"}},
                   {"additionalProperties", false}}}}}},
      });

      auto valid_call_toks = tok.encode(
          "<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>,days:3,unit:<|\"|>C<|\"|>}<tool_call|>", true);
      valid_call_toks.push_back(g4_tr_eos);
      backend.last_grammar.reset();
      backend.set_script(valid_call_toks);
      const json req_strict = {
          {"model", "gemma4-26b-a4b"},
          {"messages", json::array({json{{"role", "user"}, {"content", "Seoul weather?"}}})},
          {"tools", strict_tools},
          {"tool_choice", "required"},
          {"temperature", 0},
          {"stream", false},
      };
      auto res_strict = api.chat(req_strict.dump());
      check(res_strict.reply.status == 200, "gemma4 strict:true tool_choice=required returns 200");
      const json j_strict = json::parse(res_strict.reply.body);
      check(j_strict["choices"][0]["finish_reason"] == "tool_calls" &&
                j_strict["choices"][0]["message"]["tool_calls"].size() == 1,
            "gemma4 strict:true valid call emits tool_calls");
      const auto g_strict = backend.last_grammar;
      check(g_strict != nullptr, "gemma4 strict:true tool_choice=required attaches compiled GBNF grammar");

      auto compiled_accepts = [&](const std::shared_ptr<const vx::spec::Grammar>& gr, const std::string& text) -> bool {
        auto st = gr->start();
        const auto ids = tok.encode(text, true);
        std::vector<uint8_t> allow(static_cast<size_t>(tok.n_vocab()), 0);
        for (int32_t tid : ids) {
          gr->allowed(st, allow);
          if (tid < 0 || static_cast<size_t>(tid) >= allow.size() || allow[static_cast<size_t>(tid)] == 0) return false;
          st = gr->advance(st, tid);
        }
        gr->allowed(st, allow);
        return allow[static_cast<size_t>(g4_tr_eos)] != 0;
      };
      check(compiled_accepts(g_strict, "<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>}<tool_call|>"),
            "gemma4 strict GBNF accepts required-only valid call");
      check(compiled_accepts(g_strict, "<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>,days:3,unit:<|\"|>F<|\"|>}<tool_call|>"),
            "gemma4 strict GBNF accepts valid required+optional+enum call");
      check(!compiled_accepts(g_strict, "<|tool_call>call:get_weather{}<tool_call|>"),
            "gemma4 strict GBNF rejects call missing required 'city'");
      check(!compiled_accepts(g_strict, "<|tool_call>call:get_weather{city:123}<tool_call|>"),
            "gemma4 strict GBNF rejects wrong type (integer for string 'city')");
      check(!compiled_accepts(g_strict, "<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>,unit:<|\"|>K<|\"|>}<tool_call|>"),
            "gemma4 strict GBNF rejects value outside enum ['C','F']");
      check(!compiled_accepts(g_strict, "<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>,extra:1}<tool_call|>"),
            "gemma4 strict GBNF rejects undeclared property under additionalProperties=false");

      // Defense-in-depth: even if backend ignores grammar mask and emits invalid call, Router::finish_tool_call rejects it
      auto bad_call_toks = tok.encode("<|tool_call>call:get_weather{}<tool_call|>", true);
      bad_call_toks.push_back(g4_tr_eos);
      backend.set_script(bad_call_toks);
      auto res_bad = api.chat(req_strict.dump());
      check(res_bad.reply.status == 200, "gemma4 strict post-parse guard completes without crash");
      const json j_bad = json::parse(res_bad.reply.body);
      check(!j_bad["choices"][0]["message"].contains("tool_calls") &&
                j_bad["choices"][0]["finish_reason"] == "stop",
            "gemma4 strict finish_tool_call suppresses invalid call missing required key");

      // HTTP 400 on unsatisfiable parameters:false, unsupported strict keyword 'pattern',
      // and strict:true with declared properties missing additionalProperties:false (Codex R2 P1-2)
      json req_false = req_strict;
      req_false["tools"][0]["function"]["parameters"] = false;
      check(api.chat(req_false.dump()).reply.status == 400,
            "gemma4 rejects unsatisfiable parameters:false with HTTP 400");
      json req_pat = req_strict;
      req_pat["tools"][0]["function"]["parameters"]["properties"]["city"]["pattern"] = "^[A-Z]+$";
      check(api.chat(req_pat.dump()).reply.status == 400,
            "gemma4 strict:true rejects unsupported JSON Schema keyword 'pattern' with HTTP 400");
      json req_open_ap = req_strict;
      req_open_ap["tools"][0]["function"]["parameters"].erase("additionalProperties");
      check(api.chat(req_open_ap.dump()).reply.status == 400,
            "R2-P1 #2: gemma4 strict:true with declared properties and omitted additionalProperties returns HTTP 400");
      json req_true_ap = req_strict;
      req_true_ap["tools"][0]["function"]["parameters"]["additionalProperties"] = true;
      check(api.chat(req_true_ap.dump()).reply.status == 400,
            "R2-P1 #2: gemma4 strict:true with declared properties and additionalProperties:true returns HTTP 400");
    }

    sched.stop();
  }
}

void test_v080_production_completeness() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

  // 1. Tokenizer fallback pre-tokenizers (qwen2, default, empty) + make_fallback_chat_template + load_cli_prompt_file
  {
    for (const char* pre_name : {"qwen2", "default", ""}) {
      auto vd = make_test_vocab(kTmpl);
      vd.pre = pre_name;
      vx::serve::Tokenizer ft(std::move(vd));
      const auto ids = ft.encode("Hello 123!", false);
      check(ft.decode(ids) == "Hello 123!", "fallback pre-tokenizer roundtrip");
    }
    auto vd_notmpl = make_test_vocab("");
    vx::serve::Tokenizer tok_nt(std::move(vd_notmpl));
    auto fb_tmpl = vx::serve::make_fallback_chat_template(tok_nt, false, false);
    const std::string rendered = fb_tmpl->render(
        json::array({json{{"role", "user"}, {"content", "hi"}}}), json(nullptr), true, json{{"enable_thinking", false}});
    check(rendered.find("<|im_start|>user\nhi<|im_end|>") != std::string::npos, "fallback ChatML renders user message");

    const auto tmp_json = std::filesystem::temp_directory_path() /
                          ("vx-cli-prompts-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json");
    {
      std::ofstream out(tmp_json);
      out << R"({"name":"test","items":[{"id":"a","tokens":[65,66,67]},{"id":"b","tokens":[68,69]}]})";
    }
    struct TmpDel {
      std::filesystem::path p;
      ~TmpDel() { std::error_code ec; std::filesystem::remove(p, ec); }
    } del{tmp_json};
    const auto seqs = vx::serve::load_cli_prompt_file(tmp_json.string());
    check(seqs.size() == 2 && seqs[0].tokens == std::vector<int32_t>{65, 66, 67} &&
              seqs[1].tokens == std::vector<int32_t>{68, 69},
          "load_cli_prompt_file parses multi-item JSON token sequences");
  }

  // 2. Multi-choice n=1..16, multi-prompt completions, /slots, /props, /v1/embeddings, /tokenize, /metrics, runtime LoRA
  {
    vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
    vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
    auto trie = make_trie(tok);
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.max_slots = 8;
    mc.max_context = 4096;
    mc.max_rows = 8;
    mc.eos_after = 3;
    auto be = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(*be, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "qwen4-v080-test";
    ac.model_path = "/models/qwen4.gguf";
    ac.reuse = false;
    ac.temperature = 0.0f;
    ac.validate_lora_path = [](const std::string& p, std::string& err) -> bool {
      if (p.find("blocked") != std::string::npos) {
        err = "blocked by path policy";
        return false;
      }
      return true;
    };
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    // 2a. n=3 non-stream chat completions
    {
      auto r = api.chat(json{
          {"model", "qwen4-v080-test"},
          {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
          {"n", 3},
          {"max_tokens", 4},
          {"temperature", 0.7},
          {"seed", 42},
          {"stream", false},
      }.dump());
      check(r.reply.status == 200, "chat n=3 non-stream returns 200");
      const json j = json::parse(r.reply.body);
      check(j["choices"].size() == 3 && j["choices"][0]["index"] == 0 &&
                j["choices"][1]["index"] == 1 && j["choices"][2]["index"] == 2,
            "chat n=3 returns 3 indexed choices");
      check(j["usage"]["completion_tokens"].get<int>() >= 3, "chat n=3 aggregates completion_tokens");
    }

    // 2b. n=2 streaming chat completions (single [DONE] + choice indices 0 & 1)
    {
      auto r = api.chat(json{
          {"model", "qwen4-v080-test"},
          {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
          {"n", 2},
          {"max_tokens", 3},
          {"temperature", 0.7},
          {"stream", true},
          {"stream_options", {{"include_usage", true}}},
      }.dump());
      check(r.stream != nullptr, "chat n=2 stream opens");
      std::set<int> seen_idx;
      int done_count = 0;
      bool saw_usage = false;
      for (;;) {
        std::string ev;
        bool to = false;
        if (!r.stream->pop(ev, 5000, to)) break;
        if (ev == "[DONE]") { ++done_count; continue; }
        const json cj = json::parse(ev);
        if (cj.contains("choices")) {
          for (const auto& ch : cj["choices"]) seen_idx.insert(ch["index"].get<int>());
        }
        if (cj.contains("usage") && !cj["usage"].is_null()) saw_usage = true;
      }
      check(seen_idx.count(0) && seen_idx.count(1) && done_count == 1 && saw_usage,
            "chat n=2 stream emits both choice indices, aggregated usage, and single [DONE]");
    }

    // 2c. n=0 and n=17 rejected with 400
    check(api.chat(R"({"messages":[{"role":"user","content":"hi"}],"n":0})").reply.status == 400, "chat n=0 -> 400");
    check(api.chat(R"({"messages":[{"role":"user","content":"hi"}],"n":17})").reply.status == 400, "chat n=17 -> 400");

    // 2d. Multi-item prompt array + n=2 on /v1/completions (non-stream & stream)
    {
      auto r = api.completions(json{
          {"model", "qwen4-v080-test"},
          {"prompt", json::array({"alpha", "beta"})},
          {"n", 2},
          {"max_tokens", 3},
          {"stream", false},
      }.dump());
      check(r.reply.status == 200, "completions multi-prompt x n=2 non-stream returns 200");
      const json j = json::parse(r.reply.body);
      check(j["choices"].size() == 4 && j["choices"][3]["index"] == 3,
            "completions 2 prompts x n=2 returns 4 indexed choices");

      auto rs = api.completions(json{
          {"model", "qwen4-v080-test"},
          {"prompt", json::array({json::array({65, 66}), json::array({67, 68})})},
          {"n", 1},
          {"max_tokens", 2},
          {"stream", true},
      }.dump());
      check(rs.stream != nullptr, "completions multi-token-array stream opens");
      std::set<int> cidx;
      int dones = 0;
      for (;;) {
        std::string ev;
        bool to = false;
        if (!rs.stream->pop(ev, 5000, to)) break;
        if (ev == "[DONE]") { ++dones; continue; }
        const json cj = json::parse(ev);
        if (cj.contains("choices")) {
          for (const auto& ch : cj["choices"]) cidx.insert(ch["index"].get<int>());
        }
      }
      check(cidx.count(0) && cidx.count(1) && dones == 1,
            "completions multi-token-array stream emits both indices and single [DONE]");
    }

    // 2e. /slots, /props, /tokenize (add_special + with_pieces), /metrics (histograms + vx_model_info)
    {
      const auto sl = api.slots();
      check(sl.status == 200, "GET /slots returns 200");
      const json jsl = json::parse(sl.body);
      check(jsl.is_array() && jsl.size() == 8 && jsl[0].contains("is_processing") && jsl[0].contains("n_ctx"),
            "GET /slots returns 8 slot objects with required fields");

      const auto pr = api.props();
      check(pr.status == 200, "GET /props returns 200");
      const json jpr = json::parse(pr.body);
      check(jpr["total_slots"] == 8 && jpr["model_path"] == "/models/qwen4.gguf" &&
                jpr["default_generation_settings"]["n_ctx"] == 4096 && jpr["modalities"].contains("vision"),
            "GET /props returns total_slots, model_path, default_generation_settings, modalities");

      const auto tk = api.tokenize(R"({"content":"hi","add_special":true,"with_pieces":true})");
      check(tk.status == 200, "POST /tokenize with_pieces returns 200");
      const json jtk = json::parse(tk.body);
      check(jtk["tokens"].is_array() && jtk["tokens"].size() == 2 &&
                jtk["tokens"][0].is_object() && jtk["tokens"][0]["piece"] == "h",
            "POST /tokenize with_pieces returns {id, piece} objects");

      const auto mt = api.metrics();
      check(mt.status == 200, "GET /metrics returns 200");
      check(mt.body.find("vx_model_info{") != std::string::npos, "GET /metrics exposes vx_model_info");
      check(mt.body.find("vx_time_to_first_token_seconds_bucket{") != std::string::npos,
            "GET /metrics exposes TTFT Prometheus histogram");
      check(mt.body.find("vx_time_per_output_token_seconds_bucket{") != std::string::npos,
            "GET /metrics exposes ITL Prometheus histogram");
      check(mt.body.find("vx_time_to_first_token_seconds_count{") != std::string::npos,
            "GET /metrics exposes TTFT observation count");
    }

    // 2f. POST /v1/embeddings (float, array, tokens, base64, Matryoshka dimensions)
    {
      const auto e1 = api.embeddings(R"({"model":"qwen4-v080-test","input":"hello world"})");
      check(e1.status == 200, "POST /v1/embeddings single string returns 200");
      const json je1 = json::parse(e1.body);
      check(je1["object"] == "list" && je1["data"].size() == 1 && je1["data"][0]["embedding"].size() == 64,
            "embeddings returns 64-dim vector");
      double norm2 = 0.0;
      for (const auto& v : je1["data"][0]["embedding"]) norm2 += v.get<double>() * v.get<double>();
      check(std::abs(std::sqrt(norm2) - 1.0) < 1e-4, "embeddings output is L2-normalized");

      const auto e2 = api.embeddings(R"({"model":"qwen4-v080-test","input":["alpha","beta"]})");
      check(e2.status == 200, "POST /v1/embeddings batch array returns 200");
      const json je2 = json::parse(e2.body);
      check(je2["data"].size() == 2 && je2["data"][0]["index"] == 0 && je2["data"][1]["index"] == 1 &&
                je2["data"][0]["embedding"] != je2["data"][1]["embedding"],
            "embeddings batch produces distinct indexed vectors");

      const auto e_tok = api.embeddings(R"({"model":"qwen4-v080-test","input":[65,66,67]})");
      check(e_tok.status == 200, "POST /v1/embeddings token-id array returns 200");

      const auto e_b64 = api.embeddings(R"({"model":"qwen4-v080-test","input":"hello","encoding_format":"base64"})");
      check(e_b64.status == 200, "POST /v1/embeddings base64 returns 200");
      const json jeb = json::parse(e_b64.body);
      check(jeb["data"][0]["embedding"].is_string() && jeb["data"][0]["embedding"].get<std::string>().size() == 344,
            "embeddings base64 encodes 64 float32 values (256 bytes -> 344 base64 chars)");

      const auto e_dim = api.embeddings(R"({"model":"qwen4-v080-test","input":"hello","dimensions":16})");
      check(e_dim.status == 200, "POST /v1/embeddings Matryoshka dimensions=16 returns 200");
      const json jed = json::parse(e_dim.body);
      check(jed["data"][0]["embedding"].size() == 16, "embeddings Matryoshka truncated to 16 dims");
      double dnorm2 = 0.0;
      for (const auto& v : jed["data"][0]["embedding"]) dnorm2 += v.get<double>() * v.get<double>();
      check(std::abs(std::sqrt(dnorm2) - 1.0) < 1e-4, "embeddings Matryoshka re-normalized to unit L2 norm");

      check(api.embeddings(R"({"model":"qwen4-v080-test","input":"hello","dimensions":128})").status == 400,
            "embeddings dimensions > model dim returns 400");
    }

    // 2g. Runtime LoRA hot-load & hot-unload via POST /v1/lora
    {
      const auto blk = api.lora_update(R"({"action":"load","path":"/tmp/blocked.gguf","scale":1.0})");
      check(blk.status == 400, "POST /v1/lora load rejected by validate_lora_path (400)");

      const auto ld = api.lora_update(R"({"action":"load","path":"/models/style_a.gguf","scale":0.75})");
      check(ld.status == 200, "POST /v1/lora action=load returns 200");
      const json jld = json::parse(ld.body);
      check(jld["loaded"] == true && jld["adapters"].size() == 1 && jld["adapters"][0]["name"] == "style_a",
            "POST /v1/lora action=load registers adapter");

      const auto dup = api.lora_update(R"({"action":"load","path":"/models/style_a.gguf","scale":1.0})");
      check(dup.status == 400, "POST /v1/lora duplicate load rejected with 400");

      const auto ul = api.lora_update(R"({"action":"unload","name":"style_a"})");
      check(ul.status == 200, "POST /v1/lora action=unload returns 200");
      const json jul = json::parse(ul.body);
      check(jul["unloaded"] == true && jul["adapters"].empty(), "POST /v1/lora action=unload removes adapter");

      const auto nf = api.lora_update(R"({"action":"unload","name":"nonexistent"})");
      check(nf.status == 404, "POST /v1/lora unload missing adapter returns 404");
    }

    // 2h. Qwen nested object/array tool schema + composite tools + response_format union grammar
    {
      const json nested_tools = json::array({json{
          {"type", "function"},
          {"function", {
              {"name", "deploy"},
              {"strict", true},
              {"parameters", {
                  {"type", "object"},
                  {"properties", {
                      {"ports", {{"type", "array"}, {"items", {{"type", "integer"}}}}},
                      {"meta", {
                          {"type", "object"},
                          {"properties", {{"prod", {{"type", "boolean"}}}}},
                          {"required", json::array({"prod"})},
                          {"additionalProperties", false},
                      }},
                  }},
                  {"required", json::array({"ports", "meta"})},
                  {"additionalProperties", false},
              }},
          }},
      }});
      const std::string qg = api.render_tool_gbnf(nested_tools.dump(), "deploy", false);
      check(grammar_accepts_text(
                tok, trie, qg,
                "<tool_call>\n<function=deploy>\n<parameter=ports>\n[80, 443]\n</parameter>\n<parameter=meta>\n{\"prod\":true}\n</parameter>\n</function>\n</tool_call>"),
            "Qwen nested object/array tool GBNF accepts schema-valid nested call");
      check(!grammar_accepts_text(
                tok, trie, qg,
                "<tool_call>\n<function=deploy>\n<parameter=ports>\n[\"bad\"]\n</parameter>\n<parameter=meta>\n{\"prod\":true}\n</parameter>\n</function>\n</tool_call>"),
            "Qwen nested object/array tool GBNF rejects string inside integer array");
      check(!grammar_accepts_text(
                tok, trie, qg,
                "<tool_call>\n<function=deploy>\n<parameter=ports>\n[80]\n</parameter>\n<parameter=meta>\n{\"prod\":123}\n</parameter>\n</function>\n</tool_call>"),
            "Qwen nested object/array tool GBNF rejects wrong type inside nested object");
    }

    sched.stop();
  }

  // 3. Gemma 4 `vxg4str` allows '<' characters while rejecting embedded `<|"|>`
  {
    auto vd = make_test_vocab(kTmpl);
    // Remove Qwen special tokens so Api::Impl activates gemma4_dialect (matching real Gemma 4 GGUF vocab).
    for (auto& t : vd.tokens) {
      if (t == "<think>") t = "<unused_th0>";
      else if (t == "</think>") t = "<unused_th1>";
      else if (t == "<tool_call>") t = "<unused_tc0>";
      else if (t == "</tool_call>") t = "<unused_tc1>";
    }
    auto add_sp = [&](const char* txt) {
      vd.tokens.emplace_back(txt);
      vd.types.push_back(vx::serve::kTokControl);
    };
    add_sp("<|turn>");
    add_sp("<turn|>");
    add_sp("<|channel>");
    add_sp("<channel|>");
    add_sp("<|tool_call>");
    add_sp("<tool_call|>");
    add_sp("<|\"|>");
    vx::serve::Tokenizer gtok(std::move(vd));
    auto gtrie = make_trie(gtok);
    ScriptedBackend gbe(gtok.n_vocab(), gtok.data().eos);
    vx::serve::SchedConfig gsc;
    gsc.park_slots = 0;
    gsc.max_snapshots = 0;
    vx::serve::Scheduler gsched(gbe, gsc);
    vx::serve::ApiConfig gac;
    gac.model_id = "gemma4-26b-a4b";
    vx::serve::Api gapi(gsched, gtok, nullptr, gtrie, gac);

    // Unsupported backend returns HTTP 501 for /v1/embeddings
    check(gapi.embeddings(R"({"input":"hello"})").status == 501,
          "POST /v1/embeddings returns 501 when backend does not support embeddings");

    const json g_tools = json::array({json{
        {"type", "function"},
        {"function", {
            {"name", "eval_code"},
            {"strict", true},
            {"parameters", {
                {"type", "object"},
                {"properties", {{"code", {{"type", "string"}}}}},
                {"required", json::array({"code"})},
                {"additionalProperties", false},
            }},
        }},
    }});
    const std::string g4_gbnf = gapi.render_tool_gbnf(g_tools.dump(), "eval_code", false);
    check(grammar_accepts_text(gtok, gtrie, g4_gbnf, "<|tool_call>call:eval_code{code:<|\"|>if (a < b && c < 10) { return <div>ok</div>; }<|\"|>}<tool_call|>"),
          "Gemma 4 vxg4str accepts '<' and HTML tags inside string parameter");
    check(grammar_accepts_text(gtok, gtrie, g4_gbnf, "<|tool_call>call:eval_code{code:<|\"|>edge<|\"|<|<|<|<|\"|>}<tool_call|>"),
          "Gemma 4 vxg4str accepts partial delimiter prefixes '<|\"|' followed by '<'");
    check(grammar_accepts_text(gtok, gtrie, g4_gbnf, "<|tool_call>call:eval_code{code:<|\"|>tail<|\"|<|\"|>}<tool_call|>"),
          "Gemma 4 vxg4str accepts trailing '<|\"|' immediately before closing delimiter");
    check(!grammar_accepts_text(gtok, gtrie, g4_gbnf, "<|tool_call>call:eval_code{code:<|\"|>bad<|\"|>extra<|\"|>}<tool_call|>"),
          "Gemma 4 vxg4str still rejects unescaped embedded '<|\"|>' delimiter");
    gsched.stop();
  }

  // 4. Logprobs stop-sequence tail trimming + /v1/completions echo prompt logprobs alignment
  {
    struct LogprobScriptedBackend final : vx::serve::Backend {
      vx::serve::BackendInfo bi;
      std::vector<int32_t> script;
      size_t idx = 0;
      int pos = 0;
      bool used = false;
      vx::serve::BackendStats st;
      LogprobScriptedBackend(int32_t nv, int32_t eos) {
        bi.name = "lp-scripted";
        bi.n_vocab = nv;
        bi.eos = {eos};
        bi.max_slots = 2;
        bi.max_context = 1024;
        bi.max_rows = 2;
      }
      const vx::serve::BackendInfo& info() const override { return bi; }
      int open() override { if (used) return -1; used = true; pos = 0; idx = 0; return 0; }
      void close(int) override { used = false; pos = 0; idx = 0; }
      int position(int) const override { return pos; }
      void prefill(std::vector<vx::serve::PrefillItem>& items) override {
        for (auto& it : items) {
          pos += static_cast<int>(it.tokens.size());
          if (it.want_logits) {
            it.logits.assign(static_cast<size_t>(bi.n_vocab), -10.f);
            const int32_t t0 = idx < script.size() ? script[idx++] : bi.eos[0];
            it.logits[static_cast<size_t>(t0)] = 10.f;
          }
        }
      }
      void decode(std::vector<vx::serve::DecodeItem>& items) override {
        for (auto& it : items) {
          ++pos;
          const int32_t tok = idx < script.size() ? script[idx++] : bi.eos[0];
          it.out = {tok};
          if (it.want_top_logprobs >= 0) {
            std::vector<float> z(static_cast<size_t>(bi.n_vocab), -10.f);
            z[static_cast<size_t>(tok)] = 10.f;
            it.logprobs.push_back(vx::serve::compute_token_logprob(z.data(), z.size(), tok, it.want_top_logprobs));
          }
        }
      }
      vx::serve::BackendStats stats() const override { return st; }
    };

    vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
    vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
    LogprobScriptedBackend be(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(be, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "lp-test";
    ac.reuse = false;
    ac.temperature = 0.0f;
    vx::serve::Api api(sched, tok, &tmpl, nullptr, ac);

    // 4a. Stop sequence "STOP" trimmed from both content AND logprobs.content
    be.script = tok.encode("helloSTOP", false);
    be.script.push_back(tok.data().eos);
    auto rc = api.chat(json{
        {"model", "lp-test"},
        {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
        {"stop", json::array({"STOP"})},
        {"logprobs", true},
        {"top_logprobs", 1},
        {"temperature", 0},
        {"stream", false},
    }.dump());
    check(rc.reply.status == 200, "stop+logprobs chat returns 200");
    const json jrc = json::parse(rc.reply.body);
    check(jrc["choices"][0]["message"]["content"] == "hello", "stop trimmed from content");
    check(jrc["choices"][0]["logprobs"]["content"].size() == 5,
          "stop sequence tokens trimmed from logprobs.content");

    // 4b. /v1/completions echo:true prepends prompt tokens with null logprobs & monotonic offsets
    be.script = tok.encode("cd", false);
    be.script.push_back(tok.data().eos);
    auto rcm = api.completions(json{
        {"model", "lp-test"},
        {"prompt", "ab"},
        {"echo", true},
        {"logprobs", 1},
        {"max_tokens", 4},
        {"temperature", 0},
        {"stream", false},
    }.dump());
    check(rcm.reply.status == 200, "completions echo+logprobs returns 200");
    const json jcm = json::parse(rcm.reply.body);
    const json& clp = jcm["choices"][0]["logprobs"];
    check(clp["tokens"].size() == 4 && clp["tokens"][0] == "a" && clp["tokens"][1] == "b" &&
              clp["tokens"][2] == "c" && clp["tokens"][3] == "d",
          "echo logprobs includes prompt + completion tokens in order");
    check(clp["token_logprobs"][0].is_null() && clp["token_logprobs"][1].is_null() &&
              clp["token_logprobs"][2].is_number() && clp["token_logprobs"][3].is_number(),
          "echo logprobs sets null for prompt tokens and numeric logprobs for generated tokens");
    check(clp["text_offset"][0] == 0 && clp["text_offset"][1] == 1 &&
              clp["text_offset"][2] == 2 && clp["text_offset"][3] == 3,
          "echo logprobs text_offset aligns continuously across prompt and completion");

    sched.stop();
  }

  // 5. Live HTTP Keep-Alive, /slots, /props, /v1/embeddings, and 503 server_busy overload guard while /health stays 200
  {
    vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
    vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.max_slots = 8;
    mc.max_context = 2048;
    mc.max_rows = 8;
    mc.window_ms = 60;
    mc.eos_after = 20;
    auto be = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(*be, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "http-v080-test";
    ac.model_path = "/models/test.gguf";
    ac.reuse = false;
    vx::serve::Api api(sched, tok, &tmpl, nullptr, ac);

    vx::serve::HttpConfig hc;
    hc.host = "127.0.0.1";
    hc.port = 0;
    hc.threads = 4;  // max_concurrent_req = 4 (+2 reserved threads for /health, /slots, /props, /metrics)
    hc.keep_alive_timeout_s = 30;
    hc.keep_alive_max_count = 100;
    vx::serve::HttpServer srv(api, hc);
    srv.start();
    const int port = srv.port();

    // 5a. Keep-Alive reuse across /health, /slots, /props, /v1/embeddings
    {
      httplib::Client cli("127.0.0.1", port);
      cli.set_keep_alive(true);
      auto r_h = cli.Get("/health");
      auto r_s = cli.Get("/slots");
      auto r_p = cli.Get("/props");
      auto r_e = cli.Post("/v1/embeddings", R"({"input":"keepalive"})", "application/json");
      check(r_h && r_h->status == 200 && r_s && r_s->status == 200 &&
                r_p && r_p->status == 200 && r_e && r_e->status == 200,
            "HTTP Keep-Alive serves /health, /slots, /props, /v1/embeddings over one connection");
    }

    // 5b. Saturate all 4 worker streams -> 5th generation returns 503 server_busy while /health & /slots stay 200
    {
      std::atomic<int> streams_started{0};
      std::atomic<bool> release_streams{false};
      std::vector<std::thread> workers;
      const std::string body = R"({"model":"http-v080-test","messages":[{"role":"user","content":"slow"}],"stream":true,"max_tokens":20})";
      for (int i = 0; i < 4; ++i) {
        workers.emplace_back([&, port]() {
          httplib::Client c("127.0.0.1", port);
          c.set_read_timeout(10);
          bool counted = false;
          (void)c.Post("/v1/chat/completions", httplib::Headers{}, body, "application/json", [&](const char*, size_t) {
            if (!counted) {
              counted = true;
              streams_started.fetch_add(1, std::memory_order_release);
            }
            return !release_streams.load(std::memory_order_acquire);
          });
        });
      }
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (streams_started.load(std::memory_order_acquire) < 4 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      check(streams_started.load(std::memory_order_acquire) == 4, "4 concurrent SSE streams established");

      httplib::Client probe("127.0.0.1", port);
      probe.set_read_timeout(5);
      auto r_busy = probe.Post("/v1/chat/completions",
                               R"({"model":"http-v080-test","messages":[{"role":"user","content":"overflow"}],"stream":false,"max_tokens":2})",
                               "application/json");
      check(r_busy && r_busy->status == 503 && r_busy->body.find("server_busy") != std::string::npos &&
                r_busy->get_header_value("Retry-After") == "1",
            "5th request under full stream saturation returns HTTP 503 server_busy with Retry-After");

      auto r_health = probe.Get("/health");
      auto r_slots = probe.Get("/slots");
      check(r_health && r_health->status == 200 && r_slots && r_slots->status == 200,
            "/health and /slots stay 200 responsive on reserved threads during 100% stream saturation");

      release_streams.store(true, std::memory_order_release);
      for (auto& th : workers) th.join();

      // Wait briefly for server stream completion deleters to release active_streams
      bool recovered = false;
      for (int attempt = 0; attempt < 30; ++attempt) {
        auto r_ok = probe.Post("/v1/embeddings", R"({"input":"recovered"})", "application/json");
        if (r_ok && r_ok->status == 200) {
          recovered = true;
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      check(recovered, "HTTP server recovers immediately after saturated streams close");
    }

    srv.begin_shutdown([&]() { sched.stop(); });
  }
}

void test_v080_codex_r1_regressions() {
  struct WaitSink final : public vx::serve::Sink {
    std::mutex mu;
    std::condition_variable cv;
    std::vector<int32_t> toks;
    vx::serve::Finish fin = vx::serve::Finish::None;
    vx::serve::Usage usage{};
    std::string err;
    bool done = false;
    bool on_tokens(const int32_t* t, size_t n) override {
      std::lock_guard lk(mu);
      toks.insert(toks.end(), t, t + n);
      return true;
    }
    bool cancelled() const override { return false; }
    void on_done(vx::serve::Finish f, const vx::serve::Usage& u, const std::string& e) override {
      std::lock_guard lk(mu);
      fin = f;
      usage = u;
      err = e;
      done = true;
      cv.notify_all();
    }
    bool wait_ms(int ms = 5000) {
      std::unique_lock lk(mu);
      return cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return done; });
    }
  };

  // 1) [P0 #1] Sleep/wake snapshot ID collision guard when snapshots_survive_sleep == false (Gemma4/Mistral5 contract)
  {
    vx::serve::MockConfig mc;
    mc.n_vocab = 128;
    mc.eos = {1};
    mc.max_slots = 4;
    mc.max_context = 512;
    mc.max_rows = 8;
    mc.kv_bytes_per_token = 4096;  // positive like Gemma4 & Mistral5!
    mc.clear_snapshots_on_sleep = true;
    auto be = vx::serve::make_mock_backend(mc);
    check(!be->info().snapshots_survive_sleep && be->info().kv_bytes_per_token == 4096,
          "R1-1: backend declares snapshots_survive_sleep=false with positive kv_bytes_per_token");

    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 4;
    sc.min_reuse_tokens = 16;
    vx::serve::Scheduler sched(*be, sc);

    auto run_prompt = [&](const std::vector<int32_t>& prompt, bool reuse) {
      auto sk = std::make_shared<WaitSink>();
      vx::serve::GenRequest g;
      g.prompt = prompt;
      g.max_tokens = 6;
      g.seed = 42;
      g.reuse = reuse;
      g.sink = sk;
      (void)sched.submit(std::move(g));
      check(sk->wait_ms(5000) && sk->fin == vx::serve::Finish::Length, "R1-1: request completed");
      return std::make_pair(sk->toks, sk->usage.reused);
    };

    std::vector<int32_t> prompt_a, prompt_b;
    for (int i = 0; i < 24; ++i) {
      prompt_a.push_back(10 + i);
      prompt_b.push_back(50 + i);
    }
    std::vector<int32_t> prompt_a_ext = prompt_a;
    prompt_a_ext.push_back(99);

    // Baseline without reuse
    const auto [ref_toks, ref_reused] = run_prompt(prompt_a_ext, false);
    check(ref_reused == 0 && ref_toks.size() == 6, "R1-1: baseline prompt A+suffix produced 6 tokens");

    // Save snapshot for Prompt A (ID=1), sleep (destroys snapshots & resets ID counter to 1), wake via Prompt B (gets ID=1!)
    (void)run_prompt(prompt_a, true);
    sched.request_sleep();
    const auto sleep_dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!be->sleeping() && std::chrono::steady_clock::now() < sleep_dl) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    check(be->sleeping(), "R1-1: backend entered sleep");
    (void)run_prompt(prompt_b, true);
    check(!be->sleeping(), "R1-1: backend woke for prompt B");

    // Now run Prompt A + suffix with reuse=true: MUST NOT restore Prompt B's KV via collided snapshot ID=1!
    const auto [post_toks, post_reused] = run_prompt(prompt_a_ext, true);
    check(post_reused == 0 && post_toks == ref_toks,
          "R1-1 [P0]: post-sleep Prompt A+suffix does not collide with Prompt B snapshot ID=1");
    sched.stop();
  }

  // 2) [P1 #3] Multi-replica LoRA hot-load & hot-unload atomic rollback + faulted-replica exclusion
  {
    std::atomic<bool> fail_rep1_unload{false};
    std::atomic<bool> fail_rep1_load{false};
    std::atomic<bool> fail_rep0_load{false};

    vx::serve::MockConfig mc0;
    mc0.n_vocab = 64;
    mc0.eos = {1};
    mc0.max_slots = 4;
    mc0.lora_adapters = {
        vx::serve::LoraAdapterState{"ad_a", "/tmp/ad_a.gguf", 0.5f, 16.0f, 4},
        vx::serve::LoraAdapterState{"ad_b", "/tmp/ad_b.gguf", 1.25f, 16.0f, 4},
    };
    mc0.lora_load_hook = [&](const std::string&, float, std::string& e) -> bool {
      if (fail_rep0_load.load(std::memory_order_acquire)) {
        e = "injected rep0 rollback load failure";
        return false;
      }
      return true;
    };
    vx::serve::MockConfig mc1 = mc0;
    mc1.lora_load_hook = [&](const std::string&, float, std::string& e) -> bool {
      if (fail_rep1_load.load(std::memory_order_acquire)) {
        e = "injected rep1 load failure";
        return false;
      }
      return true;
    };
    mc1.lora_unload_hook = [&](const std::string&, std::string& e) -> bool {
      if (fail_rep1_unload.load(std::memory_order_acquire)) {
        e = "injected rep1 unload failure";
        return false;
      }
      return true;
    };

    auto be0 = vx::serve::make_mock_backend(mc0);
    auto be1 = vx::serve::make_mock_backend(mc1);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(*be0, sc);
    sched.add_replica(*be1);

    // 2a. Middle-adapter unload failure on replica 1 -> replica 0 rolls back to exact [ad_a (0.5), ad_b (1.25)] order & scales
    fail_rep1_unload.store(true, std::memory_order_release);
    std::string err;
    const auto ust = sched.unload_lora_adapter("ad_a", err);
    check(ust != vx::serve::LoraScaleStatus::Ok, "R1-2a: multi-replica unload fails when replica 1 fails");
    const auto ads0_after_u = be0->lora_adapters_state();
    const auto ads1_after_u = be1->lora_adapters_state();
    check(ads0_after_u.size() == 2 && ads1_after_u.size() == 2 &&
              ads0_after_u[0].name == "ad_a" && std::fabs(ads0_after_u[0].scale - 0.5f) < 1e-5f &&
              ads0_after_u[1].name == "ad_b" && std::fabs(ads0_after_u[1].scale - 1.25f) < 1e-5f &&
              !sched.backend_faulted(),
          "R1-2a: replica 0 rolled back middle-adapter unload preserving exact order & scales");
    fail_rep1_unload.store(false, std::memory_order_release);

    // 2b. Hot-load failure on replica 1 -> replica 0 rolls back to exact [ad_a, ad_b]
    fail_rep1_load.store(true, std::memory_order_release);
    err.clear();
    const auto lst = sched.load_lora_adapter("/tmp/ad_c.gguf", 0.75f, err);
    check(lst != vx::serve::LoraScaleStatus::Ok, "R1-2b: multi-replica load fails when replica 1 fails");
    const auto ads0_after_l = be0->lora_adapters_state();
    check(ads0_after_l.size() == 2 && ads0_after_l[0].name == "ad_a" && ads0_after_l[1].name == "ad_b" &&
              !sched.backend_faulted(),
          "R1-2b: replica 0 rolled back failed multi-replica load cleanly");
    fail_rep1_load.store(false, std::memory_order_release);

    // 2c. Rollback itself fails on replica 0 -> replica 0 latched faulted & requests route strictly to healthy replica 1
    fail_rep1_unload.store(true, std::memory_order_release);
    fail_rep0_load.store(true, std::memory_order_release);
    err.clear();
    const auto fst = sched.unload_lora_adapter("ad_b", err);
    check(fst == vx::serve::LoraScaleStatus::Faulted && !sched.backend_faulted() &&
              sched.backend_fault_message().find("rollback failed") != std::string::npos,
          "R1-2c: failed rollback latches fault on diverged replica 0 while healthy replica 1 stays alive");
    // [Codex R2 P1-3] Verify public LoRA state & API /v1/lora NEVER expose uncommitted state [ad_a] after failed rollback!
    {
      const std::string lj = sched.lora_json();
      const auto lads = sched.lora_adapters_state();
      check(lads.size() == 2 && lads[0].name == "ad_a" && lads[1].name == "ad_b" &&
                lj.find("\"ad_a\"") != std::string::npos && lj.find("\"ad_b\"") != std::string::npos,
            "R1-2c: sched.lora_json() and lora_adapters_state() preserve committed [ad_a, ad_b] after failed rollback");
      vx::serve::VocabData vd_l = make_test_vocab("");
      vx::serve::Tokenizer tok_l(vd_l);
      vx::serve::ApiConfig ac_l;
      ac_l.model_id = "lora-rb-test";
      vx::serve::Api api_l(sched, tok_l, nullptr, nullptr, ac_l);
      const auto rep_lora = api_l.lora_list();
      check(rep_lora.status == 200 &&
                rep_lora.body.find("\"ad_a\"") != std::string::npos &&
                rep_lora.body.find("\"ad_b\"") != std::string::npos,
            "R1-2c: GET /v1/lora API still reports committed [ad_a, ad_b] from healthy replica 1");
    }
    const uint64_t w0_before = be0->stats().windows;
    const uint64_t w1_before = be1->stats().windows;
    // Send 4 requests through scheduler -> ALL must route exclusively to healthy replica 1 (0 windows on faulted replica 0)!
    for (int i = 0; i < 4; ++i) {
      auto sk = std::make_shared<WaitSink>();
      vx::serve::GenRequest g;
      g.prompt = {5, 6, 7};
      g.max_tokens = 2;
      g.seed = static_cast<uint64_t>(100 + i);
      g.sink = sk;
      (void)sched.submit(std::move(g));
      check(sk->wait_ms(5000) && sk->fin == vx::serve::Finish::Length,
            "R1-2c: request routes cleanly to healthy replica 1 while faulted replica 0 is excluded");
    }
    check(be0->stats().windows == w0_before && be1->stats().windows > w1_before,
          "R1-2c: faulted replica 0 received 0 windows while healthy replica 1 served all requests");
    sched.stop();
  }

  // 3) [P1 #4] Backend exception inside decode_wait() during concurrent /v1/embeddings must NOT std::terminate
  {
    std::atomic<bool> arm_fault{false};
    std::atomic<bool> fired{false};
    vx::serve::MockConfig mc;
    mc.n_vocab = 64;
    mc.eos = {1};
    mc.max_slots = 4;
    mc.max_rows = 8;
    mc.lanes = 2;
    mc.window_ms = 25.0;
    mc.decode_wait_hook = [&](int) {
      if (arm_fault.load(std::memory_order_acquire) && !fired.exchange(true, std::memory_order_acq_rel)) {
        throw vx::DeviceFaultError(-1, "injected async lane fault during embed drain_lanes");
      }
    };
    auto be = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.stagger = 1;  // force 2-lane async decode
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(*be, sc);

    auto sk0 = std::make_shared<WaitSink>();
    auto sk1 = std::make_shared<WaitSink>();
    for (auto* skp : {&sk0, &sk1}) {
      vx::serve::GenRequest g;
      g.prompt = {5, 6, 7};
      g.max_tokens = 20;
      g.seed = 7;
      g.sink = *skp;
      (void)sched.submit(std::move(g));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    arm_fault.store(true, std::memory_order_release);

    std::vector<float> emb;
    std::string eerr;
    int estatus = 0;
    const bool eok = sched.embed({5, 6, 7}, emb, eerr, &estatus);
    check(!eok && estatus == 503 && sched.backend_faulted(),
          "R1-3: DeviceFaultError in decode_wait() during embed returns 503 and latches fault without terminating");
    check(sk0->wait_ms(5000) && sk0->fin == vx::serve::Finish::Error &&
              sk1->wait_ms(5000) && sk1->fin == vx::serve::Finish::Error,
          "R1-3: concurrent active decode requests fail cleanly after lane fault");
    sched.stop();
  }

  // 4) [P1 #9] Default Keep-Alive = 5s/100 & idle Keep-Alive clients must NOT starve /health or new requests
  {
    vx::serve::HttpConfig def_hc;
    check(def_hc.keep_alive_timeout_s == 5 && def_hc.keep_alive_max_count == 100,
          "R1-4: HttpConfig defaults restore safe Keep-Alive timeout (5s) and max count (100)");

    vx::serve::VocabData vd = make_test_vocab("");
    vx::serve::Tokenizer tok(vd);

    vx::serve::MockConfig mc;
    mc.n_vocab = static_cast<int32_t>(vd.tokens.size());
    mc.eos = {vd.eos};
    mc.max_slots = 4;
    auto be = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(*be, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "keepalive-test";
    vx::serve::Api api(sched, tok, nullptr, nullptr, ac);

    vx::serve::HttpConfig hc;
    hc.host = "127.0.0.1";
    hc.port = 0;
    hc.threads = 4;
    vx::serve::HttpServer srv(api, hc);
    srv.start();
    const int port = srv.port();

    // Open 8 independent persistent Keep-Alive clients (2x --threads) and leave all 8 idle sockets open!
    std::vector<std::unique_ptr<httplib::Client>> idle_clients;
    for (int i = 0; i < 8; ++i) {
      auto c = std::make_unique<httplib::Client>("127.0.0.1", port);
      c->set_keep_alive(true);
      c->set_read_timeout(3);
      auto r = c->Get("/health");
      check(r && r->status == 200, "R1-4: idle Keep-Alive client established");
      idle_clients.push_back(std::move(c));
    }

    // 9th client must get /health and /v1/embeddings immediately (< 1500 ms, NOT blocked for 5s/60s!)
    const auto t0 = std::chrono::steady_clock::now();
    httplib::Client probe("127.0.0.1", port);
    probe.set_read_timeout(3);
    auto rh = probe.Get("/health");
    auto re = probe.Post("/v1/embeddings", R"({"input":"ab"})", "application/json");
    const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
    check(rh && rh->status == 200 && re && re->status == 200 && dt_ms < 1500,
          "R1-4: 8 idle Keep-Alive connections on --threads 4 do not starve /health or /v1/embeddings");

    idle_clients.clear();
    srv.begin_shutdown([&]() { sched.stop(); });
  }

  // 5) [P1 #11] /v1/completions echo:true + logprobs with add_bos=true excludes auto-BOS and aligns text_offset
  {
    vx::serve::VocabData vd = make_test_vocab("");
    vd.bos = static_cast<int32_t>(vd.tokens.size());
    vd.tokens.emplace_back("<bos>");
    vd.types.push_back(vx::serve::kTokControl);
    vd.add_bos = true;
    vx::serve::Tokenizer tok(vd);

    vx::serve::MockConfig mc;
    mc.n_vocab = static_cast<int32_t>(vd.tokens.size());
    mc.eos = {vd.eos};
    mc.max_slots = 4;
    auto be = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(*be, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "bos-echo-test";
    vx::serve::Api api(sched, tok, nullptr, nullptr, ac);

    const auto r = api.completions(
        R"({"model":"bos-echo-test","prompt":"ab","echo":true,"logprobs":1,"max_tokens":2,"temperature":0})");
    check(r.reply.status == 200, "R1-5: echo+logprobs completion with add_bos=true returned 200");
    const auto j = json::parse(r.reply.body);
    const std::string text = j["choices"][0]["text"].get<std::string>();
    const auto& lp = j["choices"][0]["logprobs"];
    check(text.rfind("ab", 0) == 0 && text.find("<bos>") == std::string::npos,
          "R1-5: echoed completion text starts with 'ab' without '<bos>'");
    bool has_bos_lp = false;
    for (const auto& t : lp["tokens"]) {
      if (t.get<std::string>() == "<bos>") has_bos_lp = true;
    }
    check(!has_bos_lp && lp["tokens"].size() >= 3 &&
              lp["text_offset"][0].get<int>() == 0 &&
              lp["text_offset"][2].get<int>() == 2,
          "R1-5: echo logprobs excludes auto-prepended BOS and aligns first generated token text_offset to 2");

    // Verify streaming echo+logprobs first generated token offset == 2 as well
    const auto rs = api.completions(
        R"({"model":"bos-echo-test","prompt":"ab","echo":true,"logprobs":1,"max_tokens":1,"temperature":0,"stream":true})");
    check(rs.stream != nullptr, "R1-5: streaming echo+logprobs opened");
    int first_gen_off = -1;
    for (;;) {
      std::string ev;
      bool timed_out = false;
      if (!rs.stream->pop(ev, 5000, timed_out)) break;
      if (timed_out) break;
      if (!ev.empty() && ev[0] == '{') {
        const auto sj = json::parse(ev);
        if (sj.contains("choices") && !sj["choices"].empty() &&
            sj["choices"][0].contains("logprobs") && sj["choices"][0]["logprobs"].is_object()) {
          first_gen_off = sj["choices"][0]["logprobs"]["text_offset"][0].get<int>();
          break;
        }
      }
    }
    check(first_gen_off == 2, "R1-5: streaming echo+logprobs aligns first generated token text_offset to 2");
    sched.stop();
  }
}

void test_v040_usability_suite() {
  namespace fs = std::filesystem;

  // 1) Shared bundle_discovery, cache list/rm, TOML/JSON config, Levenshtein + parse_serve_argv
  {
    const fs::path tmp = fs::temp_directory_path() / "vx_v040_usability_disc";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    const fs::path d_gguf = tmp / "qwen-split";
    const fs::path d_fitq = tmp / "muse-fitq";
    fs::create_directories(d_gguf, ec);
    fs::create_directories(d_fitq, ec);
    auto write_min_gguf = [](const fs::path& p, size_t total_size = 24) {
      std::ofstream f(p, std::ios::binary);
      const uint32_t ver = 3;
      const uint64_t zero = 0;
      f.write("GGUF", 4);
      f.write(reinterpret_cast<const char*>(&ver), 4);
      f.write(reinterpret_cast<const char*>(&zero), 8);
      f.write(reinterpret_cast<const char*>(&zero), 8);
      if (total_size > 24) {
        std::string pad(total_size - 24, '\0');
        f.write(pad.data(), static_cast<std::streamsize>(pad.size()));
      }
    };
    {
      write_min_gguf(d_gguf / "qwen-Q4_K_M-00001-of-00002.gguf", 1000);
      write_min_gguf(d_gguf / "qwen-Q4_K_M-00002-of-00002.gguf", 1500);
      std::ofstream(d_gguf / "qwen-mtp.vxd", std::ios::binary) << std::string(128, 'M');
      std::ofstream(d_gguf / "qwen-mmproj.gguf", std::ios::binary) << std::string(256, 'V');
      std::ofstream(d_fitq / "muse-FITQ_T3P5.fitq", std::ios::binary) << std::string(2048, 'F');
    }

    const auto b1 = vx::serve::discover_serve_bundle(d_gguf, false, false);
    check(b1.model_path.filename() == "qwen-Q4_K_M-00001-of-00002.gguf" && b1.shard_count == 2 && b1.total_bytes == 2500,
          "v040: discover_serve_bundle resolves split GGUF shard 1 and sums bytes");
    check(b1.drafter_path.filename() == "qwen-mtp.vxd" && b1.vision_path.filename() == "qwen-mmproj.gguf",
          "v040: discover_serve_bundle finds sibling .vxd drafter and mmproj");
    const auto b1_no = vx::serve::discover_serve_bundle(d_gguf, true, true);
    check(b1_no.drafter_path.empty() && b1_no.vision_path.empty(),
          "v040: discover_serve_bundle respects no_drafter and no_vision");
    const auto b2 = vx::serve::discover_serve_bundle(d_fitq, false, false);
    check(b2.is_fitq && b2.model_path.filename() == "muse-FITQ_T3P5.fitq",
          "v040: discover_serve_bundle detects .fitq");

    const auto scanned = vx::serve::scan_serve_models_dir(tmp);
    check(scanned.size() == 2, "v040: scan_serve_models_dir discovers 2 distinct bundles");

    const auto listed = vx::serve::list_cached_serve_models({}, tmp);
    check(listed.size() == 2, "v040: list_cached_serve_models finds 2 cached models");
    std::string removed_id, rm_err;
    check(!vx::serve::remove_cached_serve_model("muse", removed_id, rm_err, tmp),
          "v040: remove_cached_serve_model refuses fuzzy substring 'muse'");
    check(vx::serve::remove_cached_serve_model("muse-FITQ_T3P5", removed_id, rm_err, tmp) &&
              removed_id == "muse-fitq/muse-FITQ_T3P5",
          "v040: remove_cached_serve_model deletes unique subdir bundle by bare stem and returns qualified ID");
    check(vx::serve::list_cached_serve_models({}, tmp).size() == 1,
          "v040: 1 cached model remains after remove");

    // TOML + JSON config loading + parse_serve_argv integration (`--config`, `--ctx auto`, `--cors-origin`, `--alias`, `--models-dir` array, typo hint)
    const fs::path cfg_toml = tmp / "vx.toml";
    const fs::path cfg_json = tmp / "vx.json";
    const fs::path cfg_tsplit = tmp / "vx_tsplit.toml";
    {
      std::ofstream(cfg_toml, std::ios::binary)
          << "[serve]\nport = 8123\ncors_origin = \"https://ui.local\"\nctx = \"auto\"\nalias = \"cfg-model\"\nmodels_dir = [\"dirA\", \"dirB\"]\n";
      std::ofstream(cfg_json, std::ios::binary)
          << R"({"host":"127.0.0.1","port":8124,"no_vision":true,"models_dir":["./m1","./m2"]})";
      std::ofstream(cfg_tsplit, std::ios::binary)
          << "[serve]\ntensor_split = \"70:30\"\n";
    }
    std::map<std::string, std::string> kv;
    std::string cerr;
    check(vx::serve::load_serve_config_file(cfg_toml, kv, cerr) && kv["port"] == "8123" &&
              kv["cors-origin"] == "https://ui.local" && kv["models-dir"] == "dirA\ndirB",
          "v040: load_serve_config_file parses TOML including newline-delimited models_dir array");
    check(vx::serve::load_serve_config_file(cfg_json, kv, cerr) && kv["port"] == "8124" &&
              kv["no-vision"] == "true" && kv["models-dir"] == "./m1\n./m2",
          "v040: load_serve_config_file parses JSON including newline-delimited models_dir array");

    auto run_parse = [](std::vector<std::string> args) {
      std::vector<char*> ptrs;
      for (auto& s : args) ptrs.push_back(s.data());
      return vx::serve::parse_serve_argv(static_cast<int>(ptrs.size()), ptrs.data(), 0);
    };
    const auto parsed = run_parse({"--config", cfg_toml.string(), "--port", "9001"});
    check(parsed.at("port") == "9001" && parsed.at("cors-allow-origin") == "https://ui.local" &&
              parsed.at("model-id") == "cfg-model" && parsed.at("models-dir") == "dirA\ndirB" &&
              parsed.at("ctx-auto") == "1" && !parsed.count("ctx"),
          "v040: parse_serve_argv loads --config, CLI overrides config, normalizes --ctx auto / --cors-origin / --alias");

    // P1-10 & P1-11: CLI alias flags override config-file defaults cleanly without false conflict, and numeric --ctx clears ctx-auto
    const auto parsed_override = run_parse(
        {"--config", cfg_toml.string(), "--alias", "cli-model", "--cors-origin", "https://cli.local", "--ctx", "4096"});
    check(parsed_override.at("model-id") == "cli-model" &&
              parsed_override.at("cors-allow-origin") == "https://cli.local" &&
              parsed_override.at("ctx") == "4096" && !parsed_override.count("ctx-auto"),
          "p1-10/p1-11: CLI --alias / --cors-origin / numeric --ctx cleanly override --config defaults");

    // P1-10: Conflicting explicit CLI flags (--ctx 1 --max-context auto) must be rejected
    bool saw_ctx_conflict = false;
    try {
      (void)run_parse({"--ctx", "1", "--max-context", "auto"});
    } catch (const std::exception& e) {
      saw_ctx_conflict = std::string(e.what()).find("conflicting") != std::string::npos;
    }
    check(saw_ctx_conflict, "p1-10: conflicting CLI --ctx and --max-context rejected");

    // P1-13: Unimplemented --tensor-split must be explicitly rejected (both CLI and --config)
    bool saw_tsplit_cli_err = false;
    try {
      (void)run_parse({"--tensor-split", "70:30"});
    } catch (const std::exception& e) {
      saw_tsplit_cli_err = std::string(e.what()).find("not supported") != std::string::npos;
    }
    check(saw_tsplit_cli_err, "p1-13: CLI --tensor-split explicitly rejected as unsupported");
    bool saw_tsplit_cfg_err = false;
    try {
      (void)run_parse({"--config", cfg_tsplit.string()});
    } catch (const std::exception& e) {
      saw_tsplit_cfg_err = std::string(e.what()).find("not supported") != std::string::npos;
    }
    check(saw_tsplit_cfg_err, "p1-13: --config tensor_split explicitly rejected as unsupported");

    bool saw_typo_hint = false;
    try {
      (void)run_parse({"--prot", "8080"});
    } catch (const std::exception& e) {
      saw_typo_hint = std::string(e.what()).find("did you mean '--port'") != std::string::npos;
    }
    check(saw_typo_hint, "v040: parse_serve_argv emits Levenshtein did-you-mean hint for unknown flag");
    fs::remove_all(tmp, ec);
  }

  // 2) Live HTTP server tests:
  //    - Async early startup (/health -> 503 {"status":"loading"} -> publish_api -> 200 {"status":"ok"})
  //    - Content-negotiated GET / (HTML WebUI vs "Ollama is running") + unconditional GET /ui
  //    - OpenAI Responses API: POST /v1/responses (non-stream + SSE + reasoning + tool_calls + previous_response_id + store:false), GET/DELETE /v1/responses/{id}
  //    - Ollama /api/embed (single + batch + dimensions) and /api/embeddings
  //    - Router Mode: multi-model catalog on /v1/models & /api/tags, POST /v1/models/load & /v1/models/unload, --cors-origin
  {
    const std::string tmpl_src =
        "{%- for m in messages -%}"
        "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
        "{%- endfor -%}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    auto vd = make_test_vocab(tmpl_src);
    vx::serve::Tokenizer tok(vd);
    vx::serve::ChatTemplate tmpl(tmpl_src, "", "<|im_end|>");
    auto trie = make_trie(tok);

    struct EmbedScriptedBackend final : ScriptedBackend {
      using ScriptedBackend::ScriptedBackend;
      bool embed(const std::vector<int32_t>& tokens, std::vector<float>& out) override {
        out.assign(8, 0.0f);
        double n2 = 0.0;
        for (size_t i = 0; i < out.size(); ++i) {
          out[i] = static_cast<float>((tokens.empty() ? 1 : tokens[i % tokens.size()]) + static_cast<int>(i) + 1);
          n2 += static_cast<double>(out[i]) * static_cast<double>(out[i]);
        }
        const float inv = (n2 > 0.0) ? static_cast<float>(1.0 / std::sqrt(n2)) : 1.0f;
        for (float& v : out) v *= inv;
        return true;
      }
    };
    EmbedScriptedBackend backend(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    sc.max_active = 4;
    sc.park_slots = 0;
    vx::serve::Scheduler sched(backend, sc);

    vx::serve::ApiConfig ac;
    ac.model_id = "qwen4-usability";
    ac.thinking_default = true;
    ac.reuse = false;
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    vx::serve::HttpConfig hc;
    hc.host = "127.0.0.1";
    hc.port = 0;
    hc.cors_allow_origin = "*";
    hc.threads = 8;

    // Start server in async loading state (nullptr Api*)
    vx::serve::HttpServer svr(static_cast<vx::serve::Api*>(nullptr), hc);
    svr.set_loading_state(true, "qwen4-usability");
    svr.set_model_catalog({
        vx::serve::HttpModelEntry{"qwen4-usability", vx::serve::ModelMeta{}, false},
        vx::serve::HttpModelEntry{"gemma4-31b-local", vx::serve::ModelMeta{}, false},
    });
    svr.set_swap_handler([&](const std::string& body, std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
      const auto j = json::parse(body);
      const std::string target = j.value("model", "");
      if (target.empty()) return vx::serve::HttpReply{400, "application/json", R"({"error":{"message":"model required"}})"};
      publish(&api);
      return vx::serve::HttpReply{200, "application/json", json{{"status", "loaded"}, {"model", target}, {"loaded", true}}.dump()};
    });
    svr.set_unload_handler([&](std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
      publish(nullptr);
      return vx::serve::HttpReply{200, "application/json", R"({"status":"unloaded","loaded":false})"};
    });
    svr.start();

    httplib::Client cli("127.0.0.1", svr.port());
    cli.set_read_timeout(10);

    // 2a. Early loading state -> /health returns 503 {"status":"loading","model":"qwen4-usability"}
    {
      auto r = cli.Get("/health");
      check(r && r->status == 503, "v040: /health returns 503 while loading");
      const json hj = json::parse(r->body);
      check(hj["status"] == "loading" && hj["model"] == "qwen4-usability", "v040: /health loading payload matches");
      check(r->get_header_value("Access-Control-Allow-Origin") == "*", "v040: explicit CORS '*' header emitted");
      check(r->get_header_value("Access-Control-Allow-Methods").find("DELETE") != std::string::npos,
            "v040: CORS allows DELETE method");
    }

    // 2b. Content-negotiated GET / (HTML vs Ollama plain text) + unconditional GET /ui
    {
      auto r_plain = cli.Get("/");
      check(r_plain && r_plain->status == 200 && r_plain->body == "Ollama is running",
            "v040: GET / without text/html returns Ollama plain text");
      auto r_html = cli.Get("/", httplib::Headers{{"Accept", "text/html,application/xhtml+xml"}});
      check(r_html && r_html->status == 200 &&
                r_html->get_header_value("Content-Type").find("text/html") != std::string::npos &&
                r_html->body.find("BlackwellXceed WebUI") != std::string::npos &&
                r_html->body.find("I18N") != std::string::npos,
            "v040: GET / with Accept: text/html serves BlackwellXceed bilingual WebUI");
      auto r_ui = cli.Get("/ui");
      check(r_ui && r_ui->status == 200 &&
                r_ui->get_header_value("Content-Type").find("text/html") != std::string::npos &&
                r_ui->body.find("BlackwellXceed WebUI") != std::string::npos &&
                r_ui->body.find("editingState") != std::string::npos &&
                r_ui->body.find("editBanner") != std::string::npos &&
                r_ui->body.find("exitEditMode") != std::string::npos &&
                r_ui->body.find("Browser storage is full") != std::string::npos &&
                r_ui->body.find("chats.slice(0, 40)") == std::string::npos &&
                r_ui->body.find("ensureModelLoaded") != std::string::npos &&
                r_ui->body.find("modelLoadState") != std::string::npos &&
                r_ui->body.find("makeMsgId") != std::string::npos &&
                r_ui->body.find("mergeChatPair") != std::string::npos &&
                r_ui->body.find("editEpoch") != std::string::npos &&
                r_ui->body.find("streamEditEpoch") != std::string::npos &&
                r_ui->body.find("withStoreLock") != std::string::npos &&
                r_ui->body.find("navigator.locks") != std::string::npos &&
                r_ui->body.find("stripDraftsForStorage") != std::string::npos &&
                r_ui->body.find("replaceMsgId") != std::string::npos &&
                r_ui->body.find("canCommitRegen") != std::string::npos &&
                r_ui->body.find("sawFinishReason") != std::string::npos &&
                r_ui->body.find("reasoningOnlyNoAnswer") != std::string::npos &&
                r_ui->body.find("badFinishReason") != std::string::npos &&
                r_ui->body.find("tailMsgIds") != std::string::npos &&
                r_ui->body.find("orphanedDraft") != std::string::npos &&
                r_ui->body.find("draftChatId") != std::string::npos &&
                r_ui->body.find("sendingPending") != std::string::npos &&
                r_ui->body.find("draftEpoch") != std::string::npos &&
                r_ui->body.find("data-msg-id") != std::string::npos &&
                r_ui->body.find("d.default_max_tokens > 0") != std::string::npos &&
                r_ui->body.find("parsedMaxTok >= 1") != std::string::npos &&
                r_ui->body.find("isChatDeleted") != std::string::npos &&
                r_ui->body.find("ev && ev.error") != std::string::npos &&
                r_ui->body.find("bx_deleted") != std::string::npos &&
                r_ui->body.find("window.addEventListener(\"storage\"") != std::string::npos,
            "v040: GET /ui serves hardened BlackwellXceed WebUI with Web Locks, editEpoch, non-destructive regen, draft exclusion & max_tokens guard");
    }

    // 2c. Publish active API -> /health becomes 200 ok with loaded:true & model; /v1/models & /api/tags list full catalog
    svr.publish_api(&api);
    {
      auto r_h = cli.Get("/health");
      const json hj = json::parse(r_h->body);
      check(r_h && r_h->status == 200 && hj["status"] == "ok" && hj["loaded"] == true && hj["model"] == "qwen4-usability",
            "v040: /health flips to 200 ok with loaded=true and model ID after publish_api");
      auto r_m = cli.Get("/v1/models");
      check(r_m && r_m->status == 200, "v040: GET /v1/models -> 200");
      const json mj = json::parse(r_m->body);
      check(mj["data"].size() == 2 && mj["data"][0]["loaded"] == true && mj["data"][1]["loaded"] == false,
            "v040: /v1/models lists full catalog with loaded state");
      auto r_t = cli.Get("/api/tags");
      check(r_t && r_t->status == 200 && json::parse(r_t->body)["models"].size() == 2,
            "v040: /api/tags lists all catalog models");
    }

    // 2d. OpenAI Responses API: non-stream + previous_response_id + GET + DELETE + store:false + SSE
    {
      auto t1 = tok.encode("<think>step1</think>Answer One", true);
      t1.push_back(tok.data().eos);
      backend.set_script(t1);
      auto r1 = cli.Post("/v1/responses",
                         R"({"model":"qwen4-usability","instructions":"Be concise.","input":"First question","temperature":0})",
                         "application/json");
      check(r1 && r1->status == 200, "v040: POST /v1/responses non-stream -> 200");
      const json j1 = json::parse(r1->body);
      const std::string id1 = j1["id"].get<std::string>();
      check(j1["object"] == "response" && j1["status"] == "completed" && j1["output_text"] == "Answer One",
            "v040: /v1/responses returns canonical object + output_text");

      // GET /v1/responses/{id}
      auto rg = cli.Get(("/v1/responses/" + id1).c_str());
      check(rg && rg->status == 200 && json::parse(rg->body)["id"] == id1,
            "v040: GET /v1/responses/{id} retrieves stored response");

      // Multi-turn continuation via previous_response_id
      auto t2 = tok.encode("Answer Two", true);
      t2.push_back(tok.data().eos);
      backend.set_script(t2);
      auto r2 = cli.Post("/v1/responses",
                         json{{"model", "qwen4-usability"}, {"previous_response_id", id1}, {"input", "Follow up"}, {"temperature", 0}}.dump(),
                         "application/json");
      check(r2 && r2->status == 200, "v040: POST /v1/responses with previous_response_id -> 200");
      const json j2 = json::parse(r2->body);
      check(j2["previous_response_id"] == id1 && j2["output_text"] == "Answer Two",
            "v040: previous_response_id echoes and continues turn");

      // Unknown previous_response_id -> 400
      auto r_bad_prev = cli.Post("/v1/responses",
                                 R"({"model":"qwen4-usability","previous_response_id":"resp_nonexistent","input":"hi"})",
                                 "application/json");
      check(r_bad_prev && r_bad_prev->status == 400, "v040: unknown previous_response_id -> 400");

      // DELETE /v1/responses/{id} -> 200 then GET -> 404
      auto rd = cli.Delete(("/v1/responses/" + id1).c_str());
      check(rd && rd->status == 200 && json::parse(rd->body)["deleted"] == true,
            "v040: DELETE /v1/responses/{id} returns deleted=true");
      auto rg404 = cli.Get(("/v1/responses/" + id1).c_str());
      check(rg404 && rg404->status == 404, "v040: GET deleted response returns 404");

      // store: false does not persist
      auto t3 = tok.encode("Ephemeral", true);
      t3.push_back(tok.data().eos);
      backend.set_script(t3);
      auto r3 = cli.Post("/v1/responses",
                         R"({"model":"qwen4-usability","input":"temp","store":false,"temperature":0})",
                         "application/json");
      check(r3 && r3->status == 200, "v040: store:false -> 200");
      const std::string id3 = json::parse(r3->body)["id"].get<std::string>();
      auto rg3 = cli.Get(("/v1/responses/" + id3).c_str());
      check(rg3 && rg3->status == 404, "v040: store:false response is not persisted");

      // Streaming SSE /v1/responses with reasoning + text + tool_call
      const std::string s_script =
          "<think>plan</think>Hi\n<tool_call>\n<function=lookup>\n<parameter=q>\ntest\n</parameter>\n</function>\n</tool_call>";
      auto ts = tok.encode(s_script, true);
      ts.push_back(tok.data().eos);
      backend.set_script(ts);
      const json sreq = {
          {"model", "qwen4-usability"},
          {"input", "run tool"},
          {"stream", true},
          {"temperature", 0},
          {"tools", json::array({json{{"type", "function"}, {"name", "lookup"},
                                      {"parameters", {{"type", "object"}, {"properties", {{"q", {{"type", "string"}}}}}}}}})},
      };
      auto rs = cli.Post("/v1/responses", sreq.dump(), "application/json");
      check(rs && rs->status == 200, "v040: POST /v1/responses stream=true -> 200");
      check(rs->body.find("event: response.created\n") != std::string::npos &&
                rs->body.find("event: response.reasoning_summary_text.delta\n") != std::string::npos &&
                rs->body.find("event: response.output_text.delta\n") != std::string::npos &&
                rs->body.find("event: response.function_call_arguments.delta\n") != std::string::npos &&
                rs->body.find("event: response.completed\n") != std::string::npos,
            "v040: /v1/responses SSE emits full lifecycle events");

      // R12: Responses SSE persists stored record BEFORE emitting response.completed (0ms immediate GET + previous_response_id)
      const size_t ev_pos = rs->body.find("event: response.completed\ndata: ");
      check(ev_pos != std::string::npos, "v040-r12: found response.completed SSE event payload");
      const size_t line_start = ev_pos + std::strlen("event: response.completed\ndata: ");
      const size_t line_end = rs->body.find('\n', line_start);
      const json comp_ev = json::parse(rs->body.substr(line_start, line_end - line_start));
      const std::string sse_resp_id = comp_ev["response"]["id"].get<std::string>();
      auto r_imm = cli.Get(("/v1/responses/" + sse_resp_id).c_str());
      check(r_imm && r_imm->status == 200 && json::parse(r_imm->body)["id"] == sse_resp_id,
            "v040-r12: immediate GET /v1/responses/{id} succeeds right after SSE response.completed");
      auto t_follow = tok.encode("Continued", true);
      t_follow.push_back(tok.data().eos);
      backend.set_script(t_follow);
      auto r_follow = cli.Post("/v1/responses",
                               json{{"model", "qwen4-usability"},
                                    {"previous_response_id", sse_resp_id},
                                    {"input", "next turn"},
                                    {"temperature", 0}}.dump(),
                               "application/json");
      check(r_follow && r_follow->status == 200 && json::parse(r_follow->body)["output_text"] == "Continued",
            "v040-r12: immediate previous_response_id continuation succeeds right after SSE response.completed");
    }

    // 2e. Ollama /api/embed (single + batch + dimensions) & /api/embeddings
    {
      auto re1 = cli.Post("/api/embed", R"({"model":"qwen4-usability","input":["hello","world"],"dimensions":4})", "application/json");
      check(re1 && re1->status == 200, "v040: POST /api/embed batch -> 200");
      const json ej1 = json::parse(re1->body);
      check(ej1["embeddings"].is_array() && ej1["embeddings"].size() == 2 && ej1["embeddings"][0].size() == 4,
            "v040: /api/embed returns 2 vectors truncated to dimensions=4");

      auto re2 = cli.Post("/api/embeddings", R"({"model":"qwen4-usability","prompt":"hello"})", "application/json");
      check(re2 && re2->status == 200, "v040: POST /api/embeddings -> 200");
      const json ej2 = json::parse(re2->body);
      check(ej2["embedding"].is_array() && ej2["embedding"].size() == 8,
            "v040: /api/embeddings returns 8-dim vector");
    }

    // 2f. Router Mode POST /v1/models/unload -> /health 200 loaded:false -> POST /v1/models/load -> /health 200 ok
    {
      auto ru = cli.Post("/v1/models/unload", "{}", "application/json");
      check(ru && ru->status == 200 && json::parse(ru->body)["loaded"] == false,
            "v040: POST /v1/models/unload -> 200 unloaded");
      auto rh_un = cli.Get("/health");
      check(rh_un && rh_un->status == 200 && json::parse(rh_un->body)["loaded"] == false,
            "v040: /health reports 200 loaded=false in idle Router Mode");
      auto rl = cli.Post("/v1/models/load", R"({"model":"qwen4-usability"})", "application/json");
      check(rl && rl->status == 200 && json::parse(rl->body)["loaded"] == true,
            "v040: POST /v1/models/load reloads model");
      auto rh_re = cli.Get("/health");
      check(rh_re && rh_re->status == 200 && json::parse(rh_re->body)["status"] == "ok",
            "v040: /health is 200 ok after reload");
    }

    sched.stop();
    svr.stop();
  }

  // 3) Part B Codex R1-R12 Hardening Regressions:
  //    - bundle_discovery: incomplete split rejection, (stem, total) coexistence + invariant shard-1 stem IDs,
  //      bare m.gguf vs split m.gguf-00001-of-00002 ambiguous rm refusal, trailing-slash/`.`, repo-slug conflict refusal,
  //      multi-model subdir single-model deletion + empty subdir pruning.
  {
    const fs::path rtmp = fs::temp_directory_path() / "vx_v040_r12_hardening";
    std::error_code ec;
    fs::remove_all(rtmp, ec);
    fs::create_directories(rtmp / "org__demo", ec);
    fs::create_directories(rtmp / "org__multi", ec);
    {
      auto write_min_gguf_r12 = [](const fs::path& p) {
        std::ofstream f(p, std::ios::binary);
        const uint32_t ver = 3;
        const uint64_t zero = 0;
        f.write("GGUF", 4);
        f.write(reinterpret_cast<const char*>(&ver), 4);
        f.write(reinterpret_cast<const char*>(&zero), 8);
        f.write(reinterpret_cast<const char*>(&zero), 8);
      };
      // Incomplete split (missing shard 2) must be rejected
      write_min_gguf_r12(rtmp / "broken-00001-of-00002.gguf");
      // Coexisting (coex, 2) and (coex, 3) split groups
      write_min_gguf_r12(rtmp / "coex-00001-of-00002.gguf");
      write_min_gguf_r12(rtmp / "coex-00002-of-00002.gguf");
      write_min_gguf_r12(rtmp / "coex-00001-of-00003.gguf");
      write_min_gguf_r12(rtmp / "coex-00002-of-00003.gguf");
      write_min_gguf_r12(rtmp / "coex-00003-of-00003.gguf");
      // Single m.gguf + split m.gguf-00001-of-00002.gguf collision
      write_min_gguf_r12(rtmp / "m.gguf");
      write_min_gguf_r12(rtmp / "m.gguf-00001-of-00002.gguf");
      write_min_gguf_r12(rtmp / "m.gguf-00002-of-00002.gguf");
      // Repo-slug vs root model conflict
      write_min_gguf_r12(rtmp / "org__demo.gguf");
      write_min_gguf_r12(rtmp / "org__demo" / "inner.gguf");
      // Multi-model subdir
      write_min_gguf_r12(rtmp / "org__multi" / "a.gguf");
      std::ofstream(rtmp / "org__multi" / "a.gguf.vx_rev", std::ios::binary) << "revA";
      write_min_gguf_r12(rtmp / "org__multi" / "b.gguf");
    }

    check(vx::serve::discover_serve_bundle(rtmp / "broken-00001-of-00002.gguf").model_path.empty(),
          "v040-r12: discover_serve_bundle rejects incomplete split GGUF");
    const auto scanned = vx::serve::scan_serve_models_dir(rtmp);
    auto has_id = [&](std::string_view id) {
      return std::any_of(scanned.begin(), scanned.end(), [&](const auto& b) { return b.model_id == id; });
    };
    check(!has_id("broken-00001-of-00002") && !has_id("broken"),
          "v040-r12: scan_serve_models_dir rejects incomplete split GGUF");
    check(has_id("coex-00001-of-00002") && has_id("coex-00001-of-00003"),
          "v040-r12: coexisting (stem, 2) and (stem, 3) split groups get distinct invariant shard-1 IDs");

    std::string rem_id, rem_err;
    check(!vx::serve::remove_cached_serve_model("m.gguf", rem_id, rem_err, rtmp) &&
              rem_err.find("ambiguous") != std::string::npos,
          "v040-r12: remove_cached_serve_model refuses ambiguous bare m.gguf colliding with split short stem");
    check(!vx::serve::remove_cached_serve_model("org__demo", rem_id, rem_err, rtmp) &&
              rem_err.find("hf:org/repo") != std::string::npos,
          "v040-r12: remove_cached_serve_model refuses bare org__demo colliding with repo dir and root model");
    check(vx::serve::remove_cached_serve_model("hf:org/demo", rem_id, rem_err, rtmp) &&
              !fs::exists(rtmp / "org__demo", ec) && fs::exists(rtmp / "org__demo.gguf", ec),
          "v040-r12: explicit hf:org/demo removes repo dir without touching root org__demo.gguf");

    const fs::path trailing_slash = rtmp / "";
    const fs::path dot_root = rtmp / ".";
    check(vx::serve::remove_cached_serve_model("coex-00001-of-00002", rem_id, rem_err, trailing_slash) &&
              !fs::exists(rtmp / "coex-00001-of-00002.gguf", ec) &&
              !fs::exists(rtmp / "coex-00002-of-00002.gguf", ec) &&
              fs::exists(rtmp / "coex-00001-of-00003.gguf", ec),
          "v040-r12: trailing-slash remove deletes only target (stem, 2) split shards");
    const auto after_del = vx::serve::scan_serve_models_dir(rtmp);
    check(std::any_of(after_del.begin(), after_del.end(),
                      [](const auto& b) { return b.model_id == "coex-00001-of-00003"; }),
          "v040-r12: sibling split retains invariant shard-1 stem ID after deletion");

    check(vx::serve::remove_cached_serve_model("a", rem_id, rem_err, dot_root) &&
              !fs::exists(rtmp / "org__multi" / "a.gguf", ec) &&
              !fs::exists(rtmp / "org__multi" / "a.gguf.vx_rev", ec) &&
              fs::exists(rtmp / "org__multi" / "b.gguf", ec),
          "v040-r12: removing single model in multi-model subdir preserves sibling and cleans .vx_rev");
    check(vx::serve::remove_cached_serve_model("org__multi/b", rem_id, rem_err, rtmp) &&
              !fs::exists(rtmp / "org__multi", ec),
          "v040-r12: removing last model in subdir prunes empty directory");

    fs::remove_all(rtmp, ec);
  }

  // 4) Part B Codex R12: Initial startup load serialization under swap_mu with concurrent /v1/models/load
  {
    const std::string tmpl_src = "{%- for m in messages -%}{{ m['content'] }}{%- endfor -%}";
    auto vd = make_test_vocab(tmpl_src);
    vx::serve::Tokenizer tok(vd);
    vx::serve::ChatTemplate tmpl(tmpl_src, "", "<|im_end|>");
    auto trie = make_trie(tok);
    ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    sc.max_active = 2;
    sc.park_slots = 0;
    vx::serve::Scheduler sched(backend, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "init-model";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    vx::serve::HttpConfig hc;
    hc.host = "127.0.0.1";
    hc.port = 0;
    hc.threads = 4;

    vx::serve::HttpServer svr(static_cast<vx::serve::Api*>(nullptr), hc);
    svr.set_loading_state(true, "init-model");
    std::atomic<bool> init_done{false};
    std::atomic<bool> swap_saw_init_done{false};
    svr.set_swap_handler([&](const std::string&, std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
      swap_saw_init_done.store(init_done.load(std::memory_order_acquire), std::memory_order_release);
      publish(&api);
      return vx::serve::HttpReply{200, "application/json", R"({"status":"loaded","loaded":true,"model":"second-model"})"};
    });
    svr.start();

    std::string init_err;
    std::thread init_th([&]() {
      (void)svr.load_initial_api(
          "init-model",
          [&]() -> vx::serve::Api* {
            std::this_thread::sleep_for(std::chrono::milliseconds(120));
            init_done.store(true, std::memory_order_release);
            return &api;
          },
          init_err);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    httplib::Client cli_h("127.0.0.1", svr.port());
    cli_h.set_read_timeout(10);
    auto r_h = cli_h.Get("/health");
    check(r_h && r_h->status == 503 && json::parse(r_h->body)["status"] == "loading",
          "v040-r12: /health returns 503 loading while load_initial_api is active");

    // Fire concurrent /v1/models/load while load_initial_api holds swap_mu -> must serialize strictly after init_done!
    auto r_l = cli_h.Post("/v1/models/load", R"({"model":"second-model"})", "application/json");
    init_th.join();
    check(r_l && r_l->status == 200 && swap_saw_init_done.load(),
          "v040-r12: /v1/models/load serializes cleanly behind load_initial_api under swap_mu");

    sched.stop();
    svr.stop();
  }

  // 5) Proactive P0-1: Cache-external symlink/junction deletion & traversal guard
  {
    const fs::path ext_dir = fs::temp_directory_path() / "vx_v040_p01_external_target";
    const fs::path cache_dir = fs::temp_directory_path() / "vx_v040_p01_cache";
    std::error_code ec;
    // Remove links safely before remove_all
    fs::remove(cache_dir / "org__ext", ec);
    fs::remove(cache_dir / "org__nested" / "escape", ec);
    fs::remove_all(cache_dir, ec);
    fs::remove_all(ext_dir, ec);
    fs::create_directories(ext_dir, ec);
    fs::create_directories(cache_dir / "org__nested", ec);
    {
      auto write_min_g = [](const fs::path& p) {
        std::ofstream f(p, std::ios::binary);
        uint32_t v = 3; uint64_t z = 0;
        f.write("GGUF", 4); f.write(reinterpret_cast<const char*>(&v), 4);
        f.write(reinterpret_cast<const char*>(&z), 8); f.write(reinterpret_cast<const char*>(&z), 8);
      };
      write_min_g(ext_dir / "secret.gguf");
      write_min_g(cache_dir / "org__nested" / "local.gguf");
    }
    const fs::path ext_link = cache_dir / "org__ext";
    const fs::path nested_link = cache_dir / "org__nested" / "escape";
    bool links_created = false;
#if defined(_WIN32)
    {
      const std::string cmd1 = "cmd /C mklink /J \"" + ext_link.string() + "\" \"" + ext_dir.string() + "\" >NUL 2>&1";
      const std::string cmd2 = "cmd /C mklink /J \"" + nested_link.string() + "\" \"" + ext_dir.string() + "\" >NUL 2>&1";
      links_created = (std::system(cmd1.c_str()) == 0) && (std::system(cmd2.c_str()) == 0);
    }
#else
    {
      std::error_code ec1, ec2;
      fs::create_directory_symlink(ext_dir, ext_link, ec1);
      fs::create_directory_symlink(ext_dir, nested_link, ec2);
      links_created = !ec1 && !ec2;
    }
#endif
    check(links_created, "p0-1: created external directory junction/symlink for security test");
    if (links_created) {
      const auto sc = vx::serve::scan_serve_models_dir(cache_dir);
      const bool leaked_secret = std::any_of(sc.begin(), sc.end(), [](const auto& b) {
        return b.display_name == "secret" || b.model_id.find("secret") != std::string::npos;
      });
      check(!leaked_secret, "p0-1: scan_serve_models_dir never traverses external junction/symlink");

      std::string rem_id, rem_err;
      check(!vx::serve::remove_cached_serve_model("hf:org/ext", rem_id, rem_err, cache_dir),
            "p0-1: remove_cached_serve_model refuses hf:org/ext pointing outside cache root");
      check(fs::exists(ext_dir / "secret.gguf", ec),
            "p0-1: external target file survives hf:org/ext refusal");
      check(!vx::serve::remove_cached_serve_model("org__ext/secret", rem_id, rem_err, cache_dir),
            "p0-1: remove_cached_serve_model refuses org__ext/secret");
      check(!vx::serve::remove_cached_serve_model("hf:org/nested", rem_id, rem_err, cache_dir),
            "p0-1: remove_cached_serve_model refuses repo dir containing nested junction/symlink");
      check(fs::exists(ext_dir / "secret.gguf", ec),
            "p0-1: external target file survives nested junction refusal");
    }
    fs::remove(nested_link, ec);
    fs::remove(ext_link, ec);
    fs::remove_all(cache_dir, ec);
    fs::remove_all(ext_dir, ec);
  }

  // 6) Proactive P0-2: Stable directory-qualified canonical IDs for subdir models + bare short stem rm rules
  {
    const fs::path p02 = fs::temp_directory_path() / "vx_v040_p02_stable_ids";
    std::error_code ec;
    fs::remove_all(p02, ec);
    fs::create_directories(p02 / "b__repo", ec);
    auto write_min_g_p02 = [](const fs::path& p) {
      std::ofstream f(p, std::ios::binary);
      uint32_t v = 3; uint64_t z = 0;
      f.write("GGUF", 4); f.write(reinterpret_cast<const char*>(&v), 4);
      f.write(reinterpret_cast<const char*>(&z), 8); f.write(reinterpret_cast<const char*>(&z), 8);
    };
    {
      write_min_g_p02(p02 / "b__repo" / "m.gguf");
    }
    const auto s1 = vx::serve::scan_serve_models_dir(p02);
    check(s1.size() == 1 && s1[0].model_id == "b__repo/m",
          "p0-2: lone subdir model receives stable directory-qualified ID b__repo/m");

    fs::create_directories(p02 / "a__repo", ec);
    {
      write_min_g_p02(p02 / "a__repo" / "m.gguf");
    }
    const auto s2 = vx::serve::scan_serve_models_dir(p02);
    auto has_id = [](const auto& vec, std::string_view id) {
      return std::any_of(vec.begin(), vec.end(), [&](const auto& b) { return b.model_id == id; });
    };
    check(s2.size() == 2 && has_id(s2, "a__repo/m") && has_id(s2, "b__repo/m"),
          "p0-2: adding a__repo/m.gguf preserves b__repo/m canonical ID without shifting");

    std::string rem_id, rem_err;
    check(!vx::serve::remove_cached_serve_model("m", rem_id, rem_err, p02) &&
              rem_err.find("ambiguous") != std::string::npos &&
              fs::exists(p02 / "a__repo" / "m.gguf", ec) && fs::exists(p02 / "b__repo" / "m.gguf", ec),
          "p0-2: bare short stem 'm' refused with ambiguity error when multiple subdirs match");

    {
      write_min_g_p02(p02 / "m.gguf");
    }
    check(vx::serve::remove_cached_serve_model("m", rem_id, rem_err, p02) && rem_id == "m" &&
              !fs::exists(p02 / "m.gguf", ec) &&
              fs::exists(p02 / "a__repo" / "m.gguf", ec) && fs::exists(p02 / "b__repo" / "m.gguf", ec),
          "p0-2: bare short stem 'm' succeeds on exact root match without touching subdir models");

    check(vx::serve::remove_cached_serve_model("a__repo/m", rem_id, rem_err, p02) && rem_id == "a__repo/m",
          "p0-2: exact qualified ID a__repo/m removes target cleanly");
    check(vx::serve::remove_cached_serve_model("m", rem_id, rem_err, p02) && rem_id == "b__repo/m" &&
              !fs::exists(p02 / "b__repo", ec),
          "p0-2: bare short stem 'm' succeeds when strictly unique across cache and prunes empty subdir");
    fs::remove_all(p02, ec);
  }

  // 7) Proactive P0-3: Duplicate/inconsistent split shard index guard & exact verified shard_paths deletion
  {
    const fs::path p03 = fs::temp_directory_path() / "vx_v040_p03_dup_shards";
    std::error_code ec;
    fs::remove_all(p03, ec);
    fs::create_directories(p03, ec);
    {
      auto write_min_gguf_p03 = [](const fs::path& p) {
        std::ofstream f(p, std::ios::binary);
        const uint32_t ver = 3;
        const uint64_t zero = 0;
        f.write("GGUF", 4);
        f.write(reinterpret_cast<const char*>(&ver), 4);
        f.write(reinterpret_cast<const char*>(&zero), 8);
        f.write(reinterpret_cast<const char*>(&zero), 8);
      };
      write_min_gguf_p03(p03 / "ok-00001-of-00002.gguf");
      write_min_gguf_p03(p03 / "ok-00002-of-00002.gguf");
      std::ofstream(p03 / "ok-00001-of-00002.gguf.keep", std::ios::binary) << "KEEP";
      // Out-of-range shard_idx=3 in a 2-shard group must mark group inconsistent and reject discovery/deletion
      write_min_gguf_p03(p03 / "bad-00001-of-00002.gguf");
      write_min_gguf_p03(p03 / "bad-00002-of-00002.gguf");
      write_min_gguf_p03(p03 / "bad-00003-of-00002.gguf");
      // Duplicate shard index via differing extension case (.gguf + .GGUF) on case-sensitive filesystems
      write_min_gguf_p03(p03 / "dup-00001-of-00002.gguf");
      write_min_gguf_p03(p03 / "dup-00002-of-00002.gguf");
      write_min_gguf_p03(p03 / "dup-00002-of-00002.GGUF");
    }
    int dup_file_count = 0;
    for (const auto& ent : fs::directory_iterator(p03, ec)) {
      const std::string fn = ent.path().filename().string();
      if (fn.rfind("dup-", 0) == 0) ++dup_file_count;
    }

    const auto sc = vx::serve::scan_serve_models_dir(p03);
    const auto ok_it = std::find_if(sc.begin(), sc.end(), [](const auto& b) { return b.model_id == "ok-00001-of-00002"; });
    check(ok_it != sc.end() && ok_it->shard_paths.size() == 2 &&
              ok_it->shard_paths[0].filename() == "ok-00001-of-00002.gguf" &&
              ok_it->shard_paths[1].filename() == "ok-00002-of-00002.gguf",
          "p0-3: valid split group records exact 1-per-index verified shard_paths");

    const bool saw_bad = std::any_of(sc.begin(), sc.end(), [](const auto& b) { return b.display_name == "bad"; });
    check(!saw_bad && vx::serve::discover_serve_bundle(p03 / "bad-00001-of-00002.gguf").model_path.empty(),
          "p0-3: inconsistent split group with out-of-range shard rejected from discovery");

    std::string rem_id, rem_err;
    check(!vx::serve::remove_cached_serve_model("bad-00001-of-00002", rem_id, rem_err, p03) &&
              fs::exists(p03 / "bad-00001-of-00002.gguf", ec),
          "p0-3: remove_cached_serve_model refuses inconsistent split group");

    if (dup_file_count == 3) {
      const bool saw_dup = std::any_of(sc.begin(), sc.end(), [](const auto& b) { return b.display_name == "dup"; });
      check(!saw_dup && vx::serve::discover_serve_bundle(p03 / "dup-00001-of-00002.gguf").model_path.empty(),
            "p0-3: duplicate shard_idx (.gguf + .GGUF) split group rejected from discovery");
      check(!vx::serve::remove_cached_serve_model("dup-00001-of-00002", rem_id, rem_err, p03) &&
                fs::exists(p03 / "dup-00002-of-00002.gguf", ec) && fs::exists(p03 / "dup-00002-of-00002.GGUF", ec),
            "p0-3: duplicate shard_idx split group refused on deletion");
    }

    check(vx::serve::remove_cached_serve_model("ok-00001-of-00002", rem_id, rem_err, p03) &&
              !fs::exists(p03 / "ok-00001-of-00002.gguf", ec) &&
              !fs::exists(p03 / "ok-00002-of-00002.gguf", ec) &&
              fs::exists(p03 / "ok-00001-of-00002.gguf.keep", ec),
          "p0-3: valid split removal deletes exact verified shard_paths without touching sibling files");
    fs::remove_all(p03, ec);
  }

  // 8) Proactive CX P1-8 & CX P1-9:
  //    - /v1/responses active model validation (404 on unknown), Router auto-swap to cataloged model B,
  //      actual runtime model ID recorded (stream & non-stream)
  //    - parallel_tool_calls: false & Anthropic disable_parallel_tool_use: true single-tool enforcement
  //    - Text A -> Tool call -> Text B Responses SSE strict output_index & buffer consistency
  //    - Router unknown-model load/unload 404 preserves live model A
  //    - Single-model unload without reload handler refused (501)
  //    - Shutdown while /v1/models/load waits on load_initial_api completes without deadlock!
  {
    const std::string tmpl_src =
        "{%- for m in messages -%}"
        "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
        "{%- endfor -%}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    auto vd = make_test_vocab(tmpl_src);
    vx::serve::Tokenizer tok(vd);
    vx::serve::ChatTemplate tmpl(tmpl_src, "", "<|im_end|>");
    auto trie = make_trie(tok);

    ScriptedBackend backend_a(tok.n_vocab(), tok.data().eos);
    ScriptedBackend backend_b(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    sc.max_active = 4;
    sc.park_slots = 0;
    vx::serve::Scheduler sched_a(backend_a, sc);
    vx::serve::Scheduler sched_b(backend_b, sc);

    vx::serve::ApiConfig ac_a;
    ac_a.model_id = "model-a";
    ac_a.thinking_default = false;
    ac_a.reuse = false;
    vx::serve::Api api_a(sched_a, tok, &tmpl, trie, ac_a);

    vx::serve::ApiConfig ac_b = ac_a;
    ac_b.model_id = "model-b";
    vx::serve::Api api_b(sched_b, tok, &tmpl, trie, ac_b);

    // 8a. parallel_tool_calls: false & Anthropic disable_parallel_tool_use: true (tool_choice=auto, no GBNF!)
    {
      const std::string two_calls =
          "<tool_call>\n<function=lookup>\n<parameter=q>\nfirst\n</parameter>\n</function>\n</tool_call>\n"
          "<tool_call>\n<function=lookup>\n<parameter=q>\nsecond\n</parameter>\n</function>\n</tool_call>";
      auto toks_two = tok.encode(two_calls, true);
      toks_two.push_back(tok.data().eos);
      const json tools_def = json::array({json{
          {"type", "function"},
          {"function", {{"name", "lookup"}, {"parameters", {{"type", "object"}, {"properties", {{"q", {{"type", "string"}}}}}}}}}}});

      backend_a.set_script(toks_two);
      const json req_par_on = {{"model", "model-a"}, {"messages", json::array({{{"role", "user"}, {"content", "go"}}})},
                               {"tools", tools_def}, {"tool_choice", "auto"}, {"parallel_tool_calls", true}, {"temperature", 0}};
      auto r_on = api_a.chat(req_par_on.dump());
      check(r_on.reply.status == 200 && json::parse(r_on.reply.body)["choices"][0]["message"]["tool_calls"].size() == 2,
            "p1-8: parallel_tool_calls=true emits both tool calls");

      backend_a.set_script(toks_two);
      const json req_par_off = {{"model", "model-a"}, {"messages", json::array({{{"role", "user"}, {"content", "go"}}})},
                                {"tools", tools_def}, {"tool_choice", "auto"}, {"parallel_tool_calls", false}, {"temperature", 0}};
      auto r_off = api_a.chat(req_par_off.dump());
      check(r_off.reply.status == 200 && json::parse(r_off.reply.body)["choices"][0]["message"]["tool_calls"].size() == 1,
            "p1-8: parallel_tool_calls=false enforces single tool call under tool_choice=auto");

      backend_a.set_script(toks_two);
      const json anth_req = {
          {"model", "model-a"},
          {"max_tokens", 256},
          {"temperature", 0},
          {"messages", json::array({{{"role", "user"}, {"content", "go"}}})},
          {"tools", json::array({{{"name", "lookup"}, {"input_schema", {{"type", "object"}, {"properties", {{"q", {{"type", "string"}}}}}}}}})},
          {"tool_choice", {{"type", "auto"}, {"disable_parallel_tool_use", true}}}};
      auto r_anth = vx::serve::anthropic_messages(api_a, anth_req.dump(), "model-a");
      check(r_anth.reply.status == 200, "p1-8: Anthropic disable_parallel_tool_use=true returns 200");
      const json anth_j = json::parse(r_anth.reply.body);
      int tool_use_cnt = 0;
      for (const auto& blk : anth_j["content"]) {
        if (blk.value("type", "") == "tool_use") ++tool_use_cnt;
      }
      check(tool_use_cnt == 1 && anth_j["stop_reason"] == "tool_use",
            "p1-8: Anthropic disable_parallel_tool_use=true enforces single tool_use block");
    }

    // 8b. Text A -> Tool call -> Text B streaming on /v1/responses (strict output_index + buffer consistency)
    {
      const std::string interleaved =
          "Alpha\n<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>\nBeta";
      auto toks_int = tok.encode(interleaved, true);
      toks_int.push_back(tok.data().eos);
      backend_a.set_script(toks_int);

      const json req_int = {
          {"model", "default"},
          {"input", "interleaved"},
          {"stream", true},
          {"temperature", 0},
          {"tools", json::array({{{"type", "function"}, {"name", "lookup"},
                                  {"parameters", {{"type", "object"}, {"properties", {{"q", {{"type", "string"}}}}}}}}})}};
      auto rr = api_a.responses(req_int.dump());
      check(rr.stream != nullptr, "p1-8: interleaved Text A -> Tool -> Text B stream created");
      std::string sse_all;
      if (rr.stream) {
        std::string ev;
        bool to = false;
        while (rr.stream->pop(ev, 5000, to)) {
          sse_all += rr.sse_chunk(ev);
          if (ev == "[DONE]") break;
        }
      }
      // Parse every `data: {...}` line in SSE order
      std::vector<json> evs;
      std::istringstream iss(sse_all);
      std::string line;
      while (std::getline(iss, line)) {
        if (line.rfind("data: ", 0) == 0) {
          evs.push_back(json::parse(line.substr(6)));
        }
      }
      int pos_done0 = -1, pos_add1 = -1, pos_done1 = -1, pos_add2 = -1;
      json completed_resp;
      for (int i = 0; i < static_cast<int>(evs.size()); ++i) {
        const std::string tp = evs[static_cast<size_t>(i)].value("type", "");
        const int oi = evs[static_cast<size_t>(i)].value("output_index", -1);
        if (tp == "response.output_item.done" && oi == 0 && pos_done0 < 0) pos_done0 = i;
        if (tp == "response.output_item.added" && oi == 1 && pos_add1 < 0) pos_add1 = i;
        if (tp == "response.output_item.done" && oi == 1 && pos_done1 < 0) pos_done1 = i;
        if (tp == "response.output_item.added" && oi == 2 && pos_add2 < 0) pos_add2 = i;
        if (tp == "response.completed") completed_resp = evs[static_cast<size_t>(i)]["response"];
      }
      check(pos_done0 >= 0 && pos_add1 > pos_done0 && pos_done1 > pos_add1 && pos_add2 > pos_done1,
            "p1-8: Text A -> Tool -> Text B closes output_index 0 before 1 and 1 before 2");
      check(completed_resp.is_object() && completed_resp["model"] == "model-a" &&
                completed_resp["output"].size() == 3 &&
                completed_resp["output"][0]["type"] == "message" &&
                completed_resp["output"][0]["content"][0]["text"] == "Alpha" &&
                completed_resp["output"][1]["type"] == "function_call" &&
                completed_resp["output"][1]["name"] == "lookup" &&
                completed_resp["output"][2]["type"] == "message" &&
                completed_resp["output"][2]["content"][0]["text"] == "Beta" &&
                completed_resp["output_text"] == "AlphaBeta",
            "p1-8: Text A -> Tool -> Text B records exact 3-item output order, concatenated output_text, and runtime model ID");
    }

    // 8c. Single-model direct Api::responses unknown model -> 404 + actual runtime model echo
    {
      auto r_unk = api_a.responses(R"({"model":"unknown-b","input":"hi","temperature":0})");
      check(r_unk.reply.status == 404 && json::parse(r_unk.reply.body)["error"]["code"] == "model_not_found",
            "p1-8: /v1/responses rejects unknown model with 404 model_not_found");
      auto t_def = tok.encode("Ok", true);
      t_def.push_back(tok.data().eos);
      backend_a.set_script(t_def);
      auto r_def = api_a.responses(R"({"model":"default","input":"hi","temperature":0})");
      check(r_def.reply.status == 200 && json::parse(r_def.reply.body)["model"] == "model-a",
            "p1-8: /v1/responses non-stream records actual runtime model ID instead of 'default'");
    }

    // 8d. Router Mode HTTP: unknown model -> 404 without unloading A; cataloged model B -> auto-swap & runtime ID;
    //     unknown model on /v1/models/load & /v1/models/unload -> 404 preserving live model A!
    {
      vx::serve::HttpConfig hc;
      hc.host = "127.0.0.1";
      hc.port = 0;
      hc.threads = 6;
      vx::serve::HttpServer svr(&api_a, hc);
      svr.set_model_catalog({
          vx::serve::HttpModelEntry{"model-a", vx::serve::ModelMeta{}, true},
          vx::serve::HttpModelEntry{"model-b", vx::serve::ModelMeta{}, false},
      });
      std::atomic<int> swap_calls{0};
      std::atomic<int> unload_calls{0};
      svr.set_swap_handler([&](const std::string& body, std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
        ++swap_calls;
        const std::string tgt = json::parse(body).value("model", "");
        if (tgt == "model-a") {
          publish(&api_a);
          return vx::serve::HttpReply{200, "application/json", R"({"status":"loaded","model":"model-a","loaded":true})"};
        }
        if (tgt == "model-b") {
          publish(&api_b);
          return vx::serve::HttpReply{200, "application/json", R"({"status":"loaded","model":"model-b","loaded":true})"};
        }
        return vx::serve::HttpReply{404, "application/json", R"({"error":{"message":"not found","code":"model_not_found"}})"};
      });
      svr.set_unload_handler([&](std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
        ++unload_calls;
        publish(nullptr);
        return vx::serve::HttpReply{200, "application/json", R"({"status":"unloaded","loaded":false})"};
      });
      svr.start();

      httplib::Client cli("127.0.0.1", svr.port());
      cli.set_read_timeout(10);

      // Unknown model on /v1/responses -> 404, swap NOT called, model-a still loaded
      auto r_resp_404 = cli.Post("/v1/responses", R"({"model":"nonexistent-c","input":"hi","temperature":0})", "application/json");
      check(r_resp_404 && r_resp_404->status == 404 && json::parse(r_resp_404->body)["error"]["code"] == "model_not_found" &&
                swap_calls.load() == 0,
            "p1-8/p1-9: Router /v1/responses unknown model -> 404 without unloading live model-a");

      // Unknown model on /v1/models/load -> 404 BEFORE swap_fn or unloading model-a
      auto r_load_404 = cli.Post("/v1/models/load", R"({"model":"nonexistent-c"})", "application/json");
      check(r_load_404 && r_load_404->status == 404 && swap_calls.load() == 0,
            "p1-9: Router /v1/models/load unknown model -> 404 without unloading live model-a");

      // Unknown model on /v1/models/unload -> 404 BEFORE unloading live model-a
      auto r_un_404 = cli.Post("/v1/models/unload", R"({"model":"model-b"})", "application/json");
      check(r_un_404 && r_un_404->status == 404 && unload_calls.load() == 0,
            "p1-9: /v1/models/unload mismatched model -> 404 without unloading live model-a");

      // Verify model-a is still live!
      auto r_mods = cli.Get("/v1/models");
      check(r_mods && r_mods->status == 200 && json::parse(r_mods->body)["data"][0]["loaded"] == true,
            "p1-9: model-a remains loaded after unknown-model rejections");

      // Cataloged model-b on /v1/responses -> auto-swaps to model-b and reports actual runtime ID "model-b"
      auto tb = tok.encode("From B", true);
      tb.push_back(tok.data().eos);
      backend_b.set_script(tb);
      auto r_resp_b = cli.Post("/v1/responses", R"({"model":"model-b","input":"hi","temperature":0})", "application/json");
      check(r_resp_b && r_resp_b->status == 200 && json::parse(r_resp_b->body)["model"] == "model-b" &&
                json::parse(r_resp_b->body)["output_text"] == "From B" && swap_calls.load() == 1,
            "p1-8: Router /v1/responses auto-swaps to cataloged model-b and reports runtime model ID");

      svr.stop();
    }

    // 8e. Single-model unload without swap handler refused (501) so server cannot be bricked!
    {
      vx::serve::HttpConfig hc;
      hc.host = "127.0.0.1";
      hc.port = 0;
      hc.threads = 4;
      vx::serve::HttpServer svr(api_a, hc);
      std::atomic<int> unload_invoked{0};
      svr.set_unload_handler([&](std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
        ++unload_invoked;
        publish(nullptr);
        return vx::serve::HttpReply{200, "application/json", R"({"status":"unloaded","loaded":false})"};
      });
      svr.start();
      httplib::Client cli("127.0.0.1", svr.port());
      auto ru = cli.Post("/v1/models/unload", "{}", "application/json");
      check(ru && ru->status == 501 && unload_invoked.load() == 0,
            "p1-9: /v1/models/unload without reload/swap handler returns 501 instead of bricking server");
      auto rh = cli.Get("/health");
      check(rh && rh->status == 200, "p1-9: single-model server remains healthy after refused unload");
      svr.stop();
    }

    // 8f. Shutdown while /v1/models/load is blocked waiting on load_initial_api -> ZERO lock-order deadlock!
    {
      vx::serve::HttpConfig hc;
      hc.host = "127.0.0.1";
      hc.port = 0;
      hc.threads = 4;
      vx::serve::HttpServer svr(static_cast<vx::serve::Api*>(nullptr), hc);
      svr.set_loading_state(true, "model-a");
      svr.set_swap_handler([&](const std::string&, std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
        publish(&api_a);
        return vx::serve::HttpReply{200, "application/json", R"({"status":"loaded","loaded":true})"};
      });
      svr.start();

      std::mutex gate_mu;
      std::condition_variable gate_cv;
      bool loader_entered = false;
      bool release_loader = false;
      std::string init_err;
      std::thread init_th([&]() {
        (void)svr.load_initial_api(
            "model-a",
            [&]() -> vx::serve::Api* {
              {
                std::lock_guard lk(gate_mu);
                loader_entered = true;
              }
              gate_cv.notify_all();
              std::unique_lock lk(gate_mu);
              gate_cv.wait_for(lk, std::chrono::seconds(5), [&] { return release_loader; });
              return &api_a;
            },
            init_err);
      });
      {
        std::unique_lock lk(gate_mu);
        gate_cv.wait_for(lk, std::chrono::seconds(5), [&] { return loader_entered; });
      }
      std::atomic<int> load_status{0};
      std::thread req_th([&]() {
        httplib::Client cli_d("127.0.0.1", svr.port());
        cli_d.set_read_timeout(5);
        auto r = cli_d.Post("/v1/models/load", R"({"model":"model-b"})", "application/json");
        load_status.store(r ? r->status : -1);
      });
      // Give /v1/models/load time to enter load_cv.wait inside wait_for_initial_load_and_lock_swap
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      // Trigger shutdown BEFORE releasing loader: old code deadlocked (state_mu -> swap_mu vs swap_mu -> state_mu)!
      std::thread stop_th([&]() { svr.stop(); });
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      {
        std::lock_guard lk(gate_mu);
        release_loader = true;
      }
      gate_cv.notify_all();
      init_th.join();
      req_th.join();
      stop_th.join();
      check(load_status.load() == 503 || load_status.load() == -1,
            "p1-9: concurrent shutdown while /v1/models/load waits on load_initial_api exits without deadlock");
    }

    sched_a.stop();
    sched_b.stop();
  }

  // 9) Codex Round 1 Comprehensive P0/P1 Regression Suite:
  //    9a. P0-1 & P1-16: Dup-ext stem collision (m.gguf + m.fitq + org/m.gguf), external ./models collision, DS41 discovery & safe delete
  //    9b. P0-2: 4-digit uppercase split GGUF + atomic rollback on locked shard (Windows)
  //    9c. P1-15, P1-18, P1-19: Arch-incompatible vision refusal, multi-root collision disambiguation, nested org/a + org/repo/b
  //    9d. P0-4 & P1-1 & P1-3: Default CORS disabled (no ACAO header, same-origin allowed, cross-origin 403) + /v1/models active prepend object check
  //    9e. P1-4..8 & AX P1-5/7: TRUE two-distinct-Api dynamic destroy/recreate swap + active stream protection + all endpoints + shared ResponseStore
  //                             + cancel -> response.incomplete (not stored) + sequence_number/content_part + instructions isolation
  {
    // 9a. P0-1 & P1-16
    const fs::path r1a = fs::temp_directory_path() / "vx_codex_r1_p01_ds41";
    std::error_code ec;
    fs::remove_all(r1a, ec);
    const fs::path cache_a = r1a / "cache";
    const fs::path ext_models = r1a / "models";
    fs::create_directories(cache_a / "org", ec);
    fs::create_directories(cache_a / "ds41_bundle" / "other", ec);
    fs::create_directories(ext_models, ec);
    {
      auto write_min_g_r1a = [](const fs::path& p) {
        std::ofstream f(p, std::ios::binary);
        uint32_t v = 3; uint64_t z = 0;
        f.write("GGUF", 4); f.write(reinterpret_cast<const char*>(&v), 4);
        f.write(reinterpret_cast<const char*>(&z), 8); f.write(reinterpret_cast<const char*>(&z), 8);
      };
      write_min_g_r1a(cache_a / "m.gguf");
      std::ofstream(cache_a / "m.fitq", std::ios::binary) << "M_FITQ";
      write_min_g_r1a(cache_a / "org" / "m.gguf");
      write_min_g_r1a(ext_models / "extonly.gguf");
      write_min_g_r1a(cache_a / "org" / "extonly.gguf");
      // DS41 bundle with manifest.json + core.vxds + aux GGUFs + unrelated user files
      std::ofstream(cache_a / "ds41_bundle" / "manifest.json", std::ios::binary)
          << R"({"model_type":"deepseek_v41","version":1})";
      std::ofstream(cache_a / "ds41_bundle" / "core-00001-of-00001.vxds", std::ios::binary) << "VXDS_CORE";
      std::ofstream(cache_a / "ds41_bundle" / "DSpark-3L.gguf", std::ios::binary) << "AUX_DSPARK";
      std::ofstream(cache_a / "ds41_bundle" / "Engram-Hash.gguf", std::ios::binary) << "AUX_ENGRAM";
      std::ofstream(cache_a / "ds41_bundle" / "Vision-Proj.gguf", std::ios::binary) << "AUX_VIS";
      std::ofstream(cache_a / "ds41_bundle" / "notes.txt", std::ios::binary) << "KEEP_NOTES";
      write_min_g_r1a(cache_a / "ds41_bundle" / "other" / "B.gguf");
    }
    std::string rem_id, rem_err;
    check(!vx::serve::remove_cached_serve_model("m", rem_id, rem_err, cache_a) &&
              rem_err.find("ambiguous") != std::string::npos &&
              fs::exists(cache_a / "m.gguf", ec) && fs::exists(cache_a / "m.fitq", ec) &&
              fs::exists(cache_a / "org" / "m.gguf", ec),
          "r1-p0-1: bare 'm' refused as ambiguous when m.gguf + m.fitq + org/m.gguf coexist");

    check(!vx::serve::remove_cached_serve_model("extonly", rem_id, rem_err, cache_a, {ext_models}) &&
              (rem_err.find("ambiguous") != std::string::npos || rem_err.find("external") != std::string::npos) &&
              fs::exists(cache_a / "org" / "extonly.gguf", ec) && fs::exists(ext_models / "extonly.gguf", ec),
          "r1-p0-1: bare 'extonly' refused when colliding with external ./models entry shown by vx list");

    const auto sc_ds41 = vx::serve::scan_serve_models_dir(cache_a);
    const auto ds_it = std::find_if(sc_ds41.begin(), sc_ds41.end(),
                                    [](const auto& b) { return b.model_id == "ds41_bundle" && b.is_ds41_dir; });
    const bool leaked_aux = std::any_of(sc_ds41.begin(), sc_ds41.end(), [](const auto& b) {
      return b.display_name.find("DSpark") != std::string::npos ||
             b.display_name.find("Engram") != std::string::npos ||
             b.display_name.find("Vision") != std::string::npos;
    });
    check(ds_it != sc_ds41.end() && !leaked_aux,
          "r1-p1-16: DS41 bundle with manifest.json + .vxds discovered and auxiliary GGUFs excluded");

    check(vx::serve::remove_cached_serve_model("ds41_bundle", rem_id, rem_err, cache_a) &&
              !fs::exists(cache_a / "ds41_bundle" / "core-00001-of-00001.vxds", ec) &&
              !fs::exists(cache_a / "ds41_bundle" / "manifest.json", ec) &&
              fs::exists(cache_a / "ds41_bundle" / "notes.txt", ec) &&
              fs::exists(cache_a / "ds41_bundle" / "other" / "B.gguf", ec),
          "r1-p0-1: deleting DS41 bundle removes only owned checkpoint files and preserves unrelated user files");
    fs::remove_all(r1a, ec);

    // 9b. P0-2: 4-digit uppercase split GGUF + atomic rollback on locked shard
    const fs::path r1b = fs::temp_directory_path() / "vx_codex_r1_p02_atomic";
    fs::remove_all(r1b, ec);
    fs::create_directories(r1b, ec);
    {
      auto write_min_gguf_r1b = [](const fs::path& p) {
        std::ofstream f(p, std::ios::binary);
        const uint32_t ver = 3;
        const uint64_t zero = 0;
        f.write("GGUF", 4);
        f.write(reinterpret_cast<const char*>(&ver), 4);
        f.write(reinterpret_cast<const char*>(&zero), 8);
        f.write(reinterpret_cast<const char*>(&zero), 8);
      };
      write_min_gguf_r1b(r1b / "demo-0001-OF-0002.GGUF");
      write_min_gguf_r1b(r1b / "demo-0002-OF-0002.GGUF");
    }
    const auto b4 = vx::serve::discover_serve_bundle(r1b / "demo-0001-OF-0002.GGUF");
    const auto sc4 = vx::serve::scan_serve_models_dir(r1b);
    check(b4.shard_count == 2 && b4.display_name == "demo" && b4.shard_paths.size() == 2 &&
              sc4.size() == 1 && sc4[0].model_id == "demo-0001-OF-0002",
          "r1-p0-2: 4-digit uppercase split GGUF discovered cleanly");
#if defined(_WIN32)
    {
      const std::wstring lock_w = (r1b / "demo-0002-OF-0002.GGUF").wstring();
      HANDLE hLock = CreateFileW(lock_w.c_str(), GENERIC_READ, 0 /*exclusive lock*/, nullptr, OPEN_EXISTING,
                                 FILE_ATTRIBUTE_NORMAL, nullptr);
      check(hLock != INVALID_HANDLE_VALUE, "r1-p0-2: locked shard 2 exclusively on Windows");
      if (hLock != INVALID_HANDLE_VALUE) {
        std::string r_id, r_err;
        const bool ok_del = vx::serve::remove_cached_serve_model("demo-0001-OF-0002", r_id, r_err, r1b);
        check(!ok_del && fs::exists(r1b / "demo-0001-OF-0002.GGUF", ec) &&
                  fs::exists(r1b / "demo-0002-OF-0002.GGUF", ec),
              "r1-p0-2: locked shard 2 causes rm to fail AND roll back shard 1 intact");
        CloseHandle(hLock);
      }
    }
#endif
    {
      std::string r_id, r_err;
      check(vx::serve::remove_cached_serve_model("demo-0001-OF-0002", r_id, r_err, r1b) &&
                !fs::exists(r1b / "demo-0001-OF-0002.GGUF", ec) &&
                !fs::exists(r1b / "demo-0002-OF-0002.GGUF", ec),
            "r1-p0-2: unlocked 4-digit uppercase split GGUF deletes all shards cleanly");
    }
    fs::remove_all(r1b, ec);

    // 9c. P1-15, P1-18, P1-19
    const fs::path r1c = fs::temp_directory_path() / "vx_codex_r1_p15_18_19";
    fs::remove_all(r1c, ec);
    const fs::path d_m5 = r1c / "m5";
    const fs::path rootA = r1c / "rootA";
    const fs::path rootB = r1c / "rootB";
    const fs::path nest = r1c / "nested";
    fs::create_directories(d_m5, ec);
    fs::create_directories(rootA, ec);
    fs::create_directories(rootB, ec);
    fs::create_directories(nest / "org" / "repo", ec);
    {
      auto write_min_g_r1c = [](const fs::path& p) {
        std::ofstream f(p, std::ios::binary);
        uint32_t v = 3; uint64_t z = 0;
        f.write("GGUF", 4); f.write(reinterpret_cast<const char*>(&v), 4);
        f.write(reinterpret_cast<const char*>(&z), 8); f.write(reinterpret_cast<const char*>(&z), 8);
      };
      write_min_g_r1c(d_m5 / "mistral5-nano-Q4_K_M.gguf");
      std::ofstream(d_m5 / "vision-proj-qwen.gguf", std::ios::binary) << "WRONG_VIS";
      write_min_g_r1c(rootA / "m.gguf");
      write_min_g_r1c(rootB / "m.gguf");
      write_min_g_r1c(nest / "org" / "a.gguf");
      write_min_g_r1c(nest / "org" / "repo" / "b.gguf");
    }
    const auto bm5 = vx::serve::discover_serve_bundle(d_m5 / "mistral5-nano-Q4_K_M.gguf");
    check(bm5.vision_path.empty(),
          "r1-p1-15: incompatible vision-proj-qwen.gguf is NOT auto-attached to Mistral 5 model");

    const auto multi_roots = vx::serve::scan_serve_models_dirs({rootA, rootB});
    check(multi_roots.size() == 2 &&
              std::any_of(multi_roots.begin(), multi_roots.end(), [](const auto& b) { return b.model_id == "rootA/m"; }) &&
              std::any_of(multi_roots.begin(), multi_roots.end(), [](const auto& b) { return b.model_id == "rootB/m"; }),
          "r1-p1-18: multi-root scan disambiguates colliding IDs into rootA/m and rootB/m without silent shadowing");

    const auto nested_sc = vx::serve::scan_serve_models_dir(nest);
    check(nested_sc.size() == 2 &&
              std::any_of(nested_sc.begin(), nested_sc.end(), [](const auto& b) { return b.model_id == "org/a"; }) &&
              std::any_of(nested_sc.begin(), nested_sc.end(), [](const auto& b) { return b.model_id == "org/repo/b"; }),
          "r1-p1-19: nested org/a.gguf and org/repo/b.gguf are both discovered");
    fs::remove_all(r1c, ec);

    // 9d & 9e: Default CORS (P0-4), /v1/models object integrity (P1-3), and TRUE two-distinct-Api dynamic swap +
    // active stream protection (P1-4..8, AX P1-5 & P1-7)
    const std::string tmpl_src =
        "{%- for m in messages -%}"
        "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
        "{%- endfor -%}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    auto vd = make_test_vocab(tmpl_src);
    vx::serve::Tokenizer tok(vd);
    vx::serve::ChatTemplate tmpl(tmpl_src, "", "<|im_end|>");
    auto trie = make_trie(tok);

    struct GatedEmbedBackend final : ScriptedBackend {
      using ScriptedBackend::ScriptedBackend;
      std::mutex gate_mu;
      std::condition_variable gate_cv;
      int pause_at_step = 0;  // 1-based decode call to pause on
      int decode_calls = 0;
      bool paused_reached = false;
      bool gate_released = false;

      void arm_pause(int at_step) {
        std::lock_guard lk(gate_mu);
        pause_at_step = at_step;
        decode_calls = 0;
        paused_reached = false;
        gate_released = false;
      }
      bool wait_paused(int ms = 3000) {
        std::unique_lock lk(gate_mu);
        return gate_cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return paused_reached; });
      }
      void release_pause() {
        {
          std::lock_guard lk(gate_mu);
          gate_released = true;
        }
        gate_cv.notify_all();
      }
      void decode(std::vector<vx::serve::DecodeItem>& items) override {
        {
          std::unique_lock lk(gate_mu);
          if (pause_at_step > 0 && ++decode_calls == pause_at_step) {
            paused_reached = true;
            gate_cv.notify_all();
            gate_cv.wait_for(lk, std::chrono::seconds(5), [&] { return gate_released; });
          }
        }
        ScriptedBackend::decode(items);
      }
      bool embed(const std::vector<int32_t>& tokens, std::vector<float>& out) override {
        out.assign(4, 0.25f);
        if (!tokens.empty()) out[0] = static_cast<float>(tokens[0]);
        return true;
      }
    };

    // 9d: Default HttpConfig{} CORS check + /v1/models active prepend object integrity
    {
      vx::serve::HttpConfig hc_def;
      check(hc_def.cors_allow_origin.empty(), "r1-p0-4: HttpConfig defaults cors_allow_origin to empty (disabled)");
      hc_def.host = "127.0.0.1";
      hc_def.port = 0;
      hc_def.threads = 4;

      GatedEmbedBackend be_def(tok.n_vocab(), tok.data().eos);
      vx::serve::SchedConfig sc_d;
      sc_d.max_active = 2;
      sc_d.park_slots = 0;
      vx::serve::Scheduler sched_d(be_def, sc_d);
      vx::serve::ApiConfig ac_d;
      ac_d.model_id = "custom-alias";
      ac_d.thinking_default = false;
      ac_d.reuse = false;
      vx::serve::Api api_d(sched_d, tok, &tmpl, trie, ac_d);

      vx::serve::HttpServer svr_d(&api_d, hc_def);
      svr_d.set_model_catalog({vx::serve::HttpModelEntry{"cat-b", vx::serve::ModelMeta{}, false}});
      svr_d.start();

      httplib::Client cli_d("127.0.0.1", svr_d.port());
      cli_d.set_read_timeout(10);

      // Default CORS: NO Access-Control-Allow-Origin header
      auto rh0 = cli_d.Get("/health");
      check(rh0 && rh0->status == 200 && rh0->get_header_value("Access-Control-Allow-Origin").empty(),
            "r1-p0-4: default server emits NO Access-Control-Allow-Origin header");

      // Same-origin browser request (embedded WebUI) allowed without ACAO header
      const std::string same_orig = "http://127.0.0.1:" + std::to_string(svr_d.port());
      auto rh_same = cli_d.Get("/v1/models", httplib::Headers{{"Origin", same_orig}});
      check(rh_same && rh_same->status == 200 && rh_same->get_header_value("Access-Control-Allow-Origin").empty(),
            "r1-p0-4: same-origin Origin header allowed cleanly for embedded WebUI");

      // Cross-origin request blocked with 403
      auto rh_evil = cli_d.Get("/v1/models", httplib::Headers{{"Origin", "https://evil.example"}});
      check(rh_evil && rh_evil->status == 403 && rh_evil->get_header_value("Access-Control-Allow-Origin").empty(),
            "r1-p0-4: cross-origin request rejected with 403 when CORS disabled");

      // Single-model /v1/models active prepend NOT in catalog -> EVERY element is an object!
      auto rm_d = cli_d.Get("/v1/models");
      check(rm_d && rm_d->status == 200, "r1-p1-3: GET /v1/models -> 200");
      const json mj_d = json::parse(rm_d->body);
      check(mj_d["data"].is_array() && mj_d["data"].size() == 2 &&
                mj_d["data"][0].is_object() && mj_d["data"][1].is_object() &&
                mj_d["data"][0]["id"] == "custom-alias" && mj_d["data"][0]["loaded"] == true &&
                mj_d["data"][1]["id"] == "cat-b" && mj_d["data"][1]["loaded"] == false,
            "r1-p1-3: /v1/models prepends non-catalog active model as a proper JSON object");

      sched_d.stop();
      svr_d.stop();
    }

    // 9e: TRUE two-distinct-Api dynamic destroy/recreate swap + active stream protection + all endpoints +
    // shared ResponseStore across swaps + cancel -> response.incomplete + sequence_number + instructions isolation!
    {
      struct DynRuntime {
        std::unique_ptr<GatedEmbedBackend> be;
        std::unique_ptr<vx::serve::Scheduler> sched;
        std::unique_ptr<vx::serve::Api> api;
      };

      vx::serve::HttpConfig hc;
      hc.host = "127.0.0.1";
      hc.port = 0;
      hc.threads = 8;
      vx::serve::HttpServer svr(static_cast<vx::serve::Api*>(nullptr), hc);
      svr.set_model_catalog({
          vx::serve::HttpModelEntry{"model-a", vx::serve::ModelMeta{}, false},
          vx::serve::HttpModelEntry{"model-b", vx::serve::ModelMeta{}, false},
      });

      std::mutex script_mu;
      std::map<std::string, std::vector<int32_t>> scripts_by_model;
      std::string last_captured_prompt_a;
      std::atomic<int> swap_count{0};
      std::unique_ptr<DynRuntime> active_rt;
      std::mutex rt_ptr_mu;
      GatedEmbedBackend* live_be_ptr = nullptr;

      auto make_dyn_rt = [&](const std::string& model_id) -> std::unique_ptr<DynRuntime> {
        auto r = std::make_unique<DynRuntime>();
        r->be = std::make_unique<GatedEmbedBackend>(tok.n_vocab(), tok.data().eos);
        {
          std::lock_guard lk(script_mu);
          if (auto it = scripts_by_model.find(model_id); it != scripts_by_model.end()) {
            r->be->set_script(it->second);
          }
        }
        vx::serve::SchedConfig sc;
        sc.max_active = 4;
        sc.park_slots = 0;
        r->sched = std::make_unique<vx::serve::Scheduler>(*r->be, sc);
        vx::serve::ApiConfig ac;
        ac.model_id = model_id;
        ac.thinking_default = false;
        ac.reuse = false;
        ac.response_store = svr.response_store();
        r->api = std::make_unique<vx::serve::Api>(*r->sched, tok, &tmpl, trie, ac);
        return r;
      };

      auto set_model_script = [&](const std::string& mid, const std::string& text) {
        auto toks = tok.encode(text, true);
        toks.push_back(tok.data().eos);
        {
          std::lock_guard lk(script_mu);
          scripts_by_model[mid] = toks;
        }
        std::lock_guard lk(rt_ptr_mu);
        if (active_rt && active_rt->api && active_rt->api->model_id() == mid) {
          active_rt->be->set_script(toks);
        }
      };

      svr.set_swap_handler([&](const std::string& body, std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
        const std::string tgt = json::parse(body).value("model", "");
        if (tgt != "model-a" && tgt != "model-b") {
          return vx::serve::HttpReply{404, "application/json", R"({"error":{"message":"not found","code":"model_not_found"}})"};
        }
        publish(nullptr);  // blocks in HttpServer until all active streams release their ApiLease!
        ++swap_count;
        {
          std::lock_guard lk(rt_ptr_mu);
          live_be_ptr = nullptr;
        }
        if (active_rt) {
          if (active_rt->sched) active_rt->sched->stop();
          active_rt.reset();  // TRUE destruction of old Api & Scheduler!
        }
        active_rt = make_dyn_rt(tgt);
        {
          std::lock_guard lk(rt_ptr_mu);
          live_be_ptr = active_rt->be.get();
        }
        publish(active_rt->api.get());
        return vx::serve::HttpReply{200, "application/json",
                                    json{{"status", "swapped"}, {"loaded", true}, {"model", tgt}}.dump()};
      });
      svr.set_unload_handler([&](std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
        publish(nullptr);
        {
          std::lock_guard lk(rt_ptr_mu);
          live_be_ptr = nullptr;
        }
        if (active_rt) {
          if (active_rt->sched) active_rt->sched->stop();
          active_rt.reset();
        }
        return vx::serve::HttpReply{200, "application/json", R"({"status":"unloaded","loaded":false})"};
      });

      set_model_script("model-a", "StreamFromA");
      set_model_script("model-b", "ReplyFromB");
      active_rt = make_dyn_rt("model-a");
      live_be_ptr = active_rt->be.get();
      svr.publish_api(active_rt->api.get());
      svr.start();

      httplib::Client cli("127.0.0.1", svr.port());
      cli.set_read_timeout(10);

      // (1) P1-6: Active stream on model-a MUST NOT be cancelled when concurrent request for model-b arrives!
      {
        live_be_ptr->arm_pause(2);
        std::string stream_a_body;
        int stream_a_status = 0;
        std::thread th_a([&]() {
          httplib::Client ca("127.0.0.1", svr.port());
          ca.set_read_timeout(10);
          auto ra = ca.Post("/v1/chat/completions",
                            R"({"model":"model-a","messages":[{"role":"user","content":"slow"}],"stream":true,"temperature":0})",
                            "application/json");
          if (ra) {
            stream_a_status = ra->status;
            stream_a_body = ra->body;
          }
        });
        check(live_be_ptr->wait_paused(3000), "r1-p1-6: stream A reached mid-generation pause");

        std::string resp_b_body;
        int resp_b_status = 0;
        std::thread th_b([&]() {
          httplib::Client cb("127.0.0.1", svr.port());
          cb.set_read_timeout(10);
          auto rb = cb.Post("/v1/chat/completions",
                            R"({"model":"model-b","messages":[{"role":"user","content":"swap now"}],"temperature":0})",
                            "application/json");
          if (rb) {
            resp_b_status = rb->status;
            resp_b_body = rb->body;
          }
        });
        // Wait 80ms: swap MUST still be blocked inside publish(nullptr) waiting on stream A's ApiLease!
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        const int swaps_while_streaming = swap_count.load();
        live_be_ptr->release_pause();
        th_a.join();
        th_b.join();
        check(swaps_while_streaming == 0, "r1-p1-6: concurrent model-b swap waits while stream A holds ApiLease");

        std::string stream_a_text;
        {
          std::istringstream ss(stream_a_body);
          std::string ln;
          while (std::getline(ss, ln)) {
            if (!ln.empty() && ln.back() == '\r') ln.pop_back();
            if (ln.rfind("data: ", 0) == 0 && ln != "data: [DONE]") {
              const json cj = json::parse(ln.substr(6));
              if (cj.contains("choices") && cj["choices"].is_array() && !cj["choices"].empty() &&
                  cj["choices"][0].contains("delta") && cj["choices"][0]["delta"].contains("content") &&
                  cj["choices"][0]["delta"]["content"].is_string()) {
                stream_a_text += cj["choices"][0]["delta"]["content"].get<std::string>();
              }
            }
          }
        }
        check(stream_a_status == 200 && stream_a_text == "StreamFromA" &&
                  stream_a_body.find("[DONE]") != std::string::npos,
              "r1-p1-6: stream A completes intact without being cancelled by model-b swap");
        check(resp_b_status == 200 && json::parse(resp_b_body)["model"] == "model-b" &&
                  json::parse(resp_b_body)["choices"][0]["message"]["content"] == "ReplyFromB" &&
                  swap_count.load() == 1,
              "r1-p1-6: model-b auto-swaps and serves cleanly right after stream A finishes");
      }

      // (2) P1-4: Ollama (/api/chat, /api/generate, /api/embed) + Anthropic (/v1/messages) + /v1/embeddings route & auto-swap!
      {
        set_model_script("model-a", "OllamaFromA");
        auto ro_chat = cli.Post("/api/chat",
                                R"({"model":"model-a:latest","messages":[{"role":"user","content":"hi"}],"stream":false})",
                                "application/json");
        check(ro_chat && ro_chat->status == 200 &&
                  json::parse(ro_chat->body)["message"]["content"] == "OllamaFromA",
              "r1-p1-4: /api/chat auto-swaps to model-a (with :latest tag) and runs on model-a");

        set_model_script("model-b", "GenFromB");
        auto ro_gen = cli.Post("/api/generate", R"({"model":"model-b","prompt":"hi","stream":false})", "application/json");
        check(ro_gen && ro_gen->status == 200 && json::parse(ro_gen->body)["response"] == "GenFromB",
              "r1-p1-4: /api/generate auto-swaps to model-b");

        auto ro_emb = cli.Post("/api/embed", R"({"model":"model-a","input":"hi"})", "application/json");
        check(ro_emb && ro_emb->status == 200 && json::parse(ro_emb->body)["model"] == "model-a",
              "r1-p1-4: /api/embed auto-swaps to model-a");

        set_model_script("model-b", "AnthFromB");
        auto r_anth = cli.Post("/v1/messages",
                               R"({"model":"model-b","max_tokens":32,"messages":[{"role":"user","content":"hi"}]})",
                               "application/json");
        check(r_anth && r_anth->status == 200 && json::parse(r_anth->body)["model"] == "model-b" &&
                  json::parse(r_anth->body)["content"][0]["text"] == "AnthFromB",
              "r1-p1-4: /v1/messages auto-swaps to model-b");

        auto r_emb = cli.Post("/v1/embeddings", R"({"model":"model-a","input":"hi"})", "application/json");
        check(r_emb && r_emb->status == 200 && json::parse(r_emb->body)["model"] == "model-a",
              "r1-p1-4: /v1/embeddings auto-swaps to model-a");

        auto r_unk_ol = cli.Post("/api/chat",
                                 R"({"model":"no-such-model","messages":[{"role":"user","content":"hi"}],"stream":false})",
                                 "application/json");
        check(r_unk_ol && r_unk_ol->status == 404, "r1-p1-4: /api/chat rejects unknown model with 404");
        auto r_unk_an = cli.Post("/v1/messages",
                                 R"({"model":"no-such-model","max_tokens":16,"messages":[{"role":"user","content":"hi"}]})",
                                 "application/json");
        check(r_unk_an && r_unk_an->status == 404, "r1-p1-4: /v1/messages rejects unknown model with 404");
      }

      // (3) P1-8 & AX P1-7: Shared ResponseStore survives dynamic destroy/recreate A -> B -> A swap,
      //     rejects cross-model previous_response_id, and isolates Turn-1 `instructions` without stripping real `system`!
      {
        set_model_script("model-a", "TurnOneA");
        const json t1_req = {
            {"model", "model-a"},
            {"instructions", "TURN1_SECRET_INST"},
            {"input", json::array({{{"role", "system"}, {"content", "REAL_PERSISTENT_SYS"}},
                                   {{"role", "user"}, {"content", "Hello A"}}})},
            {"temperature", 0}};
        auto r1 = cli.Post("/v1/responses", t1_req.dump(), "application/json");
        check(r1 && r1->status == 200, "r1-p1-8: Turn 1 on model-a -> 200");
        const std::string resp_a_id = json::parse(r1->body)["id"].get<std::string>();

        // Swap to model-b (completely destroys Api A & Scheduler A!)
        set_model_script("model-b", "B_Ok");
        auto r_sw_b = cli.Post("/v1/models/load", R"({"model":"model-b"})", "application/json");
        check(r_sw_b && r_sw_b->status == 200, "r1-p1-8: swapped to model-b (Api A destroyed)");

        // GET /v1/responses/{resp_a_id} MUST STILL succeed while model-b is active!
        auto r_get_b = cli.Get(("/v1/responses/" + resp_a_id).c_str());
        check(r_get_b && r_get_b->status == 200 && json::parse(r_get_b->body)["model"] == "model-a",
              "r1-p1-8: GET /v1/responses/{id} survives dynamic A -> B swap");

        // Cross-model previous_response_id on model-b MUST return 400!
        auto r_cross = cli.Post("/v1/responses",
                                json{{"model", "model-b"}, {"previous_response_id", resp_a_id}, {"input", "cross"}}.dump(),
                                "application/json");
        check(r_cross && r_cross->status == 400,
              "r1-p1-8: cross-model previous_response_id on model-b rejected with 400");

        // Swap BACK to model-a (brand-new Api A2!) and continue via previous_response_id WITHOUT instructions
        set_model_script("model-a", "TurnTwoA");
        auto r2 = cli.Post("/v1/responses",
                           json{{"model", "model-a"}, {"previous_response_id", resp_a_id}, {"input", "Next"}, {"temperature", 0}}.dump(),
                           "application/json");
        check(r2 && r2->status == 200 && json::parse(r2->body)["output_text"] == "TurnTwoA",
              "r1-p1-8: previous_response_id succeeds after dynamic A -> B -> A swap");
        {
          std::lock_guard lk(rt_ptr_mu);
          if (live_be_ptr) {
            std::lock_guard blk(live_be_ptr->mu);
            last_captured_prompt_a = tok.decode(live_be_ptr->last_prompt);
          }
        }
        check(last_captured_prompt_a.find("REAL_PERSISTENT_SYS") != std::string::npos &&
                  last_captured_prompt_a.find("TURN1_SECRET_INST") == std::string::npos,
              "r1-ax-p1-7: Turn-1 instructions isolated from ResponseStore history while real system message preserved");
      }

      // (4) AX P1-5 & P1-7: Responses SSE sequence_number (0..N-1), content_part.added/done, AND cancelled stream -> response.incomplete (NOT stored!)
      {
        set_model_script("model-a", "SeqHello");
        auto r_seq = cli.Post("/v1/responses",
                              R"({"model":"model-a","input":"say hi","stream":true,"temperature":0})",
                              "application/json");
        check(r_seq && r_seq->status == 200, "r1-ax-p1-5: streaming /v1/responses -> 200");
        std::vector<json> evs;
        std::istringstream iss(r_seq->body);
        std::string ln;
        while (std::getline(iss, ln)) {
          if (ln.rfind("data: ", 0) == 0) evs.push_back(json::parse(ln.substr(6)));
        }
        bool seq_ok = !evs.empty();
        int idx_cp_add = -1, idx_txt_delta = -1, idx_txt_done = -1, idx_cp_done = -1;
        for (int i = 0; i < static_cast<int>(evs.size()); ++i) {
          if (!evs[static_cast<size_t>(i)].contains("sequence_number") ||
              evs[static_cast<size_t>(i)]["sequence_number"].get<int>() != i) {
            seq_ok = false;
          }
          const std::string tp = evs[static_cast<size_t>(i)].value("type", "");
          if (tp == "response.content_part.added" && idx_cp_add < 0) idx_cp_add = i;
          if (tp == "response.output_text.delta" && idx_txt_delta < 0) idx_txt_delta = i;
          if (tp == "response.output_text.done" && idx_txt_done < 0) idx_txt_done = i;
          if (tp == "response.content_part.done" && idx_cp_done < 0) idx_cp_done = i;
        }
        check(seq_ok, "r1-ax-p1-5: every Responses SSE frame carries strictly consecutive sequence_number 0..N-1");
        check(idx_cp_add >= 0 && idx_txt_delta > idx_cp_add && idx_txt_done > idx_txt_delta && idx_cp_done > idx_txt_done,
              "r1-ax-p1-5: Responses SSE emits content_part.added before text delta and content_part.done after text done");

        // Cancel a live streaming /v1/responses mid-generation -> MUST emit response.incomplete (cancelled) & NOT store!
        set_model_script("model-a", "WillBeCancelledMidway");
        live_be_ptr->arm_pause(2);
        std::string cancel_sse;
        int cancel_status = 0;
        std::thread th_c([&]() {
          httplib::Client cc("127.0.0.1", svr.port());
          cc.set_read_timeout(10);
          auto rc = cc.Post("/v1/responses",
                            R"({"model":"model-a","input":"cancel me","stream":true,"store":true,"temperature":0})",
                            "application/json");
          if (rc) {
            cancel_status = rc->status;
            cancel_sse = rc->body;
          }
        });
        const bool paused_ok = live_be_ptr->wait_paused(3000);
        // Cancel active request id via /slots (array with id_task) + POST /v1/cancel ({"request": id})
        int64_t active_req_id = 0;
        if (paused_ok) {
          auto r_sl = cli.Get("/slots");
          if (r_sl && r_sl->status == 200) {
            const json sj = json::parse(r_sl->body);
            if (sj.is_array()) {
              for (const auto& sl : sj) {
                if (sl.value("is_processing", false) && sl.value("id_task", int64_t{-1}) >= 0) {
                  active_req_id = sl["id_task"].get<int64_t>();
                  break;
                }
              }
            }
          }
        }
        int cancel_post_status = 0;
        if (active_req_id > 0) {
          auto r_can = cli.Post("/v1/cancel", json{{"request", active_req_id}}.dump(), "application/json");
          cancel_post_status = r_can ? r_can->status : -1;
        }
        live_be_ptr->release_pause();
        th_c.join();
        check(paused_ok, "r1-p1-7: streaming /v1/responses paused mid-generation");
        check(active_req_id > 0, "r1-p1-7: discovered active request ID from /slots");
        check(cancel_post_status == 200, "r1-p1-7: POST /v1/cancel -> 200");

        check(cancel_status == 200 &&
                  cancel_sse.find("event: response.incomplete\n") != std::string::npos &&
                  cancel_sse.find("event: response.completed\n") == std::string::npos,
              "r1-p1-7: cancelled Responses SSE emits response.incomplete and NEVER response.completed");
        const size_t inc_pos = cancel_sse.find("event: response.incomplete\ndata: ");
        check(inc_pos != std::string::npos, "r1-p1-7: found response.incomplete payload");
        if (inc_pos != std::string::npos) {
          const size_t ls = inc_pos + std::strlen("event: response.incomplete\ndata: ");
          const size_t le = cancel_sse.find('\n', ls);
          const json inc_ev = json::parse(cancel_sse.substr(ls, le - ls));
          const std::string can_resp_id = inc_ev["response"]["id"].get<std::string>();
          check(inc_ev["response"]["status"] == "incomplete" &&
                    inc_ev["response"]["incomplete_details"]["reason"] == "cancelled",
                "r1-p1-7: cancelled response carries status=incomplete and reason=cancelled");
          auto r_not_stored = cli.Get(("/v1/responses/" + can_resp_id).c_str());
          check(r_not_stored && r_not_stored->status == 404,
                "r1-p1-7: cancelled Responses SSE is NOT persisted in ResponseStore");
        }
      }

      if (active_rt && active_rt->sched) active_rt->sched->stop();
      svr.stop();
      active_rt.reset();
    }
  }

  // 10) Codex Round 2 Comprehensive P0/P1 Regression Suite:
  //    10a. P0-1: Unified list/rm final ID index (cache/m + models/m; external models/org/m + cache/org__m/other)
  //    10b. P0-2: Strict DS41 owned-file manifest/index resolution preserving unowned adapter_model.safetensors & qwen.gguf
  //    10c. P0-3: Transactional delete checked rollback (`rbec`) + logical commit to .vx_trash + unlink failure reporting
  //    10d. P1-1: Non-recursive state_mu lock: chat during initial loading & after unload returns 503 promptly + /health responsive
  //    10e. P1-5, P1-6, P1-7, P1-8 + Multi-line TOML: VX_DRAFTER=off / VX_MMPROJ=off normalization, rejected mmproj suppression,
  //         Qwen HF DFlash2 -> dflash2-dir vs Gemma4 HF DFlash -> drafter, mixed DS41+Qwen+nested dir scan, multi-line TOML array
  {
    std::error_code ec;
    auto write_synth_gguf = [](const fs::path& p,
                               const std::vector<std::pair<std::string, std::string>>& str_kvs,
                               const std::vector<std::pair<std::string, uint32_t>>& u32_kvs = {}) {
      std::ofstream out(p, std::ios::binary);
      auto put_u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
      auto put_u64 = [&](uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); };
      auto put_str = [&](const std::string& s) {
        put_u64(static_cast<uint64_t>(s.size()));
        if (!s.empty()) out.write(s.data(), static_cast<std::streamsize>(s.size()));
      };
      out.write("GGUF", 4);
      put_u32(3);  // GGUF v3
      put_u64(0);  // tensor_count
      put_u64(static_cast<uint64_t>(str_kvs.size() + u32_kvs.size()));
      for (const auto& [k, v] : str_kvs) {
        put_str(k);
        put_u32(8);  // GGUF_TYPE_STRING
        put_str(v);
      }
      for (const auto& [k, v] : u32_kvs) {
        put_str(k);
        put_u32(4);  // GGUF_TYPE_UINT32
        put_u32(v);
      }
    };

    // 10a. P0-1: Unified final ID index between list and rm
    {
      const fs::path r2a = fs::temp_directory_path() / "vx_codex_r2_p01_unified";
      fs::remove_all(r2a, ec);
      const fs::path cache_d = r2a / "cache";
      const fs::path ext_d = r2a / "models";
      fs::create_directories(cache_d / "org__m", ec);
      fs::create_directories(ext_d / "org", ec);
      {
        write_synth_gguf(cache_d / "m.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf(ext_d / "m.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf(ext_d / "org" / "m.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf(cache_d / "org__m" / "other.gguf", {{"general.architecture", "qwen35moe"}});
      }
      const auto listed = vx::serve::list_cached_serve_models({ext_d}, cache_d);
      auto has_listed = [&](std::string_view id) {
        return std::any_of(listed.begin(), listed.end(), [&](const auto& it) { return it.id == id; });
      };
      check(has_listed("cache/m") && has_listed("models/m") && has_listed("org/m") && has_listed("org__m/other"),
            "r2-p0-1: list_cached_serve_models builds unified disambiguated IDs across cache + external models");

      std::string rid, rerr;
      check(!vx::serve::remove_cached_serve_model("m", rid, rerr, cache_d, {ext_d}) &&
                rerr.find("ambiguous") != std::string::npos &&
                fs::exists(cache_d / "m.gguf", ec) && fs::exists(ext_d / "m.gguf", ec),
            "r2-p0-1: rm('m') refuses when cache/m.gguf and models/m.gguf coexist");
      check(!vx::serve::remove_cached_serve_model("models/m", rid, rerr, cache_d, {ext_d}) &&
                rerr.find("external") != std::string::npos &&
                fs::exists(cache_d / "m.gguf", ec) && fs::exists(ext_d / "m.gguf", ec),
            "r2-p0-1: rm('models/m') refuses external entry immediately");
      check(!vx::serve::remove_cached_serve_model("org/m", rid, rerr, cache_d, {ext_d}) &&
                rerr.find("external") != std::string::npos &&
                fs::exists(ext_d / "org" / "m.gguf", ec) &&
                fs::exists(cache_d / "org__m" / "other.gguf", ec),
            "r2-p0-1: rm('org/m') refuses external models/org/m.gguf WITHOUT falling through to cache/org__m repo delete");
      check(vx::serve::remove_cached_serve_model("cache/m", rid, rerr, cache_d, {ext_d}) &&
                rid == "cache/m" && !fs::exists(cache_d / "m.gguf", ec) && fs::exists(ext_d / "m.gguf", ec),
            "r2-p0-1: rm('cache/m') removes ONLY the exact cached entry and leaves external models/m.gguf untouched");
      fs::remove_all(r2a, ec);
    }

    // 10b. P0-2: Strict DS41 owned-file manifest/index resolution preserving unowned safetensors & gguf
    {
      const fs::path r2b = fs::temp_directory_path() / "vx_codex_r2_p02_ds41_owned";
      fs::remove_all(r2b, ec);
      const fs::path ddir = r2b / "ds41_strict";
      fs::create_directories(ddir, ec);
      {
        std::ofstream(ddir / "manifest.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","version":1,"files":["core-00001-of-00001.vxds"]})";
        std::ofstream(ddir / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        std::ofstream(ddir / "core-00001-of-00001.vxds", std::ios::binary) << "DS41_VXDS";
        std::ofstream(ddir / "model.safetensors.index.json", std::ios::binary)
            << R"({"metadata":{},"weight_map":{"model.embed_tokens.weight":"model-00001-of-00001.safetensors"}})";
        {
          std::ofstream sf(ddir / "model-00001-of-00001.safetensors", std::ios::binary);
          const uint64_t hlen = 2;
          sf.write(reinterpret_cast<const char*>(&hlen), 8);
          sf.write("{}", 2);
        }
        std::ofstream(ddir / "adapter_model.safetensors", std::ios::binary) << "KEEP_UNOWNED_ADAPTER";
        write_synth_gguf(ddir / "qwen.gguf", {{"general.architecture", "qwen35moe"}});
        std::ofstream(ddir / "notes.txt", std::ios::binary) << "KEEP_NOTES";
      }
      std::string rid, rerr;
      check(vx::serve::remove_cached_serve_model("ds41_strict", rid, rerr, r2b) &&
                !fs::exists(ddir / "manifest.json", ec) &&
                !fs::exists(ddir / "config.json", ec) &&
                !fs::exists(ddir / "core-00001-of-00001.vxds", ec) &&
                !fs::exists(ddir / "model.safetensors.index.json", ec) &&
                !fs::exists(ddir / "model-00001-of-00001.safetensors", ec) &&
                fs::exists(ddir / "adapter_model.safetensors", ec) &&
                fs::exists(ddir / "qwen.gguf", ec) &&
                fs::exists(ddir / "notes.txt", ec),
            "r2-p0-2: DS41 rm deletes strictly manifest/index-owned files and preserves unowned adapter_model.safetensors & qwen.gguf");
      fs::remove_all(r2b, ec);
    }

    // 10c. P0-3: Transactional delete checked rollback + logical commit to .vx_trash + unlink failure reporting
    {
      const fs::path r2c = fs::temp_directory_path() / "vx_codex_r2_p03_tx";
      fs::remove_all(r2c, ec);
      fs::create_directories(r2c, ec);
      const fs::path s1 = r2c / "sh-00001-of-00002.gguf";
      const fs::path s2 = r2c / "sh-00002-of-00002.gguf";
      std::ofstream(s1, std::ios::binary) << "S1";
      std::ofstream(s2, std::ios::binary) << "S2";

      // (1) Staging failure on 2nd shard with clean rollback
      {
        int rename_n = 0;
        vx::serve::detail::DeleteTxOps ops;
        ops.rename_fn = [&](const fs::path& from, const fs::path& to, std::error_code& oec) {
          ++rename_n;
          if (rename_n == 2) {
            oec = std::make_error_code(std::errc::permission_denied);
            return;
          }
          fs::rename(from, to, oec);
        };
        std::string derr;
        const bool ok = vx::serve::detail::transactional_delete_files_in_root({s1, s2}, r2c, r2c, "sh", derr, {}, &ops);
        check(!ok && fs::exists(s1, ec) && fs::exists(s2, ec),
              "r2-p0-3: staging failure on shard 2 fails and restores shard 1 intact");
      }

      // (2) Injected rollback rename failure (`rbec`) is checked and loudly reported (NEVER silently ignored!)
      {
        int rename_n = 0;
        vx::serve::detail::DeleteTxOps ops;
        ops.rename_fn = [&](const fs::path& from, const fs::path& to, std::error_code& oec) {
          ++rename_n;
          if (rename_n == 2 || rename_n == 3) {  // fail 2nd stage AND rollback of 1st
            oec = std::make_error_code(std::errc::io_error);
            return;
          }
          fs::rename(from, to, oec);
        };
        std::string derr;
        const bool ok = vx::serve::detail::transactional_delete_files_in_root({s1, s2}, r2c, r2c, "sh", derr, {}, &ops);
        check(!ok && derr.find("rollback FAILED") != std::string::npos,
              "r2-p0-3: failed rollback rename (rbec) is explicitly reported instead of ignored");
        // Restore s1 from stage for next test
        fs::remove_all(r2c, ec);
        fs::create_directories(r2c, ec);
        std::ofstream(s1, std::ios::binary) << "S1";
        std::ofstream(s2, std::ios::binary) << "S2";
      }

      // (3) Injected physical unlink failure AFTER atomic logical commit to .vx_trash/<nonce>:
      //     zero files remain visible in active cache dir AND caller receives explicit error naming remaining path!
      {
        int remove_n = 0;
        vx::serve::detail::DeleteTxOps ops;
        ops.remove_fn = [&](const fs::path& p, std::error_code& oec) -> bool {
          ++remove_n;
          if (remove_n == 2) {
            oec = std::make_error_code(std::errc::device_or_resource_busy);
            return false;
          }
          return fs::remove(p, oec);
        };
        std::string derr;
        const bool ok = vx::serve::detail::transactional_delete_files_in_root({s1, s2}, r2c, r2c, "sh", derr, {}, &ops);
        check(!ok && !fs::exists(s1, ec) && !fs::exists(s2, ec) &&
                  derr.find("logical delete committed") != std::string::npos &&
                  derr.find("physical cleanup failed") != std::string::npos &&
                  vx::serve::scan_serve_models_dir(r2c).empty(),
              "r2-p0-3: physical unlink failure after logical commit leaves 0 active shards and reports remaining .vx_trash path");
      }
      fs::remove_all(r2c, ec);
    }

    // 10d. P1-1: Non-recursive state_mu lock when inference arrives during loading OR after unload
    {
      const std::string tmpl_src = "{%- for m in messages -%}{{ m['content'] }}{%- endfor -%}";
      auto vd = make_test_vocab(tmpl_src);
      vx::serve::Tokenizer tok(vd);
      vx::serve::ChatTemplate tmpl(tmpl_src, "", "<|im_end|>");
      auto trie = make_trie(tok);
      ScriptedBackend be_u(tok.n_vocab(), tok.data().eos);
      vx::serve::SchedConfig sc_u;
      sc_u.max_active = 2;
      sc_u.park_slots = 0;
      vx::serve::Scheduler sched_u(be_u, sc_u);
      vx::serve::ApiConfig ac_u;
      ac_u.model_id = "r2-p1-1-model";
      ac_u.thinking_default = false;
      vx::serve::Api api_u(sched_u, tok, &tmpl, trie, ac_u);

      vx::serve::HttpConfig hc_u;
      hc_u.host = "127.0.0.1";
      hc_u.port = 0;
      hc_u.threads = 4;
      vx::serve::HttpServer svr_u(static_cast<vx::serve::Api*>(nullptr), hc_u);
      svr_u.set_loading_state(true, "r2-p1-1-model");
      svr_u.set_swap_handler([&](const std::string&, std::function<void(vx::serve::Api*)> pub) -> vx::serve::HttpReply {
        pub(&api_u);
        return vx::serve::HttpReply{200, "application/json", R"({"status":"loaded","loaded":true})"};
      });
      svr_u.set_unload_handler([&](std::function<void(vx::serve::Api*)> pub) -> vx::serve::HttpReply {
        pub(nullptr);
        return vx::serve::HttpReply{200, "application/json", R"({"status":"unloaded","loaded":false})"};
      });
      svr_u.start();

      std::mutex lmu;
      std::condition_variable lcv;
      bool loader_in = false, release_l = false;
      std::string init_err;
      std::thread lth([&]() {
        (void)svr_u.load_initial_api(
            "r2-p1-1-model",
            [&]() -> vx::serve::Api* {
              {
                std::lock_guard lk(lmu);
                loader_in = true;
              }
              lcv.notify_all();
              std::unique_lock lk(lmu);
              lcv.wait_for(lk, std::chrono::seconds(5), [&] { return release_l; });
              return &api_u;
            },
            init_err);
      });
      {
        std::unique_lock lk(lmu);
        lcv.wait_for(lk, std::chrono::seconds(5), [&] { return loader_in; });
      }

      httplib::Client cli_u("127.0.0.1", svr_u.port());
      cli_u.set_read_timeout(3);
      auto r_chat_loading = cli_u.Post("/v1/chat/completions",
                                       R"({"model":"r2-p1-1-model","messages":[{"role":"user","content":"hi"}]})",
                                       "application/json");
      auto r_health_loading = cli_u.Get("/health");
      check(r_chat_loading && r_chat_loading->status == 503 &&
                r_chat_loading->body.find("loading") != std::string::npos,
            "r2-p1-1: POST /v1/chat/completions while loading returns 503 promptly without state_mu recursive deadlock");
      check(r_health_loading && r_health_loading->status == 503 &&
                json::parse(r_health_loading->body)["status"] == "loading",
            "r2-p1-1: subsequent GET /health responds promptly after loading-state 503");

      {
        std::lock_guard lk(lmu);
        release_l = true;
      }
      lcv.notify_all();
      lth.join();

      // Unload model -> POST /v1/chat/completions must return 503 promptly without deadlock AND /health stays responsive!
      auto r_un = cli_u.Post("/v1/models/unload", "{}", "application/json");
      check(r_un && r_un->status == 200, "r2-p1-1: POST /v1/models/unload -> 200");
      auto r_chat_unloaded = cli_u.Post("/v1/chat/completions",
                                        R"({"messages":[{"role":"user","content":"hi"}]})",
                                        "application/json");
      auto r_health_unloaded = cli_u.Get("/health");
      check(r_chat_unloaded && r_chat_unloaded->status == 503,
            "r2-p1-1: POST /v1/chat/completions after unload returns 503 promptly without state_mu recursive deadlock");
      check(r_health_unloaded && r_health_unloaded->status == 200 &&
                json::parse(r_health_unloaded->body)["loaded"] == false,
            "r2-p1-1: subsequent GET /health responds 200 loaded=false promptly after unloaded 503");

      sched_u.stop();
      svr_u.stop();
    }

    // 10e. P1-5, P1-6, P1-7, P1-8 + Multi-line TOML array parsing
    {
      const fs::path r2e = fs::temp_directory_path() / "vx_codex_r2_p15_18";
      fs::remove_all(r2e, ec);
      const fs::path d_qwen = r2e / "qwen_bundle";
      const fs::path d_g4 = r2e / "gemma4_bundle";
      const fs::path d_mixed = r2e / "mixed_root";
      fs::create_directories(d_qwen / "qwen_dflash2_hf", ec);
      fs::create_directories(d_g4 / "gemma4_dflash_hf", ec);
      fs::create_directories(d_mixed / "org" / "repo", ec);
      {
        // Qwen model + incompatible Gemma mmproj (projection_dim=2816 != 2048) + compatible Qwen HF DFlash2 dir
        write_synth_gguf(d_qwen / "qwen-Q4.gguf", {{"general.architecture", "qwen35moe"}}, {{"qwen35moe.embedding_length", 2048}});
        write_synth_gguf(d_qwen / "mmproj-gemma.gguf", {{"clip.projector_type", "gemma4"}}, {{"clip.vision.projection_dim", 2816}});
        std::ofstream(d_qwen / "qwen_dflash2_hf" / "config.json", std::ios::binary)
            << R"({"model_type":"dflash","hidden_size":2048,"target_layer_ids":[1,5,10,20,35]})";
        std::ofstream(d_qwen / "qwen_dflash2_hf" / "model.safetensors", std::ios::binary) << "DFLASH2_SF";

        // Gemma 4 model + valid Gemma 4 HF SafeTensors DFlash dir (exact gemma4_dflash.cu schema) + incompatible .vxd
        write_synth_gguf(d_g4 / "gemma4-26b.gguf", {{"general.architecture", "gemma4"}}, {{"gemma4.embedding_length", 2816}});
        std::ofstream(d_g4 / "gemma4_dflash_hf" / "config.json", std::ios::binary)
            << R"({"architectures":["Gemma4DFlashDraftModel"],"hidden_size":2816,"dflash_config":{"target_layer_ids":[2,8,16,24]}})";
        std::ofstream(d_g4 / "gemma4_dflash_hf" / "model.safetensors", std::ios::binary) << "G4_DFLASH_SF";
        std::ofstream(d_g4 / "wrong-mtp.vxd", std::ios::binary) << "WRONG_VXD";

        // Mixed directory: DeepSeek V4.1 GGUF + Qwen GGUF + nested org/repo/b.gguf
        write_synth_gguf(d_mixed / "ds41_main.gguf", {{"general.architecture", "deepseek_v41"}});
        write_synth_gguf(d_mixed / "qwen_main.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf(d_mixed / "org" / "repo" / "b.gguf", {{"general.architecture", "qwen35moe"}});
      }

      // P1-6 & P1-7 on Qwen bundle
      const auto bq = vx::serve::discover_serve_bundle(d_qwen / "qwen-Q4.gguf");
      check(bq.vision_path.empty() && bq.vision_external_suppressed,
            "r2-p1-6: Qwen + incompatible mmproj-gemma.gguf suppresses external mmproj auto-rediscovery");
      check(bq.drafter_path.empty() && bq.dflash_dir.filename() == "qwen_dflash2_hf",
            "r2-p1-7: Qwen HF DFlash2 directory routes to dflash_dir and NOT GGUF/MTP drafter_path");
      check(vx::vision::discover_mmproj_path((d_qwen / "qwen-Q4.gguf").string(), "", 2048).empty(),
            "r2-p1-6: vision::discover_mmproj_path filters out projection_dim-mismatched mmproj-gemma.gguf");

      // P1-7 on Gemma 4 bundle
      const auto bg4 = vx::serve::discover_serve_bundle(d_g4 / "gemma4-26b.gguf");
      check(bg4.drafter_path.filename() == "gemma4_dflash_hf" && bg4.dflash_dir.empty(),
            "r2-p1-7: Gemma 4 HF SafeTensors DFlash dir routes to drafter_path while incompatible .vxd is ignored");

      // P1-5 & P1-6 & P1-7 through resolve_serve_bundle_opts (including VX_DRAFTER=off & VX_MMPROJ=off)
      struct EnvRestore {
        std::string key;
        std::optional<std::string> prev;
        explicit EnvRestore(const char* k) : key(k) {
          if (const char* v = std::getenv(k)) prev = std::string(v);
        }
        void set(const char* v) const {
#if defined(_WIN32)
          _putenv_s(key.c_str(), v ? v : "");
#else
          if (v && *v) setenv(key.c_str(), v, 1);
          else unsetenv(key.c_str());
#endif
        }
        ~EnvRestore() {
          set(prev ? prev->c_str() : "");
        }
      };
      {
        EnvRestore g_dr("VX_DRAFTER"), g_mm("VX_MMPROJ"), g_d2("VX_DFLASH2_MODEL");
        g_dr.set("");
        g_mm.set("");
        g_d2.set("");
        std::string qpath = (d_qwen / "qwen-Q4.gguf").string();
        std::vector<char*> av = {const_cast<char*>("vx"), const_cast<char*>("serve"), const_cast<char*>(qpath.c_str())};
        const auto opts_def = vx::serve::resolve_serve_bundle_opts(static_cast<int>(av.size()), av.data(), 2);
        check(opts_def.count("drafter") == 0 && opts_def.count("dflash2-dir") == 1 &&
                  opts_def.at("dflash2-dir").find("qwen_dflash2_hf") != std::string::npos &&
                  opts_def.count("mmproj") == 0 && opts_def.count("no-external-mmproj") == 1,
              "r2-p1-6/7: resolve_serve_bundle_opts routes Qwen HF DFlash2 -> dflash2-dir and sets no-external-mmproj=1");

        g_dr.set("off");
        g_mm.set("off");
        const auto opts_off = vx::serve::resolve_serve_bundle_opts(static_cast<int>(av.size()), av.data(), 2);
        check(opts_off.count("drafter") == 0 && opts_off.count("dflash2-dir") == 0 &&
                  opts_off.count("no-drafter") == 1 && opts_off.at("no-drafter") == "1" &&
                  opts_off.count("mmproj") == 1 && opts_off.at("mmproj") == "off" &&
                  opts_off.count("no-vision") == 1,
              "r2-p1-5: VX_DRAFTER=off & VX_MMPROJ=off normalize to no-drafter=1 and mmproj=off (never drafter='off')");
      }

      // P1-8: Mixed root with DS41 GGUF + Qwen GGUF + nested org/repo/b.gguf discovers ALL 3 individually
      const auto sc_mix = vx::serve::scan_serve_models_dir(d_mixed);
      auto has_mix = [&](std::string_view id) {
        return std::any_of(sc_mix.begin(), sc_mix.end(), [&](const auto& b) { return b.model_id == id; });
      };
      check(sc_mix.size() == 3 && has_mix("ds41_main") && has_mix("qwen_main") && has_mix("org/repo/b"),
            "r2-p1-8: mixed directory with DS41 GGUF + Qwen GGUF + nested org/repo/b.gguf discovers all 3 models");

      // Bonus: Multi-line TOML models_dir array
      const fs::path ml_toml = r2e / "multiline.toml";
      {
        std::ofstream out(ml_toml, std::ios::binary);
        out << "[serve]\n"
            << "models_dir = [\n"
            << "  \"dirA\",\n"
            << "  \"dirB\"\n"
            << "]\n"
            << "port = 8099\n";
      }
      std::map<std::string, std::string> cfg_kv;
      std::string cfg_err;
      check(vx::serve::load_serve_config_file(ml_toml, cfg_kv, cfg_err) &&
                cfg_kv["models-dir"] == "dirA\ndirB" && cfg_kv["port"] == "8099",
            "r2-bonus: multi-line TOML models_dir array parses into newline-delimited roots");

      fs::remove_all(r2e, ec);
    }
  }

  // 11) Codex Round 3 Comprehensive Regression Suite:
  //    11a. P0-1: `vx rm` shares `--models-dir` & `--config` external roots with `vx list`
  //    11b. P0-2: DS41 rm preserves co-located `mmproj-qwen.gguf`, `qwen.gguf`, `adapter_model.safetensors` & ignores non-file-ref manifest strings
  //    11c. P0-3: `.vx_trash` creation failure triggers immediate rollback restoring all split shards intact
  //    11d. P1-2: Auto-discovered same-family mmproj with mismatched projection_dim (2560 vs 2048) rejected by BOTH bundle_discovery & vision::discover_mmproj_path(explicit_is_auto=true)
  //    11e. P1-3: Explicit `--drafter DFlash-B` strictly wins over sibling auto-discovered `DFlash-A`
  //    11f. P1-4: Gemma4 (2816) rejects incompatible Qwen HF DFlash2 dir (hidden_size=2048 or missing dflash_config/architectures)
  //    11g. P1-5: Mixed directory with VXDS (`manifest.json` + `.vxds`) + 2 non-DS41 GGUFs discovers all 3 AND resolves cleanly via ds41::resolve_deepseek_v41_paths
  {
    std::error_code ec;
    auto write_synth_gguf3 = [](const fs::path& p,
                                const std::vector<std::pair<std::string, std::string>>& str_kvs,
                                const std::vector<std::pair<std::string, uint32_t>>& u32_kvs = {}) {
      std::ofstream out(p, std::ios::binary);
      auto put_u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
      auto put_u64 = [&](uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); };
      auto put_str = [&](const std::string& s) {
        put_u64(static_cast<uint64_t>(s.size()));
        if (!s.empty()) out.write(s.data(), static_cast<std::streamsize>(s.size()));
      };
      out.write("GGUF", 4);
      put_u32(3);
      put_u64(0);
      put_u64(static_cast<uint64_t>(str_kvs.size() + u32_kvs.size()));
      for (const auto& [k, v] : str_kvs) {
        put_str(k);
        put_u32(8);
        put_str(v);
      }
      for (const auto& [k, v] : u32_kvs) {
        put_str(k);
        put_u32(4);
        put_u32(v);
      }
    };

    // 11a. P0-1: `vx rm m --cache-dir cache --models-dir external` (and `--config`) refuses to delete `cache/org/m.gguf`
    {
      const fs::path r3a = fs::temp_directory_path() / "vx_codex_r3_p01_rm_models_dir";
      fs::remove_all(r3a, ec);
      const fs::path cdir = r3a / "cache";
      const fs::path edir = r3a / "external";
      fs::create_directories(cdir / "org", ec);
      fs::create_directories(edir, ec);
      write_synth_gguf3(cdir / "org" / "m.gguf", {{"general.architecture", "qwen35moe"}});
      write_synth_gguf3(edir / "m.gguf", {{"general.architecture", "qwen35moe"}});
      const fs::path cfg_f = r3a / "rm.toml";
      {
        std::ofstream cf(cfg_f, std::ios::binary);
        std::string es = edir.string();
        std::replace(es.begin(), es.end(), '\\', '/');
        cf << "models_dir = \"" << es << "\"\n";
      }

      std::string cs = cdir.string(), es = edir.string(), fs_cfg = cfg_f.string();
      std::vector<char*> av_md = {const_cast<char*>("vx"), const_cast<char*>("rm"), const_cast<char*>("m"),
                                  const_cast<char*>("--cache-dir"), const_cast<char*>(cs.c_str()),
                                  const_cast<char*>("--models-dir"), const_cast<char*>(es.c_str())};
      const int rc_md = vx::serve::command("rm", static_cast<int>(av_md.size()), av_md.data(), nullptr);
      check(rc_md != 0 && fs::exists(cdir / "org" / "m.gguf", ec) && fs::exists(edir / "m.gguf", ec),
            "r3-p0-1: vx rm m --cache-dir cache --models-dir external refuses external match and preserves cache/org/m.gguf");

      std::vector<char*> av_cfg = {const_cast<char*>("vx"), const_cast<char*>("rm"), const_cast<char*>("m"),
                                   const_cast<char*>("--cache-dir"), const_cast<char*>(cs.c_str()),
                                   const_cast<char*>("--config"), const_cast<char*>(fs_cfg.c_str())};
      const int rc_cfg = vx::serve::command("rm", static_cast<int>(av_cfg.size()), av_cfg.data(), nullptr);
      check(rc_cfg != 0 && fs::exists(cdir / "org" / "m.gguf", ec) && fs::exists(edir / "m.gguf", ec),
            "r3-p0-1: vx rm m --config (with models_dir) refuses external match and preserves cache/org/m.gguf");

      std::vector<char*> av_ok = {const_cast<char*>("vx"), const_cast<char*>("rm"), const_cast<char*>("org/m"),
                                  const_cast<char*>("--cache-dir"), const_cast<char*>(cs.c_str()),
                                  const_cast<char*>("--models-dir"), const_cast<char*>(es.c_str())};
      const int rc_ok = vx::serve::command("rm", static_cast<int>(av_ok.size()), av_ok.data(), nullptr);
      check(rc_ok == 0 && !fs::exists(cdir / "org" / "m.gguf", ec) && fs::exists(edir / "m.gguf", ec),
            "r3-p0-1: vx rm org/m removes exact cached model while leaving external/m.gguf untouched");
      fs::remove_all(r3a, ec);
    }

    // 11b. P0-2: DS41 delete preserves co-located `mmproj-qwen.gguf`, `qwen.gguf`, `adapter_model.safetensors`,
    //      and ignores arbitrary non-file-ref strings in `manifest.json`!
    {
      const fs::path r3b = fs::temp_directory_path() / "vx_codex_r3_p02_ds41_mmproj";
      fs::remove_all(r3b, ec);
      const fs::path ddir = r3b / "ds";
      fs::create_directories(ddir, ec);
      {
        std::ofstream(ddir / "manifest.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","notes":"qwen.gguf","description":"mmproj-qwen.gguf","version":1})";
        std::ofstream(ddir / "core.vxds", std::ios::binary) << "DS41_VXDS_CORE";
        write_synth_gguf3(ddir / "qwen.gguf", {{"general.architecture", "qwen35moe"}}, {{"qwen35moe.embedding_length", 2048}});
        write_synth_gguf3(ddir / "mmproj-qwen.gguf", {{"clip.projector_type", "qwen3vl_merger"}}, {{"clip.vision.projection_dim", 2048}});
        std::ofstream(ddir / "adapter_model.safetensors", std::ios::binary) << "UNOWNED_ADAPTER";
      }
      std::string rid, rerr;
      check(vx::serve::remove_cached_serve_model("ds", rid, rerr, r3b) &&
                !fs::exists(ddir / "manifest.json", ec) &&
                !fs::exists(ddir / "core.vxds", ec) &&
                fs::exists(ddir / "qwen.gguf", ec) &&
                fs::exists(ddir / "mmproj-qwen.gguf", ec) &&
                fs::exists(ddir / "adapter_model.safetensors", ec),
            "r3-p0-2: DS41 rm preserves co-located mmproj-qwen.gguf, qwen.gguf, and adapter_model.safetensors");
      fs::remove_all(r3b, ec);
    }

    // 11c. P0-3: Regular file blocking `.vx_trash` creation forces immediate rollback (zero shards lost!)
    {
      const fs::path r3c = fs::temp_directory_path() / "vx_codex_r3_p03_trash_fail";
      fs::remove_all(r3c, ec);
      fs::create_directories(r3c / "org", ec);
      const fs::path sh1 = r3c / "org" / "sp-00001-of-00002.gguf";
      const fs::path sh2 = r3c / "org" / "sp-00002-of-00002.gguf";
      auto write_min_gguf_r3c = [](const fs::path& p) {
        std::ofstream f(p, std::ios::binary);
        const uint32_t ver = 3;
        const uint64_t zero = 0;
        f.write("GGUF", 4);
        f.write(reinterpret_cast<const char*>(&ver), 4);
        f.write(reinterpret_cast<const char*>(&zero), 8);
        f.write(reinterpret_cast<const char*>(&zero), 8);
      };
      write_min_gguf_r3c(sh1);
      write_min_gguf_r3c(sh2);
      // Regular file at `<cache_root>/.vx_trash` blocks fs::create_directories(".vx_trash")!
      std::ofstream(r3c / ".vx_trash", std::ios::binary) << "BLOCKER";

      std::string rid, rerr;
      const bool ok_rm = vx::serve::remove_cached_serve_model("org/sp-00001-of-00002", rid, rerr, r3c);
      check(!ok_rm && rerr.find("restored all 2 staged file(s) cleanly") != std::string::npos &&
                fs::exists(sh1, ec) && fs::exists(sh2, ec),
            "r3-p0-3: .vx_trash creation failure rolls back all staged shards intact instead of unlinking");
      fs::remove_all(r3c, ec);
    }

    // 11d, 11e, 11f, 11g: P1-2 (mmproj hidden size), P1-3 (explicit drafter precedence), P1-4 (Gemma4 DFlash), P1-5 (mixed VXDS + 2 GGUFs)
    {
      const fs::path r3d = fs::temp_directory_path() / "vx_codex_r3_p12_15";
      fs::remove_all(r3d, ec);
      const fs::path d_mm = r3d / "qwen_mm_dim";
      const fs::path d_dr = r3d / "qwen_dr_prec";
      const fs::path d_g4_bad1 = r3d / "g4_qwen_dflash";
      const fs::path d_g4_bad2 = r3d / "g4_wrong_dim_dflash";
      const fs::path d_mix_vx = r3d / "mix_vxds_2gguf";
      fs::create_directories(d_mm, ec);
      fs::create_directories(d_dr / "DFlash-A", ec);
      fs::create_directories(d_dr / "DFlash-B", ec);
      fs::create_directories(d_g4_bad1 / "qwen_dflash_dir", ec);
      fs::create_directories(d_g4_bad2 / "g4_dflash_2048", ec);
      fs::create_directories(d_mix_vx, ec);

      // P1-2: Qwen hidden=2048 + same-family Qwen mmproj with projection_dim=2560
      write_synth_gguf3(d_mm / "qwen2048.gguf", {{"general.architecture", "qwen35moe"}}, {{"qwen35moe.embedding_length", 2048}});
      write_synth_gguf3(d_mm / "mmproj-F16.gguf", {{"clip.projector_type", "qwen3vl_merger"}}, {{"clip.vision.projection_dim", 2560}});
      const auto bmm = vx::serve::discover_serve_bundle(d_mm / "qwen2048.gguf");
      check(bmm.vision_path.empty() && bmm.vision_external_suppressed,
            "r3-p1-2: same-family Qwen mmproj with mismatched projection_dim (2560 vs 2048) rejected by bundle_discovery");
      check(vx::vision::discover_mmproj_path((d_mm / "qwen2048.gguf").string(), (d_mm / "mmproj-F16.gguf").string(), 2048,
                                             /*explicit_is_auto=*/true).empty(),
            "r3-p1-2: vision::discover_mmproj_path skips mismatched auto-promoted mmproj when explicit_is_auto=true");
      check(!vx::vision::discover_mmproj_path((d_mm / "qwen2048.gguf").string(), (d_mm / "mmproj-F16.gguf").string(), 2048,
                                              /*explicit_is_auto=*/false).empty(),
            "r3-p1-2: vision::discover_mmproj_path keeps explicit user --mmproj path when explicit_is_auto=false");

      // P1-3: Explicit `--drafter DFlash-B` strictly wins over sibling auto-discoverable `DFlash-A`
      write_synth_gguf3(d_dr / "qwen.gguf", {{"general.architecture", "qwen35moe"}}, {{"qwen35moe.embedding_length", 2048}});
      std::ofstream(d_dr / "DFlash-A" / "config.json", std::ios::binary)
          << R"({"model_type":"dflash","hidden_size":2048,"target_layer_ids":[1,5,10,20,35]})";
      std::ofstream(d_dr / "DFlash-A" / "model.safetensors", std::ios::binary) << "A";
      std::ofstream(d_dr / "DFlash-B" / "config.json", std::ios::binary)
          << R"({"model_type":"dflash","hidden_size":2048,"target_layer_ids":[1,5,10,20,35]})";
      std::ofstream(d_dr / "DFlash-B" / "model.safetensors", std::ios::binary) << "B";
      {
        std::string mp = (d_dr / "qwen.gguf").string();
        std::string db = (d_dr / "DFlash-B").string();
        std::vector<char*> av = {const_cast<char*>("vx"), const_cast<char*>("serve"), const_cast<char*>(mp.c_str()),
                                 const_cast<char*>("--drafter"), const_cast<char*>(db.c_str())};
        const auto opts_p13 = vx::serve::resolve_serve_bundle_opts(static_cast<int>(av.size()), av.data(), 2);
        check(opts_p13.count("drafter") == 1 && opts_p13.at("drafter").find("DFlash-B") != std::string::npos &&
                  opts_p13.count("dflash2-dir") == 0,
              "r3-p1-3: explicit --drafter DFlash-B prevents auto-discovered DFlash-A from populating dflash2-dir");
      }

      // P1-4: Gemma4 (2816) rejects Qwen-style HF DFlash2 dir (missing dflash_config/architectures & hidden_size=2048)
      write_synth_gguf3(d_g4_bad1 / "gemma4-26b.gguf", {{"general.architecture", "gemma4"}}, {{"gemma4.embedding_length", 2816}});
      std::ofstream(d_g4_bad1 / "qwen_dflash_dir" / "config.json", std::ios::binary)
          << R"({"model_type":"dflash","hidden_size":2048,"target_layer_ids":[1,5,10,20,35]})";
      std::ofstream(d_g4_bad1 / "qwen_dflash_dir" / "model.safetensors", std::ios::binary) << "QW_DF";
      const auto bg4_b1 = vx::serve::discover_serve_bundle(d_g4_bad1 / "gemma4-26b.gguf");
      check(bg4_b1.drafter_path.empty() && bg4_b1.dflash_dir.empty(),
            "r3-p1-4: Gemma4 rejects incompatible Qwen HF DFlash2 dir (model_type=dflash, hidden_size=2048)");

      write_synth_gguf3(d_g4_bad2 / "gemma4-26b.gguf", {{"general.architecture", "gemma4"}}, {{"gemma4.embedding_length", 2816}});
      std::ofstream(d_g4_bad2 / "g4_dflash_2048" / "config.json", std::ios::binary)
          << R"({"architectures":["Gemma4DFlashDraftModel"],"hidden_size":2048,"dflash_config":{"target_layer_ids":[2,8,16,24]}})";
      std::ofstream(d_g4_bad2 / "g4_dflash_2048" / "model.safetensors", std::ios::binary) << "G4_WRONG_DIM";
      const auto bg4_b2 = vx::serve::discover_serve_bundle(d_g4_bad2 / "gemma4-26b.gguf");
      check(bg4_b2.drafter_path.empty() && bg4_b2.dflash_dir.empty(),
            "r3-p1-4: Gemma4 rejects HF DFlash dir with mismatched hidden_size (2048 vs 2816)");

      // P1-5: Mixed directory with VXDS (`manifest.json` + `.vxds`) + 2 independent non-DS41 GGUFs discovers all 3 AND loads VXDS cleanly!
      std::ofstream(d_mix_vx / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
      std::ofstream(d_mix_vx / "core-00001-of-00001.vxds", std::ios::binary) << "DS41_VXDS";
      write_synth_gguf3(d_mix_vx / "qwen-a.gguf", {{"general.architecture", "qwen35moe"}});
      write_synth_gguf3(d_mix_vx / "qwen-b.gguf", {{"general.architecture", "qwen35moe"}});
      const auto sc_vx = vx::serve::scan_serve_models_dir(d_mix_vx);
      auto has_vx = [&](std::string_view id) {
        return std::any_of(sc_vx.begin(), sc_vx.end(), [&](const auto& b) { return b.model_id == id; });
      };
      check(sc_vx.size() == 3 && has_vx("mix_vxds_2gguf") && has_vx("qwen-a") && has_vx("qwen-b"),
            "r3-p1-5: mixed VXDS + 2 non-DS41 GGUFs directory discovers all 3 models");
#if defined(CX_ENABLE_DS41)
      {
        vx::ds41::ResolvedDs41Paths rp;
        std::string rerr;
        const vx::ds41::ResolveDs41Options core_only{/*discover_dspark=*/false, /*discover_engram=*/false,
                                                     /*discover_vision=*/false};
        check(vx::ds41::is_deepseek_v41_model_path(d_mix_vx) &&
                  vx::ds41::resolve_deepseek_v41_paths(d_mix_vx, &rp, &rerr, core_only) &&
                  rp.format == vx::ds41::SourceFormat::Vxds &&
                  rp.core_paths.size() == 1 && rp.core_paths[0].filename() == "core-00001-of-00001.vxds",
              "r3-p1-5: ds41::resolve_deepseek_v41_paths loads VXDS cleanly in mixed dir with 2 non-DS41 GGUFs");
      }
#endif
      fs::remove_all(r3d, ec);
    }
  }

  // 12) Codex Round 4 Comprehensive Regression Suite:
  //    12a. P0-1: DS41 rm in dir with core.vxds + Qwen config.json + Qwen model.safetensors (+ index.json) preserves Qwen weights & config
  //    12b. P0-2: DS41 GGUF bundle with co-located foreign mmproj-qwen.gguf (NO qwen.gguf -> mixed_models=false) preserves mmproj-qwen.gguf
  //    12c. P0-3: DS41 manifest subpath `"vision_path":"shared/mmproj.gguf"` does NOT match unrelated top-level `mmproj.gguf`
  //    12d. P1-1: Reloading initial model ID also present in `--models-dir` restores explicit `--drafter DFlash-B` & `--mmproj`
  //    12e. P1-2: Auto-discovered sibling `mtp.vxd` sets `drafter-auto=1` and NEVER blocks co-located HF `DFlash2-DMTP/`
  //    12f. P1-3: Qwen HF DFlash2 hidden-size check uses shared `dmtp_policy.h` parser (`draft_config.hidden_size` + top-level precedence)
  //    12g. P2 control: Valid ViT mmproj GGUF with real tensors (`mmproj-valid-48.gguf` vs `mmproj-valid-64.gguf`) accepted when dim matches & rejected on mismatch
  //    12h. WebUI HTML markers for R4 P0-4/P0-5/P0-6 (`tailMsgIds`, `orphanedDraft`, `draftChatId`, `badFinishReason`)
  {
    std::error_code ec;
    auto write_synth_gguf4 = [](const fs::path& p,
                                const std::vector<std::pair<std::string, std::string>>& str_kvs,
                                const std::vector<std::pair<std::string, uint32_t>>& u32_kvs = {}) {
      std::ofstream out(p, std::ios::binary);
      auto put_u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
      auto put_u64 = [&](uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); };
      auto put_str = [&](const std::string& s) {
        put_u64(static_cast<uint64_t>(s.size()));
        if (!s.empty()) out.write(s.data(), static_cast<std::streamsize>(s.size()));
      };
      out.write("GGUF", 4);
      put_u32(3);
      put_u64(0);
      put_u64(static_cast<uint64_t>(str_kvs.size() + u32_kvs.size()));
      for (const auto& [k, v] : str_kvs) {
        put_str(k);
        put_u32(8);
        put_str(v);
      }
      for (const auto& [k, v] : u32_kvs) {
        put_str(k);
        put_u32(4);
        put_u32(v);
      }
    };

    // Valid minimal ViT mmproj GGUF with real F32 tensors (matches vision::parse_vision_config)
    auto write_valid_vit_mmproj = [](const fs::path& p, uint32_t proj_dim) {
      std::vector<uint8_t> hdr;
      auto push_u32 = [&](uint32_t v) {
        for (int i = 0; i < 4; ++i) hdr.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
      };
      auto push_u64 = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) hdr.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
      };
      auto push_f32 = [&](float f) {
        uint32_t v = 0;
        std::memcpy(&v, &f, 4);
        push_u32(v);
      };
      auto push_str = [&](std::string_view s) {
        push_u64(s.size());
        hdr.insert(hdr.end(), s.begin(), s.end());
      };
      auto kv_str = [&](std::string_view k, std::string_view v) { push_str(k); push_u32(8); push_str(v); };
      auto kv_u32 = [&](std::string_view k, uint32_t v) { push_str(k); push_u32(4); push_u32(v); };
      auto kv_f32 = [&](std::string_view k, float v) { push_str(k); push_u32(6); push_f32(v); };
      auto kv_bool = [&](std::string_view k, bool v) { push_str(k); push_u32(7); hdr.push_back(v ? 1 : 0); };
      auto kv_f32_arr = [&](std::string_view k, const std::vector<float>& vals) {
        push_str(k); push_u32(9); push_u32(6); push_u64(vals.size());
        for (float f : vals) push_f32(f);
      };
      const uint32_t H = 16, NH = 2, FF = 32, P = 4, M = 2, S = 4, mdim = H * M * M;
      struct TSpec {
        std::string name;
        std::vector<uint64_t> dims;
        size_t elems;
      };
      const std::vector<TSpec> specs = {
          {"v.patch_embd.weight", {P, P, 3, H}, static_cast<size_t>(P * P * 3 * H)},
          {"v.patch_embd.weight.1", {P, P, 3, H}, static_cast<size_t>(P * P * 3 * H)},
          {"v.patch_embd.bias", {H}, H},
          {"v.position_embd.weight", {H, S * S}, static_cast<size_t>(H * S * S)},
          {"v.blk.0.ln1.weight", {H}, H},
          {"v.blk.0.ln1.bias", {H}, H},
          {"v.blk.0.attn_qkv.weight", {H, 3 * H}, static_cast<size_t>(3 * H * H)},
          {"v.blk.0.attn_qkv.bias", {3 * H}, static_cast<size_t>(3 * H)},
          {"v.blk.0.attn_out.weight", {H, H}, static_cast<size_t>(H * H)},
          {"v.blk.0.attn_out.bias", {H}, H},
          {"v.blk.0.ln2.weight", {H}, H},
          {"v.blk.0.ln2.bias", {H}, H},
          {"v.blk.0.ffn_up.weight", {H, FF}, static_cast<size_t>(H * FF)},
          {"v.blk.0.ffn_up.bias", {FF}, FF},
          {"v.blk.0.ffn_down.weight", {FF, H}, static_cast<size_t>(FF * H)},
          {"v.blk.0.ffn_down.bias", {H}, H},
          {"v.post_ln.weight", {H}, H},
          {"v.post_ln.bias", {H}, H},
          {"mm.0.weight", {mdim, mdim}, static_cast<size_t>(mdim * mdim)},
          {"mm.0.bias", {mdim}, mdim},
          {"mm.2.weight", {mdim, proj_dim}, static_cast<size_t>(mdim * proj_dim)},
          {"mm.2.bias", {proj_dim}, proj_dim},
      };
      hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
      push_u32(3);
      push_u64(specs.size());
      push_u64(15);
      kv_str("general.architecture", "clip");
      kv_str("general.type", "mmproj");
      kv_str("clip.projector_type", "qwen3vl_merger");
      kv_bool("clip.has_vision_encoder", true);
      kv_bool("clip.use_gelu", true);
      kv_u32("clip.vision.block_count", 1);
      kv_u32("clip.vision.embedding_length", H);
      kv_u32("clip.vision.attention.head_count", NH);
      kv_u32("clip.vision.feed_forward_length", FF);
      kv_u32("clip.vision.projection_dim", proj_dim);
      kv_u32("clip.vision.patch_size", P);
      kv_u32("clip.vision.spatial_merge_size", M);
      kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
      kv_f32_arr("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
      kv_f32_arr("clip.vision.image_std", {0.5f, 0.5f, 0.5f});
      uint64_t cur_off = 0;
      for (const auto& t : specs) {
        push_str(t.name);
        push_u32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) push_u64(d);
        push_u32(0);  // GGML_TYPE_F32
        push_u64(cur_off);
        const uint64_t nb = static_cast<uint64_t>(t.elems) * 4ull;
        cur_off += ((nb + 31ull) / 32ull) * 32ull;
      }
      while ((hdr.size() % 32u) != 0) hdr.push_back(0);
      hdr.resize(hdr.size() + static_cast<size_t>(cur_off), 0);
      std::ofstream out(p, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    };

    // 12a. P0-1: DS41 rm with core.vxds + Qwen config.json + Qwen model.safetensors (+ index.json) preserves Qwen files
    {
      const fs::path r4a = fs::temp_directory_path() / "vx_codex_r4_p01_ds41_qwen_st";
      fs::remove_all(r4a, ec);
      const fs::path d1 = r4a / "ds_single";
      const fs::path d2 = r4a / "ds_indexed";
      fs::create_directories(d1, ec);
      fs::create_directories(d2, ec);
      auto write_st_stub_r4 = [](const fs::path& p) {
        std::ofstream sf(p, std::ios::binary);
        const uint64_t hlen = 2;
        sf.write(reinterpret_cast<const char*>(&hlen), 8);
        sf.write("{}", 2);
      };
      std::ofstream(d1 / "core.vxds", std::ios::binary) << "DS41_VXDS";
      std::ofstream(d1 / "config.json", std::ios::binary) << R"({"model_type":"qwen3_5_moe","hidden_size":2048})";
      write_st_stub_r4(d1 / "model.safetensors");
      std::ofstream(d1 / "tokenizer.json", std::ios::binary) << "{}";

      std::ofstream(d2 / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
      std::ofstream(d2 / "core.vxds", std::ios::binary) << "DS41_VXDS_2";
      std::ofstream(d2 / "config.json", std::ios::binary) << R"({"model_type":"qwen3_5_moe","hidden_size":2048})";
      std::ofstream(d2 / "model.safetensors.index.json", std::ios::binary)
          << R"({"weight_map":{"embed.weight":"model-00001-of-00001.safetensors"}})";
      write_st_stub_r4(d2 / "model-00001-of-00001.safetensors");

      std::string rid, rerr;
      check(vx::serve::remove_cached_serve_model("ds_single", rid, rerr, r4a) &&
                !fs::exists(d1 / "core.vxds", ec) &&
                fs::exists(d1 / "config.json", ec) &&
                fs::exists(d1 / "model.safetensors", ec) &&
                fs::exists(d1 / "tokenizer.json", ec),
            "r4-p0-1: DS41 rm deletes core.vxds while preserving co-located Qwen config.json, model.safetensors, and tokenizer.json");
      check(vx::serve::remove_cached_serve_model("ds_indexed", rid, rerr, r4a) &&
                !fs::exists(d2 / "core.vxds", ec) &&
                !fs::exists(d2 / "manifest.json", ec) &&
                fs::exists(d2 / "config.json", ec) &&
                fs::exists(d2 / "model.safetensors.index.json", ec) &&
                fs::exists(d2 / "model-00001-of-00001.safetensors", ec),
            "r4-p0-1: DS41 rm preserves co-located Qwen model.safetensors.index.json and safetensors shards");

      const fs::path d3 = r4a / "ds_manifest_stray_st";
      fs::create_directories(d3, ec);
      std::ofstream(d3 / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
      std::ofstream(d3 / "core.vxds", std::ios::binary) << "DS41_VXDS_3";
      write_st_stub_r4(d3 / "model.safetensors");
      // R16 P0-4: Loader (`vxds_format.cpp:982-996`) selects RawSafetensors before VXDS when no foreign-arch
      // config.json exists, yet neither config.json nor manifest proves ownership of `model.safetensors` —
      // `vx rm` MUST refuse deletion rather than switching to delete `core.vxds` or deleting unowned weights!
      check(!vx::serve::remove_cached_serve_model("ds_manifest_stray_st", rid, rerr, r4a) &&
                fs::exists(d3 / "manifest.json", ec) &&
                fs::exists(d3 / "core.vxds", ec) &&
                fs::exists(d3 / "model.safetensors", ec),
            "r4-p0-1/r16-p0-4: DS41 manifest+vxds+unreferenced model.safetensors without config.json refuses deletion preserving all files");
      fs::remove_all(r4a, ec);
    }

    // 12b. P0-2: DS41 GGUF bundle + co-located foreign mmproj-qwen.gguf (NO qwen.gguf!) preserves mmproj-qwen.gguf
    {
      const fs::path r4b = fs::temp_directory_path() / "vx_codex_r4_p02_ds41_foreign_mmproj";
      fs::remove_all(r4b, ec);
      const fs::path ddir = r4b / "ds";
      fs::create_directories(ddir, ec);
      std::ofstream(ddir / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
      write_synth_gguf4(ddir / "core.gguf", {{"general.architecture", "deepseek_v41"}});
      write_synth_gguf4(ddir / "mmproj-qwen.gguf", {{"clip.projector_type", "qwen3vl_merger"}},
                        {{"clip.vision.projection_dim", 2048}});
      std::string rid, rerr;
      check(vx::serve::remove_cached_serve_model("ds", rid, rerr, r4b) &&
                !fs::exists(ddir / "manifest.json", ec) &&
                !fs::exists(ddir / "core.gguf", ec) &&
                fs::exists(ddir / "mmproj-qwen.gguf", ec),
            "r4-p0-2: DS41 GGUF rm preserves co-located mmproj-qwen.gguf even when no qwen.gguf exists in directory");
      fs::remove_all(r4b, ec);
    }

    // 12c. P0-3: Manifest subpath `"vision_path":"shared/mmproj.gguf"` does NOT delete top-level `mmproj.gguf`
    {
      const fs::path r4c = fs::temp_directory_path() / "vx_codex_r4_p03_manifest_subpath";
      fs::remove_all(r4c, ec);
      const fs::path ddir = r4c / "ds";
      fs::create_directories(ddir / "shared", ec);
      std::ofstream(ddir / "manifest.json", std::ios::binary)
          << R"({"model_type":"deepseek_v41","vision_path":"shared/mmproj.gguf","version":1})";
      std::ofstream(ddir / "core.vxds", std::ios::binary) << "DS41_VXDS";
      std::ofstream(ddir / "shared" / "mmproj.gguf", std::ios::binary) << "SUBDIR_MMPROJ";
      write_synth_gguf4(ddir / "qwen.gguf", {{"general.architecture", "qwen35moe"}}, {{"qwen35moe.embedding_length", 2048}});
      write_synth_gguf4(ddir / "mmproj.gguf", {{"clip.projector_type", "qwen3vl_merger"}}, {{"clip.vision.projection_dim", 2048}});
      std::string rid, rerr;
      check(vx::serve::remove_cached_serve_model("ds", rid, rerr, r4c) &&
                !fs::exists(ddir / "manifest.json", ec) &&
                !fs::exists(ddir / "core.vxds", ec) &&
                fs::exists(ddir / "qwen.gguf", ec) &&
                fs::exists(ddir / "mmproj.gguf", ec) &&
                fs::exists(ddir / "shared" / "mmproj.gguf", ec),
            "r4-p0-3: DS41 manifest subpath 'shared/mmproj.gguf' NEVER matches/deletes top-level Qwen mmproj.gguf");
      fs::remove_all(r4c, ec);
    }

    // 12d, 12e, 12f, 12g: P1-1 (initial preset reload), P1-2 (auto MTP + DFlash2-DMTP), P1-3 (shared shape parser), P2 (valid ViT control)
    {
      const fs::path r4d = fs::temp_directory_path() / "vx_codex_r4_p11_p13";
      fs::remove_all(r4d, ec);
      const fs::path d_p11 = r4d / "models_p11";
      const fs::path d_p12 = r4d / "models_p12";
      const fs::path d_p13_bad = r4d / "qwen_draft_cfg_bad";
      const fs::path d_p13_ok = r4d / "qwen_draft_cfg_ok";
      const fs::path d_p13_top_bad = r4d / "qwen_top_bad";
      const fs::path d_p2 = r4d / "valid_vit_ctrl";
      fs::create_directories(d_p11 / "DFlash-A", ec);
      fs::create_directories(d_p11 / "other_sub" / "DFlash-Other", ec);
      fs::create_directories(r4d / "DFlash-B", ec);
      fs::create_directories(d_p12 / "DFlash2-DMTP", ec);
      fs::create_directories(d_p13_bad / "dflash_bad", ec);
      fs::create_directories(d_p13_ok / "dflash_ok", ec);
      fs::create_directories(d_p13_top_bad / "dflash_top_bad", ec);
      fs::create_directories(d_p2, ec);

      // P1-1: Initial model `q` also cataloged under `--models-dir` (where auto-discovery sees DFlash-A),
      // while initial startup explicitly passed `--drafter DFlash-B --mmproj custom-mmproj.gguf`!
      write_synth_gguf4(d_p11 / "q.gguf", {{"general.architecture", "qwen35moe"}}, {{"qwen35moe.embedding_length", 2048}});
      write_synth_gguf4(d_p11 / "other_sub" / "other.gguf", {{"general.architecture", "qwen35moe"}},
                        {{"qwen35moe.embedding_length", 2048}});
      std::ofstream(d_p11 / "DFlash-A" / "config.json", std::ios::binary)
          << R"({"model_type":"dflash","hidden_size":2048})";
      std::ofstream(d_p11 / "DFlash-A" / "model.safetensors", std::ios::binary) << "DFA";
      std::ofstream(d_p11 / "other_sub" / "DFlash-Other" / "config.json", std::ios::binary)
          << R"({"model_type":"dflash","hidden_size":2048})";
      std::ofstream(d_p11 / "other_sub" / "DFlash-Other" / "model.safetensors", std::ios::binary) << "DFO";
      std::ofstream(r4d / "DFlash-B" / "config.json", std::ios::binary)
          << R"({"model_type":"dflash","hidden_size":2048})";
      std::ofstream(r4d / "DFlash-B" / "model.safetensors", std::ios::binary) << "DFB";
      std::ofstream(r4d / "custom-mmproj.gguf", std::ios::binary) << "MM_CUSTOM";

      std::map<std::string, vx::serve::DiscoveredServeBundle> cat_map;
      for (auto& b : vx::serve::scan_serve_models_dir(d_p11)) cat_map[b.model_id] = b;
      check(cat_map.count("q") == 1 && cat_map["q"].dflash_dir.filename() == "DFlash-A",
            "r4-p1-1 setup: catalog entry 'q' auto-discovered DFlash-A");

      std::string q_str = (d_p11 / "q.gguf").string();
      std::string db_str = (r4d / "DFlash-B").string();
      std::string mm_str = (r4d / "custom-mmproj.gguf").string();
      std::vector<char*> av_init = {
          const_cast<char*>("vx"), const_cast<char*>("serve"), const_cast<char*>(q_str.c_str()),
          const_cast<char*>("--alias"), const_cast<char*>("q"),
          const_cast<char*>("--drafter"), const_cast<char*>(db_str.c_str()),
          const_cast<char*>("--mmproj"), const_cast<char*>(mm_str.c_str())};
      const auto init_opt = vx::serve::resolve_serve_bundle_opts(static_cast<int>(av_init.size()), av_init.data(), 2);

      // Reload 'q' -> MUST restore initial_opt (DFlash-B & custom-mmproj.gguf), NOT catalog DFlash-A!
      std::map<std::string, std::string> reload_opt;
      std::string reload_pos0;
      bool from_init = false;
      check(vx::serve::resolve_serve_catalog_or_initial_opts(
                "q", "q", init_opt, q_str, cat_map, false, false, reload_opt, reload_pos0, &from_init) &&
                from_init &&
                reload_opt.count("drafter") == 1 && reload_opt.at("drafter").find("DFlash-B") != std::string::npos &&
                reload_opt.count("dflash2-dir") == 0 &&
                reload_opt.count("mmproj") == 1 && reload_opt.at("mmproj").find("custom-mmproj.gguf") != std::string::npos,
            "r4-p1-1: reloading initial model 'q' also in --models-dir preserves explicit --drafter DFlash-B & --mmproj");

      // Load DIFFERENT catalog model 'other_sub/other' -> applies catalog auto-discovery (DFlash-Other)!
      std::map<std::string, std::string> other_opt = reload_opt;
      std::string other_pos0;
      bool other_init = true;
      check(vx::serve::resolve_serve_catalog_or_initial_opts(
                "other_sub/other", "q", init_opt, q_str, cat_map, false, false, other_opt, other_pos0, &other_init) &&
                !other_init &&
                other_opt.count("dflash2-dir") == 1 && other_opt.at("dflash2-dir").find("DFlash-Other") != std::string::npos &&
                other_opt.count("drafter") == 0,
            "r4-p1-1: loading distinct catalog model 'other_sub/other' still applies catalog auto-discovery");

      // P1-2: Auto-discovered `mtp.vxd` + co-located HF `DFlash2-DMTP/` -> BOTH populated with `drafter-auto=1`,
      // while explicit `--drafter mtp.vxd` clears `drafter-auto` and does NOT populate `dflash2-dir`!
      write_synth_gguf4(d_p12 / "qwen4.gguf", {{"general.architecture", "qwen35moe"}}, {{"qwen35moe.embedding_length", 2048}});
      std::ofstream(d_p12 / "mtp.vxd", std::ios::binary) << "MTP_VXD";
      std::ofstream(d_p12 / "DFlash2-DMTP" / "config.json", std::ios::binary)
          << R"({"model_type":"dflash","hidden_size":2048})";
      std::ofstream(d_p12 / "DFlash2-DMTP" / "model.safetensors", std::ios::binary) << "DMTP_SF";
      {
        std::string p12_m = (d_p12 / "qwen4.gguf").string();
        std::string p12_mtp = (d_p12 / "mtp.vxd").string();
        std::vector<char*> av_auto = {const_cast<char*>("vx"), const_cast<char*>("serve"), const_cast<char*>(p12_m.c_str())};
        const auto opts_auto = vx::serve::resolve_serve_bundle_opts(static_cast<int>(av_auto.size()), av_auto.data(), 2);
        check(opts_auto.count("drafter") == 1 && opts_auto.at("drafter").find("mtp.vxd") != std::string::npos &&
                  opts_auto.count("drafter-auto") == 1 && opts_auto.at("drafter-auto") == "1" &&
                  opts_auto.count("dflash2-dir") == 1 && opts_auto.at("dflash2-dir").find("DFlash2-DMTP") != std::string::npos,
              "r4-p1-2: auto-discovered mtp.vxd sets drafter-auto=1 and preserves co-located HF DFlash2-DMTP auto-selection");

        std::vector<char*> av_exp = {const_cast<char*>("vx"), const_cast<char*>("serve"), const_cast<char*>(p12_m.c_str()),
                                     const_cast<char*>("--drafter"), const_cast<char*>(p12_mtp.c_str())};
        const auto opts_exp = vx::serve::resolve_serve_bundle_opts(static_cast<int>(av_exp.size()), av_exp.data(), 2);
        check(opts_exp.count("drafter") == 1 && opts_exp.count("drafter-auto") == 0 && opts_exp.count("dflash2-dir") == 0,
              "r4-p1-2: explicit --drafter mtp.vxd suppresses drafter-auto and does not attach auto DFlash2-DMTP");
      }

      // P1-3: Shared `dmtp_policy.h` checkpoint shape parser (`draft_config.hidden_size` + top-level precedence)
      write_synth_gguf4(d_p13_bad / "qwen2048.gguf", {{"general.architecture", "qwen35moe"}}, {{"qwen35moe.embedding_length", 2048}});
      std::ofstream(d_p13_bad / "dflash_bad" / "config.json", std::ios::binary)
          << R"({"model_type":"dflash","draft_config":{"hidden_size":2560}})";
      std::ofstream(d_p13_bad / "dflash_bad" / "model.safetensors", std::ios::binary) << "DF2560";
      const auto bp13_bad = vx::serve::discover_serve_bundle(d_p13_bad / "qwen2048.gguf");
      check(bp13_bad.dflash_dir.empty() && bp13_bad.drafter_path.empty(),
            "r4-p1-3: Qwen (2048) rejects HF DFlash2 dir with draft_config.hidden_size=2560");

      write_synth_gguf4(d_p13_ok / "qwen2048.gguf", {{"general.architecture", "qwen35moe"}}, {{"qwen35moe.embedding_length", 2048}});
      std::ofstream(d_p13_ok / "dflash_ok" / "config.json", std::ios::binary)
          << R"({"model_type":"dflash","draft_config":{"hidden_size":2048}})";
      std::ofstream(d_p13_ok / "dflash_ok" / "model.safetensors", std::ios::binary) << "DF2048";
      const auto bp13_ok = vx::serve::discover_serve_bundle(d_p13_ok / "qwen2048.gguf");
      check(bp13_ok.dflash_dir.filename() == "dflash_ok",
            "r4-p1-3: Qwen (2048) accepts HF DFlash2 dir with matching draft_config.hidden_size=2048");

      write_synth_gguf4(d_p13_top_bad / "qwen2048.gguf", {{"general.architecture", "qwen35moe"}}, {{"qwen35moe.embedding_length", 2048}});
      std::ofstream(d_p13_top_bad / "dflash_top_bad" / "config.json", std::ios::binary)
          << R"({"model_type":"dflash","hidden_size":2560,"dflash_config":{"hidden_size":2048}})";
      std::ofstream(d_p13_top_bad / "dflash_top_bad" / "model.safetensors", std::ios::binary) << "DF_TOP_2560";
      const auto bp13_top = vx::serve::discover_serve_bundle(d_p13_top_bad / "qwen2048.gguf");
      check(bp13_top.dflash_dir.empty(),
            "r4-p1-3: top-level hidden_size=2560 takes precedence over nested dflash_config.hidden_size=2048 (matches CUDA loader)");

      // P2 positive control: valid ViT mmproj GGUFs WITH real F32 tensors (`proj_dim=48` vs `proj_dim=64`)
      write_synth_gguf4(d_p2 / "qwen48.gguf", {{"general.architecture", "qwen35moe"}}, {{"qwen35moe.embedding_length", 48}});
      write_valid_vit_mmproj(d_p2 / "mmproj-valid-48.gguf", 48);
      write_valid_vit_mmproj(d_p2 / "mmproj-valid-64.gguf", 64);
      check(vx::vision::discover_mmproj_path((d_p2 / "qwen48.gguf").string(), (d_p2 / "mmproj-valid-48.gguf").string(),
                                             48, /*explicit_is_auto=*/true)
                    .find("mmproj-valid-48.gguf") != std::string::npos,
            "r4-p2-ctrl: valid ViT mmproj GGUF with real tensors and matching projection_dim=48 is ACCEPTED");
      check(vx::vision::discover_mmproj_path((d_p2 / "qwen48.gguf").string(), (d_p2 / "mmproj-valid-64.gguf").string(),
                                             48, /*explicit_is_auto=*/true)
                .empty(),
            "r4-p2-ctrl: valid ViT mmproj GGUF with real tensors and mismatched projection_dim=64 vs 48 is REJECTED");

      // 12h. WebUI HTML R4 markers check
      const std::string& r4_html = vx::serve::webui_playground_html();
      check(r4_html.find("tailMsgIds") != std::string::npos &&
                r4_html.find("orphanedDraft") != std::string::npos &&
                r4_html.find("draftChatId") != std::string::npos &&
                r4_html.find("badFinishReason") != std::string::npos &&
                r4_html.find("orphanMoveBtn") != std::string::npos,
            "r4-webui: embedded WebUI contains R4 P0-4/P0-5/P0-6 integrity markers");

      fs::remove_all(r4d, ec);
    }
  }

  // 13) Codex Round 5 Comprehensive Regression Suite:
  //    13a. P0-1: Structural JSON check for DS41 `config.json` — preserves DeepSeek-V3 SafeTensors/config/tokenizer
  //               AND Qwen `config.json` with `"_name_or_path": "D:/models/ds41"`!
  //    13b. P0-2: Foreign `mmproj-DeepSeek-VL2-F16.gguf` preserved in DS41 dir (no generic `"deepseek"` match)!
  //    13c. P1-1: DS41 verified 2-shard `SourceFormat::VtqGguf` (shard 2 omits `general.architecture`) sums both
  //               shards in `vx list` and deletes both shards in `vx rm`; incomplete split set fails BEFORE deleting!
  //    13d. P1-2: Explicit `VX_DRAFTER=B.vxd` overrides sibling auto-discovered `mtp.vxd` + `DFlash2-DMTP/` in catalog load!
  //    13e. P1-3: DFlash2 omitting `hidden_size` resolves CUDA loader's default `2560` (rejected for 2048 Qwen, accepted for 2560)!
  //    13f. WebUI R5 markers (`chatDraftEpochs`, `handleActiveChatRemotelyDeleted`, `moveOrphanDraftTo`)!
  {
    std::error_code ec;
    auto write_synth_gguf5 = [](const fs::path& p,
                                const std::vector<std::pair<std::string, std::string>>& str_kvs,
                                const std::vector<std::pair<std::string, uint32_t>>& u32_kvs = {},
                                const std::vector<std::pair<std::string, uint16_t>>& u16_kvs = {}) {
      std::ofstream out(p, std::ios::binary);
      auto put_u16 = [&](uint16_t v) { out.write(reinterpret_cast<const char*>(&v), 2); };
      auto put_u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
      auto put_u64 = [&](uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); };
      auto put_str = [&](const std::string& s) {
        put_u64(static_cast<uint64_t>(s.size()));
        if (!s.empty()) out.write(s.data(), static_cast<std::streamsize>(s.size()));
      };
      out.write("GGUF", 4);
      put_u32(3);
      put_u64(0);
      put_u64(static_cast<uint64_t>(str_kvs.size() + u32_kvs.size() + u16_kvs.size()));
      for (const auto& [k, v] : str_kvs) {
        put_str(k);
        put_u32(8);
        put_str(v);
      }
      for (const auto& [k, v] : u32_kvs) {
        put_str(k);
        put_u32(4);
        put_u32(v);
      }
      for (const auto& [k, v] : u16_kvs) {
        put_str(k);
        put_u32(2);
        put_u16(v);
      }
    };

    // 13a. P0-1: DeepSeek-V3 config + Qwen `_name_or_path` containing "ds41" MUST NOT be claimed as DS41!
    {
      const fs::path r5a = fs::temp_directory_path() / "vx_codex_r5_p01_ds41_cfg";
      fs::remove_all(r5a, ec);
      const fs::path d_v3 = r5a / "ds_v3_co";
      const fs::path d_qw = r5a / "ds_qwen_namepath";
      fs::create_directories(d_v3, ec);
      fs::create_directories(d_qw, ec);

      auto write_st_stub_r5 = [](const fs::path& p) {
        std::ofstream sf(p, std::ios::binary);
        const uint64_t hlen = 2;
        sf.write(reinterpret_cast<const char*>(&hlen), 8);
        sf.write("{}", 2);
      };
      std::ofstream(d_v3 / "core.vxds", std::ios::binary) << "DS41_VXDS";
      std::ofstream(d_v3 / "config.json", std::ios::binary)
          << R"({"model_type":"deepseek_v3","architectures":["DeepseekV3ForCausalLM"],"hidden_size":7168})";
      std::ofstream(d_v3 / "model.safetensors.index.json", std::ios::binary)
          << R"({"weight_map":{"w":"model-00001-of-00001.safetensors"}})";
      write_st_stub_r5(d_v3 / "model-00001-of-00001.safetensors");
      std::ofstream(d_v3 / "tokenizer.json", std::ios::binary) << "{}";

      std::ofstream(d_qw / "core.vxds", std::ios::binary) << "DS41_VXDS_2";
      std::ofstream(d_qw / "config.json", std::ios::binary)
          << R"({"model_type":"qwen3_5_moe","_name_or_path":"D:/models/ds41","hidden_size":2048})";
      write_st_stub_r5(d_qw / "model.safetensors");
      std::ofstream(d_qw / "tokenizer.json", std::ios::binary) << "{}";

      std::string rid, rerr;
      check(vx::serve::remove_cached_serve_model("ds_v3_co", rid, rerr, r5a) &&
                !fs::exists(d_v3 / "core.vxds", ec) &&
                fs::exists(d_v3 / "config.json", ec) &&
                fs::exists(d_v3 / "model.safetensors.index.json", ec) &&
                fs::exists(d_v3 / "model-00001-of-00001.safetensors", ec) &&
                fs::exists(d_v3 / "tokenizer.json", ec),
            "r5-p0-1: DS41 rm preserves co-located DeepSeek-V3 config.json, safetensors index/shards, and tokenizer.json");
      check(vx::serve::remove_cached_serve_model("ds_qwen_namepath", rid, rerr, r5a) &&
                !fs::exists(d_qw / "core.vxds", ec) &&
                fs::exists(d_qw / "config.json", ec) &&
                fs::exists(d_qw / "model.safetensors", ec) &&
                fs::exists(d_qw / "tokenizer.json", ec),
            "r5-p0-1: DS41 rm preserves Qwen config.json/model.safetensors even when _name_or_path contains 'ds41'");
      fs::remove_all(r5a, ec);
    }

    // 13b. P0-2: Foreign `mmproj-DeepSeek-VL2-F16.gguf` preserved in DS41 dir (no generic `"deepseek"` match)!
    {
      const fs::path r5b = fs::temp_directory_path() / "vx_codex_r5_p02_ds_vl2";
      fs::remove_all(r5b, ec);
      const fs::path ddir = r5b / "ds";
      fs::create_directories(ddir, ec);
      std::ofstream(ddir / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
      write_synth_gguf5(ddir / "core.gguf", {{"general.architecture", "deepseek_v41"}});
      write_synth_gguf5(ddir / "mmproj-DeepSeek-VL2-F16.gguf", {{"general.architecture", "clip"}},
                        {{"clip.vision.projection_dim", 2048}});
      std::string rid, rerr;
      check(vx::serve::remove_cached_serve_model("ds", rid, rerr, r5b) &&
                !fs::exists(ddir / "manifest.json", ec) &&
                !fs::exists(ddir / "core.gguf", ec) &&
                fs::exists(ddir / "mmproj-DeepSeek-VL2-F16.gguf", ec),
            "r5-p0-2: DS41 rm preserves foreign mmproj-DeepSeek-VL2-F16.gguf (no generic 'deepseek' ownership)");
      fs::remove_all(r5b, ec);
    }

    // 13c. P1-1: Verified 2-shard DS41 VtqGguf (shard 2 omits general.architecture) -> list sums BOTH, rm deletes BOTH;
    //      incomplete DS41 split GGUF refuses deletion BEFORE removing any file!
    {
      const fs::path r5c = fs::temp_directory_path() / "vx_codex_r5_p11_ds41_split";
      fs::remove_all(r5c, ec);
      const fs::path d_ok = r5c / "ds_split_ok";
      const fs::path d_inc = r5c / "ds_split_inc";
      fs::create_directories(d_ok, ec);
      fs::create_directories(d_inc, ec);

      std::ofstream(d_ok / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
      write_synth_gguf5(d_ok / "core-00001-of-00002.gguf",
                        {{"general.architecture", "deepseek_v41"}}, {},
                        {{"split.count", static_cast<uint16_t>(2)}, {"split.no", static_cast<uint16_t>(0)}});
      write_synth_gguf5(d_ok / "core-00002-of-00002.gguf",
                        {}, {},
                        {{"split.count", static_cast<uint16_t>(2)}, {"split.no", static_cast<uint16_t>(1)}});

      std::ofstream(d_inc / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
      write_synth_gguf5(d_inc / "core-00001-of-00002.gguf",
                        {{"general.architecture", "deepseek_v41"}}, {},
                        {{"split.count", static_cast<uint16_t>(2)}, {"split.no", static_cast<uint16_t>(0)}});

#if defined(CX_ENABLE_DS41)
      const uint64_t expected_ok_bytes =
          fs::file_size(d_ok / "manifest.json", ec) +
          fs::file_size(d_ok / "core-00001-of-00002.gguf", ec) +
          fs::file_size(d_ok / "core-00002-of-00002.gguf", ec);
      const auto listed = vx::serve::list_cached_serve_models({}, r5c);
      auto it_ok = std::find_if(listed.begin(), listed.end(), [](const auto& m) { return m.id == "ds_split_ok"; });
      check(it_ok != listed.end() && it_ok->bundle.total_bytes == expected_ok_bytes,
            "r5-p1-1: vx list counts BOTH shards of verified DS41 split VtqGguf (including shard 2 omitting arch)");

      std::string rid, rerr;
      check(vx::serve::remove_cached_serve_model("ds_split_ok", rid, rerr, r5c) &&
                !fs::exists(d_ok / "manifest.json", ec) &&
                !fs::exists(d_ok / "core-00001-of-00002.gguf", ec) &&
                !fs::exists(d_ok / "core-00002-of-00002.gguf", ec),
            "r5-p1-1: vx rm deletes ALL verified DS41 split VtqGguf shards atomically");

      check(!vx::serve::remove_cached_serve_model("ds_split_inc", rid, rerr, r5c) &&
                rerr.find("incomplete") != std::string::npos &&
                fs::exists(d_inc / "manifest.json", ec) &&
                fs::exists(d_inc / "core-00001-of-00002.gguf", ec),
            "r5-p1-1: incomplete DS41 split GGUF refuses deletion BEFORE removing manifest or shard 1");
#endif
      fs::remove_all(r5c, ec);
    }

    // 13d & 13e: P1-2 (VX_DRAFTER priority in catalog load) & P1-3 (omitted hidden_size -> CUDA default 2560!)
    {
      const fs::path r5d = fs::temp_directory_path() / "vx_codex_r5_p12_p13";
      fs::remove_all(r5d, ec);
      const fs::path d_cat = r5d / "models";
      const fs::path d_omit_2048 = r5d / "omit_2048";
      const fs::path d_omit_2560 = r5d / "omit_2560";
      fs::create_directories(d_cat / "DFlash2-DMTP", ec);
      fs::create_directories(d_omit_2048 / "dflash_omit", ec);
      fs::create_directories(d_omit_2560 / "dflash_omit", ec);

      write_synth_gguf5(d_cat / "q.gguf", {{"general.architecture", "qwen35moe"}}, {{"qwen35moe.embedding_length", 2048}});
      std::ofstream(d_cat / "mtp.vxd", std::ios::binary) << "MTP_SIBLING";
      std::ofstream(d_cat / "DFlash2-DMTP" / "config.json", std::ios::binary)
          << R"({"model_type":"dflash","hidden_size":2048})";
      std::ofstream(d_cat / "DFlash2-DMTP" / "model.safetensors", std::ios::binary) << "DMTP";
      std::ofstream(r5d / "B.vxd", std::ios::binary) << "EXPLICIT_ENV_B";

      std::map<std::string, vx::serve::DiscoveredServeBundle> cat_map;
      for (auto& b : vx::serve::scan_serve_models_dir(d_cat)) cat_map[b.model_id] = b;

      struct EnvGuard5 {
        std::string key;
        std::optional<std::string> prev;
        explicit EnvGuard5(const char* k) : key(k) {
          if (const char* v = std::getenv(k)) prev = std::string(v);
        }
        void set(const char* v) const {
#if defined(_WIN32)
          _putenv_s(key.c_str(), v ? v : "");
#else
          if (v && *v) setenv(key.c_str(), v, 1);
          else unsetenv(key.c_str());
#endif
        }
        ~EnvGuard5() { set(prev ? prev->c_str() : ""); }
      };
      {
        EnvGuard5 g_dr("VX_DRAFTER"), g_d2("VX_DFLASH2_MODEL"), g_mm("VX_MMPROJ");
        g_d2.set("");
        g_mm.set("");
        const std::string b_vxd = (r5d / "B.vxd").string();
        g_dr.set(b_vxd.c_str());
        std::map<std::string, std::string> out_opt;
        std::string out_pos0;
        check(vx::serve::resolve_serve_catalog_or_initial_opts(
                  "q", "", {}, "", cat_map, false, false, out_opt, out_pos0) &&
                  out_opt.count("drafter") == 0 && out_opt.count("drafter-auto") == 0 &&
                  out_opt.count("dflash2-dir") == 0,
              "r5-p1-2: explicit VX_DRAFTER=B.vxd prevents catalog load from inserting sibling mtp.vxd or DFlash2-DMTP");

        g_dr.set("");
        std::map<std::string, std::string> out_opt_auto;
        check(vx::serve::resolve_serve_catalog_or_initial_opts(
                  "q", "", {}, "", cat_map, false, false, out_opt_auto, out_pos0) &&
                  out_opt_auto.count("drafter") == 1 && out_opt_auto.count("drafter-auto") == 1 &&
                  out_opt_auto.count("dflash2-dir") == 1,
              "r5-p1-2: when VX_DRAFTER is unset, catalog load still auto-attaches sibling mtp.vxd (drafter-auto=1) + DFlash2-DMTP");
      }

      // P1-3: Omitted hidden_size in DFlash2 config.json defaults to CUDA loader's 2560 (NOT main_hidden!)
      write_synth_gguf5(d_omit_2048 / "qwen2048.gguf", {{"general.architecture", "qwen35moe"}},
                        {{"qwen35moe.embedding_length", 2048}});
      std::ofstream(d_omit_2048 / "dflash_omit" / "config.json", std::ios::binary) << R"({"model_type":"dflash"})";
      std::ofstream(d_omit_2048 / "dflash_omit" / "model.safetensors", std::ios::binary) << "DF_DEF_2560";
      check(vx::serve::discover_serve_bundle(d_omit_2048 / "qwen2048.gguf").dflash_dir.empty(),
            "r5-p1-3: DFlash2 config omitting hidden_size defaults to 2560 and is REJECTED for 2048 Qwen model");

      write_synth_gguf5(d_omit_2560 / "qwen2560.gguf", {{"general.architecture", "qwen35moe"}},
                        {{"qwen35moe.embedding_length", 2560}});
      std::ofstream(d_omit_2560 / "dflash_omit" / "config.json", std::ios::binary) << R"({"model_type":"dflash"})";
      std::ofstream(d_omit_2560 / "dflash_omit" / "model.safetensors", std::ios::binary) << "DF_DEF_2560";
      check(vx::serve::discover_serve_bundle(d_omit_2560 / "qwen2560.gguf").dflash_dir.filename() == "dflash_omit",
            "r5-p1-3: DFlash2 config omitting hidden_size defaults to 2560 and is ACCEPTED for 2560 Qwen model");

      // 13f. WebUI R5 markers
      const std::string& r5_html = vx::serve::webui_playground_html();
      check(r5_html.find("activeReads") != std::string::npos &&
                r5_html.find("handleActiveChatRemotelyDeleted") != std::string::npos &&
                r5_html.find("moveOrphanDraftTo") != std::string::npos,
            "r5-webui: embedded WebUI contains R5 P0-3/P0-4/P0-5 markers");

      fs::remove_all(r5d, ec);
    }
  }

  // 14) Codex Round 6 Comprehensive Regression Suite:
  //    14a. P0-1: Dual manifest (`ds41_manifest.json` + non-DS41 `manifest.json` referencing `qwen.gguf`) preserves `manifest.json` & `qwen.gguf`!
  //    14b. P0-2: Generic core stem `deepseek.gguf` (`deepseek_v41`) + `mmproj-DeepSeek-OCR-F16.gguf` (`clip`) preserves `mmproj-DeepSeek-OCR-F16.gguf`!
  //    14c. P1-1: Missing shard 1 (`manifest.json` + `core-00002-of-00002.gguf` omitting arch) refuses `vx rm` BEFORE deleting manifest or shard 2!
  //    14d. P1-2: DS41 split with mismatched `split.count`/`split.no` is NOT re-registered as generic `ds/core-00001-of-00002` and refuses `vx rm`!
  //    14e. WebUI R6 markers (`knownDeletedIds`, `syncRemoteTombstones`, `attachEditMsgId`)!
  {
    std::error_code ec;
    auto write_synth_gguf6 = [](const fs::path& p,
                                const std::vector<std::pair<std::string, std::string>>& str_kvs,
                                const std::vector<std::pair<std::string, uint32_t>>& u32_kvs = {},
                                const std::vector<std::pair<std::string, uint16_t>>& u16_kvs = {}) {
      std::ofstream out(p, std::ios::binary);
      auto put_u16 = [&](uint16_t v) { out.write(reinterpret_cast<const char*>(&v), 2); };
      auto put_u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
      auto put_u64 = [&](uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); };
      auto put_str = [&](const std::string& s) {
        put_u64(static_cast<uint64_t>(s.size()));
        if (!s.empty()) out.write(s.data(), static_cast<std::streamsize>(s.size()));
      };
      out.write("GGUF", 4);
      put_u32(3);
      put_u64(0);
      put_u64(static_cast<uint64_t>(str_kvs.size() + u32_kvs.size() + u16_kvs.size()));
      for (const auto& [k, v] : str_kvs) {
        put_str(k);
        put_u32(8);
        put_str(v);
      }
      for (const auto& [k, v] : u32_kvs) {
        put_str(k);
        put_u32(4);
        put_u32(v);
      }
      for (const auto& [k, v] : u16_kvs) {
        put_str(k);
        put_u32(2);
        put_u16(v);
      }
    };

    // 14a. P0-1: Dual manifest (`ds41_manifest.json` + Qwen `manifest.json`)
    {
      const fs::path r6a = fs::temp_directory_path() / "vx_codex_r6_p01_dual_manifest";
      fs::remove_all(r6a, ec);
      const fs::path ddir = r6a / "ds";
      fs::create_directories(ddir, ec);
      std::ofstream(ddir / "core.vxds", std::ios::binary) << "DS41_VXDS";
      std::ofstream(ddir / "ds41_manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
      std::ofstream(ddir / "manifest.json", std::ios::binary)
          << R"({"model_type":"qwen3_5_moe","files":["qwen.gguf"]})";
      write_synth_gguf6(ddir / "qwen.gguf", {{"general.architecture", "qwen35moe"}});
      std::string rid, rerr;
      check(vx::serve::remove_cached_serve_model("ds", rid, rerr, r6a) &&
                !fs::exists(ddir / "core.vxds", ec) &&
                !fs::exists(ddir / "ds41_manifest.json", ec) &&
                fs::exists(ddir / "manifest.json", ec) &&
                fs::exists(ddir / "qwen.gguf", ec),
            "r6-p0-1: DS41 rm with ds41_manifest.json preserves co-located non-DS41 manifest.json and its referenced qwen.gguf");
      fs::remove_all(r6a, ec);
    }

    // 14b. P0-2: Generic core stem `deepseek.gguf` + `mmproj-DeepSeek-OCR-F16.gguf` (`clip`)
    {
      const fs::path r6b = fs::temp_directory_path() / "vx_codex_r6_p02_ocr_mmproj";
      fs::remove_all(r6b, ec);
      const fs::path ddir = r6b / "ds";
      fs::create_directories(ddir, ec);
      std::ofstream(ddir / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
      write_synth_gguf6(ddir / "deepseek.gguf", {{"general.architecture", "deepseek_v41"}});
      write_synth_gguf6(ddir / "mmproj-DeepSeek-OCR-F16.gguf", {{"general.architecture", "clip"}},
                        {{"clip.vision.projection_dim", 2048}});
      std::string rid, rerr;
      check(vx::serve::remove_cached_serve_model("ds", rid, rerr, r6b) &&
                !fs::exists(ddir / "manifest.json", ec) &&
                !fs::exists(ddir / "deepseek.gguf", ec) &&
                fs::exists(ddir / "mmproj-DeepSeek-OCR-F16.gguf", ec),
            "r6-p0-2: DS41 rm with core 'deepseek.gguf' preserves foreign mmproj-DeepSeek-OCR-F16.gguf (no core-stem substring match)");
      fs::remove_all(r6b, ec);
    }

    // 14c. P1-1: Missing shard 1 (`manifest.json` + `core-00002-of-00002.gguf` omitting arch) refuses rm BEFORE deleting anything!
    {
      const fs::path r6c = fs::temp_directory_path() / "vx_codex_r6_p11_missing_shard1";
      fs::remove_all(r6c, ec);
      const fs::path ddir = r6c / "ds";
      fs::create_directories(ddir, ec);
      std::ofstream(ddir / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
      write_synth_gguf6(ddir / "core-00002-of-00002.gguf",
                        {}, {},
                        {{"split.count", static_cast<uint16_t>(2)}, {"split.no", static_cast<uint16_t>(1)}});
      std::string rid, rerr;
      check(!vx::serve::remove_cached_serve_model("ds", rid, rerr, r6c) &&
                rerr.find("incomplete") != std::string::npos &&
                fs::exists(ddir / "manifest.json", ec) &&
                fs::exists(ddir / "core-00002-of-00002.gguf", ec),
            "r6-p1-1: DS41 dir missing shard 1 (only shard 2 omitting arch) refuses rm BEFORE deleting manifest or shard 2");
      fs::remove_all(r6c, ec);
    }

    // 14d. P1-2 & R7 P0-1: DS41 split with mismatched split.count/split.no is NOT re-registered as generic
    //      `ds/core-00001-of-00002` and refuses `vx rm` UNCONDITIONALLY in BOTH `CX_ENABLE_DS41=ON` and `OFF`!
    {
      const fs::path r6d = fs::temp_directory_path() / "vx_codex_r6_p12_invalid_split_rereg";
      fs::remove_all(r6d, ec);
      const fs::path ddir = r6d / "ds";
      fs::create_directories(ddir, ec);
      std::ofstream(ddir / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
      write_synth_gguf6(ddir / "core-00001-of-00002.gguf",
                        {{"general.architecture", "deepseek_v41"}}, {},
                        {{"split.count", static_cast<uint16_t>(2)}, {"split.no", static_cast<uint16_t>(0)}});
      write_synth_gguf6(ddir / "core-00002-of-00002.gguf",
                        {}, {},
                        {{"split.count", static_cast<uint16_t>(3)}, {"split.no", static_cast<uint16_t>(1)}});
      const auto listed = vx::serve::list_cached_serve_models({}, r6d);
      const bool has_generic_rereg = std::any_of(listed.begin(), listed.end(), [](const auto& m) {
        return m.id.find("core-00001") != std::string::npos;
      });
      check(!has_generic_rereg,
            "r6-p1-2: invalid DS41 split shards are NEVER re-registered as generic GGUF model 'ds/core-00001-of-00002'");
      std::string rid, rerr;
      check(!vx::serve::remove_cached_serve_model("ds/core-00001-of-00002", rid, rerr, r6d) &&
                !vx::serve::remove_cached_serve_model("ds", rid, rerr, r6d) &&
                rerr.find("split.count") != std::string::npos &&
                fs::exists(ddir / "manifest.json", ec) &&
                fs::exists(ddir / "core-00001-of-00002.gguf", ec) &&
                fs::exists(ddir / "core-00002-of-00002.gguf", ec),
            "r6-p1-2: neither 'ds/core-00001-of-00002' nor 'ds' can delete DS41 split with mismatched split.count (ON & OFF)");
      fs::remove_all(r6d, ec);
    }

    // 14e. WebUI R6 + R7 + R8 markers
    {
      const std::string& r6_html = vx::serve::webui_playground_html();
      check(r6_html.find("knownDeletedIds") != std::string::npos &&
                r6_html.find("syncRemoteTombstones") != std::string::npos &&
                r6_html.find("savedPlainBeforeEdit") != std::string::npos &&
                r6_html.find("cancelReadsFor") != std::string::npos &&
                r6_html.find("exitEditMode") != std::string::npos &&
                r6_html.find("recoveredDrafts") != std::string::npos &&
                r6_html.find("plainDraftIds") != std::string::npos &&
                r6_html.find("stashRecoveredDraft") != std::string::npos &&
                r6_html.find("renderedChatSnapshot") != std::string::npos &&
                r6_html.find("syncRemoteDeleteIfNeeded") != std::string::npos,
            "r6/r7/r8/r9-webui: embedded WebUI contains R6-R9 draft-id, rendered-snapshot & remote-delete sync markers");
    }

    // 15) Codex Round 7 + Round 8 Comprehensive Regression Suite (build-option-independent: runs in BOTH DS41=ON & OFF!):
    //    15a. R7 P0-1 + R8 P0-1: Mixed-arch DS41 split (`deepseek_v41` + `qwen35moe`) + coexisting `backup/ds.gguf`:
    //         rejected in BOTH ON and OFF, and `vx rm ds` / `vx rm DS` NEVER alias-deletes `backup/ds.gguf`!
    //    15b. R7 P1-1 + R8 P0-1 + R8 P1-5: Mixed dir (`manifest.json` + larger `core.gguf` + `qwen.gguf`) + `backup/ds.gguf`:
    //         lists `ds/core`, `ds/qwen`, `backup/ds` with ZERO 0-byte `ds`; `vx rm ds` refuses & preserves `backup/ds.gguf`;
    //         `vx rm ds/core` deletes core and subsequent `vx list` NEVER re-registers unrunnable `ds` while preserving `ds/qwen`!
    //    15c. R7 P1-2 + R8 P1-3: Manifest-less DS41 split with `split.count` mismatch AND truncated tensor payload on shard 1:
    //         excluded from `vx list` and refused by `vx rm`!
    //    15d. R8 P1-4: Short 2-digit DS41 split (`core-01-of-02.gguf` + `core-02-of-02.gguf`) accepted when valid (no leaked
    //         shard 2!) and excluded/refused as a whole group when invalid!
    {
      // Helper to write a GGUF v3 file with a tensor header whose tensor payload is intentionally truncated (R8 P1-3).
      auto write_truncated_tensor_gguf = [](const fs::path& p,
                                            const std::vector<std::pair<std::string, std::string>>& kvs_str,
                                            const std::vector<std::pair<std::string, uint16_t>>& kvs_u16) {
        std::ofstream f(p, std::ios::binary);
        auto w_u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
        auto w_u64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
        auto w_u16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
        auto w_str = [&](const std::string& s) {
          w_u64(s.size());
          f.write(s.data(), static_cast<std::streamsize>(s.size()));
        };
        f.write("GGUF", 4);
        w_u32(3);
        w_u64(1);  // 1 tensor declaring 256 F32 elems (1024 bytes), but we truncate payload to 16 bytes!
        w_u64(kvs_str.size() + kvs_u16.size());
        for (const auto& [k, v] : kvs_str) { w_str(k); w_u32(8); w_str(v); }
        for (const auto& [k, v] : kvs_u16) { w_str(k); w_u32(2); w_u16(v); }
        // TensorInfo: name="tok_embd.weight", n_dims=1, dim[0]=256, type=0 (F32 -> 1024 bytes), offset=0
        w_str("tok_embd.weight");
        w_u32(1);
        w_u64(256);
        w_u32(0);
        w_u64(0);
        const std::string short_payload(16, '\0');
        f.write(short_payload.data(), static_cast<std::streamsize>(short_payload.size()));
      };

      // 15a. R7 P0-1 + R8 P0-1: Mixed-arch split shards (`deepseek_v41` + `qwen35moe`) + coexisting `backup/ds.gguf`
      const fs::path r7a = fs::temp_directory_path() / "vx_codex_r7_p01_mixed_arch_split";
      fs::remove_all(r7a, ec);
      const fs::path da = r7a / "ds";
      fs::create_directories(da, ec);
      fs::create_directories(r7a / "backup", ec);
      std::ofstream(da / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
      write_synth_gguf6(da / "core-00001-of-00002.gguf",
                        {{"general.architecture", "deepseek_v41"}}, {},
                        {{"split.count", static_cast<uint16_t>(2)}, {"split.no", static_cast<uint16_t>(0)}});
      write_synth_gguf6(da / "core-00002-of-00002.gguf",
                        {{"general.architecture", "qwen35moe"}}, {},
                        {{"split.count", static_cast<uint16_t>(2)}, {"split.no", static_cast<uint16_t>(1)}});
      write_synth_gguf6(r7a / "backup" / "ds.gguf", {{"general.architecture", "qwen35moe"}});
      const auto la = vx::serve::list_cached_serve_models({}, r7a);
      check(la.size() == 1 && la[0].id == "backup/ds",
            "r7/r8-p0-1: mixed-arch DS41+Qwen split shards are NOT listed (only healthy backup/ds appears)");
      std::string rid, rerr;
      check(!vx::serve::remove_cached_serve_model("ds", rid, rerr, r7a) &&
                rerr.find("incompatible") != std::string::npos &&
                !vx::serve::remove_cached_serve_model("DS", rid, rerr, r7a) &&
                !vx::serve::remove_cached_serve_model("ds/core-00001-of-00002", rid, rerr, r7a) &&
                fs::exists(r7a / "backup" / "ds.gguf", ec) &&
                fs::exists(da / "manifest.json", ec) &&
                fs::exists(da / "core-00001-of-00002.gguf", ec) &&
                fs::exists(da / "core-00002-of-00002.gguf", ec),
            "r7/r8-p0-1: invalid ds/ refuses `vx rm ds` & `vx rm DS` BEFORE alias fallback (preserves backup/ds.gguf and shards)");
      fs::remove_all(r7a, ec);

      // 15b. R7 P1-1 + R8 P0-1 + R8 P1-5: Mixed dir (`manifest.json` + larger `core.gguf` + `qwen.gguf`) + `backup/ds.gguf`
      const fs::path r7b = fs::temp_directory_path() / "vx_codex_r7_p11_mixed_healthy_ds41";
      fs::remove_all(r7b, ec);
      const fs::path db = r7b / "ds";
      fs::create_directories(db, ec);
      fs::create_directories(r7b / "backup", ec);
      std::ofstream(db / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
      write_synth_gguf6(db / "core.gguf", {{"general.architecture", "deepseek_v41"}});
      // Pad core.gguf so it is strictly larger than qwen.gguf (matches Codex R7 P1-1 repro!)
      {
        std::ofstream pad(db / "core.gguf", std::ios::binary | std::ios::app);
        std::string z(4096, '\0');
        pad.write(z.data(), static_cast<std::streamsize>(z.size()));
      }
      write_synth_gguf6(db / "qwen.gguf", {{"general.architecture", "qwen35moe"}});
      write_synth_gguf6(r7b / "backup" / "ds.gguf", {{"general.architecture", "qwen35moe"}});

      const auto lb = vx::serve::list_cached_serve_models({}, r7b);
      const bool has_ds_core = std::any_of(lb.begin(), lb.end(), [](const auto& m) {
        return m.id == "ds/core" && m.bundle.total_bytes >= 4096;
      });
      const bool has_ds_qwen = std::any_of(lb.begin(), lb.end(), [](const auto& m) {
        return m.id == "ds/qwen" && m.bundle.total_bytes > 0;
      });
      const bool has_zero_ds = std::any_of(lb.begin(), lb.end(), [](const auto& m) {
        return m.id == "ds" || m.bundle.total_bytes == 0;
      });
      check(has_ds_core && has_ds_qwen && !has_zero_ds,
            "r7-p1-1: mixed DS41 dir lists BOTH healthy ds/core and ds/qwen with ZERO 0-byte directory entry");
      const auto db_pick = vx::serve::discover_serve_bundle(db);
      check(db_pick.model_path.filename() == "core.gguf",
            "r7-p1-1: discover_serve_bundle on mixed dir selects the larger healthy DS41 core.gguf");
      check(!vx::serve::remove_cached_serve_model("ds", rid, rerr, r7b) &&
                rerr.find("ambiguous") != std::string::npos &&
                !vx::serve::remove_cached_serve_model("DS", rid, rerr, r7b) &&
                fs::exists(r7b / "backup" / "ds.gguf", ec) &&
                fs::exists(db / "manifest.json", ec) &&
                fs::exists(db / "core.gguf", ec) &&
                fs::exists(db / "qwen.gguf", ec),
            "r8-p0-1: ambiguous ds/ refuses `vx rm ds` & `vx rm DS` BEFORE alias fallback (backup/ds.gguf preserved!)");

      // R8 P1-5: Deleting `ds/core` leaves `manifest.json` + `qwen.gguf` -> MUST NOT re-register unrunnable `ds`,
      // while keeping `ds/qwen` discoverable and still refusing `vx rm ds` (preserving `backup/ds.gguf`)!
      check(vx::serve::remove_cached_serve_model("ds/core", rid, rerr, r7b) && rid == "ds/core" &&
                !fs::exists(db / "core.gguf", ec) &&
                fs::exists(db / "manifest.json", ec) &&
                fs::exists(db / "qwen.gguf", ec),
            "r8-p1-5: explicit `vx rm ds/core` removes core.gguf cleanly");
      const auto lb_after = vx::serve::list_cached_serve_models({}, r7b);
      const bool has_ds_after = std::any_of(lb_after.begin(), lb_after.end(), [](const auto& m) { return m.id == "ds"; });
      const bool has_qwen_after = std::any_of(lb_after.begin(), lb_after.end(), [](const auto& m) { return m.id == "ds/qwen"; });
      check(!has_ds_after && has_qwen_after,
            "r8-p1-5: leftover manifest.json + qwen.gguf does NOT re-register unrunnable `ds` while preserving `ds/qwen`");
      check(!vx::serve::remove_cached_serve_model("ds", rid, rerr, r7b) &&
                fs::exists(r7b / "backup" / "ds.gguf", ec) &&
                fs::exists(db / "qwen.gguf", ec),
            "r8-p1-5: `vx rm ds` on leftover manifest-only dir refuses and never alias-deletes backup/ds.gguf");
      check(vx::serve::remove_cached_serve_model("backup/ds", rid, rerr, r7b) && rid == "backup/ds" &&
                !fs::exists(r7b / "backup" / "ds.gguf", ec),
            "r8-p0-1: explicit `vx rm backup/ds` still removes backup/ds.gguf cleanly");
      fs::remove_all(r7b, ec);

      // 15c. R7 P1-2 + R8 P1-3: Manifest-less DS41 split GGUF (split.count mismatch + truncated tensor data on shard 1!)
      const fs::path r7c = fs::temp_directory_path() / "vx_codex_r7_p12_manifestless_ds41_split";
      fs::remove_all(r7c, ec);
      const fs::path dc = r7c / "ds";
      fs::create_directories(dc, ec);
      // Intentionally NO manifest.json!
      write_synth_gguf6(dc / "core-00001-of-00002.gguf",
                        {{"general.architecture", "deepseek_v41"}}, {},
                        {{"split.count", static_cast<uint16_t>(2)}, {"split.no", static_cast<uint16_t>(0)}});
      write_synth_gguf6(dc / "core-00002-of-00002.gguf",
                        {}, {},
                        {{"split.count", static_cast<uint16_t>(3)}, {"split.no", static_cast<uint16_t>(1)}});
      const auto lc = vx::serve::list_cached_serve_models({}, r7c);
      check(lc.empty(),
            "r7-p1-2: manifest-less DS41 split with split.count mismatch is excluded from vx list & --models-dir");
      check(!vx::serve::remove_cached_serve_model("ds/core-00001-of-00002", rid, rerr, r7c) &&
                fs::exists(dc / "core-00001-of-00002.gguf", ec) &&
                fs::exists(dc / "core-00002-of-00002.gguf", ec),
            "r7-p1-2: manifest-less DS41 split with split.count mismatch cannot enter generic vx rm");
      fs::remove_all(r7c, ec);

      // R8 P1-3: Manifest-less DS41 shard 1 with valid header+arch but truncated tensor payload + arch-omitted shard 2
      const fs::path r8c = fs::temp_directory_path() / "vx_codex_r8_p13_truncated_ds41_shard1";
      fs::remove_all(r8c, ec);
      const fs::path dt = r8c / "ds";
      fs::create_directories(dt, ec);
      write_truncated_tensor_gguf(dt / "core-00001-of-00002.gguf",
                                  {{"general.architecture", "deepseek_v41"}},
                                  {{"split.count", static_cast<uint16_t>(2)}, {"split.no", static_cast<uint16_t>(0)}});
      write_synth_gguf6(dt / "core-00002-of-00002.gguf",
                        {}, {},
                        {{"split.count", static_cast<uint16_t>(2)}, {"split.no", static_cast<uint16_t>(1)}});
      const auto lt = vx::serve::list_cached_serve_models({}, r8c);
      check(lt.empty(),
            "r8-p1-3: manifest-less DS41 split with truncated tensor payload on shard 1 is excluded from vx list");
      check(!vx::serve::remove_cached_serve_model("ds/core-00001-of-00002", rid, rerr, r8c) &&
                fs::exists(dt / "core-00001-of-00002.gguf", ec) &&
                fs::exists(dt / "core-00002-of-00002.gguf", ec),
            "r8-p1-3: truncated manifest-less DS41 split shard 1 cannot bypass validation into generic vx rm");
      fs::remove_all(r8c, ec);

      // 15d. R8 P1-4: Short 2-digit DS41 split filenames (`core-01-of-02.gguf` + `core-02-of-02.gguf`)
      const fs::path r8d = fs::temp_directory_path() / "vx_codex_r8_p14_short_split_ds41";
      fs::remove_all(r8d, ec);
      const fs::path d_ok = r8d / "ds_ok";
      const fs::path d_bad = r8d / "ds_bad";
      fs::create_directories(d_ok, ec);
      fs::create_directories(d_bad, ec);
      std::ofstream(d_ok / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
      write_synth_gguf6(d_ok / "core-01-of-02.gguf",
                        {{"general.architecture", "deepseek_v41"}}, {},
                        {{"split.count", static_cast<uint16_t>(2)}, {"split.no", static_cast<uint16_t>(0)}});
      write_synth_gguf6(d_ok / "core-02-of-02.gguf",
                        {}, {},
                        {{"split.count", static_cast<uint16_t>(2)}, {"split.no", static_cast<uint16_t>(1)}});
      const uint64_t ok_expected_bytes =
          fs::file_size(d_ok / "manifest.json", ec) +
          fs::file_size(d_ok / "core-01-of-02.gguf", ec) +
          fs::file_size(d_ok / "core-02-of-02.gguf", ec);

      // Invalid short split (`split.count=3` on shard 2) MUST exclude BOTH shards (zero shard-2 leak!)
      std::ofstream(d_bad / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
      write_synth_gguf6(d_bad / "core-01-of-02.gguf",
                        {{"general.architecture", "deepseek_v41"}}, {},
                        {{"split.count", static_cast<uint16_t>(2)}, {"split.no", static_cast<uint16_t>(0)}});
      write_synth_gguf6(d_bad / "core-02-of-02.gguf",
                        {}, {},
                        {{"split.count", static_cast<uint16_t>(3)}, {"split.no", static_cast<uint16_t>(1)}});

      const auto ld = vx::serve::list_cached_serve_models({}, r8d);
      check(ld.size() == 1 && ld[0].id == "ds_ok" && ld[0].bundle.is_ds41_dir &&
                ld[0].bundle.total_bytes == ok_expected_bytes,
            "r8-p1-4: short 2-digit DS41 split (`core-01-of-02.gguf`) registers cleanly as `ds_ok` and invalid `ds_bad` leaks zero shards");
      check(vx::serve::remove_cached_serve_model("ds_ok", rid, rerr, r8d) && rid == "ds_ok" &&
                !fs::exists(d_ok / "core-01-of-02.gguf", ec) &&
                !fs::exists(d_ok / "core-02-of-02.gguf", ec),
            "r8-p1-4: `vx rm ds_ok` atomically removes manifest + both short-digit DS41 shards");
      check(!vx::serve::remove_cached_serve_model("ds_bad", rid, rerr, r8d) &&
                !vx::serve::remove_cached_serve_model("ds_bad/core-02-of-02", rid, rerr, r8d) &&
                fs::exists(d_bad / "core-01-of-02.gguf", ec) &&
                fs::exists(d_bad / "core-02-of-02.gguf", ec),
            "r8-p1-4: invalid short-digit DS41 split refuses both dir and shard-2 deletion");
      fs::remove_all(r8d, ec);

      // 15e. R9 P0-1: 2-level nested ambiguous/invalid DS41 dir (`cache/org/ds/`) + `cache/backup/ds.gguf`:
      //      `vx rm ds` & `vx rm DS` MUST refuse (preserving `backup/ds.gguf`), while `vx rm backup/ds` succeeds!
      const fs::path r9a = fs::temp_directory_path() / "vx_codex_r9_p01_2level_ds41_alias";
      fs::remove_all(r9a, ec);
      const fs::path d2l = r9a / "org" / "ds";
      fs::create_directories(d2l, ec);
      fs::create_directories(r9a / "backup", ec);
      std::ofstream(d2l / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
      write_synth_gguf6(d2l / "core.gguf", {{"general.architecture", "deepseek_v41"}});
      write_synth_gguf6(d2l / "qwen.gguf", {{"general.architecture", "qwen35moe"}});
      write_synth_gguf6(r9a / "backup" / "ds.gguf", {{"general.architecture", "qwen35moe"}});
      check(!vx::serve::remove_cached_serve_model("ds", rid, rerr, r9a) &&
                !vx::serve::remove_cached_serve_model("DS", rid, rerr, r9a) &&
                !vx::serve::remove_cached_serve_model("org/ds", rid, rerr, r9a) &&
                fs::exists(r9a / "backup" / "ds.gguf", ec) &&
                fs::exists(d2l / "core.gguf", ec),
            "r9-p0-1: 2-level blocked `org/ds` reserves leaf alias `ds`/`DS` and NEVER alias-deletes backup/ds.gguf");
      check(vx::serve::remove_cached_serve_model("backup/ds", rid, rerr, r9a) && rid == "backup/ds" &&
                !fs::exists(r9a / "backup" / "ds.gguf", ec),
            "r9-p0-1: explicit `vx rm backup/ds` still removes backup/ds.gguf cleanly");
      fs::remove_all(r9a, ec);

      // 15f. R9 P0-2 + P1-2: Corrupt/0-byte/LFS-pointer split shard #1 at root + healthy backup split in `backup/`:
      //      Corrupt split is excluded from listing, reserves `core-00001-of-00002` & `core` so `vx rm` NEVER
      //      alias-deletes `backup/core-00001-of-00002`, while explicit `vx rm backup/core-00001-of-00002` succeeds!
      for (int kind = 0; kind < 3; ++kind) {
        const fs::path r9b = fs::temp_directory_path() / ("vx_codex_r9_p02_p12_split_" + std::to_string(kind));
        fs::remove_all(r9b, ec);
        fs::create_directories(r9b / "backup", ec);
        if (kind == 0) {
          // Truncated tensor payload
          write_truncated_tensor_gguf(r9b / "core-00001-of-00002.gguf",
                                      {{"general.architecture", "deepseek_v41"}},
                                      {{"split.count", static_cast<uint16_t>(2)}, {"split.no", static_cast<uint16_t>(0)}});
        } else if (kind == 1) {
          // 0-byte shard 1 (no GGUF magic!)
          std::ofstream(r9b / "core-00001-of-00002.gguf", std::ios::binary);
        } else {
          // Git-LFS pointer text file (no GGUF magic!)
          std::ofstream(r9b / "core-00001-of-00002.gguf", std::ios::binary)
              << "version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 123456\n";
        }
        write_synth_gguf6(r9b / "core-00002-of-00002.gguf",
                          {}, {},
                          {{"split.count", static_cast<uint16_t>(2)}, {"split.no", static_cast<uint16_t>(1)}});
        write_synth_gguf6(r9b / "backup" / "core-00001-of-00002.gguf",
                          {{"general.architecture", "qwen35moe"}}, {},
                          {{"split.count", static_cast<uint16_t>(2)}, {"split.no", static_cast<uint16_t>(0)}});
        write_synth_gguf6(r9b / "backup" / "core-00002-of-00002.gguf",
                          {}, {},
                          {{"split.count", static_cast<uint16_t>(2)}, {"split.no", static_cast<uint16_t>(1)}});

        const auto lb9 = vx::serve::list_cached_serve_models({}, r9b);
        check(lb9.size() == 1 && lb9[0].id == "backup/core-00001-of-00002",
              "r9-p0-2/p1-2: truncated/0-byte/LFS split shard 1 is excluded from listing (only healthy backup listed)");
        check(!vx::serve::remove_cached_serve_model("core-00001-of-00002", rid, rerr, r9b) &&
                  !vx::serve::remove_cached_serve_model("CORE-00001-OF-00002", rid, rerr, r9b) &&
                  !vx::serve::remove_cached_serve_model("core", rid, rerr, r9b) &&
                  fs::exists(r9b / "backup" / "core-00001-of-00002.gguf", ec) &&
                  fs::exists(r9b / "backup" / "core-00002-of-00002.gguf", ec),
              "r9-p0-2/p1-2: blocked corrupt split reserves shard-1 ID & stem and NEVER alias-deletes backup split");
        check(vx::serve::remove_cached_serve_model("backup/core-00001-of-00002", rid, rerr, r9b) &&
                  rid == "backup/core-00001-of-00002" &&
                  !fs::exists(r9b / "backup" / "core-00001-of-00002.gguf", ec) &&
                  !fs::exists(r9b / "backup" / "core-00002-of-00002.gguf", ec) &&
                  fs::exists(r9b / "core-00001-of-00002.gguf", ec),
              "r9-p0-2/p1-2: explicit `vx rm backup/core-00001-of-00002` deletes only backup split cleanly");
        fs::remove_all(r9b, ec);
      }

      // 15g. R9 P1-3: DS41 `config.json` + `model.safetensors.index.json` referencing missing shards (plus co-located
      //      healthy `qwen.gguf`) MUST NOT register unrunnable `ds` while keeping `ds/qwen` discoverable!
      const fs::path r9c = fs::temp_directory_path() / "vx_codex_r9_p13_missing_st_shards";
      fs::remove_all(r9c, ec);
      const fs::path dst = r9c / "ds";
      fs::create_directories(dst, ec);
      fs::create_directories(r9c / "backup", ec);
      std::ofstream(dst / "config.json", std::ios::binary)
          << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
      std::ofstream(dst / "model.safetensors.index.json", std::ios::binary)
          << R"({"metadata":{},"weight_map":{"model.embed.weight":"model-00001-of-00002.safetensors","lm_head.weight":"model-00002-of-00002.safetensors"}})";
      // Intentionally omit both referenced .safetensors shards!
      write_synth_gguf6(dst / "qwen.gguf", {{"general.architecture", "qwen35moe"}});
      write_synth_gguf6(r9c / "backup" / "ds.gguf", {{"general.architecture", "qwen35moe"}});
      const auto lc9 = vx::serve::list_cached_serve_models({}, r9c);
      const bool saw_ds_st = std::any_of(lc9.begin(), lc9.end(), [](const auto& m) { return m.id == "ds"; });
      const bool saw_ds_qwen9 = std::any_of(lc9.begin(), lc9.end(), [](const auto& m) { return m.id == "ds/qwen"; });
      check(!saw_ds_st && saw_ds_qwen9,
            "r9-p1-3: DS41 SafeTensors index with missing shards is NOT registered as runnable `ds`, while `ds/qwen` stays discoverable");
      check(!vx::serve::remove_cached_serve_model("ds", rid, rerr, r9c) &&
                fs::exists(r9c / "backup" / "ds.gguf", ec) &&
                fs::exists(dst / "qwen.gguf", ec),
            "r9-p1-3: invalid SafeTensors-index DS41 dir refuses `vx rm ds` and preserves backup/ds.gguf & ds/qwen");
      fs::remove_all(r9c, ec);

      // Helper to write a SafeTensors file (8-byte LE header len + JSON header + optional data payload).
      auto write_min_safetensors = [](const fs::path& p, const std::string& hdr_json = "{}", size_t data_bytes = 0) {
        std::ofstream sf(p, std::ios::binary);
        const uint64_t hlen = static_cast<uint64_t>(hdr_json.size());
        sf.write(reinterpret_cast<const char*>(&hlen), 8);
        sf.write(hdr_json.data(), static_cast<std::streamsize>(hdr_json.size()));
        if (data_bytes > 0) {
          const std::string payload(data_bytes, '\x11');
          sf.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        }
      };

      // 15h. R10 P0-1: Missing shard #1 (only shard #2 remains) synthesizes & reserves `core-00001-of-00002` + `core`
      //      so `vx rm core-00001-of-00002` / `core` NEVER alias-deletes `backup/core-00001-of-00002`!
      {
        const fs::path r10a = fs::temp_directory_path() / "vx_codex_r10_p01_missing_shard1_alias";
        fs::remove_all(r10a, ec);
        fs::create_directories(r10a / "backup", ec);
        // Root has ONLY shard #2 (shard #1 missing!)
        write_synth_gguf6(r10a / "core-00002-of-00002.gguf",
                          {}, {},
                          {{"split.count", static_cast<uint16_t>(2)}, {"split.no", static_cast<uint16_t>(1)}});
        // Backup has complete healthy 2-shard split
        write_synth_gguf6(r10a / "backup" / "core-00001-of-00002.gguf",
                          {{"general.architecture", "qwen35moe"}}, {},
                          {{"split.count", static_cast<uint16_t>(2)}, {"split.no", static_cast<uint16_t>(0)}});
        write_synth_gguf6(r10a / "backup" / "core-00002-of-00002.gguf",
                          {}, {},
                          {{"split.count", static_cast<uint16_t>(2)}, {"split.no", static_cast<uint16_t>(1)}});
        check(!vx::serve::remove_cached_serve_model("core-00001-of-00002", rid, rerr, r10a) &&
                  !vx::serve::remove_cached_serve_model("CORE-00001-OF-00002", rid, rerr, r10a) &&
                  !vx::serve::remove_cached_serve_model("core", rid, rerr, r10a) &&
                  fs::exists(r10a / "backup" / "core-00001-of-00002.gguf", ec) &&
                  fs::exists(r10a / "backup" / "core-00002-of-00002.gguf", ec),
              "r10-p0-1: missing root shard #1 still reserves `core-00001-of-00002` & `core` (preserves backup split)");
        check(vx::serve::remove_cached_serve_model("backup/core-00001-of-00002", rid, rerr, r10a) &&
                  rid == "backup/core-00001-of-00002" &&
                  !fs::exists(r10a / "backup" / "core-00001-of-00002.gguf", ec),
              "r10-p0-1: explicit `vx rm backup/core-00001-of-00002` succeeds despite missing root shard #1");
        fs::remove_all(r10a, ec);
      }

      // 15i. R10 P0-2: Invalid external `--models-dir` DS41 bundle (`models/ds/`) blocks alias deletion of `cache/backup/ds.gguf`!
      {
        const fs::path r10b = fs::temp_directory_path() / "vx_codex_r10_p02_external_blocked";
        fs::remove_all(r10b, ec);
        const fs::path c_dir = r10b / "cache";
        const fs::path ext_dir = r10b / "models";
        fs::create_directories(c_dir / "backup", ec);
        fs::create_directories(ext_dir / "ds", ec);
        write_synth_gguf6(c_dir / "backup" / "ds.gguf", {{"general.architecture", "qwen35moe"}});
        std::ofstream(ext_dir / "ds" / "config.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        std::ofstream(ext_dir / "ds" / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"missing-00001-of-00001.safetensors"}})";
        check(!vx::serve::remove_cached_serve_model("ds", rid, rerr, c_dir, {ext_dir}) &&
                  !vx::serve::remove_cached_serve_model("DS", rid, rerr, c_dir, {ext_dir}) &&
                  fs::exists(c_dir / "backup" / "ds.gguf", ec),
              "r10-p0-2: invalid external models/ds blocks `vx rm ds` & protects cache/backup/ds.gguf");
        check(vx::serve::remove_cached_serve_model("backup/ds", rid, rerr, c_dir, {ext_dir}) &&
                  rid == "backup/ds" && !fs::exists(c_dir / "backup" / "ds.gguf", ec),
              "r10-p0-2: explicit `vx rm backup/ds` succeeds with external blocked models/ds");
        fs::remove_all(r10b, ec);
      }

      // 15j. R10 P0-3: Corrupted single DS41 GGUF (`ds/core.gguf`) reserves `core`/`core.gguf`/`ds/core` (preserves `backup/core.gguf`)!
      {
        const fs::path r10c = fs::temp_directory_path() / "vx_codex_r10_p03_corrupt_single_ds41";
        fs::remove_all(r10c, ec);
        const fs::path dsc = r10c / "ds";
        fs::create_directories(dsc, ec);
        fs::create_directories(r10c / "backup", ec);
        std::ofstream(dsc / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
        write_truncated_tensor_gguf(dsc / "core.gguf", {{"general.architecture", "deepseek_v41"}}, {});
        write_synth_gguf6(dsc / "qwen.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf6(r10c / "backup" / "core.gguf", {{"general.architecture", "qwen35moe"}});
        const auto l10c = vx::serve::list_cached_serve_models({}, r10c);
        const bool has_q10 = std::any_of(l10c.begin(), l10c.end(), [](const auto& m) { return m.id == "ds/qwen"; });
        const bool has_bad_core = std::any_of(l10c.begin(), l10c.end(), [](const auto& m) { return m.id == "ds/core" || m.id == "ds"; });
        check(has_q10 && !has_bad_core,
              "r10-p0-3: truncated single ds/core.gguf is excluded while healthy ds/qwen stays discoverable");
        check(!vx::serve::remove_cached_serve_model("core", rid, rerr, r10c) &&
                  !vx::serve::remove_cached_serve_model("CORE", rid, rerr, r10c) &&
                  !vx::serve::remove_cached_serve_model("core.gguf", rid, rerr, r10c) &&
                  !vx::serve::remove_cached_serve_model("ds/core", rid, rerr, r10c) &&
                  fs::exists(r10c / "backup" / "core.gguf", ec),
              "r10-p0-3: corrupted single ds/core.gguf reserves `core`/`core.gguf`/`ds/core` and protects backup/core.gguf");
        check(vx::serve::remove_cached_serve_model("backup/core", rid, rerr, r10c) &&
                  rid == "backup/core" && !fs::exists(r10c / "backup" / "core.gguf", ec),
              "r10-p0-3: explicit `vx rm backup/core` succeeds cleanly");
        fs::remove_all(r10c, ec);
      }

      // 15k. R10 P1-1: Broken SafeTensors index + coexisting `core.vxds` MUST be Invalid (Case 3 precedes Case 4 in loader!)
      {
        const fs::path r10d = fs::temp_directory_path() / "vx_codex_r10_p11_broken_st_with_vxds";
        fs::remove_all(r10d, ec);
        const fs::path d10 = r10d / "ds";
        fs::create_directories(d10, ec);
        std::ofstream(d10 / "config.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        std::ofstream(d10 / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"embed.weight":"missing-00001-of-00001.safetensors"}})";
        std::ofstream(d10 / "core.vxds", std::ios::binary) << "VXDS_COEXISTING";
        write_synth_gguf6(d10 / "qwen.gguf", {{"general.architecture", "qwen35moe"}});
        const auto l10d = vx::serve::list_cached_serve_models({}, r10d);
        const bool has_ds10 = std::any_of(l10d.begin(), l10d.end(), [](const auto& m) { return m.id == "ds"; });
        const bool has_qw10 = std::any_of(l10d.begin(), l10d.end(), [](const auto& m) { return m.id == "ds/qwen"; });
        check(!has_ds10 && has_qw10,
              "r10-p1-1: invalid DS41 SafeTensors index invalidates `ds` even when core.vxds coexists (matches loader precedence)");
        fs::remove_all(r10d, ec);
      }

      // 15l. R10 P1-2: Git LFS pointer SafeTensors (indexed AND single) MUST be rejected as Invalid!
      {
        const fs::path r10e = fs::temp_directory_path() / "vx_codex_r10_p12_lfs_safetensors";
        fs::remove_all(r10e, ec);
        const fs::path d_idx = r10e / "ds_idx";
        const fs::path d_sgl = r10e / "ds_single";
        fs::create_directories(d_idx, ec);
        fs::create_directories(d_sgl, ec);
        const char* kLfsPtr = "version https://git-lfs.github.com/spec/v1\noid sha256:0123456789abcdef\nsize 987654321\n";
        std::ofstream(d_idx / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        std::ofstream(d_idx / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"embed.weight":"model-00001-of-00001.safetensors"}})";
        std::ofstream(d_idx / "model-00001-of-00001.safetensors", std::ios::binary) << kLfsPtr;
        std::ofstream(d_sgl / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        std::ofstream(d_sgl / "model.safetensors", std::ios::binary) << kLfsPtr;
        const auto l10e = vx::serve::list_cached_serve_models({}, r10e);
        check(l10e.empty() &&
                  !vx::serve::remove_cached_serve_model("ds_idx", rid, rerr, r10e) &&
                  !vx::serve::remove_cached_serve_model("ds_single", rid, rerr, r10e),
              "r10-p1-2: Git LFS pointer SafeTensors (indexed & single) are rejected from discovery and rm");
        fs::remove_all(r10e, ec);
      }

      // 15m. R10 P1-3: Subdirectory SafeTensors shards (`weights/model-00001-of-00002.safetensors`) included in byte
      //      sizing AND complete atomic `vx rm` (pruning empty `weights/` while preserving unrelated files), plus `..` rejection!
      {
        const fs::path r10f = fs::temp_directory_path() / "vx_codex_r10_p13_subdir_safetensors";
        fs::remove_all(r10f, ec);
        const fs::path d_sub = r10f / "ds_sub";
        const fs::path d_esc = r10f / "ds_esc";
        fs::create_directories(d_sub / "weights", ec);
        fs::create_directories(d_esc, ec);
        std::ofstream(d_sub / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        std::ofstream(d_sub / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"embed.weight":"weights/model-00001-of-00002.safetensors","lm_head.weight":"weights/model-00002-of-00002.safetensors"}})";
        write_min_safetensors(d_sub / "weights" / "model-00001-of-00002.safetensors",
                              R"({"embed.weight":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        write_min_safetensors(d_sub / "weights" / "model-00002-of-00002.safetensors",
                              R"({"lm_head.weight":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        std::ofstream(d_sub / "notes.txt", std::ios::binary) << "KEEP_USER_NOTES";

        // Path traversal attempt (`../outside.safetensors`) MUST be rejected!
        write_min_safetensors(r10f / "outside.safetensors");
        std::ofstream(d_esc / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        std::ofstream(d_esc / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"../outside.safetensors"}})";

        const uint64_t expected_sub_bytes =
            fs::file_size(d_sub / "config.json", ec) +
            fs::file_size(d_sub / "model.safetensors.index.json", ec) +
            fs::file_size(d_sub / "weights" / "model-00001-of-00002.safetensors", ec) +
            fs::file_size(d_sub / "weights" / "model-00002-of-00002.safetensors", ec);
        const auto l10f = vx::serve::list_cached_serve_models({}, r10f);
        check(l10f.size() == 1 && l10f[0].id == "ds_sub" && l10f[0].bundle.total_bytes == expected_sub_bytes,
              "r10-p1-3: subdir SafeTensors shards counted in total_bytes and `..` traversal bundle rejected");
        check(vx::serve::remove_cached_serve_model("ds_sub", rid, rerr, r10f) && rid == "ds_sub" &&
                  !fs::exists(d_sub / "config.json", ec) &&
                  !fs::exists(d_sub / "model.safetensors.index.json", ec) &&
                  !fs::exists(d_sub / "weights" / "model-00001-of-00002.safetensors", ec) &&
                  !fs::exists(d_sub / "weights" / "model-00002-of-00002.safetensors", ec) &&
                  !fs::exists(d_sub / "weights", ec) &&
                  fs::exists(d_sub / "notes.txt", ec),
              "r10-p1-3: `vx rm ds_sub` atomically removes subdir weights + prunes empty `weights/` while preserving notes.txt");
        check(!vx::serve::remove_cached_serve_model("ds_esc", rid, rerr, r10f) &&
                  fs::exists(r10f / "outside.safetensors", ec),
              "r10-p1-3: `vx rm ds_esc` refuses path traversal and preserves outside.safetensors");
        fs::remove_all(r10f, ec);
      }

      // 15n. R11 P0-1: Shared SafeTensors shard between `ds/` and nested `ds/weights/` MUST refuse deletion in BOTH directions!
      {
        const fs::path r11a = fs::temp_directory_path() / "vx_codex_r11_p01_shared_st_shard";
        fs::remove_all(r11a, ec);
        const fs::path ds_top = r11a / "ds";
        const fs::path ds_sub = ds_top / "weights";
        fs::create_directories(ds_sub, ec);
        std::ofstream(ds_top / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        std::ofstream(ds_top / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"weights/shared.safetensors"}})";
        std::ofstream(ds_sub / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        std::ofstream(ds_sub / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"shared.safetensors"}})";
        write_min_safetensors(ds_sub / "shared.safetensors",
                              R"({"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})", 16);
        const auto l11a = vx::serve::list_cached_serve_models({}, r11a);
        const bool has_top = std::any_of(l11a.begin(), l11a.end(), [](const auto& m) { return m.id == "ds"; });
        const bool has_sub = std::any_of(l11a.begin(), l11a.end(), [](const auto& m) { return m.id == "ds/weights"; });
        check(has_top && has_sub,
              "r11-p0-1: both parent `ds` and nested `ds/weights` discovered cleanly");
        check(!vx::serve::remove_cached_serve_model("ds", rid, rerr, r11a) &&
                  fs::exists(ds_sub / "shared.safetensors", ec) &&
                  fs::exists(ds_top / "config.json", ec),
              "r11-p0-1: `vx rm ds` refuses when `ds/weights/shared.safetensors` is shared with `ds/weights`");
        check(!vx::serve::remove_cached_serve_model("ds/weights", rid, rerr, r11a) &&
                  fs::exists(ds_sub / "shared.safetensors", ec) &&
                  fs::exists(ds_sub / "config.json", ec),
              "r11-p0-1: `vx rm ds/weights` also refuses when `shared.safetensors` is shared with parent `ds`");
        fs::remove_all(r11a, ec);
      }

      // 15o. R11 P0-2: Missing manifest-referenced single GGUF (`core.gguf`) reserves `core`/`core.gguf`/`ds/core` (protects `backup/core.gguf`)!
      {
        const fs::path r11b = fs::temp_directory_path() / "vx_codex_r11_p02_missing_manifest_gguf";
        fs::remove_all(r11b, ec);
        const fs::path ds_miss = r11b / "ds";
        fs::create_directories(ds_miss, ec);
        fs::create_directories(r11b / "backup", ec);
        std::ofstream(ds_miss / "manifest.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","core":"core.gguf"})";
        write_synth_gguf6(ds_miss / "qwen.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf6(r11b / "backup" / "core.gguf", {{"general.architecture", "qwen35moe"}});
        check(!vx::serve::remove_cached_serve_model("core", rid, rerr, r11b) &&
                  !vx::serve::remove_cached_serve_model("CORE", rid, rerr, r11b) &&
                  !vx::serve::remove_cached_serve_model("core.gguf", rid, rerr, r11b) &&
                  !vx::serve::remove_cached_serve_model("ds/core", rid, rerr, r11b) &&
                  fs::exists(r11b / "backup" / "core.gguf", ec),
              "r11-p0-2: missing manifest-referenced `ds/core.gguf` blocks `vx rm core`/`core.gguf` and preserves backup/core.gguf");
        check(vx::serve::remove_cached_serve_model("backup/core", rid, rerr, r11b) &&
                  rid == "backup/core" && !fs::exists(r11b / "backup" / "core.gguf", ec),
              "r11-p0-2: explicit `vx rm backup/core` succeeds cleanly");
        fs::remove_all(r11b, ec);
      }

      // 15p. R11 P1-1: NO `config.json` + `core.vxds` + incomplete `model.safetensors.index.json` MUST be Invalid!
      {
        const fs::path r11c = fs::temp_directory_path() / "vx_codex_r11_p11_nocfg_broken_st";
        fs::remove_all(r11c, ec);
        const fs::path d11 = r11c / "ds";
        fs::create_directories(d11, ec);
        std::ofstream(d11 / "core.vxds", std::ios::binary) << "VXDS_NOCFG";
        std::ofstream(d11 / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"embed.weight":"missing-00001-of-00001.safetensors"}})";
        write_synth_gguf6(d11 / "qwen.gguf", {{"general.architecture", "qwen35moe"}});
        const auto l11c = vx::serve::list_cached_serve_models({}, r11c);
        const bool has_ds11 = std::any_of(l11c.begin(), l11c.end(), [](const auto& m) { return m.id == "ds"; });
        const bool has_qw11 = std::any_of(l11c.begin(), l11c.end(), [](const auto& m) { return m.id == "ds/qwen"; });
        check(!has_ds11 && has_qw11 && !vx::serve::remove_cached_serve_model("ds", rid, rerr, r11c),
              "r11-p1-1: incomplete SafeTensors index invalidates `ds` even without config.json when core.vxds coexists");
        fs::remove_all(r11c, ec);
      }

      // 15q. R11 P1-2: Truncated SafeTensors tensor `data_offsets` out-of-bounds rejected on single & indexed (with valid control)!
      {
        const fs::path r11d = fs::temp_directory_path() / "vx_codex_r11_p12_st_offsets";
        fs::remove_all(r11d, ec);
        const fs::path d_sgl_bad = r11d / "ds_sgl_bad";
        const fs::path d_idx_bad = r11d / "ds_idx_bad";
        const fs::path d_st_ok = r11d / "ds_ok";
        fs::create_directories(d_sgl_bad, ec);
        fs::create_directories(d_idx_bad, ec);
        fs::create_directories(d_st_ok, ec);
        const std::string kTensorHdr = R"({"t":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
        std::ofstream(d_sgl_bad / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        write_min_safetensors(d_sgl_bad / "model.safetensors", kTensorHdr, /*data_bytes=*/2);

        std::ofstream(d_idx_bad / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        std::ofstream(d_idx_bad / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"t":"shard-00001-of-00001.safetensors"}})";
        write_min_safetensors(d_idx_bad / "shard-00001-of-00001.safetensors", kTensorHdr, /*data_bytes=*/2);

        std::ofstream(d_st_ok / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        write_min_safetensors(d_st_ok / "model.safetensors", kTensorHdr, /*data_bytes=*/16);

        const auto l11d = vx::serve::list_cached_serve_models({}, r11d);
        check(l11d.size() == 1 && l11d[0].id == "ds_ok" &&
                  !vx::serve::remove_cached_serve_model("ds_sgl_bad", rid, rerr, r11d) &&
                  !vx::serve::remove_cached_serve_model("ds_idx_bad", rid, rerr, r11d),
              "r11-p1-2: SafeTensors out-of-bounds data_offsets rejected on single & indexed while full 16B shard passes");
        fs::remove_all(r11d, ec);
      }

      // 15r. R11 P1-3: External root named `backup` with invalid `backup/ds/` MUST NOT block explicit `vx rm backup/ds` for cached `cache/backup/ds.gguf`!
      {
        const fs::path r11e = fs::temp_directory_path() / "vx_codex_r11_p13_ext_root_backup";
        fs::remove_all(r11e, ec);
        const fs::path c_dir = r11e / "cache";
        const fs::path ext_backup = r11e / "backup";
        fs::create_directories(c_dir / "backup", ec);
        fs::create_directories(ext_backup / "ds", ec);
        write_synth_gguf6(c_dir / "backup" / "ds.gguf", {{"general.architecture", "qwen35moe"}});
        std::ofstream(ext_backup / "ds" / "config.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        std::ofstream(ext_backup / "ds" / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"missing-00001-of-00001.safetensors"}})";
        const auto l11e = vx::serve::list_cached_serve_models({ext_backup}, c_dir);
        check(l11e.size() == 1 && l11e[0].id == "backup/ds",
              "r11-p1-3: cached model listed cleanly as `backup/ds` alongside invalid external backup/ds/");
        check(!vx::serve::remove_cached_serve_model("ds", rid, rerr, c_dir, {ext_backup}) &&
                  fs::exists(c_dir / "backup" / "ds.gguf", ec),
              "r11-p1-3: short `vx rm ds` still blocked by invalid external backup/ds/");
        check(vx::serve::remove_cached_serve_model("backup/ds", rid, rerr, c_dir, {ext_backup}) &&
                  rid == "backup/ds" && !fs::exists(c_dir / "backup" / "ds.gguf", ec),
              "r11-p1-3: explicit `vx rm backup/ds` succeeds (unallocated synthetic external prefix does not shadow runnable final_id)");
        fs::remove_all(r11e, ec);
      }

      // 15s. R11 P1-4: Manifest-less truncated single DS41 `ds/core.gguf` AND manifest-referenced Git LFS pointer `ds/core.gguf`
      //      MUST BOTH be excluded from runnable discovery and reserved as blocked!
      {
        const fs::path r11f = fs::temp_directory_path() / "vx_codex_r11_p14_single_gguf_integrity";
        fs::remove_all(r11f, ec);
        // (a) Manifest-less truncated single DS41 GGUF
        const fs::path c_ml = r11f / "manifestless";
        fs::create_directories(c_ml / "ds", ec);
        fs::create_directories(c_ml / "backup", ec);
        write_truncated_tensor_gguf(c_ml / "ds" / "core.gguf", {{"general.architecture", "deepseek_v41"}}, {});
        write_synth_gguf6(c_ml / "ds" / "qwen.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf6(c_ml / "backup" / "core.gguf", {{"general.architecture", "qwen35moe"}});
        const auto l11f_a = vx::serve::list_cached_serve_models({}, c_ml);
        const bool ml_has_q = std::any_of(l11f_a.begin(), l11f_a.end(), [](const auto& m) { return m.id == "ds/qwen"; });
        const bool ml_has_bad = std::any_of(l11f_a.begin(), l11f_a.end(), [](const auto& m) { return m.id == "ds/core" || m.id == "ds"; });
        check(ml_has_q && !ml_has_bad &&
                  !vx::serve::remove_cached_serve_model("core", rid, rerr, c_ml) &&
                  !vx::serve::remove_cached_serve_model("core.gguf", rid, rerr, c_ml) &&
                  !vx::serve::remove_cached_serve_model("ds/core", rid, rerr, c_ml) &&
                  fs::exists(c_ml / "backup" / "core.gguf", ec) &&
                  vx::serve::remove_cached_serve_model("backup/core", rid, rerr, c_ml) && rid == "backup/core",
              "r11-p1-4a: manifest-less truncated single DS41 `ds/core.gguf` excluded from listing & blocks alias deletion");

        // (b) Manifest-referenced Git LFS pointer `ds/core.gguf`
        const fs::path c_lfs = r11f / "manifest_lfs";
        fs::create_directories(c_lfs / "ds", ec);
        fs::create_directories(c_lfs / "backup", ec);
        std::ofstream(c_lfs / "ds" / "manifest.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","core":"core.gguf"})";
        std::ofstream(c_lfs / "ds" / "core.gguf", std::ios::binary)
            << "version https://git-lfs.github.com/spec/v1\noid sha256:abcdef0123456789\nsize 123456789\n";
        write_synth_gguf6(c_lfs / "ds" / "qwen.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf6(c_lfs / "backup" / "core.gguf", {{"general.architecture", "qwen35moe"}});
        const auto l11f_b = vx::serve::list_cached_serve_models({}, c_lfs);
        const bool lfs_has_q = std::any_of(l11f_b.begin(), l11f_b.end(), [](const auto& m) { return m.id == "ds/qwen"; });
        const bool lfs_has_bad = std::any_of(l11f_b.begin(), l11f_b.end(), [](const auto& m) { return m.id == "ds/core" || m.id == "ds"; });
        check(lfs_has_q && !lfs_has_bad &&
                  !vx::serve::remove_cached_serve_model("core", rid, rerr, c_lfs) &&
                  !vx::serve::remove_cached_serve_model("core.gguf", rid, rerr, c_lfs) &&
                  !vx::serve::remove_cached_serve_model("ds", rid, rerr, c_lfs) &&
                  fs::exists(c_lfs / "backup" / "core.gguf", ec) &&
                  vx::serve::remove_cached_serve_model("backup/core", rid, rerr, c_lfs) && rid == "backup/core",
              "r11-p1-4b: manifest-referenced Git LFS pointer `ds/core.gguf` excluded from listing & blocks alias deletion");
        fs::remove_all(r11f, ec);
      }

      // 15t. R12 P0-1: Same-dir stem collision between blocked GGUF (LFS pointer `m.gguf`) and runnable `m.fitq`!
      {
        const fs::path r12a = fs::temp_directory_path() / "vx_codex_r12_p01_lfs_fitq_collision";
        fs::remove_all(r12a, ec);
        fs::create_directories(r12a, ec);
        std::ofstream(r12a / "m.gguf", std::ios::binary)
            << "version https://git-lfs.github.com/spec/v1\noid sha256:0123456789abcdef\nsize 12345\n";
        std::ofstream(r12a / "m.fitq", std::ios::binary) << "VALID_FITQ_MODEL";
        const auto l12a = vx::serve::list_cached_serve_models({}, r12a);
        check(l12a.size() == 1 && l12a[0].id == "m.fitq",
              "r12-p0-1: corrupt m.gguf + healthy m.fitq disambiguates m.fitq (never bare `m`)");
        check(!vx::serve::remove_cached_serve_model("m", rid, rerr, r12a) &&
                  !vx::serve::remove_cached_serve_model("M", rid, rerr, r12a) &&
                  fs::exists(r12a / "m.fitq", ec),
              "r12-p0-1: `vx rm m` refuses when blocked m.gguf shares stem with m.fitq");
        check(vx::serve::remove_cached_serve_model("m.fitq", rid, rerr, r12a) &&
                  rid == "m.fitq" && !fs::exists(r12a / "m.fitq", ec) && fs::exists(r12a / "m.gguf", ec),
              "r12-p0-1: explicit `vx rm m.fitq` succeeds without touching m.gguf");
        fs::remove_all(r12a, ec);
      }

      // 15u. R12 P0-2 + P1-1: Independent parent SafeTensors index reference protection (without parent config.json!)
      //      AND non-shared nested checkpoint true set-intersection deletion!
      {
        const fs::path r12b = fs::temp_directory_path() / "vx_codex_r12_p02_p11_st_ref_intersection";
        fs::remove_all(r12b, ec);
        // P0-2: Parent `ds/` has NO config.json/manifest/vxds, ONLY `model.safetensors.index.json` referencing `weights/shared.safetensors`!
        const fs::path p_top = r12b / "shared_case" / "ds";
        const fs::path p_sub = p_top / "weights";
        fs::create_directories(p_sub, ec);
        std::ofstream(p_top / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"weights/shared.safetensors"}})";
        std::ofstream(p_sub / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        std::ofstream(p_sub / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"shared.safetensors"}})";
        write_min_safetensors(p_sub / "shared.safetensors",
                              R"({"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})", 16);
        check(!vx::serve::remove_cached_serve_model("ds/weights", rid, rerr, r12b / "shared_case") &&
                  fs::exists(p_sub / "shared.safetensors", ec),
              "r12-p0-2: `vx rm ds/weights` refuses when parent `ds/model.safetensors.index.json` (without config.json) references shared.safetensors");

        // P1-1: Disjoint parent & nested checkpoints (`weights/parent.safetensors` vs `weights/model.safetensors`) -> `vx rm ds` MUST SUCCEED!
        const fs::path d_top = r12b / "disjoint_case" / "ds";
        const fs::path d_sub = d_top / "weights";
        fs::create_directories(d_sub, ec);
        std::ofstream(d_top / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        std::ofstream(d_top / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"p":"weights/parent.safetensors"}})";
        write_min_safetensors(d_sub / "parent.safetensors",
                              R"({"p":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})", 16);
        std::ofstream(d_sub / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        std::ofstream(d_sub / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"m":"model.safetensors"}})";
        write_min_safetensors(d_sub / "model.safetensors",
                              R"({"m":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})", 16);
        check(vx::serve::remove_cached_serve_model("ds", rid, rerr, r12b / "disjoint_case") &&
                  rid == "ds" &&
                  !fs::exists(d_top / "config.json", ec) &&
                  !fs::exists(d_sub / "parent.safetensors", ec) &&
                  fs::exists(d_sub / "config.json", ec) &&
                  fs::exists(d_sub / "model.safetensors.index.json", ec) &&
                  fs::exists(d_sub / "model.safetensors", ec),
              "r12-p1-1: `vx rm ds` succeeds on disjoint nested checkpoint and preserves `ds/weights/model.safetensors`");
        fs::remove_all(r12b, ec);
      }

      // 15v. R12 P0-3: Protect sibling `DeepSeek-Shared` Engram GGUF referenced by `ModelB`!
      {
        const fs::path r12c = fs::temp_directory_path() / "vx_codex_r12_p03_shared_engram";
        fs::remove_all(r12c, ec);
        const fs::path sh_dir = r12c / "DeepSeek-Shared";
        const fs::path mb_dir = r12c / "ModelB";
        fs::create_directories(sh_dir, ec);
        fs::create_directories(mb_dir, ec);
        std::ofstream(sh_dir / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
        write_synth_gguf6(sh_dir / "A.gguf", {{"general.architecture", "deepseek_v41"}});
        write_synth_gguf6(sh_dir / "VX-DeepSeek-V4.1-Engram.gguf", {{"general.architecture", "deepseek_v41"}});
        std::ofstream(mb_dir / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
        write_synth_gguf6(mb_dir / "B.gguf", {{"general.architecture", "deepseek_v41"}});
        check(!vx::serve::remove_cached_serve_model("DeepSeek-Shared", rid, rerr, r12c) &&
                  fs::exists(sh_dir / "VX-DeepSeek-V4.1-Engram.gguf", ec) &&
                  fs::exists(sh_dir / "A.gguf", ec),
              "r12-p0-3: `vx rm DeepSeek-Shared` refuses while sibling `ModelB` references shared Engram GGUF");
        // After removing ModelB first, DeepSeek-Shared has no remaining external references and deletes cleanly!
        check(vx::serve::remove_cached_serve_model("ModelB", rid, rerr, r12c) &&
                  vx::serve::remove_cached_serve_model("DeepSeek-Shared", rid, rerr, r12c) &&
                  !fs::exists(sh_dir / "VX-DeepSeek-V4.1-Engram.gguf", ec),
              "r12-p0-3: removing ModelB first allows subsequent `vx rm DeepSeek-Shared` to succeed cleanly");
        fs::remove_all(r12c, ec);
      }

      // 15w. R12 P0-4: Missing manifest-referenced subpath GGUF (`weights/core.gguf`) reserves `core` & protects `backup/core.gguf`!
      {
        const fs::path r12d = fs::temp_directory_path() / "vx_codex_r12_p04_manifest_subpath_missing";
        fs::remove_all(r12d, ec);
        const fs::path ds_sp = r12d / "ds";
        fs::create_directories(ds_sp, ec);
        fs::create_directories(r12d / "backup", ec);
        std::ofstream(ds_sp / "manifest.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","core":"weights/core.gguf"})";
        write_synth_gguf6(ds_sp / "qwen.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf6(r12d / "backup" / "core.gguf", {{"general.architecture", "qwen35moe"}});
        check(!vx::serve::remove_cached_serve_model("core", rid, rerr, r12d) &&
                  !vx::serve::remove_cached_serve_model("core.gguf", rid, rerr, r12d) &&
                  !vx::serve::remove_cached_serve_model("ds/core", rid, rerr, r12d) &&
                  fs::exists(r12d / "backup" / "core.gguf", ec),
              "r12-p0-4: missing manifest subpath `weights/core.gguf` blocks `vx rm core`/`core.gguf` and protects backup/core.gguf");
        check(vx::serve::remove_cached_serve_model("backup/core", rid, rerr, r12d) &&
                  rid == "backup/core" && !fs::exists(r12d / "backup" / "core.gguf", ec),
              "r12-p0-4: explicit `vx rm backup/core` still succeeds cleanly");
        fs::remove_all(r12d, ec);
      }

      // 15x. R12 P1-2: Unconditional single-GGUF integrity check rejects 0-byte & HTML error page `.gguf` files!
      {
        const fs::path r12e = fs::temp_directory_path() / "vx_codex_r12_p12_0byte_html_gguf";
        fs::remove_all(r12e, ec);
        fs::create_directories(r12e / "backup", ec);
        { std::ofstream(r12e / "zero.gguf", std::ios::binary); }
        std::ofstream(r12e / "html_err.gguf", std::ios::binary) << "<html><body>502 Bad Gateway</body></html>";
        write_synth_gguf6(r12e / "backup" / "zero.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf6(r12e / "backup" / "html_err.gguf", {{"general.architecture", "qwen35moe"}});
        const auto l12e = vx::serve::list_cached_serve_models({}, r12e);
        const bool leaked_bad = std::any_of(l12e.begin(), l12e.end(), [](const auto& m) {
          return m.id == "zero" || m.id == "html_err";
        });
        check(!leaked_bad && l12e.size() == 2 &&
                  !vx::serve::remove_cached_serve_model("zero", rid, rerr, r12e) &&
                  !vx::serve::remove_cached_serve_model("html_err", rid, rerr, r12e) &&
                  fs::exists(r12e / "backup" / "zero.gguf", ec) &&
                  fs::exists(r12e / "backup" / "html_err.gguf", ec),
              "r12-p1-2: 0-byte and HTML error page single `.gguf` files rejected from listing & protect backup aliases");
        fs::remove_all(r12e, ec);
      }

      // 15y. R12 P1-3: Mixed `core.vxds` + Qwen `config.json` + valid Qwen `model.safetensors` selects VXDS in loader AND preserves Qwen on rm!
      {
        const fs::path r12f = fs::temp_directory_path() / "vx_codex_r12_p13_foreign_st_vs_vxds";
        fs::remove_all(r12f, ec);
        const fs::path d_mix = r12f / "ds";
        fs::create_directories(d_mix, ec);
        std::ofstream(d_mix / "core.vxds", std::ios::binary) << "VXDS_CORE_PAYLOAD";
        std::ofstream(d_mix / "config.json", std::ios::binary)
            << R"({"model_type":"qwen3_5_moe","architectures":["Qwen3_5MoeForCausalLM"],"hidden_size":2048})";
        write_min_safetensors(d_mix / "model.safetensors",
                              R"({"t":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})", 16);
#if defined(CX_ENABLE_DS41)
        {
          vx::ds41::ResolvedDs41Paths rp_mix;
          std::string mix_err;
          const vx::ds41::ResolveDs41Options core_only{false, false, false};
          check(vx::ds41::resolve_deepseek_v41_paths(d_mix, &rp_mix, &mix_err, core_only) &&
                    rp_mix.format == vx::ds41::SourceFormat::Vxds &&
                    rp_mix.core_paths.size() == 1 &&
                    rp_mix.core_paths[0].filename() == "core.vxds",
                "r12-p1-3: ds41 loader skips foreign Qwen model.safetensors and selects core.vxds");
        }
#endif
        const auto l12f = vx::serve::list_cached_serve_models({}, r12f);
        check(l12f.size() == 1 && l12f[0].id == "ds" &&
                  vx::serve::remove_cached_serve_model("ds", rid, rerr, r12f) &&
                  !fs::exists(d_mix / "core.vxds", ec) &&
                  fs::exists(d_mix / "config.json", ec) &&
                  fs::exists(d_mix / "model.safetensors", ec),
              "r12-p1-3: mixed core.vxds + Qwen safetensors discovered cleanly & rm preserves Qwen files");
        fs::remove_all(r12f, ec);
      }

      // 15z. R12 P1-4: Unsupported SafeTensors dtype (`F8_E5M2`) rejected while supported `F8_E4M3` passes!
      {
        const fs::path r12g = fs::temp_directory_path() / "vx_codex_r12_p14_st_dtype_whitelist";
        fs::remove_all(r12g, ec);
        const fs::path d_bad_dt = r12g / "ds_e5m2";
        const fs::path d_ok_dt = r12g / "ds_e4m3";
        fs::create_directories(d_bad_dt, ec);
        fs::create_directories(d_ok_dt, ec);
        std::ofstream(d_bad_dt / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        write_min_safetensors(d_bad_dt / "model.safetensors",
                              R"({"t":{"dtype":"F8_E5M2","shape":[4],"data_offsets":[0,4]}})", 4);
        std::ofstream(d_ok_dt / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        write_min_safetensors(d_ok_dt / "model.safetensors",
                              R"({"t":{"dtype":"F8_E4M3","shape":[4],"data_offsets":[0,4]}})", 4);
        const auto l12g = vx::serve::list_cached_serve_models({}, r12g);
        check(l12g.size() == 1 && l12g[0].id == "ds_e4m3" &&
                  !vx::serve::remove_cached_serve_model("ds_e5m2", rid, rerr, r12g),
              "r12-p1-4: unsupported SafeTensors dtype F8_E5M2 rejected while supported F8_E4M3 passes");
        fs::remove_all(r12g, ec);
      }

      // 16a. R13 P0-1: Case-different GGUF/FITQ stem collision (`M.gguf` LFS pointer + `m.fitq` valid)!
      {
        const fs::path r13a = fs::temp_directory_path() / "vx_codex_r13_p01_case_lfs_fitq";
        fs::remove_all(r13a, ec);
        fs::create_directories(r13a, ec);
        std::ofstream(r13a / "M.gguf", std::ios::binary)
            << "version https://git-lfs.github.com/spec/v1\noid sha256:abcdef0123456789\nsize 12345\n";
        std::ofstream(r13a / "m.fitq", std::ios::binary) << "VALID_FITQ_MODEL";
        const auto l13a = vx::serve::list_cached_serve_models({}, r13a);
#if defined(_WIN32)
        check(l13a.size() == 1 && l13a[0].id == "m.fitq",
              "r13-p0-1: Windows M.gguf (LFS) + m.fitq disambiguates m.fitq (never bare `m`)");
        check(!vx::serve::remove_cached_serve_model("m", rid, rerr, r13a) &&
                  !vx::serve::remove_cached_serve_model("M", rid, rerr, r13a) &&
                  fs::exists(r13a / "m.fitq", ec),
              "r13-p0-1: Windows `vx rm m`/`M` refuses when blocked M.gguf shares case-insensitive stem with m.fitq");
        check(vx::serve::remove_cached_serve_model("m.fitq", rid, rerr, r13a) &&
                  rid == "m.fitq" && !fs::exists(r13a / "m.fitq", ec) && fs::exists(r13a / "M.gguf", ec),
              "r13-p0-1: explicit `vx rm m.fitq` succeeds cleanly while preserving M.gguf");
#else
        check(l13a.size() == 1 && !l13a[0].id.empty(),
              "r13-p0-1: POSIX M.gguf (LFS) + m.fitq lists cleanly");
#endif
        fs::remove_all(r13a, ec);
      }

      // 16b. R13 P0-2: Missing manifest subpath `weights/core.gguf` MUST protect `ds/weights/core` (disambiguating `ds/weights/core.fitq`)
      //      AND preserve `ds/core` + `core` protection!
      {
        const fs::path r13b = fs::temp_directory_path() / "vx_codex_r13_p02_manifest_subpath_fitq";
        fs::remove_all(r13b, ec);
        const fs::path ds_b = r13b / "ds";
        fs::create_directories(ds_b / "weights", ec);
        fs::create_directories(r13b / "backup", ec);
        std::ofstream(ds_b / "manifest.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","core":"weights/core.gguf"})";
        std::ofstream(ds_b / "weights" / "core.fitq", std::ios::binary) << "VALID_SUB_FITQ";
        write_synth_gguf6(r13b / "backup" / "core.gguf", {{"general.architecture", "qwen35moe"}});
        const auto l13b = vx::serve::list_cached_serve_models({}, r13b);
        const bool has_fitq_disamb = std::any_of(l13b.begin(), l13b.end(), [](const auto& m) {
          return m.id == "ds/weights/core.fitq";
        });
        const bool has_bare_sub = std::any_of(l13b.begin(), l13b.end(), [](const auto& m) {
          return m.id == "ds/weights/core";
        });
        check(has_fitq_disamb && !has_bare_sub,
              "r13-p0-2: missing manifest subpath `weights/core.gguf` disambiguates `ds/weights/core.fitq` in vx list");
        check(!vx::serve::remove_cached_serve_model("ds/weights/core", rid, rerr, r13b) &&
                  !vx::serve::remove_cached_serve_model("ds/core", rid, rerr, r13b) &&
                  !vx::serve::remove_cached_serve_model("core", rid, rerr, r13b) &&
                  fs::exists(ds_b / "weights" / "core.fitq", ec) &&
                  fs::exists(r13b / "backup" / "core.gguf", ec),
              "r13-p0-2: `vx rm ds/weights/core`, `ds/core`, and `core` ALL refuse when manifest weights/core.gguf is missing");
        check(vx::serve::remove_cached_serve_model("ds/weights/core.fitq", rid, rerr, r13b) &&
                  rid == "ds/weights/core.fitq" && !fs::exists(ds_b / "weights" / "core.fitq", ec) &&
                  vx::serve::remove_cached_serve_model("backup/core", rid, rerr, r13b) &&
                  rid == "backup/core" && !fs::exists(r13b / "backup" / "core.gguf", ec),
              "r13-p0-2: explicit `vx rm ds/weights/core.fitq` and `vx rm backup/core` both succeed cleanly");
        fs::remove_all(r13b, ec);
      }

      // 16c. R13 P0-3: SafeTensors index internal symlink/junction reference protects shared shard, and escaping link fails closed!
      {
        const fs::path r13c = fs::temp_directory_path() / "vx_codex_r13_p03_st_internal_link";
        fs::remove_all(r13c, ec);
        const fs::path cache_c = r13c / "cache";
        const fs::path ds_c = cache_c / "ds";
        const fs::path w_c = ds_c / "weights";
        const fs::path ext_c = r13c / "outside";
        fs::create_directories(w_c, ec);
        fs::create_directories(ext_c, ec);
        std::ofstream(w_c / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        std::ofstream(w_c / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"shared.safetensors"}})";
        write_min_safetensors(w_c / "shared.safetensors",
                              R"({"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})", 16);
        write_min_safetensors(ext_c / "secret.safetensors",
                              R"({"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})", 16);
        const fs::path alias_link = ds_c / "alias_weights";
        const fs::path esc_link = ds_c / "escape_weights";
        bool link_ok = false;
#if defined(_WIN32)
        {
          const std::string c1 = "cmd /C mklink /J \"" + alias_link.string() + "\" \"" + w_c.string() + "\" >NUL 2>&1";
          const std::string c2 = "cmd /C mklink /J \"" + esc_link.string() + "\" \"" + ext_c.string() + "\" >NUL 2>&1";
          link_ok = (std::system(c1.c_str()) == 0) && (std::system(c2.c_str()) == 0);
        }
#else
        {
          std::error_code le1, le2;
          fs::create_directory_symlink(w_c, alias_link, le1);
          fs::create_directory_symlink(ext_c, esc_link, le2);
          link_ok = !le1 && !le2;
        }
#endif
        check(link_ok, "r13-p0-3: created internal & external directory junctions/symlinks for SafeTensors index test");
        if (link_ok) {
          // Case (1): Parent index references `alias_weights/shared.safetensors` (in-bundle link to `ds/weights/shared.safetensors`)!
          std::ofstream(ds_c / "model.safetensors.index.json", std::ios::binary)
              << R"({"weight_map":{"w":"alias_weights/shared.safetensors"}})";
          check(!vx::serve::remove_cached_serve_model("ds/weights", rid, rerr, cache_c) &&
                    fs::exists(w_c / "shared.safetensors", ec),
                "r13-p0-3a: `vx rm ds/weights` refuses when parent index references shared.safetensors via internal link");
          // Case (2): Parent index references escaping link `escape_weights/secret.safetensors` -> fail-closed refusal!
          std::ofstream(ds_c / "model.safetensors.index.json", std::ios::binary)
              << R"({"weight_map":{"w":"escape_weights/secret.safetensors"}})";
          check(!vx::serve::remove_cached_serve_model("ds/weights", rid, rerr, cache_c) &&
                    fs::exists(w_c / "shared.safetensors", ec) &&
                    fs::exists(ext_c / "secret.safetensors", ec),
                "r13-p0-3b: `vx rm ds/weights` fails closed when parent index references escaping symlink/junction");
        }
        fs::remove(alias_link, ec);
        fs::remove(esc_link, ec);
        fs::remove_all(r13c, ec);
      }

      // 16d. R13 P0-4: Standalone multi-GGUF dir `Models/{A.gguf, A-Engram.gguf, B.gguf}` protects sibling `DeepSeek-Shared`
      //      in BOTH `CX_ENABLE_DS41=ON` and `OFF` builds!
      {
        const fs::path r13d = fs::temp_directory_path() / "vx_codex_r13_p04_multi_gguf_shared_engram";
        fs::remove_all(r13d, ec);
        const fs::path mod_d = r13d / "Models";
        const fs::path sh_d = r13d / "DeepSeek-Shared";
        fs::create_directories(mod_d, ec);
        fs::create_directories(sh_d, ec);
        write_synth_gguf6(mod_d / "A.gguf", {{"general.architecture", "deepseek_v41"}});
        write_synth_gguf6(mod_d / "A-Engram.gguf", {{"general.architecture", "deepseek_v41_engram"}});
        write_synth_gguf6(mod_d / "B.gguf", {{"general.architecture", "deepseek_v41"}});
        std::ofstream(sh_d / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
        write_synth_gguf6(sh_d / "C.gguf", {{"general.architecture", "deepseek_v41"}});
        write_synth_gguf6(sh_d / "VX-DeepSeek-V4.1-Engram.gguf", {{"general.architecture", "deepseek_v41_engram"}});
        check(!vx::serve::remove_cached_serve_model("DeepSeek-Shared", rid, rerr, r13d) &&
                  fs::exists(sh_d / "VX-DeepSeek-V4.1-Engram.gguf", ec) &&
                  fs::exists(sh_d / "C.gguf", ec),
              "r13-p0-4: `vx rm DeepSeek-Shared` refuses because standalone Models/B.gguf skips A-Engram.gguf and uses shared Engram");
        check(vx::serve::remove_cached_serve_model("Models/B", rid, rerr, r13d) &&
                  vx::serve::remove_cached_serve_model("DeepSeek-Shared", rid, rerr, r13d) &&
                  !fs::exists(sh_d / "VX-DeepSeek-V4.1-Engram.gguf", ec),
              "r13-p0-4: after removing Models/B (leaving only Models/A using local A-Engram), `vx rm DeepSeek-Shared` succeeds");
        fs::remove_all(r13d, ec);
      }

      // 16e. R13 P0-5: Ambiguous optional Vision sidecars (`mmproj-one.gguf`, `mmproj-two.gguf`) in `ModelB` MUST NOT
      //      discard `ModelB`'s valid shared Engram reference in `DeepSeek-Shared`!
      {
        const fs::path r13e = fs::temp_directory_path() / "vx_codex_r13_p05_ambig_vision_keeps_engram";
        fs::remove_all(r13e, ec);
        const fs::path sh_e = r13e / "DeepSeek-Shared";
        const fs::path mb_e = r13e / "ModelB";
        fs::create_directories(sh_e, ec);
        fs::create_directories(mb_e, ec);
        std::ofstream(sh_e / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
        write_synth_gguf6(sh_e / "A.gguf", {{"general.architecture", "deepseek_v41"}});
        write_synth_gguf6(sh_e / "VX-DeepSeek-V4.1-Engram.gguf", {{"general.architecture", "deepseek_v41_engram"}});
        std::ofstream(mb_e / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
        write_synth_gguf6(mb_e / "B.gguf", {{"general.architecture", "deepseek_v41"}});
        write_synth_gguf6(mb_e / "mmproj-one.gguf", {{"general.architecture", "clip"}});
        write_synth_gguf6(mb_e / "mmproj-two.gguf", {{"general.architecture", "clip"}});
        check(!vx::serve::remove_cached_serve_model("DeepSeek-Shared", rid, rerr, r13e) &&
                  fs::exists(sh_e / "VX-DeepSeek-V4.1-Engram.gguf", ec),
              "r13-p0-5: Vision ambiguity in ModelB does not discard shared Engram protection for DeepSeek-Shared");
        fs::remove_all(r13e, ec);
      }

      // 16f. R13 P0-6: `ds/core.vxds` + unrelated `ds/B-Engram.gguf` (`deepseek_v41_engram`) MUST preserve `B-Engram.gguf`
      //      in BOTH `CX_ENABLE_DS41=ON` and `OFF` builds!
      {
        const fs::path r13f = fs::temp_directory_path() / "vx_codex_r13_p06_vxds_preserves_engram_gguf";
        fs::remove_all(r13f, ec);
        const fs::path ds_f = r13f / "ds";
        fs::create_directories(ds_f, ec);
        std::ofstream(ds_f / "core.vxds", std::ios::binary) << "VXDS_CORE_DATA";
        write_synth_gguf6(ds_f / "B-Engram.gguf", {{"general.architecture", "deepseek_v41_engram"}});
        check(vx::serve::remove_cached_serve_model("ds", rid, rerr, r13f) &&
                  rid == "ds" &&
                  !fs::exists(ds_f / "core.vxds", ec) &&
                  fs::exists(ds_f / "B-Engram.gguf", ec),
              "r13-p0-6: `vx rm ds` on VXDS core deletes core.vxds and preserves unrelated B-Engram.gguf (ON & OFF)");
        fs::remove_all(r13f, ec);
      }

      // 16g. R13 P1-1: Disjoint parent index (`weights/model.safetensors`) + child index (`child.safetensors`) MUST allow `vx rm ds`!
      {
        const fs::path r13g = fs::temp_directory_path() / "vx_codex_r13_p11_disjoint_model_st";
        fs::remove_all(r13g, ec);
        const fs::path d_top = r13g / "ds";
        const fs::path d_sub = d_top / "weights";
        fs::create_directories(d_sub, ec);
        std::ofstream(d_top / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        std::ofstream(d_top / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"p":"weights/model.safetensors"}})";
        write_min_safetensors(d_sub / "model.safetensors",
                              R"({"p":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})", 16);
        std::ofstream(d_sub / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        std::ofstream(d_sub / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"c":"child.safetensors"}})";
        write_min_safetensors(d_sub / "child.safetensors",
                              R"({"c":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})", 16);
        check(vx::serve::remove_cached_serve_model("ds", rid, rerr, r13g) &&
                  rid == "ds" &&
                  !fs::exists(d_top / "config.json", ec) &&
                  !fs::exists(d_sub / "model.safetensors", ec) &&
                  fs::exists(d_sub / "config.json", ec) &&
                  fs::exists(d_sub / "model.safetensors.index.json", ec) &&
                  fs::exists(d_sub / "child.safetensors", ec),
              "r13-p1-1: `vx rm ds` succeeds when child index selects only child.safetensors (not falsely claiming weights/model.safetensors)");
        fs::remove_all(r13g, ec);
      }

      // 16h. R13 P1-2: Another core's dedicated Engram (`DeepSeek-Shared/C-Engram.gguf` owned by `C.gguf`) MUST NOT falsely
      //      block `vx rm DeepSeek-Shared` when `Other/B.gguf` exists!
      {
        const fs::path r13h = fs::temp_directory_path() / "vx_codex_r13_p12_dedicated_engram_not_shared";
        fs::remove_all(r13h, ec);
        const fs::path sh_h = r13h / "DeepSeek-Shared";
        const fs::path oth_h = r13h / "Other";
        fs::create_directories(sh_h, ec);
        fs::create_directories(oth_h, ec);
        std::ofstream(sh_h / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
        write_synth_gguf6(sh_h / "C.gguf", {{"general.architecture", "deepseek_v41"}});
        write_synth_gguf6(sh_h / "C-Engram.gguf", {{"general.architecture", "deepseek_v41_engram"}});
        write_synth_gguf6(oth_h / "B.gguf", {{"general.architecture", "deepseek_v41"}});
        check(vx::serve::remove_cached_serve_model("DeepSeek-Shared", rid, rerr, r13h) &&
                  rid == "DeepSeek-Shared" &&
                  !fs::exists(sh_h / "C.gguf", ec) &&
                  !fs::exists(sh_h / "C-Engram.gguf", ec) &&
                  fs::exists(oth_h / "B.gguf", ec),
              "r13-p1-2: C-dedicated C-Engram.gguf in DeepSeek-Shared is excluded for Other/B.gguf so `vx rm DeepSeek-Shared` succeeds");
        fs::remove_all(r13h, ec);
      }

      // 16i. R13 P1-3: UTF-8 BOM-prefixed Qwen `config.json` + valid Qwen `model.safetensors` + `core.vxds` MUST select VXDS
      //      in BOTH loader AND discovery and preserve Qwen files on `vx rm ds`!
      {
        const fs::path r13i = fs::temp_directory_path() / "vx_codex_r13_p13_utf8_bom_qwen_cfg";
        fs::remove_all(r13i, ec);
        const fs::path d_bom = r13i / "ds";
        fs::create_directories(d_bom, ec);
        std::ofstream(d_bom / "core.vxds", std::ios::binary) << "VXDS_BOM_CORE";
        {
          std::ofstream cfg_f(d_bom / "config.json", std::ios::binary);
          const unsigned char bom[3] = {0xEF, 0xBB, 0xBF};
          cfg_f.write(reinterpret_cast<const char*>(bom), 3);
          cfg_f << R"({"model_type":"qwen3_5_moe","architectures":["Qwen3_5MoeForCausalLM"],"hidden_size":2048})";
        }
        write_min_safetensors(d_bom / "model.safetensors",
                              R"({"t":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})", 16);
#if defined(CX_ENABLE_DS41)
        {
          vx::ds41::ResolvedDs41Paths rp_bom;
          std::string bom_err;
          const vx::ds41::ResolveDs41Options core_only{false, false, false};
          check(vx::ds41::resolve_deepseek_v41_paths(d_bom, &rp_bom, &bom_err, core_only) &&
                    rp_bom.format == vx::ds41::SourceFormat::Vxds &&
                    rp_bom.core_paths.size() == 1 &&
                    rp_bom.core_paths[0].filename() == "core.vxds",
                "r13-p1-3: ds41 loader skips UTF-8 BOM Qwen config.json + safetensors and selects core.vxds");
        }
#endif
        const auto l13i = vx::serve::list_cached_serve_models({}, r13i);
        check(l13i.size() == 1 && l13i[0].id == "ds" &&
                  vx::serve::remove_cached_serve_model("ds", rid, rerr, r13i) &&
                  !fs::exists(d_bom / "core.vxds", ec) &&
                  fs::exists(d_bom / "config.json", ec) &&
                  fs::exists(d_bom / "model.safetensors", ec),
              "r13-p1-3: UTF-8 BOM Qwen config.json + core.vxds discovered cleanly & rm preserves Qwen files");
        fs::remove_all(r13i, ec);
      }

      // 17a. R14 P0-1: Windows case-different VALID `M.gguf` + VALID `m.fitq` stem collision MUST refuse BOTH `vx rm m` AND `vx rm M`!
      {
        const fs::path r14a = fs::temp_directory_path() / "vx_codex_r14_p01_valid_case_gguf_fitq";
        fs::remove_all(r14a, ec);
        fs::create_directories(r14a, ec);
        write_synth_gguf6(r14a / "M.gguf", {{"general.architecture", "qwen35moe"}});
        std::ofstream(r14a / "m.fitq", std::ios::binary) << "VALID_FITQ_MODEL";
        const auto l14a = vx::serve::list_cached_serve_models({}, r14a);
#if defined(_WIN32)
        const bool has_m_gguf = std::any_of(l14a.begin(), l14a.end(), [](const auto& m) { return m.id == "M.gguf"; });
        const bool has_m_fitq = std::any_of(l14a.begin(), l14a.end(), [](const auto& m) { return m.id == "m.fitq"; });
        check(l14a.size() == 2 && has_m_gguf && has_m_fitq,
              "r14-p0-1: Windows valid M.gguf + valid m.fitq both disambiguated with extensions in vx list");
        check(!vx::serve::remove_cached_serve_model("m", rid, rerr, r14a) &&
                  !vx::serve::remove_cached_serve_model("M", rid, rerr, r14a) &&
                  fs::exists(r14a / "M.gguf", ec) && fs::exists(r14a / "m.fitq", ec),
              "r14-p0-1: Windows `vx rm m` and `vx rm M` BOTH refused when valid M.gguf + valid m.fitq coexist");
        check(vx::serve::remove_cached_serve_model("m.fitq", rid, rerr, r14a) &&
                  rid == "m.fitq" && !fs::exists(r14a / "m.fitq", ec) && fs::exists(r14a / "M.gguf", ec),
              "r14-p0-1: explicit `vx rm m.fitq` deletes ONLY m.fitq and preserves M.gguf");
#else
        check(l14a.size() == 2, "r14-p0-1: POSIX valid M.gguf + valid m.fitq both listed cleanly");
#endif
        fs::remove_all(r14a, ec);
      }

      // 17b. R14 P0-2: Missing manifest subpath `weights/core.gguf` MUST protect BOTH `ds/core` (`ds/core.fitq`)
      //      AND `ds/weights/core` (`ds/weights/core.fitq`) AND bare `core`!
      {
        const fs::path r14b = fs::temp_directory_path() / "vx_codex_r14_p02_manifest_parent_and_child_fitq";
        fs::remove_all(r14b, ec);
        const fs::path ds_b = r14b / "ds";
        fs::create_directories(ds_b / "weights", ec);
        std::ofstream(ds_b / "manifest.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","core":"weights/core.gguf"})";
        std::ofstream(ds_b / "core.fitq", std::ios::binary) << "VALID_PARENT_FITQ";
        std::ofstream(ds_b / "weights" / "core.fitq", std::ios::binary) << "VALID_CHILD_FITQ";
        const auto l14b = vx::serve::list_cached_serve_models({}, r14b);
        const bool has_par_fitq = std::any_of(l14b.begin(), l14b.end(), [](const auto& m) { return m.id == "ds/core.fitq"; });
        const bool has_sub_fitq = std::any_of(l14b.begin(), l14b.end(), [](const auto& m) { return m.id == "ds/weights/core.fitq"; });
        const bool has_bare = std::any_of(l14b.begin(), l14b.end(), [](const auto& m) {
          return m.id == "ds/core" || m.id == "ds/weights/core";
        });
        check(has_par_fitq && has_sub_fitq && !has_bare,
              "r14-p0-2: missing manifest weights/core.gguf disambiguates BOTH ds/core.fitq and ds/weights/core.fitq");
        check(!vx::serve::remove_cached_serve_model("ds/core", rid, rerr, r14b) &&
                  !vx::serve::remove_cached_serve_model("ds/weights/core", rid, rerr, r14b) &&
                  !vx::serve::remove_cached_serve_model("core", rid, rerr, r14b) &&
                  fs::exists(ds_b / "core.fitq", ec) &&
                  fs::exists(ds_b / "weights" / "core.fitq", ec),
              "r14-p0-2: `vx rm ds/core`, `ds/weights/core`, and `core` ALL refuse preserving both FITQs on disk");
        check(vx::serve::remove_cached_serve_model("ds/core.fitq", rid, rerr, r14b) &&
                  rid == "ds/core.fitq" && !fs::exists(ds_b / "core.fitq", ec) &&
                  fs::exists(ds_b / "weights" / "core.fitq", ec) &&
                  vx::serve::remove_cached_serve_model("ds/weights/core.fitq", rid, rerr, r14b) &&
                  rid == "ds/weights/core.fitq" && !fs::exists(ds_b / "weights" / "core.fitq", ec),
              "r14-p0-2: explicit `ds/core.fitq` and `ds/weights/core.fitq` deletions both succeed cleanly");
        fs::remove_all(r14b, ec);
      }

      // 17c. R14 P0-3: Sibling DS41 bundles `A` and `B` in the same cache where `A`'s SafeTensors index uses an
      //      in-cache symlink/junction to `B`'s real shard -> `vx rm B` MUST refuse and preserve `B/shared.safetensors`!
      {
        const fs::path r14c = fs::temp_directory_path() / "vx_codex_r14_p03_sibling_bundle_link";
        fs::remove_all(r14c, ec);
        const fs::path cache_c = r14c / "cache";
        const fs::path dir_a = cache_c / "A";
        const fs::path dir_b = cache_c / "B";
        fs::create_directories(dir_a, ec);
        fs::create_directories(dir_b, ec);
        std::ofstream(dir_b / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        std::ofstream(dir_b / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"shared.safetensors"}})";
        write_min_safetensors(dir_b / "shared.safetensors",
                              R"({"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})", 16);
        std::ofstream(dir_a / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        std::ofstream(dir_a / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"link_b/shared.safetensors"}})";
        const fs::path link_b = dir_a / "link_b";
        bool link_ok = false;
#if defined(_WIN32)
        {
          const std::string cmd = "cmd /C mklink /J \"" + link_b.string() + "\" \"" + dir_b.string() + "\" >NUL 2>&1";
          link_ok = (std::system(cmd.c_str()) == 0);
        }
#else
        {
          std::error_code le;
          fs::create_directory_symlink(dir_b, link_b, le);
          link_ok = !le;
        }
#endif
        check(link_ok, "r14-p0-3: created sibling directory junction/symlink A/link_b -> B");
        if (link_ok) {
          check(!vx::serve::remove_cached_serve_model("B", rid, rerr, cache_c) &&
                    fs::exists(dir_b / "shared.safetensors", ec) &&
                    fs::exists(dir_b / "config.json", ec),
                "r14-p0-3: `vx rm B` refuses when sibling DS41 bundle A references B/shared.safetensors via internal cache link");
        }
        fs::remove(link_b, ec);
        fs::remove_all(r14c, ec);
      }

      // 17d. R14 P0-4: VXDS bundle `ds/core.vxds` + `ds/core.vxengram` + unrelated `ds/B.vxengram` -> `vx rm ds`
      //      MUST delete ONLY `core.vxds` + confirmed `core.vxengram` while preserving unrelated `ds/B.vxengram`!
      {
        const fs::path r14d = fs::temp_directory_path() / "vx_codex_r14_p04_vxds_sidecar_ownership";
        fs::remove_all(r14d, ec);
        const fs::path ds_d = r14d / "ds";
        fs::create_directories(ds_d, ec);
        std::ofstream(ds_d / "core.vxds", std::ios::binary) << "VXDS_CORE_PAYLOAD";
        std::ofstream(ds_d / "core.vxengram", std::ios::binary) << "VXDS_OWNED_ENGRAM";
        std::ofstream(ds_d / "B.vxengram", std::ios::binary) << "UNRELATED_B_ENGRAM";
        check(vx::serve::remove_cached_serve_model("ds", rid, rerr, r14d) &&
                  rid == "ds" &&
                  !fs::exists(ds_d / "core.vxds", ec) &&
                  !fs::exists(ds_d / "core.vxengram", ec) &&
                  fs::exists(ds_d / "B.vxengram", ec),
              "r14-p0-4: `vx rm ds` deletes core.vxds + resolver-selected core.vxengram and preserves unrelated B.vxengram");
        fs::remove_all(r14d, ec);
      }

      // 17e. R14 P0-5: Mixed dir `Models/{A.gguf, A-Engram.gguf, B.gguf, legacy.vxds}` + `DeepSeek-Shared` ->
      //      `vx rm DeepSeek-Shared` MUST refuse in BOTH `CX_ENABLE_DS41=ON` AND `CX_ENABLE_DS41=OFF`!
      {
        const fs::path r14e = fs::temp_directory_path() / "vx_codex_r14_p05_mixed_vxds_gguf_engram";
        fs::remove_all(r14e, ec);
        const fs::path mod_e = r14e / "Models";
        const fs::path sh_e = r14e / "DeepSeek-Shared";
        fs::create_directories(mod_e, ec);
        fs::create_directories(sh_e, ec);
        std::ofstream(mod_e / "legacy.vxds", std::ios::binary) << "LEGACY_VXDS_CORE";
        write_synth_gguf6(mod_e / "A.gguf", {{"general.architecture", "deepseek_v41"}});
        write_synth_gguf6(mod_e / "A-Engram.gguf", {{"general.architecture", "deepseek_v41_engram"}});
        write_synth_gguf6(mod_e / "B.gguf", {{"general.architecture", "deepseek_v41"}});
        std::ofstream(sh_e / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
        write_synth_gguf6(sh_e / "C.gguf", {{"general.architecture", "deepseek_v41"}});
        write_synth_gguf6(sh_e / "VX-DeepSeek-V4.1-Engram.gguf", {{"general.architecture", "deepseek_v41_engram"}});
        check(!vx::serve::remove_cached_serve_model("DeepSeek-Shared", rid, rerr, r14e) &&
                  fs::exists(sh_e / "VX-DeepSeek-V4.1-Engram.gguf", ec) &&
                  fs::exists(sh_e / "C.gguf", ec),
              "r14-p0-5: `vx rm DeepSeek-Shared` refuses in BOTH ON and OFF when Models/ has legacy.vxds + A.gguf + A-Engram.gguf + B.gguf");
        fs::remove_all(r14e, ec);
      }

      // 18a. R15 P0-1: Windows valid `m.fitq` + valid split `M-00001-of-00002.gguf` + `M-00002-of-00002.gguf` ->
      //      `vx list` disambiguates `m.fitq`, BOTH `vx rm m` AND `vx rm M` refused (files preserved), explicit `m.fitq` works!
      {
        const fs::path r15a = fs::temp_directory_path() / "vx_codex_r15_p01_split_vs_fitq_case";
        fs::remove_all(r15a, ec);
        fs::create_directories(r15a, ec);
        std::ofstream(r15a / "m.fitq", std::ios::binary) << "VALID_FITQ_R15";
        write_synth_gguf6(r15a / "M-00001-of-00002.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf6(r15a / "M-00002-of-00002.gguf", {{"general.architecture", "qwen35moe"}});
        const auto l15a = vx::serve::list_cached_serve_models({}, r15a);
#if defined(_WIN32)
        const bool has_fitq15 = std::any_of(l15a.begin(), l15a.end(), [](const auto& m) { return m.id == "m.fitq"; });
        const bool has_split15 = std::any_of(l15a.begin(), l15a.end(), [](const auto& m) { return m.id == "M-00001-of-00002"; });
        check(l15a.size() == 2 && has_fitq15 && has_split15,
              "r15-p0-1: Windows valid m.fitq + M-00001-of-00002.gguf disambiguates m.fitq in vx list");
        check(!vx::serve::remove_cached_serve_model("m", rid, rerr, r15a) &&
                  !vx::serve::remove_cached_serve_model("M", rid, rerr, r15a) &&
                  fs::exists(r15a / "m.fitq", ec) &&
                  fs::exists(r15a / "M-00001-of-00002.gguf", ec) &&
                  fs::exists(r15a / "M-00002-of-00002.gguf", ec),
              "r15-p0-1: Windows `vx rm m` AND `vx rm M` BOTH refused when valid m.fitq collides with M split GGUF");
        check(vx::serve::remove_cached_serve_model("m.fitq", rid, rerr, r15a) &&
                  rid == "m.fitq" && !fs::exists(r15a / "m.fitq", ec) &&
                  fs::exists(r15a / "M-00001-of-00002.gguf", ec) &&
                  fs::exists(r15a / "M-00002-of-00002.gguf", ec),
              "r15-p0-1: explicit `vx rm m.fitq` deletes ONLY m.fitq and preserves M split shards");
#else
        check(l15a.size() == 2, "r15-p0-1: POSIX valid m.fitq + M split both listed cleanly");
#endif
        fs::remove_all(r15a, ec);
      }

      // 18b. R15 P0-2: Existing-but-corrupted manifest subpath `ds/weights/core.gguf` (Git LFS pointer AND 0-byte!)
      //      MUST disambiguate `ds/core.fitq` AND refuse `vx rm ds/core`!
      for (int kind = 0; kind < 2; ++kind) {
        const fs::path r15b = fs::temp_directory_path() / ("vx_codex_r15_p02_corrupt_subpath_" + std::to_string(kind));
        fs::remove_all(r15b, ec);
        const fs::path ds_b = r15b / "ds";
        fs::create_directories(ds_b / "weights", ec);
        std::ofstream(ds_b / "manifest.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","core":"weights/core.gguf"})";
        std::ofstream(ds_b / "core.fitq", std::ios::binary) << "VALID_PARENT_FITQ";
        std::ofstream(ds_b / "weights" / "core.fitq", std::ios::binary) << "VALID_CHILD_FITQ";
        if (kind == 0) {
          std::ofstream(ds_b / "weights" / "core.gguf", std::ios::binary)
              << "version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 12345\n";
        } else {
          std::ofstream(ds_b / "weights" / "core.gguf", std::ios::binary);  // 0-byte
        }
        const auto l15b = vx::serve::list_cached_serve_models({}, r15b);
        const bool has_par = std::any_of(l15b.begin(), l15b.end(), [](const auto& m) { return m.id == "ds/core.fitq"; });
        const bool has_sub = std::any_of(l15b.begin(), l15b.end(), [](const auto& m) { return m.id == "ds/weights/core.fitq"; });
        const bool has_bare = std::any_of(l15b.begin(), l15b.end(), [](const auto& m) {
          return m.id == "ds/core" || m.id == "ds/weights/core";
        });
        check(has_par && has_sub && !has_bare,
              kind == 0 ? "r15-p0-2a: existing LFS subpath weights/core.gguf disambiguates BOTH ds/core.fitq and ds/weights/core.fitq"
                        : "r15-p0-2b: existing 0-byte subpath weights/core.gguf disambiguates BOTH ds/core.fitq and ds/weights/core.fitq");
        check(!vx::serve::remove_cached_serve_model("ds/core", rid, rerr, r15b) &&
                  !vx::serve::remove_cached_serve_model("ds/weights/core", rid, rerr, r15b) &&
                  !vx::serve::remove_cached_serve_model("core", rid, rerr, r15b) &&
                  fs::exists(ds_b / "core.fitq", ec) &&
                  fs::exists(ds_b / "weights" / "core.fitq", ec),
              kind == 0 ? "r15-p0-2a: `vx rm ds/core` refused when weights/core.gguf is LFS pointer"
                        : "r15-p0-2b: `vx rm ds/core` refused when weights/core.gguf is 0-byte");
        fs::remove_all(r15b, ec);
      }

      // 18c. R15 P0-3: Sibling `A/` WITHOUT `config.json` (ONLY `model.safetensors.index.json` + `link_b -> B`)
      //      MUST protect `B/shared.safetensors` from `vx rm B`!
      {
        const fs::path r15c = fs::temp_directory_path() / "vx_codex_r15_p03_sibling_nocfg_st_index";
        fs::remove_all(r15c, ec);
        const fs::path cache_c = r15c / "cache";
        const fs::path dir_a = cache_c / "A";
        const fs::path dir_b = cache_c / "B";
        fs::create_directories(dir_a, ec);
        fs::create_directories(dir_b, ec);
        std::ofstream(dir_b / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41","engram_layer_ids":[2]})";
        std::ofstream(dir_b / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"shared.safetensors"}})";
        write_min_safetensors(dir_b / "shared.safetensors",
                              R"({"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})", 16);
        // Note: `A/` intentionally has NO `config.json`, NO `manifest.json`, NO `.vxds`!
        std::ofstream(dir_a / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"link_b/shared.safetensors"}})";
        const fs::path link_b = dir_a / "link_b";
        bool link_ok = false;
#if defined(_WIN32)
        {
          const std::string cmd = "cmd /C mklink /J \"" + link_b.string() + "\" \"" + dir_b.string() + "\" >NUL 2>&1";
          link_ok = (std::system(cmd.c_str()) == 0);
        }
#else
        {
          std::error_code le;
          fs::create_directory_symlink(dir_b, link_b, le);
          link_ok = !le;
        }
#endif
        check(link_ok, "r15-p0-3: created config-less sibling junction/symlink A/link_b -> B");
        if (link_ok) {
          check(!vx::serve::remove_cached_serve_model("B", rid, rerr, cache_c) &&
                    fs::exists(dir_b / "shared.safetensors", ec) &&
                    fs::exists(dir_b / "config.json", ec),
                "r15-p0-3: `vx rm B` refuses when config-less sibling A/model.safetensors.index.json references B/shared.safetensors via link");
        }
        fs::remove(link_b, ec);
        fs::remove_all(r15c, ec);
      }

      // 18d. R15 P0-4: Mixed GGUF/VXDS dir `Models/` (`manifest.json` core=`A.gguf`, `A.gguf`, `A-Engram.gguf`,
      //      plus separate `legacy.vxds`, `legacy.vxengram`, `tokenizer.json`) -> `vx rm Models` deletes ONLY the
      //      selected GGUF bundle and NEVER deletes `legacy.vxds`, `legacy.vxengram`, or shared `tokenizer.json`!
      {
        const fs::path r15d = fs::temp_directory_path() / "vx_codex_r15_p04_mixed_gguf_preserves_vxds";
        fs::remove_all(r15d, ec);
        const fs::path mod_d = r15d / "Models";
        fs::create_directories(mod_d, ec);
        std::ofstream(mod_d / "manifest.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","version":1,"core":"A.gguf"})";
        write_synth_gguf6(mod_d / "A.gguf", {{"general.architecture", "deepseek_v41"}});
        write_synth_gguf6(mod_d / "A-Engram.gguf", {{"general.architecture", "deepseek_v41_engram"}});
        std::ofstream(mod_d / "legacy.vxds", std::ios::binary) << "KEEP_LEGACY_VXDS";
        std::ofstream(mod_d / "legacy.vxengram", std::ios::binary) << "KEEP_LEGACY_VXENGRAM";
        std::ofstream(mod_d / "tokenizer.json", std::ios::binary) << R"({"version":"1.0"})";
        check(vx::serve::remove_cached_serve_model("Models", rid, rerr, r15d) &&
                  rid == "Models" &&
                  !fs::exists(mod_d / "manifest.json", ec) &&
                  !fs::exists(mod_d / "A.gguf", ec) &&
                  !fs::exists(mod_d / "A-Engram.gguf", ec) &&
                  fs::exists(mod_d / "legacy.vxds", ec) &&
                  fs::exists(mod_d / "legacy.vxengram", ec) &&
                  fs::exists(mod_d / "tokenizer.json", ec),
              "r15-p0-4: `vx rm Models` deletes selected GGUF bundle and preserves unrelated legacy.vxds, legacy.vxengram, and tokenizer.json");
        fs::remove_all(r15d, ec);
      }

      // 18e. R15 P1-1: Missing manifest split subpath `weights/core-00001-of-00002.gguf` + `ds/core.fitq` ->
      //      `vx list` shows `ds/core.fitq` (NOT `ds/core`!), `vx rm ds/core` refuses, `vx rm ds/core.fitq` succeeds!
      {
        const fs::path r15e = fs::temp_directory_path() / "vx_codex_r15_p11_missing_split_subpath_fitq";
        fs::remove_all(r15e, ec);
        const fs::path ds_e = r15e / "ds";
        fs::create_directories(ds_e / "weights", ec);
        std::ofstream(ds_e / "manifest.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","core":"weights/core-00001-of-00002.gguf"})";
        std::ofstream(ds_e / "core.fitq", std::ios::binary) << "VALID_PARENT_FITQ_P11";
        std::ofstream(ds_e / "weights" / "core.fitq", std::ios::binary) << "VALID_CHILD_FITQ_P11";
        const auto l15e = vx::serve::list_cached_serve_models({}, r15e);
        const bool has_par = std::any_of(l15e.begin(), l15e.end(), [](const auto& m) { return m.id == "ds/core.fitq"; });
        const bool has_sub = std::any_of(l15e.begin(), l15e.end(), [](const auto& m) { return m.id == "ds/weights/core.fitq"; });
        const bool has_bare = std::any_of(l15e.begin(), l15e.end(), [](const auto& m) {
          return m.id == "ds/core" || m.id == "ds/weights/core";
        });
        check(has_par && has_sub && !has_bare,
              "r15-p1-1: missing split subpath weights/core-00001-of-00002.gguf disambiguates ds/core.fitq & ds/weights/core.fitq in vx list");
        check(!vx::serve::remove_cached_serve_model("ds/core", rid, rerr, r15e) &&
                  !vx::serve::remove_cached_serve_model("ds/weights/core", rid, rerr, r15e) &&
                  fs::exists(ds_e / "core.fitq", ec) &&
                  fs::exists(ds_e / "weights" / "core.fitq", ec),
              "r15-p1-1: `vx rm ds/core` and `ds/weights/core` refused when split subpath is missing");
        check(vx::serve::remove_cached_serve_model("ds/core.fitq", rid, rerr, r15e) &&
                  rid == "ds/core.fitq" && !fs::exists(ds_e / "core.fitq", ec) &&
                  fs::exists(ds_e / "weights" / "core.fitq", ec),
              "r15-p1-1: explicit `vx rm ds/core.fitq` (matching vx list ID) succeeds cleanly");
        fs::remove_all(r15e, ec);
      }

      // ---- 19. Codex Round 16 Regression Tests (unconditional in BOTH CX_ENABLE_DS41=ON and OFF!) ----
      // 19a. R16 P0-1: Same-directory alternate SafeTensors index (`B/model.alt.safetensors.index.json`) sharing
      //      `shared.safetensors` with `B/model.safetensors.index.json` MUST block `vx rm B`!
      {
        const fs::path r16a = fs::temp_directory_path() / "vx_codex_r16_p01_same_dir_alt_idx";
        fs::remove_all(r16a, ec);
        const fs::path dir_b = r16a / "B";
        fs::create_directories(dir_b, ec);
        std::ofstream(dir_b / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41"})";
        std::ofstream(dir_b / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"shared.safetensors"}})";
        std::ofstream(dir_b / "model.alt.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"shared.safetensors"}})";
        write_min_safetensors(dir_b / "shared.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        check(!vx::serve::remove_cached_serve_model("B", rid, rerr, r16a) &&
                  fs::exists(dir_b / "shared.safetensors", ec) &&
                  fs::exists(dir_b / "model.alt.safetensors.index.json", ec),
              "r16-p0-1: `vx rm B` refuses when same-dir model.alt.safetensors.index.json also references shared.safetensors");
        fs::remove_all(r16a, ec);
      }

      // 19b. R16 P0-2: Config-less subdir `weights/` containing an auxiliary `adapter_model.safetensors.index.json`
      //      AND `model.safetensors` (without default `model.safetensors.index.json`) MUST still protect
      //      `weights/model.safetensors` from parent `vx rm ds`!
      {
        const fs::path r16b = fs::temp_directory_path() / "vx_codex_r16_p02_aux_sub_idx";
        fs::remove_all(r16b, ec);
        const fs::path d_par = r16b / "ds";
        const fs::path d_sub = d_par / "weights";
        fs::create_directories(d_sub, ec);
        std::ofstream(d_par / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41"})";
        std::ofstream(d_par / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"weights/model.safetensors"}})";
        write_min_safetensors(d_sub / "model.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        std::ofstream(d_sub / "adapter_model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"a":"adapter.safetensors"}})";
        write_min_safetensors(d_sub / "adapter.safetensors",
                              R"({"a":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        check(!vx::serve::remove_cached_serve_model("ds", rid, rerr, r16b) &&
                  fs::exists(d_sub / "model.safetensors", ec) &&
                  fs::exists(d_sub / "adapter.safetensors", ec),
              "r16-p0-2: auxiliary adapter_model.safetensors.index.json in weights/ does NOT disable weights/model.safetensors protection");
        fs::remove_all(r16b, ec);
      }

      // 19c. R16 P0-3: Config-less sibling `A/model.safetensors.index.json` referencing `../B/shared.safetensors`
      //      (in-cache relative path) OR escaping `../../outside.safetensors` MUST block `vx rm B` (fail-closed)!
      {
        const fs::path r16c = fs::temp_directory_path() / "vx_codex_r16_p03_dotdot_st_ref";
        fs::remove_all(r16c, ec);
        const fs::path cache_c = r16c / "cache";
        const fs::path dir_a = cache_c / "A";
        const fs::path dir_b = cache_c / "B";
        fs::create_directories(dir_a, ec);
        fs::create_directories(dir_b, ec);
        write_min_safetensors(r16c / "outside.safetensors",
                              R"({"o":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        std::ofstream(dir_b / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41"})";
        std::ofstream(dir_b / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"shared.safetensors"}})";
        write_min_safetensors(dir_b / "shared.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        // Case (1): In-cache relative `../B/shared.safetensors`
        std::ofstream(dir_a / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"../B/shared.safetensors"}})";
        check(!vx::serve::remove_cached_serve_model("B", rid, rerr, cache_c) &&
                  fs::exists(dir_b / "shared.safetensors", ec),
              "r16-p0-3a: `vx rm B` refuses when sibling A/model.safetensors.index.json references ../B/shared.safetensors");
        // Case (2): Escaping `../../outside.safetensors` -> fail-closed refusal!
        std::ofstream(dir_a / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"../../outside.safetensors"}})";
        check(!vx::serve::remove_cached_serve_model("B", rid, rerr, cache_c) &&
                  fs::exists(dir_b / "shared.safetensors", ec) &&
                  fs::exists(r16c / "outside.safetensors", ec),
              "r16-p0-3b: `vx rm B` fails closed when sibling A/model.safetensors.index.json references escaping ../../outside.safetensors");
        fs::remove_all(r16c, ec);
      }

      // 19d. R16 P0-4: Config-less dir with DS41 `manifest.json` + valid SafeTensors index/shard + unrelated
      //      `legacy.vxds` & `legacy.vxengram`:
      //      (a) With explicit `core: "model.safetensors.index.json"` -> deletes ONLY SafeTensors + manifest,
      //          NEVER deleting `legacy.vxds` or `legacy.vxengram`!
      //      (b) Without manifest SafeTensors ownership ref -> REFUSES deletion (NEVER falls through to VXDS)!
      {
        const fs::path r16d = fs::temp_directory_path() / "vx_codex_r16_p04_st_vs_vxds_nocfg";
        fs::remove_all(r16d, ec);
        // Case (a): manifest explicitly declares `core: "model.safetensors.index.json"`
        const fs::path d_exp = r16d / "ds_explicit";
        fs::create_directories(d_exp, ec);
        std::ofstream(d_exp / "manifest.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","core":"model.safetensors.index.json"})";
        std::ofstream(d_exp / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"model-00001-of-00001.safetensors"}})";
        write_min_safetensors(d_exp / "model-00001-of-00001.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        std::ofstream(d_exp / "legacy.vxds", std::ios::binary) << "KEEP_LEGACY_VXDS_19D";
        std::ofstream(d_exp / "legacy.vxengram", std::ios::binary) << "KEEP_LEGACY_ENGRAM_19D";
        check(vx::serve::remove_cached_serve_model("ds_explicit", rid, rerr, r16d) &&
                  !fs::exists(d_exp / "manifest.json", ec) &&
                  !fs::exists(d_exp / "model.safetensors.index.json", ec) &&
                  !fs::exists(d_exp / "model-00001-of-00001.safetensors", ec) &&
                  fs::exists(d_exp / "legacy.vxds", ec) &&
                  fs::exists(d_exp / "legacy.vxengram", ec),
              "r16-p0-4a: config-less manifest core=model.safetensors.index.json deletes ONLY SafeTensors+manifest and preserves legacy.vxds/vxengram");

        // Case (b): manifest does NOT reference SafeTensors, NO config.json -> loader still picks RawSafetensors
        //           over VXDS, ownership is unproven -> REFUSES deletion preserving ALL files!
        const fs::path d_unp = r16d / "ds_unproven";
        fs::create_directories(d_unp, ec);
        std::ofstream(d_unp / "manifest.json", std::ios::binary) << R"({"model_type":"deepseek_v41","version":1})";
        std::ofstream(d_unp / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"model-00001-of-00001.safetensors"}})";
        write_min_safetensors(d_unp / "model-00001-of-00001.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        std::ofstream(d_unp / "legacy.vxds", std::ios::binary) << "KEEP_LEGACY_VXDS_UNP";
        std::ofstream(d_unp / "legacy.vxengram", std::ios::binary) << "KEEP_LEGACY_ENGRAM_UNP";
        check(!vx::serve::remove_cached_serve_model("ds_unproven", rid, rerr, r16d) &&
                  fs::exists(d_unp / "manifest.json", ec) &&
                  fs::exists(d_unp / "model.safetensors.index.json", ec) &&
                  fs::exists(d_unp / "model-00001-of-00001.safetensors", ec) &&
                  fs::exists(d_unp / "legacy.vxds", ec) &&
                  fs::exists(d_unp / "legacy.vxengram", ec),
              "r16-p0-4b: config-less unproven RawSafetensors + legacy.vxds refuses deletion rather than deleting VXDS");
        fs::remove_all(r16d, ec);
      }

      // 19e. R16 P1-1: Cache root `m.fitq` + DIFFERENT subdir `org/M-00001-of-00002.gguf` & `org/M-00002-of-00002.gguf`
      //      -> `vx list` shows `m` AND `vx rm m` SUCCEEDS deleting ONLY root `m.fitq` (leaving `org/M-*` intact)!
      {
        const fs::path r16e = fs::temp_directory_path() / "vx_codex_r16_p11_cross_dir_split_id";
        fs::remove_all(r16e, ec);
        fs::create_directories(r16e / "org", ec);
        std::ofstream(r16e / "m.fitq", std::ios::binary) << "VALID_ROOT_FITQ_19E";
        write_synth_gguf6(r16e / "org" / "M-00001-of-00002.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf6(r16e / "org" / "M-00002-of-00002.gguf", {});
        const auto l16e = vx::serve::list_cached_serve_models({}, r16e);
        const bool has_m = std::any_of(l16e.begin(), l16e.end(), [](const auto& m) { return m.id == "m"; });
        const bool has_org_m = std::any_of(l16e.begin(), l16e.end(),
                                           [](const auto& m) { return m.id == "org/M-00001-of-00002"; });
        check(has_m && has_org_m,
              "r16-p1-1: root m.fitq + subdir org/M-00001-of-00002.gguf lists root as exact ID `m`");
        check(vx::serve::remove_cached_serve_model("m", rid, rerr, r16e) &&
                  rid == "m" && !fs::exists(r16e / "m.fitq", ec) &&
                  fs::exists(r16e / "org" / "M-00001-of-00002.gguf", ec) &&
                  fs::exists(r16e / "org" / "M-00002-of-00002.gguf", ec),
              "r16-p1-1: `vx rm m` succeeds on exact root ID `m` despite org/M-00001-of-00002.gguf in another subdir");
        fs::remove_all(r16e, ec);
      }

      // ---- 20. Codex Round 17 Regression Tests (unconditional in BOTH CX_ENABLE_DS41=ON and OFF!) ----
      // 20a. R17 P0-1: Symlinked SafeTensors index (`A/model.safetensors.index.json -> ../B/model.safetensors.index.json`)
      //      MUST NOT be skipped as `B`'s own index by dereferenced `canon_file_key()` — `vx rm B` MUST refuse!
      {
        const fs::path r17a = fs::temp_directory_path() / "vx_codex_r17_p01_symlink_idx";
        fs::remove_all(r17a, ec);
        const fs::path dir_a = r17a / "A";
        const fs::path dir_b = r17a / "B";
        fs::create_directories(dir_a, ec);
        fs::create_directories(dir_b, ec);
        std::ofstream(dir_b / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41"})";
        std::ofstream(dir_b / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"shared.safetensors"}})";
        write_min_safetensors(dir_b / "shared.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        write_min_safetensors(dir_a / "shared.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        std::error_code lec;
        fs::create_symlink(fs::path("..") / "B" / "model.safetensors.index.json",
                           dir_a / "model.safetensors.index.json", lec);
        if (!lec) {
          check(!vx::serve::remove_cached_serve_model("B", rid, rerr, r17a) &&
                    fs::exists(dir_b / "model.safetensors.index.json", ec) &&
                    fs::exists(dir_b / "shared.safetensors", ec),
                "r17-p0-1: `vx rm B` refuses when sibling A/model.safetensors.index.json symlinks to B/model.safetensors.index.json");
        } else {
          // Do NOT mask missing Windows file-symlink privilege with a synthetic passing check; log explicit skip.
          std::cerr << "[SKIP] r17-p0-1: file symlink privilege unavailable (" << lec.message() << ")\n";
        }
        fs::remove_all(r17a, ec);
      }

      // 20b. R17 P0-2: DS41 directory `cache/ds/core.vxds` coexisting with same-parent split GGUF
      //      `cache/ds-00001-of-00002.gguf` + `cache/ds-00002-of-00002.gguf` -> `vx rm ds` MUST refuse!
      {
        const fs::path r17b = fs::temp_directory_path() / "vx_codex_r17_p02_ds41_dir_split_collision";
        fs::remove_all(r17b, ec);
        const fs::path d_ds = r17b / "ds";
        fs::create_directories(d_ds, ec);
        std::ofstream(d_ds / "core.vxds", std::ios::binary) << "DS41_CORE_17B";
        write_synth_gguf6(r17b / "ds-00001-of-00002.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf6(r17b / "ds-00002-of-00002.gguf", {});
        check(!vx::serve::remove_cached_serve_model("ds", rid, rerr, r17b) &&
                  fs::exists(d_ds / "core.vxds", ec) &&
                  fs::exists(r17b / "ds-00001-of-00002.gguf", ec),
              "r17-p0-2: `vx rm ds` refuses when DS41 dir `ds/` collides with same-parent split GGUF `ds-00001-of-00002.gguf`");
        check(vx::serve::remove_cached_serve_model("ds-00001-of-00002", rid, rerr, r17b) &&
                  !fs::exists(r17b / "ds-00001-of-00002.gguf", ec) &&
                  !fs::exists(r17b / "ds-00002-of-00002.gguf", ec) &&
                  fs::exists(d_ds / "core.vxds", ec),
              "r17-p0-2: explicit `vx rm ds-00001-of-00002` removes only the split GGUF preserving ds/core.vxds");
        check(vx::serve::remove_cached_serve_model("ds", rid, rerr, r17b) &&
                  !fs::exists(d_ds / "core.vxds", ec),
              "r17-p0-2: `vx rm ds` succeeds once colliding split GGUF is removed");
        fs::remove_all(r17b, ec);
      }

      // 20c. R17 P0-3 + P0-4: Manifest referencing a distinct SafeTensors file (`other.safetensors`, or on POSIX
      //      `Model.safetensors` alongside `model.safetensors`) MUST NOT grant ownership over `model.safetensors`!
      {
        const fs::path r17c = fs::temp_directory_path() / "vx_codex_r17_p03_p04_st_identity";
        fs::remove_all(r17c, ec);
        const fs::path d_id = r17c / "ds";
        fs::create_directories(d_id, ec);
        std::ofstream(d_id / "manifest.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","core":"other.safetensors"})";
        write_min_safetensors(d_id / "other.safetensors",
                              R"({"o":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        write_min_safetensors(d_id / "model.safetensors",
                              R"({"m":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        check(!vx::serve::remove_cached_serve_model("ds", rid, rerr, r17c) &&
                  fs::exists(d_id / "other.safetensors", ec) &&
                  fs::exists(d_id / "model.safetensors", ec),
              "r17-p0-4: manifest core=other.safetensors does NOT grant ownership over distinct model.safetensors");
#if !defined(_WIN32)
        // Case-sensitive POSIX exact check: `Model.safetensors` vs `model.safetensors` AND `Model.safetensors.index.json`
        const fs::path d_cs = r17c / "ds_case";
        fs::create_directories(d_cs, ec);
        std::ofstream(d_cs / "manifest.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","core":"Model.safetensors"})";
        write_min_safetensors(d_cs / "Model.safetensors",
                              R"({"M":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        write_min_safetensors(d_cs / "model.safetensors",
                              R"({"m":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        check(!vx::serve::remove_cached_serve_model("ds_case", rid, rerr, r17c) &&
                  fs::exists(d_cs / "Model.safetensors", ec) &&
                  fs::exists(d_cs / "model.safetensors", ec),
              "r17-p0-4 (POSIX): manifest core=Model.safetensors refuses deletion preserving both Model.safetensors and model.safetensors");
        const fs::path d_par = r17c / "ds_p03";
        const fs::path d_sub = d_par / "weights";
        fs::create_directories(d_sub, ec);
        std::ofstream(d_par / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41"})";
        std::ofstream(d_par / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"weights/model.safetensors"}})";
        write_min_safetensors(d_sub / "model.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        std::ofstream(d_sub / "Model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"a":"adapter.safetensors"}})";
        write_min_safetensors(d_sub / "adapter.safetensors",
                              R"({"a":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        check(!vx::serve::remove_cached_serve_model("ds_p03", rid, rerr, r17c) &&
                  fs::exists(d_sub / "model.safetensors", ec),
              "r17-p0-3 (POSIX): uppercase Model.safetensors.index.json does NOT disable weights/model.safetensors protection");
#endif
        fs::remove_all(r17c, ec);
      }

      // 20d. R17 P1-1: Standalone `ds41_manifest.json` + `model.safetensors` + `tokenizer.json` (NO config.json,
      //      NO manifest.json, NO .vxds/.gguf) MUST be recognized identically by discovery (`vx list`), shared
      //      structural helper, AND actual serving `is_deepseek_v41_model_path()` / `resolve_deepseek_v41_paths()`!
      {
        const fs::path r17d = fs::temp_directory_path() / "vx_codex_r17_p11_ds41_manifest_serve_parity";
        fs::remove_all(r17d, ec);
        const fs::path d_m = r17d / "ds";
        fs::create_directories(d_m, ec);
        std::ofstream(d_m / "ds41_manifest.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","core":"model.safetensors"})";
        write_min_safetensors(d_m / "model.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        std::ofstream(d_m / "tokenizer.json", std::ios::binary) << R"({"version":"1.0"})";
        const auto l17d = vx::serve::list_cached_serve_models({}, r17d);
        const bool listed_ds = std::any_of(l17d.begin(), l17d.end(),
                                           [](const auto& m) { return m.id == "ds" && m.bundle.is_ds41_dir; });
        check(listed_ds && vx::ds41::sidecar::dir_has_verified_ds41_manifest(d_m),
              "r17-p1-1: ds41_manifest.json + model.safetensors discovered as DS41 bundle in vx list");
#if defined(CX_ENABLE_DS41)
        check(vx::ds41::is_deepseek_v41_model_path(d_m) &&
                  vx::ds41::is_deepseek_v41_model_path(d_m / "ds41_manifest.json"),
              "r17-p1-1: serving is_deepseek_v41_model_path() matches discovery for ds41_manifest.json-only SafeTensors dir");
        vx::ds41::ResolvedDs41Paths rp17;
        std::string rerr17;
        const vx::ds41::ResolveDs41Options core_only{/*discover_dspark=*/false, /*discover_engram=*/false,
                                                     /*discover_vision=*/false};
        check(vx::ds41::resolve_deepseek_v41_paths(d_m, &rp17, &rerr17, core_only) &&
                  rp17.format == vx::ds41::SourceFormat::RawSafetensors &&
                  rp17.core_paths.size() == 1 &&
                  rp17.core_paths[0].filename() == "model.safetensors" &&
                  fs::is_regular_file(rp17.tokenizer_path / "tokenizer.json", ec),
              "r17-p1-1: serving resolve_deepseek_v41_paths() routes ds41_manifest.json dir to RawSafetensors + tokenizer");
#endif
        // Also verify a non-DS41 ds41_manifest.json is rejected structurally by BOTH!
        const fs::path d_bad17 = r17d / "not_ds";
        fs::create_directories(d_bad17, ec);
        std::ofstream(d_bad17 / "ds41_manifest.json", std::ios::binary)
            << R"({"model_type":"qwen35moe","notes":"mentions deepseek_v41 in notes only"})";
        write_min_safetensors(d_bad17 / "model.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        check(!vx::ds41::sidecar::dir_has_verified_ds41_manifest(d_bad17),
              "r17-p1-1: structural manifest check rejects non-DS41 model_type even when notes mention deepseek_v41");
#if defined(CX_ENABLE_DS41)
        check(!vx::ds41::is_deepseek_v41_model_path(d_bad17),
              "r17-p1-1: serving is_deepseek_v41_model_path() rejects non-DS41 ds41_manifest.json structurally");
#endif
        fs::remove_all(r17d, ec);
      }

      // ---- 21. Codex Round 18 Regression Tests (unconditional in BOTH CX_ENABLE_DS41=ON and OFF!) ----
      // 21a. R18 P0-2: Nested `cache/org/{ds/core.vxds, ds-00001-of-00002.gguf, ds-00002-of-00002.gguf}` ->
      //      BOTH `vx rm org/ds` AND case-varied `vx rm org/DS` MUST refuse (preserving `ds/core.vxds`)!
      {
        const fs::path r18a = fs::temp_directory_path() / "vx_codex_r18_p02_nested_ds_ci_collision";
        fs::remove_all(r18a, ec);
        const fs::path d_org_ds = r18a / "org" / "ds";
        fs::create_directories(d_org_ds, ec);
        std::ofstream(d_org_ds / "core.vxds", std::ios::binary) << "DS41_NESTED_CORE_18A";
        write_synth_gguf6(r18a / "org" / "ds-00001-of-00002.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf6(r18a / "org" / "ds-00002-of-00002.gguf", {});
        check(!vx::serve::remove_cached_serve_model("org/ds", rid, rerr, r18a) &&
                  !vx::serve::remove_cached_serve_model("org/DS", rid, rerr, r18a) &&
                  fs::exists(d_org_ds / "core.vxds", ec) &&
                  fs::exists(r18a / "org" / "ds-00001-of-00002.gguf", ec),
              "r18-p0-2: BOTH `vx rm org/ds` AND `vx rm org/DS` refuse when nested DS41 dir collides with split GGUF");
        check(vx::serve::remove_cached_serve_model("org/ds-00001-of-00002", rid, rerr, r18a) &&
                  !fs::exists(r18a / "org" / "ds-00001-of-00002.gguf", ec) &&
                  fs::exists(d_org_ds / "core.vxds", ec),
              "r18-p0-2: explicit `vx rm org/ds-00001-of-00002` deletes only split GGUF preserving org/ds/core.vxds");
        check(vx::serve::remove_cached_serve_model("org/DS", rid, rerr, r18a) &&
                  !fs::exists(d_org_ds / "core.vxds", ec),
              "r18-p0-2: `vx rm org/DS` succeeds cleanly once colliding split GGUF is removed");
        fs::remove_all(r18a, ec);
      }

      // 21b. R18 P0-3: Legacy DS41 model_type aliases (`ds41`, `deepseek-v4`, `deepseek-v4.1`) recognized
      //      identically by discovery, manifest validator, AND serving `is_deepseek_v41_model_path()`,
      //      NEVER letting `vx rm ds` fall through to alias-delete `backup/ds.gguf`!
      {
        const fs::path r18b = fs::temp_directory_path() / "vx_codex_r18_p03_legacy_ds41_aliases";
        fs::remove_all(r18b, ec);
        for (const char* alias_mt : {"ds41", "deepseek-v4", "deepseek-v4.1"}) {
          const fs::path sub_case = r18b / alias_mt;
          const fs::path d_ds = sub_case / "ds";
          const fs::path d_bak = sub_case / "backup";
          fs::create_directories(d_ds, ec);
          fs::create_directories(d_bak, ec);
          std::ofstream(d_ds / "manifest.json", std::ios::binary)
              << R"({"model_type":")" << alias_mt << R"(","core":"model.safetensors"})";
          write_min_safetensors(d_ds / "model.safetensors",
                                R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
          std::ofstream(d_ds / "tokenizer.json", std::ios::binary) << R"({"version":"1.0"})";
          write_synth_gguf6(d_bak / "ds.gguf", {{"general.architecture", "qwen35moe"}});
          const auto l18b = vx::serve::list_cached_serve_models({}, sub_case);
          const bool saw_ds = std::any_of(l18b.begin(), l18b.end(),
                                          [](const auto& m) { return m.id == "ds" && m.bundle.is_ds41_dir; });
          const std::string m_disc = std::string("r18-p0-3: legacy alias '") + alias_mt + "' discovered as DS41 bundle";
          check(saw_ds && vx::ds41::sidecar::dir_has_verified_ds41_manifest(d_ds), m_disc.c_str());
#if defined(CX_ENABLE_DS41)
          const std::string m_srv =
              std::string("r18-p0-3: serving is_deepseek_v41_model_path() recognizes legacy alias '") + alias_mt + "'";
          check(vx::ds41::is_deepseek_v41_model_path(d_ds), m_srv.c_str());
#endif
          const std::string m_rm =
              std::string("r18-p0-3: `vx rm ds` deletes DS41 bundle '") + alias_mt + "' and NEVER touches backup/ds.gguf";
          check(vx::serve::remove_cached_serve_model("ds", rid, rerr, sub_case) &&
                    rid == "ds" && !fs::exists(d_ds / "model.safetensors", ec) &&
                    fs::exists(d_bak / "ds.gguf", ec),
                m_rm.c_str());
        }
        fs::remove_all(r18b, ec);
      }

      // 21c. R18 P0-4: Truncated DS41 `manifest.json` (`{"model_type":"deepseek_v41","core":"missing.gguf",`)
      //      MUST fail full-JSON validation, mark `ds` Invalid/blocked, and refuse `vx rm ds` preserving `other.gguf`!
      {
        const fs::path r18c = fs::temp_directory_path() / "vx_codex_r18_p04_truncated_manifest";
        fs::remove_all(r18c, ec);
        const fs::path d_ds = r18c / "ds";
        const fs::path d_bak = r18c / "backup";
        fs::create_directories(d_ds, ec);
        fs::create_directories(d_bak, ec);
        std::ofstream(d_ds / "manifest.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","core":"missing.gguf",)";
        write_synth_gguf6(d_ds / "other.gguf", {{"general.architecture", "deepseek_v41"}});
        write_synth_gguf6(d_bak / "ds.gguf", {{"general.architecture", "qwen35moe"}});
        check(!vx::ds41::sidecar::is_verified_ds41_manifest_file(d_ds / "manifest.json") &&
                  vx::ds41::sidecar::dir_has_corrupt_ds41_manifest(d_ds),
              "r18-p0-4: truncated DS41 manifest.json rejected by full-JSON validator and flagged CorruptDs41");
        const auto l18c = vx::serve::list_cached_serve_models({}, r18c);
        const bool listed_ds_dir = std::any_of(l18c.begin(), l18c.end(),
                                               [](const auto& m) { return m.id == "ds" && m.bundle.is_ds41_dir; });
        check(!listed_ds_dir, "r18-p0-4: directory with truncated DS41 manifest.json is NOT registered as runnable `ds`");
        check(!vx::serve::remove_cached_serve_model("ds", rid, rerr, r18c) &&
                  fs::exists(d_ds / "other.gguf", ec) &&
                  fs::exists(d_bak / "ds.gguf", ec),
              "r18-p0-4: `vx rm ds` refuses on truncated manifest preserving both ds/other.gguf and backup/ds.gguf");
        fs::remove_all(r18c, ec);
      }

      // 21d. R18 P1-1: Overlapping search roots (`--cache-dir cache --models-dir cache/org`) containing ONE model
      //      `cache/org/m.gguf` MUST deduplicate stem reservations so `vx rm org/m` succeeds cleanly!
      {
        const fs::path r18d = fs::temp_directory_path() / "vx_codex_r18_p11_overlapping_roots";
        fs::remove_all(r18d, ec);
        fs::create_directories(r18d / "org", ec);
        write_synth_gguf6(r18d / "org" / "m.gguf", {{"general.architecture", "qwen35moe"}});
        const std::vector<fs::path> overlap_extra = {r18d / "org"};
        const auto l18d = vx::serve::list_cached_serve_models(overlap_extra, r18d);
        check(l18d.size() == 1 && l18d[0].id == "org/m",
              "r18-p1-1: overlapping --cache-dir cache + --models-dir cache/org lists org/m exactly once");
        check(vx::serve::remove_cached_serve_model("org/m", rid, rerr, r18d, overlap_extra) &&
                  rid == "org/m" && !fs::exists(r18d / "org" / "m.gguf", ec),
              "r18-p1-1: `vx rm org/m` succeeds cleanly with overlapping --models-dir cache/org (no double count)");
        fs::remove_all(r18d, ec);
      }

      // 21e. R18 P1-2: `cache/m.fitq` + child DS41 dir `cache/m/core.vxds` -> Phase-1 complete reservation ensures
      //      `vx list` disambiguates `m.fitq` (NOT `m`!) and both exact listed IDs (`m.fitq` & `m-2`) delete cleanly!
      {
        const fs::path r18e = fs::temp_directory_path() / "vx_codex_r18_p12_fitq_vs_ds41_dir";
        fs::remove_all(r18e, ec);
        fs::create_directories(r18e / "m", ec);
        std::ofstream(r18e / "m.fitq", std::ios::binary) << "VALID_FITQ_18E";
        std::ofstream(r18e / "m" / "core.vxds", std::ios::binary) << "VALID_DS41_18E";
        const auto l18e = vx::serve::list_cached_serve_models({}, r18e);
        const bool has_m_fitq = std::any_of(l18e.begin(), l18e.end(), [](const auto& m) { return m.id == "m.fitq"; });
        const bool has_bare_m = std::any_of(l18e.begin(), l18e.end(), [](const auto& m) { return m.id == "m"; });
        const bool has_m_2 = std::any_of(l18e.begin(), l18e.end(), [](const auto& m) { return m.id == "m-2"; });
        check(has_m_fitq && !has_bare_m && has_m_2,
              "r18-p1-2: cache/m.fitq + cache/m/core.vxds disambiguates m.fitq & m-2 in vx list (never bare `m`)");
        check(!vx::serve::remove_cached_serve_model("m", rid, rerr, r18e) &&
                  fs::exists(r18e / "m.fitq", ec) && fs::exists(r18e / "m" / "core.vxds", ec),
              "r18-p1-2: ambiguous bare `vx rm m` refused preserving both m.fitq and m/core.vxds");
        check(vx::serve::remove_cached_serve_model("m.fitq", rid, rerr, r18e) &&
                  rid == "m.fitq" && !fs::exists(r18e / "m.fitq", ec) &&
                  fs::exists(r18e / "m" / "core.vxds", ec),
              "r18-p1-2: explicit `vx rm m.fitq` (exact vx list ID) deletes ONLY m.fitq");
        check(vx::serve::remove_cached_serve_model("m", rid, rerr, r18e) &&
                  rid == "m" && !fs::exists(r18e / "m" / "core.vxds", ec),
              "r18-p1-2: `vx rm m` deletes remaining m/core.vxds cleanly once m.fitq is removed");
        // Also test deleting `m-2` FIRST while `m.fitq` still coexists!
        fs::create_directories(r18e / "m", ec);
        std::ofstream(r18e / "m.fitq", std::ios::binary) << "VALID_FITQ_18E_B";
        std::ofstream(r18e / "m" / "core.vxds", std::ios::binary) << "VALID_DS41_18E_B";
        check(vx::serve::remove_cached_serve_model("m-2", rid, rerr, r18e) &&
                  rid == "m-2" && !fs::exists(r18e / "m" / "core.vxds", ec) &&
                  fs::exists(r18e / "m.fitq", ec),
              "r18-p1-2: explicit `vx rm m-2` (exact vx list ID) deletes ONLY m/core.vxds while m.fitq survives");
        fs::remove_all(r18e, ec);
      }

      // ---- 22. Codex Round 19 Regression Tests (unconditional in BOTH CX_ENABLE_DS41=ON and OFF!) ----
      // 22a. R19 P0-1: Overlapping `--cache-dir cache --models-dir cache/org` with
      //      `cache/org/repo/{ds-00001-of-00002.gguf, ds-00002-of-00002.gguf, ds/core.vxds}` ->
      //      `vx rm org/repo/ds` MUST refuse (preserving BOTH split shards & DS41 dir!), while explicit
      //      `vx rm org/repo/ds-00001-of-00002` deletes ONLY the split GGUF shards!
      {
        const fs::path r19a = fs::temp_directory_path() / "vx_codex_r19_p01_overlap_split_ds41";
        fs::remove_all(r19a, ec);
        const fs::path d_repo = r19a / "org" / "repo";
        fs::create_directories(d_repo / "ds", ec);
        write_synth_gguf6(d_repo / "ds-00001-of-00002.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf6(d_repo / "ds-00002-of-00002.gguf", {});
        std::ofstream(d_repo / "ds" / "core.vxds", std::ios::binary) << "DS41_OVERLAP_19A";
        const std::vector<fs::path> extra19a = {r19a / "org"};
        check(!vx::serve::remove_cached_serve_model("org/repo/ds", rid, rerr, r19a, extra19a) &&
                  fs::exists(d_repo / "ds-00001-of-00002.gguf", ec) &&
                  fs::exists(d_repo / "ds-00002-of-00002.gguf", ec) &&
                  fs::exists(d_repo / "ds" / "core.vxds", ec),
              "r19-p0-1: `vx rm org/repo/ds` refuses under overlapping roots preserving both split shards & ds/core.vxds");
        check(vx::serve::remove_cached_serve_model("org/repo/ds-00001-of-00002", rid, rerr, r19a, extra19a) &&
                  !fs::exists(d_repo / "ds-00001-of-00002.gguf", ec) &&
                  !fs::exists(d_repo / "ds-00002-of-00002.gguf", ec) &&
                  fs::exists(d_repo / "ds" / "core.vxds", ec),
              "r19-p0-1: explicit `vx rm org/repo/ds-00001-of-00002` deletes ONLY split shards preserving ds/core.vxds");
        fs::remove_all(r19a, ec);
      }

      // 22b. R19 P0-2: Large valid DS41 `manifest.json` (~384 KB, >256 KiB, <=4 MiB) MUST be accepted identically
      //      by discovery, serving, and deletion (NEVER falling through to `backup/ds.gguf`); AND oversized (>4 MiB)
      //      DS41 `manifest.json` (cue at head OR tail) MUST fail closed (`CorruptDs41`), reserving `ds` and refusing!
      {
        const fs::path r19b = fs::temp_directory_path() / "vx_codex_r19_p02_large_manifest";
        fs::remove_all(r19b, ec);
        const fs::path d_ds = r19b / "ds";
        const fs::path d_bak = r19b / "backup";
        fs::create_directories(d_ds, ec);
        fs::create_directories(d_bak, ec);
        {
          std::ofstream mf(d_ds / "manifest.json", std::ios::binary);
          mf << R"({"model_type":"deepseek_v41","core":"model.safetensors","weight_map":{)";
          bool first_w = true;
          for (int lyr = 0; lyr < 32; ++lyr) {
            for (int exp = 0; exp < 64; ++exp) {
              for (const char* proj : {"gate_proj", "up_proj", "down_proj"}) {
                if (!first_w) mf << ",";
                first_w = false;
                mf << "\"model.layers." << lyr << ".mlp.experts." << exp << "." << proj
                   << ".weight\":\"model.safetensors\"";
              }
            }
          }
          mf << "}}";
        }
        const auto mf_sz = fs::file_size(d_ds / "manifest.json", ec);
        write_min_safetensors(d_ds / "model.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        std::ofstream(d_ds / "tokenizer.json", std::ios::binary) << R"({"version":"1.0"})";
        write_synth_gguf6(d_bak / "ds.gguf", {{"general.architecture", "qwen35moe"}});
        const auto l19b = vx::serve::list_cached_serve_models({}, r19b);
        const bool listed_large_ds = std::any_of(l19b.begin(), l19b.end(),
                                                 [](const auto& m) { return m.id == "ds" && m.bundle.is_ds41_dir; });
        check(mf_sz > 256u * 1024u && listed_large_ds && vx::ds41::sidecar::dir_has_verified_ds41_manifest(d_ds),
              "r19-p0-2: 384 KB valid DS41 manifest.json (>256 KiB, <=4 MiB) discovered as runnable DS41 bundle");
#if defined(CX_ENABLE_DS41)
        check(vx::ds41::is_deepseek_v41_model_path(d_ds),
              "r19-p0-2: serving is_deepseek_v41_model_path() accepts 384 KB valid DS41 manifest.json");
#endif
        check(vx::serve::remove_cached_serve_model("ds", rid, rerr, r19b) &&
                  rid == "ds" && !fs::exists(d_ds / "model.safetensors", ec) &&
                  fs::exists(d_bak / "ds.gguf", ec),
              "r19-p0-2: `vx rm ds` removes 384 KB DS41 bundle and NEVER touches backup/ds.gguf");

        // Oversized (>4 MiB) DS41 manifest (cue placed at TAIL after >4 MiB payload!) -> fail-closed `CorruptDs41`!
        fs::create_directories(d_ds, ec);
        {
          std::ofstream mf(d_ds / "manifest.json", std::ios::binary);
          mf << R"({"padding":")";
          const std::string chunk(65536, 'a');
          for (int k = 0; k < 66; ++k) mf << chunk;  // >4.1 MiB
          mf << R"(","model_type":"deepseek_v41","core":"model.safetensors"})";
        }
        write_min_safetensors(d_ds / "model.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        check(vx::ds41::sidecar::inspect_ds41_manifest_file(d_ds / "manifest.json") ==
                  vx::ds41::sidecar::ManifestCheckStatus::CorruptDs41,
              "r19-p0-2: oversized (>4 MiB) DS41 manifest.json fails closed as CorruptDs41");
        check(!vx::serve::remove_cached_serve_model("ds", rid, rerr, r19b) &&
                  fs::exists(d_ds / "model.safetensors", ec) &&
                  fs::exists(d_bak / "ds.gguf", ec),
              "r19-p0-2: oversized (>4 MiB) DS41 manifest refuses `vx rm ds` preserving ds/ and backup/ds.gguf");
        fs::remove_all(r19b, ec);
      }

      // 22c. R19 P0-3: Corrupt sibling `ds41_manifest.json` alongside valid `manifest.json` referencing missing
      //      `core.gguf` MUST still collect missing-ref blocked alias `core` so `core.fitq` is disambiguated as
      //      `ds/core.fitq` and `vx rm ds/core` refuses!
      {
        const fs::path r19c = fs::temp_directory_path() / "vx_codex_r19_p03_sibling_corrupt_manifest";
        fs::remove_all(r19c, ec);
        const fs::path d_ds = r19c / "ds";
        fs::create_directories(d_ds, ec);
        std::ofstream(d_ds / "manifest.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","core":"core.gguf"})";
        std::ofstream(d_ds / "ds41_manifest.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","core":"core.gguf",)";
        std::ofstream(d_ds / "core.fitq", std::ios::binary) << "VALID_FITQ_19C";
        const auto l19c = vx::serve::list_cached_serve_models({}, r19c);
        const bool has_fitq_id = std::any_of(l19c.begin(), l19c.end(),
                                             [](const auto& m) { return m.id == "ds/core.fitq"; });
        const bool has_bare_core = std::any_of(l19c.begin(), l19c.end(),
                                               [](const auto& m) { return m.id == "ds/core"; });
        check(has_fitq_id && !has_bare_core,
              "r19-p0-3: valid sibling manifest missing core.gguf disambiguates ds/core.fitq despite corrupt ds41_manifest.json");
        check(!vx::serve::remove_cached_serve_model("ds/core", rid, rerr, r19c) &&
                  !vx::serve::remove_cached_serve_model("ds", rid, rerr, r19c) &&
                  fs::exists(d_ds / "core.fitq", ec),
              "r19-p0-3: `vx rm ds/core` & `vx rm ds` refuse preserving ds/core.fitq");
        check(vx::serve::remove_cached_serve_model("ds/core.fitq", rid, rerr, r19c) &&
                  rid == "ds/core.fitq" && !fs::exists(d_ds / "core.fitq", ec),
              "r19-p0-3: explicit `vx rm ds/core.fitq` deletes ONLY core.fitq cleanly");
        fs::remove_all(r19c, ec);
      }

      // 22d. R19 P1-1: `config.json`-only SafeTensors DS41 dir with alias `model_type` (`deepseek-v41`, `ds41`,
      //      `deepseek-v4`, `deepseek-v4.1`) MUST agree 100% between discovery (`vx list`), shared structural
      //      helper, AND serving `is_deepseek_v41_model_path()` / `resolve_deepseek_v41_paths()`, while rejecting
      //      foreign Qwen `config.json` that only mentions `deepseek_v41` inside `_name_or_path`!
      {
        const fs::path r19d = fs::temp_directory_path() / "vx_codex_r19_p11_config_alias_parity";
        fs::remove_all(r19d, ec);
        for (const char* cfg_mt : {"deepseek-v41", "ds41", "deepseek-v4", "deepseek-v4.1"}) {
          const fs::path d_sub = r19d / cfg_mt;
          const fs::path d_ds = d_sub / "ds";
          fs::create_directories(d_ds, ec);
          std::ofstream(d_ds / "config.json", std::ios::binary)
              << R"({"model_type":")" << cfg_mt << R"("})";
          write_min_safetensors(d_ds / "model.safetensors",
                                R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
          std::ofstream(d_ds / "tokenizer.json", std::ios::binary) << R"({"version":"1.0"})";
          const auto l19d = vx::serve::list_cached_serve_models({}, d_sub);
          const bool listed_cfg = std::any_of(l19d.begin(), l19d.end(),
                                              [](const auto& m) { return m.id == "ds" && m.bundle.is_ds41_dir; });
          const std::string md = std::string("r19-p1-1: config.json-only alias '") + cfg_mt + "' discovered as DS41";
          check(listed_cfg && vx::ds41::sidecar::dir_has_verified_ds41_config(d_ds), md.c_str());
#if defined(CX_ENABLE_DS41)
          const std::string ms =
              std::string("r19-p1-1: serving is_deepseek_v41_model_path() accepts config.json-only alias '") + cfg_mt + "'";
          check(vx::ds41::is_deepseek_v41_model_path(d_ds), ms.c_str());
          vx::ds41::ResolvedDs41Paths rp19;
          std::string rerr19;
          const vx::ds41::ResolveDs41Options core_only{/*discover_dspark=*/false, /*discover_engram=*/false,
                                                       /*discover_vision=*/false};
          const std::string mr =
              std::string("r19-p1-1: resolve_deepseek_v41_paths() resolves config.json-only alias '") + cfg_mt + "' to RawSafetensors";
          check(vx::ds41::resolve_deepseek_v41_paths(d_ds, &rp19, &rerr19, core_only) &&
                    rp19.format == vx::ds41::SourceFormat::RawSafetensors,
                mr.c_str());
#endif
        }
        // Negative control: Qwen config.json mentioning `deepseek_v41` only in `_name_or_path` MUST be rejected!
        const fs::path d_qwen = r19d / "qwen_neg";
        fs::create_directories(d_qwen, ec);
        std::ofstream(d_qwen / "config.json", std::ios::binary)
            << R"({"model_type":"qwen3_5_moe","_name_or_path":"D:/models/deepseek_v41"})";
        write_min_safetensors(d_qwen / "model.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        check(!vx::ds41::sidecar::dir_has_verified_ds41_config(d_qwen) &&
                  vx::ds41::sidecar::dir_has_explicit_non_ds41_config(d_qwen),
              "r19-p1-1: structural config check rejects Qwen config mentioning deepseek_v41 only in _name_or_path");
#if defined(CX_ENABLE_DS41)
        check(!vx::ds41::is_deepseek_v41_model_path(d_qwen),
              "r19-p1-1: serving is_deepseek_v41_model_path() rejects Qwen config mentioning deepseek_v41 only in _name_or_path");
#endif
        fs::remove_all(r19d, ec);
      }

      // 22e. R19 P1-2: DS41 directory colliding with split GGUF (`org/ds/core.vxds` + `org/ds-00001-of-00002.gguf`)
      //      AND Windows case-varied (`m.fitq` + `M/core.vxds`) MUST assign unique deletable `-2` listing IDs
      //      (`org/ds-2`, `M-2`) while continuing to refuse bare/ambiguous `org/ds`, `m`, `M`!
      {
        const fs::path r19e = fs::temp_directory_path() / "vx_codex_r19_p12_ds41_disambig_id";
        fs::remove_all(r19e, ec);
        const fs::path d_org_ds = r19e / "org" / "ds";
        fs::create_directories(d_org_ds, ec);
        std::ofstream(d_org_ds / "core.vxds", std::ios::binary) << "DS41_19E";
        write_synth_gguf6(r19e / "org" / "ds-00001-of-00002.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf6(r19e / "org" / "ds-00002-of-00002.gguf", {});
        const auto l19e = vx::serve::list_cached_serve_models({}, r19e);
        const bool has_org_ds2 = std::any_of(l19e.begin(), l19e.end(),
                                             [](const auto& m) { return m.id == "org/ds-2" && m.bundle.is_ds41_dir; });
        const bool has_bare_org_ds = std::any_of(l19e.begin(), l19e.end(),
                                                 [](const auto& m) { return m.id == "org/ds"; });
        check(has_org_ds2 && !has_bare_org_ds,
              "r19-p1-2: colliding org/ds/core.vxds gets disambiguated `org/ds-2` in vx list (never undeletable `org/ds`)");
        check(!vx::serve::remove_cached_serve_model("org/ds", rid, rerr, r19e) &&
                  !vx::serve::remove_cached_serve_model("org/DS", rid, rerr, r19e) &&
                  fs::exists(d_org_ds / "core.vxds", ec),
              "r19-p1-2: ambiguous `vx rm org/ds` & `vx rm org/DS` remain refused");
        check(vx::serve::remove_cached_serve_model("org/ds-2", rid, rerr, r19e) &&
                  rid == "org/ds-2" && !fs::exists(d_org_ds / "core.vxds", ec) &&
                  fs::exists(r19e / "org" / "ds-00001-of-00002.gguf", ec),
              "r19-p1-2: explicit listed ID `vx rm org/ds-2` deletes ONLY org/ds/core.vxds preserving split GGUF");
#if defined(_WIN32)
        const fs::path r19e_w = r19e / "win_case";
        fs::create_directories(r19e_w / "M", ec);
        std::ofstream(r19e_w / "m.fitq", std::ios::binary) << "FITQ_19E_WIN";
        std::ofstream(r19e_w / "M" / "core.vxds", std::ios::binary) << "DS41_19E_WIN";
        const auto l19ew = vx::serve::list_cached_serve_models({}, r19e_w);
        const bool has_mf = std::any_of(l19ew.begin(), l19ew.end(), [](const auto& m) { return m.id == "m.fitq"; });
        const bool has_M2 = std::any_of(l19ew.begin(), l19ew.end(), [](const auto& m) { return m.id == "M-2" && m.bundle.is_ds41_dir; });
        const bool has_bare_M = std::any_of(l19ew.begin(), l19ew.end(), [](const auto& m) { return m.id == "M" || m.id == "m"; });
        check(has_mf && has_M2 && !has_bare_M,
              "r19-p1-2 (Win): m.fitq + M/core.vxds disambiguates as `m.fitq` and `M-2` (never bare `m`/`M`)");
        check(!vx::serve::remove_cached_serve_model("m", rid, rerr, r19e_w) &&
                  !vx::serve::remove_cached_serve_model("M", rid, rerr, r19e_w),
              "r19-p1-2 (Win): ambiguous `vx rm m` & `vx rm M` refused");
        check(vx::serve::remove_cached_serve_model("M-2", rid, rerr, r19e_w) &&
                  rid == "M-2" && !fs::exists(r19e_w / "M" / "core.vxds", ec) &&
                  fs::exists(r19e_w / "m.fitq", ec),
              "r19-p1-2 (Win): explicit `vx rm M-2` deletes ONLY M/core.vxds preserving m.fitq");
#endif
        fs::remove_all(r19e, ec);
      }

      // 22f. R19 P1-3: Overlapping `--cache-dir cache --models-dir cache/org` with
      //      `cache/org/repo/m.fitq` + `cache/org/repo/m/core.vxds` -> Global Phase 1 merges ALL roots'
      //      reservations BEFORE Phase 2 assigns IDs so `vx list` emits `org/repo/m.fitq` (NOT undeletable
      //      `org/repo/m`!) and `vx rm org/repo/m.fitq` deletes cleanly while `vx rm org/repo/m` refuses!
      {
        const fs::path r19f = fs::temp_directory_path() / "vx_codex_r19_p13_overlap_list_rm_parity";
        fs::remove_all(r19f, ec);
        const fs::path d_repo = r19f / "org" / "repo";
        fs::create_directories(d_repo / "m", ec);
        std::ofstream(d_repo / "m.fitq", std::ios::binary) << "FITQ_19F";
        std::ofstream(d_repo / "m" / "core.vxds", std::ios::binary) << "DS41_19F";
        const std::vector<fs::path> extra19f = {r19f / "org"};
        const auto l19f = vx::serve::list_cached_serve_models(extra19f, r19f);
        const bool has_fitq = std::any_of(l19f.begin(), l19f.end(),
                                          [](const auto& m) { return m.id == "org/repo/m.fitq"; });
        const bool has_bare = std::any_of(l19f.begin(), l19f.end(),
                                          [](const auto& m) { return m.id == "org/repo/m"; });
        const bool has_ds2 = std::any_of(l19f.begin(), l19f.end(),
                                         [](const auto& m) { return m.id == "repo/m-2" && m.bundle.is_ds41_dir; });
        check(has_fitq && !has_bare && has_ds2,
              "r19-p1-3: overlapping roots list `org/repo/m.fitq` + `repo/m-2` (never undeletable `org/repo/m`)");
        check(!vx::serve::remove_cached_serve_model("org/repo/m", rid, rerr, r19f, extra19f) &&
                  fs::exists(d_repo / "m.fitq", ec) &&
                  fs::exists(d_repo / "m" / "core.vxds", ec),
              "r19-p1-3: ambiguous `vx rm org/repo/m` refused under overlapping roots");
        check(vx::serve::remove_cached_serve_model("org/repo/m.fitq", rid, rerr, r19f, extra19f) &&
                  rid == "org/repo/m.fitq" && !fs::exists(d_repo / "m.fitq", ec) &&
                  fs::exists(d_repo / "m" / "core.vxds", ec),
              "r19-p1-3: exact listed ID `vx rm org/repo/m.fitq` deletes ONLY m.fitq preserving m/core.vxds");
        fs::remove_all(r19f, ec);
      }

      // ---- 23. Codex Round 20 Regression Tests (unconditional in BOTH CX_ENABLE_DS41=ON and OFF!) ----
      // 23a. R20 P0-1: Overlapping `--cache-dir cache --models-dir cache/org` with `cache/org/repo/ds.gguf`
      //      (Git LFS pointer) + `cache/repo/ds-{00001,00002}-of-00002.gguf` (valid split) -> per-root blocked
      //      aliases MUST preserve BOTH `org/repo/ds` AND `repo/ds` so `vx rm repo/ds` refuses!
      {
        const fs::path r20a = fs::temp_directory_path() / "vx_codex_r20_p01_overlap_blocked_alias";
        fs::remove_all(r20a, ec);
        fs::create_directories(r20a / "org" / "repo", ec);
        fs::create_directories(r20a / "repo", ec);
        std::ofstream(r20a / "org" / "repo" / "ds.gguf", std::ios::binary)
            << "version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 1024\n";
        write_synth_gguf6(r20a / "repo" / "ds-00001-of-00002.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf6(r20a / "repo" / "ds-00002-of-00002.gguf", {});
        const std::vector<fs::path> extra20a = {r20a / "org"};
        check(!vx::serve::remove_cached_serve_model("repo/ds", rid, rerr, r20a, extra20a) &&
                  !vx::serve::remove_cached_serve_model("org/repo/ds", rid, rerr, r20a, extra20a) &&
                  fs::exists(r20a / "repo" / "ds-00001-of-00002.gguf", ec) &&
                  fs::exists(r20a / "repo" / "ds-00002-of-00002.gguf", ec),
              "r20-p0-1: overlapping roots preserve blocked alias `repo/ds` & `org/repo/ds` protecting split shards");
        check(vx::serve::remove_cached_serve_model("repo/ds-00001-of-00002", rid, rerr, r20a, extra20a) &&
                  !fs::exists(r20a / "repo" / "ds-00001-of-00002.gguf", ec) &&
                  !fs::exists(r20a / "repo" / "ds-00002-of-00002.gguf", ec),
              "r20-p0-1: explicit shard-1 ID `repo/ds-00001-of-00002` deletes only the healthy split model");
        fs::remove_all(r20a, ec);
      }

      // 23b. R20 P0-2: Synthetic `-2` suffix MUST NEVER steal a sibling native DS41 dir name (`ds-2/` corrupt OR
      //      valid!). `org/ds` skips pre-reserved `org/ds-2` and receives `org/ds-3`!
      {
        const fs::path r20b = fs::temp_directory_path() / "vx_codex_r20_p02_native_id_pre_reserve";
        fs::remove_all(r20b, ec);
        // Subcase 1: corrupt `org/ds-2/` sibling alongside colliding `org/ds/` + split GGUF
        const fs::path d_c1 = r20b / "corrupt_sib";
        fs::create_directories(d_c1 / "org" / "ds", ec);
        fs::create_directories(d_c1 / "org" / "ds-2", ec);
        std::ofstream(d_c1 / "org" / "ds" / "core.vxds", std::ios::binary) << "VALID_DS_20B";
        std::ofstream(d_c1 / "org" / "ds-2" / "manifest.json", std::ios::binary)
            << R"({"model_type":"deepseek_v41","core":"missing.gguf",)";
        write_synth_gguf6(d_c1 / "org" / "ds-00001-of-00002.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf6(d_c1 / "org" / "ds-00002-of-00002.gguf", {});
        const auto l20b1 = vx::serve::list_cached_serve_models({}, d_c1);
        const bool has_ds3 = std::any_of(l20b1.begin(), l20b1.end(),
                                         [](const auto& m) { return m.id == "org/ds-3" && m.bundle.is_ds41_dir; });
        const bool has_ds2_stolen = std::any_of(l20b1.begin(), l20b1.end(),
                                                [](const auto& m) { return m.id == "org/ds-2"; });
        check(has_ds3 && !has_ds2_stolen,
              "r20-p0-2: colliding org/ds skips pre-reserved corrupt org/ds-2 and receives `org/ds-3` in vx list");
        check(!vx::serve::remove_cached_serve_model("org/ds-2", rid, rerr, d_c1) &&
                  fs::exists(d_c1 / "org" / "ds" / "core.vxds", ec),
              "r20-p0-2: `vx rm org/ds-2` refuses cleanly and NEVER deletes healthy org/ds/core.vxds");
        check(vx::serve::remove_cached_serve_model("org/ds-3", rid, rerr, d_c1) &&
                  rid == "org/ds-3" && !fs::exists(d_c1 / "org" / "ds" / "core.vxds", ec) &&
                  fs::exists(d_c1 / "org" / "ds-00001-of-00002.gguf", ec),
              "r20-p0-2: explicit listed `vx rm org/ds-3` deletes ONLY org/ds/core.vxds");

        // Subcase 2: VALID `org/ds-2/core.vxds` sibling keeps its native `org/ds-2` ID while `org/ds/` gets `org/ds-3`!
        const fs::path d_c2 = r20b / "valid_sib";
        fs::create_directories(d_c2 / "org" / "ds", ec);
        fs::create_directories(d_c2 / "org" / "ds-2", ec);
        std::ofstream(d_c2 / "org" / "ds" / "core.vxds", std::ios::binary) << "VALID_DS_20B2";
        std::ofstream(d_c2 / "org" / "ds-2" / "core.vxds", std::ios::binary) << "VALID_DS2_20B2";
        write_synth_gguf6(d_c2 / "org" / "ds-00001-of-00002.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf6(d_c2 / "org" / "ds-00002-of-00002.gguf", {});
        const auto l20b2 = vx::serve::list_cached_serve_models({}, d_c2);
        const bool ds2_points_real = std::any_of(l20b2.begin(), l20b2.end(), [&](const auto& m) {
          return m.id == "org/ds-2" && m.bundle.model_path.filename() == "ds-2";
        });
        const bool ds3_points_ds = std::any_of(l20b2.begin(), l20b2.end(), [&](const auto& m) {
          return m.id == "org/ds-3" && m.bundle.model_path.filename() == "ds";
        });
        check(ds2_points_real && ds3_points_ds,
              "r20-p0-2: valid sibling org/ds-2 keeps native ID while colliding org/ds gets org/ds-3");
        check(vx::serve::remove_cached_serve_model("org/ds-2", rid, rerr, d_c2) &&
                  rid == "org/ds-2" && !fs::exists(d_c2 / "org" / "ds-2" / "core.vxds", ec) &&
                  fs::exists(d_c2 / "org" / "ds" / "core.vxds", ec),
              "r20-p0-2: `vx rm org/ds-2` deletes ONLY real org/ds-2/core.vxds preserving org/ds/core.vxds");
        fs::remove_all(r20b, ec);
      }

      // 23c. R20 P0-3: Oversized (~4.8 MB) `manifest.json` with `"model_type":"deepseek_v41"` in the MIDDLE
      //      (~byte 2.3 MB, outside both first and last 64 KiB!) MUST be detected by the streaming top-level JSON
      //      scanner as `CorruptDs41`, reserving `ds` and refusing `vx rm ds` (protecting `backup/ds.gguf`)!
      //      Also verify a >4.8 MB non-DS41 manifest with nested `"metadata":{"model_type":"deepseek_v41"}`
      //      is NOT falsely flagged!
      {
        const fs::path r20c = fs::temp_directory_path() / "vx_codex_r20_p03_mid_oversized_manifest";
        fs::remove_all(r20c, ec);
        const fs::path d_ds = r20c / "ds";
        const fs::path d_bak = r20c / "backup";
        fs::create_directories(d_ds, ec);
        fs::create_directories(d_bak, ec);
        {
          std::ofstream mf(d_ds / "manifest.json", std::ios::binary);
          const std::string pad(65536, 'x');
          mf << R"({"metadata":{"blob":")";
          for (int k = 0; k < 36; ++k) mf << pad;  // ~2.36 MB before model_type
          mf << R"("},"model_type":"deepseek_v41","core":"model.safetensors","weight_map":{"blob":")";
          for (int k = 0; k < 38; ++k) mf << pad;  // ~2.49 MB after model_type (>4.85 MB total)
          mf << R"("}})";
        }
        write_min_safetensors(d_ds / "model.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        std::ofstream(d_ds / "tokenizer.json", std::ios::binary) << R"({"version":"1.0"})";
        write_synth_gguf6(d_bak / "ds.gguf", {{"general.architecture", "qwen35moe"}});
        check(vx::ds41::sidecar::inspect_ds41_manifest_file(d_ds / "manifest.json") ==
                  vx::ds41::sidecar::ManifestCheckStatus::CorruptDs41,
              "r20-p0-3: streaming scanner detects top-level model_type at ~2.36 MB inside 4.85 MB manifest.json");
        check(!vx::serve::remove_cached_serve_model("ds", rid, rerr, r20c) &&
                  fs::exists(d_ds / "model.safetensors", ec) &&
                  fs::exists(d_bak / "ds.gguf", ec),
              "r20-p0-3: mid-file oversized DS41 manifest refuses `vx rm ds` preserving ds/ and backup/ds.gguf");
        // Negative control: oversized Qwen manifest with nested `model_type: deepseek_v41` inside `metadata` only
        const fs::path d_q = r20c / "qwen_big";
        fs::create_directories(d_q, ec);
        {
          std::ofstream qf(d_q / "manifest.json", std::ios::binary);
          const std::string pad(65536, 'y');
          qf << R"({"metadata":{"model_type":"deepseek_v41","pad":")";
          for (int k = 0; k < 70; ++k) qf << pad;
          qf << R"("},"model_type":"qwen3_5_moe"})";
        }
        check(vx::ds41::sidecar::inspect_ds41_manifest_file(d_q / "manifest.json") ==
                  vx::ds41::sidecar::ManifestCheckStatus::NotDs41,
              "r20-p0-3: streaming scanner ignores nested metadata.model_type inside >4 MiB non-DS41 manifest");
        fs::remove_all(r20c, ec);
      }

      // 23d. R20 P1-1: Symmetric Section 22f deletion test — `cache/org/repo/{m.fitq, m/core.vxds}` under
      //      `--cache-dir cache --models-dir cache/org` MUST treat `repo/m-2` as cached (physically inside
      //      `cache/`) so `vx rm repo/m-2` deletes ONLY `m/core.vxds` preserving `m.fitq`, while truly
      //      external models outside `cache/` remain refused!
      {
        const fs::path r20d = fs::temp_directory_path() / "vx_codex_r20_p11_deep_cache_ds41_rm";
        fs::remove_all(r20d, ec);
        const fs::path d_cache = r20d / "cache";
        const fs::path d_ext = r20d / "external";
        const fs::path d_repo = d_cache / "org" / "repo";
        fs::create_directories(d_repo / "m", ec);
        fs::create_directories(d_ext, ec);
        std::ofstream(d_repo / "m.fitq", std::ios::binary) << "FITQ_20D";
        std::ofstream(d_repo / "m" / "core.vxds", std::ios::binary) << "DS41_20D";
        std::ofstream(d_ext / "ext_only.fitq", std::ios::binary) << "EXT_FITQ_20D";
        const std::vector<fs::path> extra20d = {d_cache / "org", d_ext};
        check(vx::serve::remove_cached_serve_model("repo/m-2", rid, rerr, d_cache, extra20d) &&
                  rid == "repo/m-2" && !fs::exists(d_repo / "m" / "core.vxds", ec) &&
                  fs::exists(d_repo / "m.fitq", ec),
              "r20-p1-1: `vx rm repo/m-2` succeeds for depth-3 cached DS41 bundle preserving m.fitq");
        check(!vx::serve::remove_cached_serve_model("ext_only", rid, rerr, d_cache, extra20d) &&
                  fs::exists(d_ext / "ext_only.fitq", ec),
              "r20-p1-1: truly external model outside cache root remains strictly refused");
        fs::remove_all(r20d, ec);
      }

      // ---- 24. Codex Round 21 Regression Tests (unconditional in BOTH CX_ENABLE_DS41=ON and OFF!) ----
      // 24a. R21 P0-1: Overlapping `--cache-dir cache --models-dir cache/org` with
      //      `cache/org/repo/{m.fitq, m-2.fitq, m/core.vxds}` -> pre-reserving ALL roots' native IDs BEFORE
      //      physical deduplication reserves `repo/m-2` for `m-2.fitq`, so `m/core.vxds` gets `repo/m-3`
      //      (NEVER stealing `repo/m-2`!), and `vx rm repo/m-2` deletes ONLY `m-2.fitq` preserving `m/core.vxds`!
      {
        const fs::path r21a = fs::temp_directory_path() / "vx_codex_r21_p01_overlap_runnable_alias";
        fs::remove_all(r21a, ec);
        const fs::path d_repo = r21a / "org" / "repo";
        fs::create_directories(d_repo / "m", ec);
        std::ofstream(d_repo / "m.fitq", std::ios::binary) << "FITQ_M_21A";
        std::ofstream(d_repo / "m-2.fitq", std::ios::binary) << "FITQ_M2_21A";
        std::ofstream(d_repo / "m" / "core.vxds", std::ios::binary) << "DS41_M_21A";
        const std::vector<fs::path> extra21a = {r21a / "org"};
        const auto l21a = vx::serve::list_cached_serve_models(extra21a, r21a);
        const bool ds_got_m3 = std::any_of(l21a.begin(), l21a.end(),
                                           [](const auto& m) { return m.id == "repo/m-3" && m.bundle.is_ds41_dir; });
        const bool ds_stole_m2 = std::any_of(l21a.begin(), l21a.end(),
                                             [](const auto& m) { return m.id == "repo/m-2" && m.bundle.is_ds41_dir; });
        check(ds_got_m3 && !ds_stole_m2,
              "r21-p0-1: overlapping roots pre-reserve repo/m-2 for m-2.fitq so m/core.vxds gets `repo/m-3`");
        check(vx::serve::remove_cached_serve_model("repo/m-2", rid, rerr, r21a, extra21a) &&
                  !fs::exists(d_repo / "m-2.fitq", ec) &&
                  fs::exists(d_repo / "m" / "core.vxds", ec) &&
                  fs::exists(d_repo / "m.fitq", ec),
              "r21-p0-1: `vx rm repo/m-2` deletes ONLY m-2.fitq preserving m/core.vxds and m.fitq");
        // Re-create m-2.fitq and verify deleting DS41's exact listed ID `repo/m-3` while m-2.fitq coexists!
        std::ofstream(d_repo / "m-2.fitq", std::ios::binary) << "FITQ_M2_21A_B";
        check(vx::serve::remove_cached_serve_model("repo/m-3", rid, rerr, r21a, extra21a) &&
                  rid == "repo/m-3" && !fs::exists(d_repo / "m" / "core.vxds", ec) &&
                  fs::exists(d_repo / "m-2.fitq", ec) && fs::exists(d_repo / "m.fitq", ec),
              "r21-p0-1: explicit `vx rm repo/m-3` deletes ONLY m/core.vxds preserving m-2.fitq and m.fitq");
        fs::remove_all(r21a, ec);
      }

      // 24b. R21 P0-2: Valid split GGUF base name (`org/ds-3` for `ds-3-00001-of-00002.gguf`) MUST be pre-reserved
      //      so colliding `org/ds/core.vxds` skips BOTH `org/ds-2` AND `org/ds-3` and receives `org/ds-4`!
      {
        const fs::path r21b = fs::temp_directory_path() / "vx_codex_r21_p02_valid_split_base_reserve";
        fs::remove_all(r21b, ec);
        fs::create_directories(r21b / "org" / "ds", ec);
        fs::create_directories(r21b / "org" / "ds-2", ec);
        std::ofstream(r21b / "org" / "ds" / "core.vxds", std::ios::binary) << "DS41_DS_21B";
        std::ofstream(r21b / "org" / "ds-2" / "core.vxds", std::ios::binary) << "DS41_DS2_21B";
        write_synth_gguf6(r21b / "org" / "ds-00001-of-00002.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf6(r21b / "org" / "ds-00002-of-00002.gguf", {});
        write_synth_gguf6(r21b / "org" / "ds-3-00001-of-00002.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf6(r21b / "org" / "ds-3-00002-of-00002.gguf", {});
        const auto l21b = vx::serve::list_cached_serve_models({}, r21b);
        const bool ds_got_4 = std::any_of(l21b.begin(), l21b.end(), [](const auto& m) {
          return m.id == "org/ds-4" && m.bundle.is_ds41_dir && m.bundle.model_path.filename() == "ds";
        });
        const bool any_ds3_id = std::any_of(l21b.begin(), l21b.end(),
                                            [](const auto& m) { return m.id == "org/ds-3"; });
        check(ds_got_4 && !any_ds3_id,
              "r21-p0-2: colliding org/ds skips BOTH org/ds-2 and split base org/ds-3, receiving `org/ds-4`");
        check(vx::serve::remove_cached_serve_model("org/ds-3", rid, rerr, r21b) &&
                  !fs::exists(r21b / "org" / "ds-3-00001-of-00002.gguf", ec) &&
                  !fs::exists(r21b / "org" / "ds-3-00002-of-00002.gguf", ec) &&
                  fs::exists(r21b / "org" / "ds" / "core.vxds", ec) &&
                  fs::exists(r21b / "org" / "ds-2" / "core.vxds", ec),
              "r21-p0-2: `vx rm org/ds-3` deletes ONLY ds-3 split shards preserving org/ds and org/ds-2");
        // Re-create ds-3 split shards and verify deleting DS41's exact listed ID `org/ds-4` while ds-3 coexists!
        write_synth_gguf6(r21b / "org" / "ds-3-00001-of-00002.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf6(r21b / "org" / "ds-3-00002-of-00002.gguf", {});
        check(vx::serve::remove_cached_serve_model("org/ds-4", rid, rerr, r21b) &&
                  rid == "org/ds-4" && !fs::exists(r21b / "org" / "ds" / "core.vxds", ec) &&
                  fs::exists(r21b / "org" / "ds-2" / "core.vxds", ec) &&
                  fs::exists(r21b / "org" / "ds-3-00001-of-00002.gguf", ec),
              "r21-p0-2: explicit `vx rm org/ds-4` deletes ONLY org/ds/core.vxds preserving org/ds-2 and ds-3");
        fs::remove_all(r21b, ec);
      }

      // 24c. R21 P0-3: Depth-3 cached bundle `cache/org/repo/B` sharing `shared.safetensors` with sibling
      //      `cache/org/repo/A/model.safetensors.index.json` (`../B/shared.safetensors`) -> `vx rm B --cache-dir
      //      cache --models-dir cache/org/repo/B` MUST refuse, preserving `B/shared.safetensors`!
      {
        const fs::path r21c = fs::temp_directory_path() / "vx_codex_r21_p03_deep_cache_shared_st";
        fs::remove_all(r21c, ec);
        const fs::path d_cache = r21c / "cache";
        const fs::path d_a = d_cache / "org" / "repo" / "A";
        const fs::path d_b = d_cache / "org" / "repo" / "B";
        fs::create_directories(d_a, ec);
        fs::create_directories(d_b, ec);
        std::ofstream(d_a / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"../B/shared.safetensors"}})";
        std::ofstream(d_b / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41"})";
        std::ofstream(d_b / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"shared.safetensors"}})";
        write_min_safetensors(d_b / "shared.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        const std::vector<fs::path> extra21c = {d_b};
        check(!vx::serve::remove_cached_serve_model("B", rid, rerr, d_cache, extra21c) &&
                  fs::exists(d_b / "shared.safetensors", ec) &&
                  fs::exists(d_b / "model.safetensors.index.json", ec),
              "r21-p0-3: deep cache Safetensors audit blocks `vx rm B` when depth-3 sibling A references ../B/shared.safetensors");
        // Once sibling A's index is removed, B deletes cleanly!
        fs::remove(d_a / "model.safetensors.index.json", ec);
        check(vx::serve::remove_cached_serve_model("B", rid, rerr, d_cache, extra21c) &&
                  !fs::exists(d_b / "shared.safetensors", ec),
              "r21-p0-3: `vx rm B` succeeds cleanly once depth-3 sibling A no longer references shared.safetensors");
        fs::remove_all(r21c, ec);
      }

      // 24d. R21 P0-4: Oversized (>4 MiB) `manifest.json` with a leading parse error (corrupted string before
      //      trailing `"model_type":"deepseek_v41"`) MUST fail closed as `CorruptDs41`, reserving `ds` and
      //      refusing `vx rm ds` (protecting `backup/ds.gguf`), while clean valid >4 MiB non-DS41 JSON still
      //      returns `NotDs41`!
      {
        const fs::path r21d = fs::temp_directory_path() / "vx_codex_r21_p04_oversized_corrupt_prefix";
        fs::remove_all(r21d, ec);
        const fs::path d_ds = r21d / "ds";
        const fs::path d_bak = r21d / "backup";
        fs::create_directories(d_ds, ec);
        fs::create_directories(d_bak, ec);
        {
          std::ofstream mf(d_ds / "manifest.json", std::ios::binary);
          const std::string pad(65536, 'z');
          // Deliberate invalid escape `\x` in leading metadata string before >4 MiB padding & trailing DS41 cue!
          mf << R"({"metadata":{"broken":"\x_corrupt","pad":")";
          for (int k = 0; k < 68; ++k) mf << pad;
          mf << R"("},"model_type":"deepseek_v41","core":"model.safetensors"})";
        }
        write_min_safetensors(d_ds / "model.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        write_synth_gguf6(d_bak / "ds.gguf", {{"general.architecture", "qwen35moe"}});
        check(vx::ds41::sidecar::inspect_ds41_manifest_file(d_ds / "manifest.json") ==
                  vx::ds41::sidecar::ManifestCheckStatus::CorruptDs41,
              "r21-p0-4: oversized manifest.json with leading parse error fails closed as CorruptDs41");
        check(!vx::serve::remove_cached_serve_model("ds", rid, rerr, r21d) &&
                  fs::exists(d_ds / "model.safetensors", ec) &&
                  fs::exists(d_bak / "ds.gguf", ec),
              "r21-p0-4: leading-corrupt oversized manifest refuses `vx rm ds` preserving ds/ and backup/ds.gguf");
        // Also verify trailing garbage after closing `}` fails closed!
        const fs::path d_trail = r21d / "ds_trail";
        fs::create_directories(d_trail, ec);
        {
          std::ofstream tf(d_trail / "manifest.json", std::ios::binary);
          const std::string pad(65536, 't');
          tf << R"({"pad":")";
          for (int k = 0; k < 68; ++k) tf << pad;
          tf << R"("}{"model_type":"deepseek_v41"})";
        }
        check(vx::ds41::sidecar::inspect_ds41_manifest_file(d_trail / "manifest.json") ==
                  vx::ds41::sidecar::ManifestCheckStatus::CorruptDs41,
              "r21-p0-4: oversized manifest.json with trailing tokens after root `}` fails closed as CorruptDs41");
        fs::remove_all(r21d, ec);
      }

      // ---- 25. Codex Round 22 Regression Tests (unconditional in BOTH CX_ENABLE_DS41=ON and OFF!) ----
      // 25a. R22 P0-1: Blocked incomplete split GGUF in subdirectory (`repo/ds-3-00001-of-00002.gguf`, missing shard 2)
      //      MUST reserve short alias `ds-3` via shared blocked-alias generator so colliding root `ds/core.vxds`
      //      skips BOTH valid split `ds-2` AND blocked split `ds-3` and receives `ds-4`!
      {
        const fs::path r22a = fs::temp_directory_path() / "vx_codex_r22_p01_blocked_split_short_alias";
        fs::remove_all(r22a, ec);
        fs::create_directories(r22a / "ds", ec);
        fs::create_directories(r22a / "repo", ec);
        std::ofstream(r22a / "ds.fitq", std::ios::binary) << "FITQ_DS_22A";
        std::ofstream(r22a / "ds" / "core.vxds", std::ios::binary) << "DS41_DS_22A";
        write_synth_gguf6(r22a / "ds-2-00001-of-00002.gguf", {{"general.architecture", "qwen35moe"}});
        write_synth_gguf6(r22a / "ds-2-00002-of-00002.gguf", {});
        write_synth_gguf6(r22a / "repo" / "ds-3-00001-of-00002.gguf", {{"general.architecture", "qwen35moe"}});
        const auto l22a = vx::serve::list_cached_serve_models({}, r22a);
        const bool ds_got_4 = std::any_of(l22a.begin(), l22a.end(), [](const auto& m) {
          return m.id == "ds-4" && m.bundle.is_ds41_dir;
        });
        const bool ds_got_3 = std::any_of(l22a.begin(), l22a.end(), [](const auto& m) { return m.id == "ds-3"; });
        check(ds_got_4 && !ds_got_3,
              "r22-p0-1: blocked subdir split repo/ds-3 reserves short alias ds-3 so ds/core.vxds gets `ds-4`");
        check(!vx::serve::remove_cached_serve_model("ds-3", rid, rerr, r22a) &&
                  fs::exists(r22a / "ds" / "core.vxds", ec) &&
                  fs::exists(r22a / "repo" / "ds-3-00001-of-00002.gguf", ec),
              "r22-p0-1: `vx rm ds-3` rejected as incomplete split preserving ds/core.vxds");
        check(vx::serve::remove_cached_serve_model("ds-4", rid, rerr, r22a) &&
                  rid == "ds-4" && !fs::exists(r22a / "ds" / "core.vxds", ec) &&
                  fs::exists(r22a / "ds.fitq", ec),
              "r22-p0-1: explicit listed `vx rm ds-4` deletes ONLY ds/core.vxds");
        fs::remove_all(r22a, ec);
      }

      // 25b. R22 P0-2: Phase 3 `root_label/raw_id` prefixing MUST check `reserved_native_ids_all` so
      //      `models/m` remains bound to `models/org/models/m.fitq` while colliding `models/m.fitq` receives
      //      `models-2/m`!
      {
        const fs::path r22b = fs::temp_directory_path() / "vx_codex_r22_p02_phase3_prefix_reserve";
        fs::remove_all(r22b, ec);
        const fs::path d_models = r22b / "models";
        const fs::path d_ext = r22b / "external";
        fs::create_directories(d_models / "org" / "models", ec);
        fs::create_directories(d_ext, ec);
        std::ofstream(d_models / "m.fitq", std::ios::binary) << "ROOT_MODELS_M_22B";
        std::ofstream(d_models / "org" / "models" / "m.fitq", std::ios::binary) << "NESTED_ORG_MODELS_M_22B";
        std::ofstream(d_ext / "m.fitq", std::ios::binary) << "EXT_M_22B";
        const std::vector<fs::path> extra22b = {d_models / "org", d_ext};
        const auto l22b = vx::serve::list_cached_serve_models(extra22b, d_models);
        const bool root_got_models2 = std::any_of(l22b.begin(), l22b.end(), [&](const auto& m) {
          return m.id == "models-2/m" && m.entry_path.parent_path().filename() == "models" &&
                 m.entry_path.parent_path().parent_path().filename() != "org";
        });
        const bool root_took_models_m = std::any_of(l22b.begin(), l22b.end(), [](const auto& m) {
          return m.id == "models/m";
        });
        check(root_got_models2 && !root_took_models_m,
              "r22-p0-2: Phase 3 skips reserved `models/m` and assigns `models-2/m` to colliding root models/m.fitq");
        check(vx::serve::remove_cached_serve_model("models/m", rid, rerr, d_models, extra22b) &&
                  !fs::exists(d_models / "org" / "models" / "m.fitq", ec) &&
                  fs::exists(d_models / "m.fitq", ec) &&
                  fs::exists(d_ext / "m.fitq", ec),
              "r22-p0-2: `vx rm models/m` removes ONLY models/org/models/m.fitq preserving root models/m.fitq");
        // Re-create models/org/models/m.fitq so Phase 3 keeps `models-2/m` active and test deleting `models-2/m`!
        fs::create_directories(d_models / "org" / "models", ec);
        std::ofstream(d_models / "org" / "models" / "m.fitq", std::ios::binary) << "NESTED_ORG_MODELS_M_22B_2";
        check(vx::serve::remove_cached_serve_model("models-2/m", rid, rerr, d_models, extra22b) &&
                  rid == "models-2/m" && !fs::exists(d_models / "m.fitq", ec) &&
                  fs::exists(d_models / "org" / "models" / "m.fitq", ec) &&
                  fs::exists(d_ext / "m.fitq", ec),
              "r22-p0-2: `vx rm models-2/m` removes ONLY root models/m.fitq preserving nested & external models");
        fs::remove_all(r22b, ec);
      }

      // 25c. R22 P0-3: Hidden non-internal directory (`.snapshot/model.safetensors.index.json` referencing
      //      `../B/shared.safetensors`) MUST be audited during deep shared-SafeTensors deletion protection!
      {
        const fs::path r22c = fs::temp_directory_path() / "vx_codex_r22_p03_hidden_snapshot_shared_st";
        fs::remove_all(r22c, ec);
        const fs::path d_cache = r22c / "cache";
        const fs::path d_snap = d_cache / "org" / "repo" / ".snapshot";
        const fs::path d_b = d_cache / "org" / "repo" / "B";
        fs::create_directories(d_snap, ec);
        fs::create_directories(d_b, ec);
        std::ofstream(d_snap / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"../B/shared.safetensors"}})";
        std::ofstream(d_b / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41"})";
        std::ofstream(d_b / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"shared.safetensors"}})";
        write_min_safetensors(d_b / "shared.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        const std::vector<fs::path> extra22c = {d_b};
        check(!vx::serve::remove_cached_serve_model("B", rid, rerr, d_cache, extra22c) &&
                  fs::exists(d_b / "shared.safetensors", ec),
              "r22-p0-3: hidden .snapshot/model.safetensors.index.json protects B/shared.safetensors");
        fs::remove(d_snap / "model.safetensors.index.json", ec);
        check(vx::serve::remove_cached_serve_model("B", rid, rerr, d_cache, extra22c) &&
                  !fs::exists(d_b / "shared.safetensors", ec),
              "r22-p0-3: `vx rm B` succeeds cleanly once .snapshot index is removed");
        fs::remove_all(r22c, ec);
      }

      // 25d. R22 P0-4: Broken link / stat error sorting BEFORE `model.safetensors.index.json` inside sibling `A/`
      //      MUST NOT abort enumeration AND MUST fail closed protecting `B/shared.safetensors`!
      {
        const fs::path r22d = fs::temp_directory_path() / "vx_codex_r22_p04_stat_err_enum_fail_closed";
        fs::remove_all(r22d, ec);
        const fs::path d_cache = r22d / "cache";
        const fs::path d_a = d_cache / "org" / "repo" / "A";
        const fs::path d_b = d_cache / "org" / "repo" / "B";
        const fs::path d_gone = r22d / "gone_target";
        fs::create_directories(d_a, ec);
        fs::create_directories(d_b, ec);
        fs::create_directories(d_gone, ec);
        std::ofstream(d_a / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"../B/shared.safetensors"}})";
        std::ofstream(d_b / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41"})";
        std::ofstream(d_b / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"shared.safetensors"}})";
        write_min_safetensors(d_b / "shared.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        const fs::path broken_ent = d_a / "00_broken_link";
        bool created_broken = false;
#if defined(_WIN32)
        const std::string jcmd = "cmd /C mklink /J \"" + broken_ent.string() + "\" \"" + d_gone.string() + "\" >NUL 2>&1";
        if (std::system(jcmd.c_str()) == 0) {
          fs::remove_all(d_gone, ec);
          created_broken = true;
        }
#else
        std::error_code lec;
        fs::create_symlink(d_gone / "missing.safetensors", broken_ent, lec);
        if (!lec) {
          fs::remove_all(d_gone, ec);
          created_broken = true;
        }
#endif
        check(created_broken, "r22-p0-4: created broken link entry 00_broken_link before model.safetensors.index.json");
        const std::vector<fs::path> extra22d = {d_b};
        check(!vx::serve::remove_cached_serve_model("B", rid, rerr, d_cache, extra22d) &&
                  fs::exists(d_b / "shared.safetensors", ec),
              "r22-p0-4: broken entry in A/ does NOT abort index enumeration and protects B/shared.safetensors");
        // Even WITHOUT a valid index in A/, the broken stat error itself fails closed on SafeTensors deletion!
        fs::remove(d_a / "model.safetensors.index.json", ec);
        check(!vx::serve::remove_cached_serve_model("B", rid, rerr, d_cache, extra22d) &&
                  fs::exists(d_b / "shared.safetensors", ec),
              "r22-p0-4: unresolved entry stat error in A/ propagates fail-closed protecting B/shared.safetensors");
        fs::remove(broken_ent, ec);
        check(vx::serve::remove_cached_serve_model("B", rid, rerr, d_cache, extra22d) &&
                  !fs::exists(d_b / "shared.safetensors", ec),
              "r22-p0-4: `vx rm B` succeeds once broken entry in A/ is removed");
        fs::remove_all(r22d, ec);
      }

      // 25e. R22 P0-5: Deep single-file SafeTensors reference (`cache/org/repo/A/model.safetensors` linked to
      //      `../B/shared.safetensors`, tested via BOTH hardlink AND symlink when available!) MUST protect B!
      {
        const fs::path r22e = fs::temp_directory_path() / "vx_codex_r22_p05_deep_single_st_link";
        fs::remove_all(r22e, ec);
        const fs::path d_cache = r22e / "cache";
        const fs::path d_a = d_cache / "org" / "repo" / "A";
        const fs::path d_b = d_cache / "org" / "repo" / "B";
        fs::create_directories(d_a, ec);
        fs::create_directories(d_b, ec);
        std::ofstream(d_a / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41"})";
        std::ofstream(d_b / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41"})";
        std::ofstream(d_b / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"w":"shared.safetensors"}})";
        write_min_safetensors(d_b / "shared.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        const std::vector<fs::path> extra22e = {d_b};
        // Hardlink check (unprivileged on BOTH Windows & POSIX!)
        std::error_code hlec;
        fs::create_hard_link(d_b / "shared.safetensors", d_a / "model.safetensors", hlec);
        check(!hlec, "r22-p0-5: created deep single-file hardlink A/model.safetensors -> B/shared.safetensors");
        check(!vx::serve::remove_cached_serve_model("B", rid, rerr, d_cache, extra22e) &&
                  fs::exists(d_b / "shared.safetensors", ec),
              "r22-p0-5: deep single-file A/model.safetensors (hardlink) protects B/shared.safetensors");
        fs::remove(d_a / "model.safetensors", ec);
        // Symlink check (runs on POSIX and Dev-Mode Windows)
        std::error_code slec;
        fs::create_symlink(fs::path("..") / "B" / "shared.safetensors", d_a / "model.safetensors", slec);
        if (!slec) {
          check(!vx::serve::remove_cached_serve_model("B", rid, rerr, d_cache, extra22e) &&
                    fs::exists(d_b / "shared.safetensors", ec),
                "r22-p0-5: deep single-file A/model.safetensors (symlink) protects B/shared.safetensors");
          fs::remove(d_a / "model.safetensors", ec);
        } else {
          std::cerr << "[SKIP] r22-p0-5-symlink: file symlink privilege unavailable (" << slec.message() << ")\n";
        }
        check(vx::serve::remove_cached_serve_model("B", rid, rerr, d_cache, extra22e) &&
                  !fs::exists(d_b / "shared.safetensors", ec),
              "r22-p0-5: `vx rm B` succeeds once deep single-file A/model.safetensors link is removed");
        fs::remove_all(r22e, ec);
      }

      // 25f. R22 P0-6: Oversized (>4 MiB) `manifest.json` with missing comma after number (`"version":1"model_type"`)
      //      and invalid nested syntax MUST fail strict RFC 8259 streaming validation as `CorruptDs41`!
      {
        const fs::path r22f = fs::temp_directory_path() / "vx_codex_r22_p06_strict_streaming_json";
        fs::remove_all(r22f, ec);
        const fs::path d_ds = r22f / "ds";
        const fs::path d_bak = r22f / "backup";
        fs::create_directories(d_ds, ec);
        fs::create_directories(d_bak, ec);
        {
          std::ofstream mf(d_ds / "manifest.json", std::ios::binary);
          const std::string pad(65536, 'p');
          mf << R"({"version":1"model_type":"deepseek_v41","pad":")";
          for (int k = 0; k < 68; ++k) mf << pad;
          mf << R"(","core":"model.safetensors"})";
        }
        write_min_safetensors(d_ds / "model.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        write_synth_gguf6(d_bak / "ds.gguf", {{"general.architecture", "qwen35moe"}});
        check(vx::ds41::sidecar::inspect_ds41_manifest_file(d_ds / "manifest.json") ==
                  vx::ds41::sidecar::ManifestCheckStatus::CorruptDs41,
              "r22-p0-6: strict streaming parser rejects missing comma `1\"model_type\"` as CorruptDs41");
        check(!vx::serve::remove_cached_serve_model("ds", rid, rerr, r22f) &&
                  fs::exists(d_ds / "model.safetensors", ec) &&
                  fs::exists(d_bak / "ds.gguf", ec),
              "r22-p0-6: malformed oversized manifest refuses `vx rm ds` preserving ds/ and backup/ds.gguf");
        // Also verify strict nested object syntax error (`{"meta":{"a":1 "b":2},...}`) fails closed!
        const fs::path d_nested = r22f / "ds_nested";
        fs::create_directories(d_nested, ec);
        {
          std::ofstream nf(d_nested / "manifest.json", std::ios::binary);
          const std::string pad(65536, 'n');
          nf << R"({"meta":{"a":1 "b":2},"pad":")";
          for (int k = 0; k < 68; ++k) nf << pad;
          nf << R"("})";
        }
        check(vx::ds41::sidecar::inspect_ds41_manifest_file(d_nested / "manifest.json") ==
                  vx::ds41::sidecar::ManifestCheckStatus::CorruptDs41,
              "r22-p0-6: strict streaming parser rejects missing comma inside nested object as CorruptDs41");
        fs::remove_all(r22f, ec);
      }

      // 25g. R22 P0-7: Existing locked/unreadable `manifest.json` (and `config.json`) MUST fail closed instead of
      //      returning `NotDs41`, keeping `ds` blocked so `vx rm ds` NEVER falls through to `backup/ds.gguf`!
      {
        const fs::path r22g = fs::temp_directory_path() / "vx_codex_r22_p07_locked_manifest";
        fs::remove_all(r22g, ec);
        const fs::path d_ds = r22g / "ds";
        const fs::path d_bak = r22g / "backup";
        fs::create_directories(d_ds, ec);
        fs::create_directories(d_bak, ec);
        const fs::path man_p = d_ds / "manifest.json";
        std::ofstream(man_p, std::ios::binary)
            << R"({"model_type":"deepseek_v41","core":"model.safetensors"})";
        write_min_safetensors(d_ds / "model.safetensors",
                              R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
        write_synth_gguf6(d_bak / "ds.gguf", {{"general.architecture", "qwen35moe"}});
#if defined(_WIN32)
        HANDLE hlock = CreateFileW(man_p.c_str(), GENERIC_READ | GENERIC_WRITE, 0 /*FileShare.None*/,
                                   nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        check(hlock != INVALID_HANDLE_VALUE, "r22-p0-7: acquired exclusive FileShare.None lock on ds/manifest.json");
        check(vx::ds41::sidecar::inspect_ds41_manifest_file(man_p) ==
                  vx::ds41::sidecar::ManifestCheckStatus::CorruptDs41,
              "r22-p0-7: locked manifest.json classified fail-closed as CorruptDs41 (not NotDs41)");
        check(!vx::serve::remove_cached_serve_model("ds", rid, rerr, r22g) &&
                  fs::exists(d_ds / "model.safetensors", ec) &&
                  fs::exists(d_bak / "ds.gguf", ec),
              "r22-p0-7: locked manifest.json blocks `vx rm ds` preserving ds/ and backup/ds.gguf");
        CloseHandle(hlock);

        // Also test locked config.json (no manifest.json!)
        fs::remove(man_p, ec);
        const fs::path cfg_p = d_ds / "config.json";
        std::ofstream(cfg_p, std::ios::binary) << R"({"model_type":"deepseek_v41"})";
        HANDLE hcfg = CreateFileW(cfg_p.c_str(), GENERIC_READ | GENERIC_WRITE, 0 /*FileShare.None*/,
                                  nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        check(hcfg != INVALID_HANDLE_VALUE, "r22-p0-7: acquired exclusive FileShare.None lock on ds/config.json");
        check(vx::ds41::sidecar::inspect_ds41_config_file(cfg_p) ==
                  vx::ds41::sidecar::ConfigCheckStatus::Unreadable,
              "r22-p0-7: locked config.json classified fail-closed as Unreadable");
        check(!vx::serve::remove_cached_serve_model("ds", rid, rerr, r22g) &&
                  fs::exists(d_ds / "model.safetensors", ec) &&
                  fs::exists(d_bak / "ds.gguf", ec),
              "r22-p0-7: locked config.json blocks `vx rm ds` preserving ds/ and backup/ds.gguf");
        CloseHandle(hcfg);
#else
        if (geteuid() != 0) {
          fs::permissions(man_p, fs::perms::none, fs::perm_options::replace, ec);
          check(vx::ds41::sidecar::inspect_ds41_manifest_file(man_p) ==
                    vx::ds41::sidecar::ManifestCheckStatus::CorruptDs41,
                "r22-p0-7: chmod 000 manifest.json classified fail-closed as CorruptDs41");
          check(!vx::serve::remove_cached_serve_model("ds", rid, rerr, r22g) &&
                    fs::exists(d_ds / "model.safetensors", ec) &&
                    fs::exists(d_bak / "ds.gguf", ec),
                "r22-p0-7: chmod 000 manifest.json blocks `vx rm ds` preserving ds/ and backup/ds.gguf");
          fs::permissions(man_p, fs::perms::owner_all, fs::perm_options::replace, ec);
        }
#endif
        fs::remove_all(r22g, ec);
      }
    }
  }
}

}  // namespace

int main() {
  try {
    test_think_without_prefill_and_budget();
    test_streaming_tool_calls_json_fallback_and_gbnf();
    test_http_endpoints_and_metadata();
    test_configurable_http_limits();
    test_v061_cross_audit_regressions();
    test_dmtp_policy_host();
    test_parse_util_and_env_registry();
    test_grammar_fast_helpers_exact_parity();
    test_mode_presets_and_selection_opts();
    test_v042_jump_forward_and_anthropic_api();
    test_v050_m3_hicache_radix_l2_l3();
    test_v050_m4_async_cpu_overlap();
    test_v050_m6_lora_and_model_hotswap();
    test_pr48_p0_01_prefix_disk_cache_ownership();
    test_pr48_p1_03_no_reuse_blocks_shared_prefix_and_lcp();
    test_pr48_p1_05_l3_promotion_respects_ram_cap();
    test_pr48_p1_08_lora_conflict_while_active();
    test_pr48_p1_12_draft_explicit_zero();
    test_pr48_p1_15_anthropic_stream_input_and_cache_tokens();
    test_pr48_r2_l1_to_l2_eviction_respects_ram_cap();
    test_pr48_r2_atomic_lora_batch_and_multireplica();
    test_pr48_r2_ko_en_penalty_force_propagation();
    test_pr48_r3_sleep_lora_concurrent_request();
    test_pr48_r3_lora_post_mutation_throw_and_fault_latch();
    test_pr48_r4_prefix_compat_hash_chunk_max();
    test_pr48_r5_exact_prompt_reuse_only_for_pf_far();
    test_mistral5_tekken_and_serve_protocol();
    test_v070_gemma4_spm_and_serve_protocol();
    test_v080_production_completeness();
    test_v080_codex_r1_regressions();
    test_v040_usability_suite();
    std::cout << "serve_protocol_fixture: " << g_checks << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "serve_protocol_fixture uncaught exception: " << e.what() << std::endl;
    return 1;
  }
}
