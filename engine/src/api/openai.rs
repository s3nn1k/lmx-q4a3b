use crate::json::Json;
use crate::runtime::{self, GenParams};
use crate::tokenizer::{ChatMessage, Effort};
use std::time::{SystemTime, UNIX_EPOCH};

pub const SSE_DONE: &str = "data: [DONE]\n\n";

pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    pub max_tokens: usize,
    pub effort: Effort,
}

pub fn parse_chat(body: &Json) -> Result<ChatRequest, String> {
    if body.bool_of("stream") != Some(true) {
        return Err("stream must be true".into());
    }
    let items = body.get("messages").and_then(Json::as_arr).filter(|items| !items.is_empty()).ok_or("messages must be a non-empty array")?;
    let valid_roles = items.iter().all(|item| matches!(item.str_of("role"), Some("user" | "assistant" | "system" | "tool")));
    if !valid_roles {
        return Err("messages must use roles user, assistant, system or tool".into());
    }
    let messages = runtime::parse_messages(body);
    let max_tokens = body.num_of("max_tokens").or_else(|| body.num_of("max_completion_tokens")).map(|value| value.max(1.0) as usize).unwrap_or(usize::MAX);
    let effort = effort_of(body.str_of("reasoning_effort"))?;
    Ok(ChatRequest { messages, max_tokens, effort })
}

fn effort_of(value: Option<&str>) -> Result<Effort, String> {
    let Some(raw) = value else {
        return Ok(Effort::Off);
    };
    let normalized = match raw {
        "medium" => "high",
        "minimal" => "low",
        other => other,
    };
    Effort::parse(normalized).ok_or_else(|| format!("unsupported reasoning_effort '{raw}'"))
}

pub fn gen_params(request: &ChatRequest, turbo: bool) -> GenParams {
    let mut params = GenParams::for_effort(request.effort, request.max_tokens);
    params.real = !turbo;
    params
}

pub fn models_json(model: &str) -> Json {
    Json::obj().set("object", "list").set("data", Json::Arr(vec![Json::obj().set("id", model).set("object", "model")]))
}

pub fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|elapsed| elapsed.as_secs()).unwrap_or(0)
}

struct StreamPart {
    buffer: String,
    shown: String,
}

impl StreamPart {
    fn new() -> StreamPart {
        StreamPart { buffer: String::new(), shown: String::new() }
    }

    fn push(&mut self, redo: bool, text: &str) -> String {
        if redo {
            self.buffer = text.to_string();
        } else {
            self.buffer.push_str(text);
        }
        let delta = if self.buffer.starts_with(&self.shown) {
            self.buffer[self.shown.len()..].to_string()
        } else {
            self.buffer.clone()
        };
        self.shown = self.buffer.clone();
        delta
    }
}

pub struct StreamState {
    id: String,
    model: String,
    created: u64,
    reasoning: StreamPart,
    content: StreamPart,
}

impl StreamState {
    pub fn new(id: String, model: String, created: u64) -> StreamState {
        StreamState { id, model, created, reasoning: StreamPart::new(), content: StreamPart::new() }
    }

    pub fn role_chunk(&self) -> Json {
        self.chunk(Json::obj().set("role", "assistant"), Json::Null)
    }

    pub fn token_chunk(&mut self, think: bool, redo: bool, text: &str) -> Option<Json> {
        let delta = if think { self.reasoning.push(redo, text) } else { self.content.push(redo, text) };
        if delta.is_empty() {
            return None;
        }
        let key = if think { "reasoning_content" } else { "content" };
        Some(self.chunk(Json::obj().set(key, delta), Json::Null))
    }

    pub fn final_chunk(&self, finish_reason: &str, usage: &Json) -> Json {
        self.chunk(Json::obj(), finish_reason).set("usage", usage.clone())
    }

    fn chunk(&self, delta: Json, finish_reason: impl Into<Json>) -> Json {
        Json::obj()
            .set("id", self.id.as_str())
            .set("object", "chat.completion.chunk")
            .set("created", self.created)
            .set("model", self.model.as_str())
            .set("choices", Json::Arr(vec![Json::obj().set("index", 0u64).set("delta", delta).set("finish_reason", finish_reason)]))
    }
}

pub fn finish_reason(done: &Json) -> &'static str {
    let context_full = done.get("stats").and_then(|stats| stats.bool_of("context_full")).unwrap_or(false);
    if context_full { "length" } else { "stop" }
}

pub fn usage_of(done: &Json) -> Json {
    let stats = done.get("stats");
    let prompt_tokens = stats.and_then(|stats| stats.num_of("prompt_tokens")).unwrap_or(0.0) as u64;
    let completion_tokens = stats.and_then(|stats| stats.num_of("tokens")).unwrap_or(0.0) as u64;
    Json::obj()
        .set("prompt_tokens", prompt_tokens)
        .set("completion_tokens", completion_tokens)
        .set("total_tokens", prompt_tokens.saturating_add(completion_tokens))
}

pub fn sse_data(json: &Json) -> String {
    format!("data: {json}\n\n")
}

pub fn error_sse(message: &str) -> String {
    let body = Json::obj().set("error", Json::obj().set("message", message).set("type", "server_error"));
    sse_data(&body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json;

    fn request(raw: &str) -> Result<ChatRequest, String> {
        parse_chat(&json::parse(raw).unwrap())
    }

    fn delta_text(chunk: &Json, key: &str) -> Option<String> {
        let choices = chunk.get("choices")?.as_arr()?;
        let delta = choices.first()?.get("delta")?;
        delta.str_of(key).map(str::to_string)
    }

    #[test]
    fn parses_messages_and_defaults() {
        let parsed = request(r#"{"stream":true,"messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hi"}]}"#).unwrap();
        assert_eq!(parsed.messages.len(), 2);
        assert_eq!(parsed.messages[0].role, "system");
        assert_eq!(parsed.messages[1].content, "hi");
        assert_eq!(parsed.max_tokens, usize::MAX);
        assert_eq!(parsed.effort, Effort::Off);
    }

    #[test]
    fn maps_reasoning_effort() {
        let of = |value: &str| {
            let raw = format!(r#"{{"stream":true,"messages":[{{"role":"user","content":"hi"}}],"reasoning_effort":"{value}"}}"#);
            request(&raw).unwrap().effort
        };
        assert_eq!(of("off"), Effort::Off);
        assert_eq!(of("low"), Effort::Low);
        assert_eq!(of("minimal"), Effort::Low);
        assert_eq!(of("medium"), Effort::High);
        assert_eq!(of("high"), Effort::High);
        assert_eq!(of("xhigh"), Effort::XHigh);
        let bad = request(r#"{"stream":true,"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"extreme"}"#);
        assert_eq!(bad.err().unwrap(), "unsupported reasoning_effort 'extreme'");
    }

    #[test]
    fn accepts_max_completion_tokens_fallback() {
        let parsed = request(r#"{"stream":true,"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":64}"#).unwrap();
        assert_eq!(parsed.max_tokens, 64);
        let clamped = request(r#"{"stream":true,"messages":[{"role":"user","content":"hi"}],"max_tokens":0}"#).unwrap();
        assert_eq!(clamped.max_tokens, 1);
    }

    #[test]
    fn rejects_missing_messages_bad_stream_and_roles() {
        assert_eq!(request(r#"{"stream":true}"#).err().unwrap(), "messages must be a non-empty array");
        assert_eq!(request(r#"{"stream":true,"messages":[]}"#).err().unwrap(), "messages must be a non-empty array");
        assert_eq!(request(r#"{"messages":[{"role":"user","content":"hi"}]}"#).err().unwrap(), "stream must be true");
        assert_eq!(request(r#"{"stream":false,"messages":[{"role":"user","content":"hi"}]}"#).err().unwrap(), "stream must be true");
        assert_eq!(request(r#"{"stream":true,"messages":[{"role":"alien","content":"hi"}]}"#).err().unwrap(), "messages must use roles user, assistant, system or tool");
    }

    #[test]
    fn lists_single_model() {
        assert_eq!(models_json("qwen4-35b-a3b").to_string(), r#"{"object":"list","data":[{"id":"qwen4-35b-a3b","object":"model"}]}"#);
    }

    #[test]
    fn builds_role_delta_and_final_chunks() {
        let mut state = StreamState::new("chatcmpl-1".into(), "qwen4-35b-a3b".into(), 1700000000);
        assert_eq!(
            state.role_chunk().to_string(),
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"qwen4-35b-a3b","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}"#
        );
        assert_eq!(
            state.token_chunk(true, false, "thinking").unwrap().to_string(),
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"qwen4-35b-a3b","choices":[{"index":0,"delta":{"reasoning_content":"thinking"},"finish_reason":null}]}"#
        );
        assert_eq!(
            state.token_chunk(false, false, "hello").unwrap().to_string(),
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"qwen4-35b-a3b","choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":null}]}"#
        );
        assert!(state.token_chunk(false, false, "").is_none());
        let usage = json::parse(r#"{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}"#).unwrap();
        assert_eq!(
            state.final_chunk("stop", &usage).to_string(),
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"qwen4-35b-a3b","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}}"#
        );
        assert_eq!(sse_data(&state.final_chunk("length", &usage)), format!("data: {}\n\n", state.final_chunk("length", &usage)));
        assert_eq!(SSE_DONE, "data: [DONE]\n\n");
    }

    #[test]
    fn reasoning_and_content_stay_separate() {
        let mut state = StreamState::new("chatcmpl-1".into(), "m".into(), 1);
        let think = state.token_chunk(true, false, "plan ").unwrap();
        assert_eq!(delta_text(&think, "reasoning_content").as_deref(), Some("plan "));
        assert_eq!(delta_text(&think, "content"), None);
        let redone = state.token_chunk(true, true, "plan more").unwrap();
        assert_eq!(delta_text(&redone, "reasoning_content").as_deref(), Some("more"));
        let content = state.token_chunk(false, false, "answer").unwrap();
        assert_eq!(delta_text(&content, "content").as_deref(), Some("answer"));
        assert_eq!(delta_text(&content, "reasoning_content"), None);
        let more = state.token_chunk(true, false, "!").unwrap();
        assert_eq!(delta_text(&more, "reasoning_content").as_deref(), Some("!"));
        let kept = state.token_chunk(false, false, "!").unwrap();
        assert_eq!(delta_text(&kept, "content").as_deref(), Some("!"));
        assert!(state.token_chunk(true, false, "").is_none());
    }

    #[test]
    fn redo_longer_text_sends_only_new_suffix() {
        let mut state = StreamState::new("chatcmpl-1".into(), "m".into(), 1);
        let first = state.token_chunk(false, false, "ab").unwrap();
        assert_eq!(delta_text(&first, "content").as_deref(), Some("ab"));
        let extended = state.token_chunk(false, true, "abc").unwrap();
        assert_eq!(delta_text(&extended, "content").as_deref(), Some("c"));
        let next = state.token_chunk(false, false, "d").unwrap();
        assert_eq!(delta_text(&next, "content").as_deref(), Some("d"));
    }

    #[test]
    fn redo_multibyte_text_sends_suffix_at_char_boundary() {
        let mut state = StreamState::new("chatcmpl-1".into(), "m".into(), 1);
        let first = state.token_chunk(false, false, "план").unwrap();
        assert_eq!(delta_text(&first, "content").as_deref(), Some("план"));
        let extended = state.token_chunk(false, true, "план ещё").unwrap();
        assert_eq!(delta_text(&extended, "content").as_deref(), Some(" ещё"));
    }

    #[test]
    fn redo_in_reasoning_does_not_move_content() {
        let mut state = StreamState::new("chatcmpl-1".into(), "m".into(), 1);
        state.token_chunk(false, false, "abc").unwrap();
        state.token_chunk(true, false, "thinking").unwrap();
        let think = state.token_chunk(true, true, "x").unwrap();
        assert_eq!(delta_text(&think, "reasoning_content").as_deref(), Some("x"));
        assert_eq!(delta_text(&think, "content"), None);
        let content = state.token_chunk(false, true, "abcdY").unwrap();
        assert_eq!(delta_text(&content, "content").as_deref(), Some("dY"));
        assert_eq!(delta_text(&content, "reasoning_content"), None);
    }

    #[test]
    fn redo_shorter_text_is_resent_whole_because_sse_cannot_roll_back() {
        let mut state = StreamState::new("chatcmpl-1".into(), "m".into(), 1);
        state.token_chunk(false, false, "abc").unwrap();
        let shortened = state.token_chunk(false, true, "a").unwrap();
        assert_eq!(delta_text(&shortened, "content").as_deref(), Some("a"));
        let next = state.token_chunk(false, false, "b").unwrap();
        assert_eq!(delta_text(&next, "content").as_deref(), Some("b"));
    }

    #[test]
    fn redo_changed_text_is_sent_whole() {
        let mut state = StreamState::new("chatcmpl-1".into(), "m".into(), 1);
        state.token_chunk(false, false, "abc").unwrap();
        let replaced = state.token_chunk(false, true, "xyz").unwrap();
        assert_eq!(delta_text(&replaced, "content").as_deref(), Some("xyz"));
        let next = state.token_chunk(false, false, "!").unwrap();
        assert_eq!(delta_text(&next, "content").as_deref(), Some("!"));
    }

    #[test]
    fn redo_empty_clears_buffer_and_emitted_prefix() {
        let mut state = StreamState::new("chatcmpl-1".into(), "m".into(), 1);
        state.token_chunk(false, false, "abc").unwrap();
        assert!(state.token_chunk(false, true, "").is_none());
        let rewritten = state.token_chunk(false, true, "abcX").unwrap();
        assert_eq!(delta_text(&rewritten, "content").as_deref(), Some("abcX"));
    }

    #[test]
    fn final_chunk_carries_usage_from_done_stats() {
        let state = StreamState::new("chatcmpl-1".into(), "m".into(), 1);
        let done = json::parse(r#"{"type":"done","stats":{"tokens":7,"prompt_tokens":19,"context_full":false}}"#).unwrap();
        let usage = usage_of(&done);
        assert_eq!(usage.to_string(), r#"{"prompt_tokens":19,"completion_tokens":7,"total_tokens":26}"#);
        let stop = state.final_chunk(finish_reason(&done), &usage);
        assert_eq!(stop.get("usage").map(Json::to_string).as_deref(), Some(r#"{"prompt_tokens":19,"completion_tokens":7,"total_tokens":26}"#));
        let full = json::parse(r#"{"type":"done","stats":{"tokens":3,"prompt_tokens":10,"context_full":true}}"#).unwrap();
        let length = state.final_chunk(finish_reason(&full), &usage_of(&full));
        assert_eq!(delta_text(&length, "content"), None);
        assert_eq!(length.get("usage").map(Json::to_string).as_deref(), Some(r#"{"prompt_tokens":10,"completion_tokens":3,"total_tokens":13}"#));
        let bare = json::parse(r#"{"type":"done"}"#).unwrap();
        assert_eq!(usage_of(&bare).to_string(), r#"{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}"#);
    }

    #[test]
    fn finish_reason_follows_context_full() {
        let done = json::parse(r#"{"type":"done","stats":{"context_full":false}}"#).unwrap();
        assert_eq!(finish_reason(&done), "stop");
        let full = json::parse(r#"{"type":"done","stats":{"context_full":true}}"#).unwrap();
        assert_eq!(finish_reason(&full), "length");
        let bare = json::parse(r#"{"type":"done"}"#).unwrap();
        assert_eq!(finish_reason(&bare), "stop");
    }

    #[test]
    fn gen_params_apply_effort_and_max_tokens() {
        let parsed = request(r#"{"stream":true,"messages":[{"role":"user","content":"hi"}],"max_tokens":32,"reasoning_effort":"medium"}"#).unwrap();
        let params = gen_params(&parsed, true);
        assert_eq!(params.effort, Effort::High);
        assert_eq!(params.max_tokens, 32);
        assert!(!params.real);
        let tuned = gen_params(&parsed, false);
        assert!(tuned.real);
    }
}
