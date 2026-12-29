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

pub struct StreamState {
    id: String,
    model: String,
    created: u64,
}

impl StreamState {
    pub fn new(id: String, model: String, created: u64) -> StreamState {
        StreamState { id, model, created }
    }

    pub fn role_chunk(&self) -> Json {
        self.chunk(Json::obj().set("role", "assistant"), Json::Null)
    }

    pub fn content_chunk(&self, think: bool, text: &str) -> Option<Json> {
        if think || text.is_empty() {
            return None;
        }
        Some(self.chunk(Json::obj().set("content", text), Json::Null))
    }

    pub fn final_chunk(&self, finish_reason: &str) -> Json {
        self.chunk(Json::obj(), finish_reason)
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
        let state = StreamState::new("chatcmpl-1".into(), "qwen4-35b-a3b".into(), 1700000000);
        assert_eq!(
            state.role_chunk().to_string(),
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"qwen4-35b-a3b","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}"#
        );
        assert!(state.content_chunk(true, "thinking").is_none());
        assert!(state.content_chunk(false, "").is_none());
        assert_eq!(
            state.content_chunk(false, "hello").unwrap().to_string(),
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"qwen4-35b-a3b","choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":null}]}"#
        );
        assert_eq!(
            state.final_chunk("stop").to_string(),
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"qwen4-35b-a3b","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#
        );
        assert_eq!(sse_data(&state.final_chunk("length")), format!("data: {}\n\n", state.final_chunk("length")));
        assert_eq!(SSE_DONE, "data: [DONE]\n\n");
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
