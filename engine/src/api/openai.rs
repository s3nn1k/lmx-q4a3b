use crate::json::Json;
use crate::runtime::{self, GenParams};
use crate::tokenizer::{ChatMessage, Effort, ToolCall};
use std::time::{SystemTime, UNIX_EPOCH};

pub const SSE_DONE: &str = "data: [DONE]\n\n";

pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    pub max_tokens: usize,
    pub effort: Effort,
    pub tools: Option<String>,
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
    let normalized = Json::obj().set("messages", Json::Arr(normalized_messages(items)?));
    let messages = runtime::parse_messages(&normalized);
    let tools = engine_tools(body.get("tools"))?;
    let max_tokens = body.num_of("max_tokens").or_else(|| body.num_of("max_completion_tokens")).map(|value| value.max(1.0) as usize).unwrap_or(usize::MAX);
    let effort = effort_of(body.str_of("reasoning_effort"))?;
    Ok(ChatRequest { messages, max_tokens, effort, tools })
}

fn normalized_messages(items: &[Json]) -> Result<Vec<Json>, String> {
    let mut messages = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        messages.push(normalized_message(item, index)?);
    }
    Ok(messages)
}

fn normalized_message(item: &Json, index: usize) -> Result<Json, String> {
    let content = message_content(item.get("content"), index)?;
    let Json::Obj(pairs) = item else { unreachable!() };
    let mut normalized = Vec::with_capacity(pairs.len() + 1);
    let mut content_set = false;
    for (key, value) in pairs {
        if key == "content" {
            normalized.push((key.clone(), Json::Str(content.clone())));
            content_set = true;
        } else {
            normalized.push((key.clone(), value.clone()));
        }
    }
    if !content_set {
        normalized.push(("content".to_string(), Json::Str(content)));
    }
    Ok(Json::Obj(normalized))
}

fn message_content(content: Option<&Json>, index: usize) -> Result<String, String> {
    match content {
        None | Some(Json::Null) => Ok(String::new()),
        Some(Json::Str(text)) => Ok(text.clone()),
        Some(Json::Arr(parts)) => content_parts(parts, index),
        Some(_) => Err(format!("messages[{index}].content must be a string or an array of text parts")),
    }
}

fn content_parts(parts: &[Json], index: usize) -> Result<String, String> {
    let mut text = String::new();
    for (part_index, part) in parts.iter().enumerate() {
        let Json::Obj(_) = part else {
            return Err(format!("messages[{index}].content[{part_index}] must be an object"));
        };
        let kind = match part.get("type") {
            Some(Json::Str(kind)) => kind.as_str(),
            Some(_) => return Err(format!("messages[{index}].content[{part_index}].type must be a string")),
            None => return Err(format!("messages[{index}].content[{part_index}].type is required")),
        };
        if kind != "text" {
            return Err(format!("messages[{index}].content[{part_index}].type '{kind}' is not supported; only text parts are accepted"));
        }
        let piece = part.str_of("text").ok_or_else(|| format!("messages[{index}].content[{part_index}].text must be a string"))?;
        text.push_str(piece);
    }
    Ok(text)
}

fn engine_tools(tools: Option<&Json>) -> Result<Option<String>, String> {
    let Some(value) = tools else { return Ok(None) };
    if matches!(value, Json::Null) {
        return Ok(None);
    }
    let items = value.as_arr().ok_or("tools must be an array")?;
    let mut lines = String::new();
    for (index, item) in items.iter().enumerate() {
        let kind = item.str_of("type").ok_or_else(|| format!("tools[{index}].type is required"))?;
        if kind != "function" {
            return Err(format!("tools[{index}].type must be function"));
        }
        let function = item.get("function").filter(|value| matches!(value, Json::Obj(_))).ok_or_else(|| format!("tools[{index}].function is required"))?;
        let name = function.str_of("name").filter(|name| !name.is_empty()).ok_or_else(|| format!("tools[{index}].function.name is required"))?;
        let description = match function.get("description") {
            None | Some(Json::Null) => "",
            Some(Json::Str(text)) => text.as_str(),
            _ => return Err(format!("tools[{index}].function.description must be a string")),
        };
        let parameters = match function.get("parameters") {
            None | Some(Json::Null) => Json::obj().set("type", "object").set("properties", Json::obj()),
            Some(value @ Json::Obj(_)) => value.clone(),
            _ => return Err(format!("tools[{index}].function.parameters must be an object")),
        };
        let schema = Json::obj()
            .set("type", "function")
            .set("function", Json::obj().set("name", name).set("description", description).set("parameters", parameters));
        lines.push_str(&schema.to_string());
        lines.push('\n');
    }
    Ok((!lines.is_empty()).then_some(lines))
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
    params.tool_schema = request.tools.clone();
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

    pub fn tool_call_chunks(&self, calls: &[ToolCall]) -> Vec<Json> {
        calls
            .iter()
            .enumerate()
            .map(|(index, call)| {
                let entry = Json::obj()
                    .set("index", index)
                    .set("id", format!("call_{index}"))
                    .set("type", "function")
                    .set("function", Json::obj().set("name", call.name.as_str()).set("arguments", arguments_text(call)));
                self.chunk(Json::obj().set("tool_calls", Json::Arr(vec![entry])), Json::Null)
            })
            .collect()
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

fn arg_value(raw: &str) -> Json {
    match crate::json::parse(raw) {
        Ok(Json::Null) | Err(_) => Json::Str(raw.to_string()),
        Ok(value) => value,
    }
}

fn arguments_text(call: &ToolCall) -> String {
    let mut object = Json::obj();
    for (key, value) in &call.args {
        object.push(key, arg_value(value));
    }
    object.to_string()
}

pub fn calls_from_done(done: &Json) -> Vec<ToolCall> {
    let Some(items) = done.get("calls").and_then(Json::as_arr) else { return Vec::new() };
    items
        .iter()
        .filter_map(|item| {
            let name = item.str_of("name")?.to_string();
            let args = item
                .get("args")
                .and_then(Json::as_arr)
                .map(|pairs| {
                    pairs
                        .iter()
                        .filter_map(|pair| {
                            let parts = pair.as_arr()?;
                            Some((parts.first()?.as_str()?.to_string(), parts.get(1)?.as_str()?.to_string()))
                        })
                        .collect()
                })
                .unwrap_or_default();
            Some(ToolCall { name, args })
        })
        .collect()
}

pub fn finish_reason(done: &Json) -> &'static str {
    let calls = done.get("calls").and_then(Json::as_arr).map(|calls| !calls.is_empty()).unwrap_or(false);
    if calls {
        return "tool_calls";
    }
    let context_full = done.get("stats").and_then(|stats| stats.bool_of("context_full")).unwrap_or(false);
    if context_full { "length" } else { "stop" }
}

pub fn closing_sse(state: &StreamState, done: &Json) -> String {
    let mut payload = String::new();
    for chunk in state.tool_call_chunks(&calls_from_done(done)) {
        payload.push_str(&sse_data(&chunk));
    }
    payload.push_str(&sse_data(&state.final_chunk(finish_reason(done), &usage_of(done))));
    payload.push_str(SSE_DONE);
    payload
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
    fn normalizes_pi_request_with_text_parts_and_tools() {
        let parsed = request(
            r#"{"stream":true,"messages":[{"role":"system","content":"be brief"},{"role":"user","content":[{"type":"text","text":"hi"}]}],"tools":[{"type":"function","function":{"name":"get_time","description":"Clock","parameters":{"type":"object","properties":{}}}}]}"#,
        )
        .unwrap();
        assert_eq!(parsed.messages.len(), 2);
        assert_eq!(parsed.messages[0].content, "be brief");
        assert_eq!(parsed.messages[1].content, "hi");
        assert!(parsed.tools.as_deref().unwrap().contains("\"name\":\"get_time\""));
    }

    #[test]
    fn concatenates_text_parts_and_normalizes_every_role() {
        let parsed = request(
            r#"{"stream":true,"messages":[{"role":"system","content":[{"type":"text","text":"sys "},{"type":"text","text":"prompt"}]},{"role":"user","content":[{"type":"text","text":"hel"},{"type":"text","text":"lo"}]},{"role":"assistant","content":[{"type":"text","text":"reply"}]},{"role":"tool","content":[{"type":"text","text":"sunny"}]}]}"#,
        )
        .unwrap();
        assert_eq!(parsed.messages[0].content, "sys prompt");
        assert_eq!(parsed.messages[1].content, "hello");
        assert_eq!(parsed.messages[2].content, "reply");
        assert_eq!(parsed.messages[3].content, "sunny");
    }

    #[test]
    fn empty_null_and_missing_content_become_empty_string() {
        let parsed = request(r#"{"stream":true,"messages":[{"role":"user","content":[]},{"role":"assistant","content":null},{"role":"system"},{"role":"user","content":""}]}"#).unwrap();
        assert_eq!(parsed.messages.len(), 4);
        assert!(parsed.messages.iter().all(|message| message.content.is_empty()));
    }

    #[test]
    fn rejects_unsupported_content_parts_and_types() {
        let with_messages = |messages: &str| {
            let raw = format!(r#"{{"stream":true,"messages":{messages}}}"#);
            request(&raw).err()
        };
        assert_eq!(
            with_messages(r#"[{"role":"user","content":[{"type":"text","text":"hi"},{"type":"image_url","image_url":{"url":"data:"}}]}]"#).as_deref(),
            Some("messages[0].content[1].type 'image_url' is not supported; only text parts are accepted")
        );
        assert_eq!(
            with_messages(r#"[{"role":"user","content":[{"type":"audio","data":"..."}]}]"#).as_deref(),
            Some("messages[0].content[0].type 'audio' is not supported; only text parts are accepted")
        );
        assert_eq!(
            with_messages(r#"[{"role":"user","content":[{"type":"toolCall","name":"x"}]}]"#).as_deref(),
            Some("messages[0].content[0].type 'toolCall' is not supported; only text parts are accepted")
        );
        assert_eq!(
            with_messages(r#"[{"role":"user","content":["hi"]}]"#).as_deref(),
            Some("messages[0].content[0] must be an object")
        );
        assert_eq!(
            with_messages(r#"[{"role":"user","content":[null]}]"#).as_deref(),
            Some("messages[0].content[0] must be an object")
        );
        assert_eq!(
            with_messages(r#"[{"role":"user","content":[{"text":"no type"}]}]"#).as_deref(),
            Some("messages[0].content[0].type is required")
        );
        assert_eq!(
            with_messages(r#"[{"role":"user","content":[{"type":"text"}]}]"#).as_deref(),
            Some("messages[0].content[0].text must be a string")
        );
        assert_eq!(
            with_messages(r#"[{"role":"user","content":42}]"#).as_deref(),
            Some("messages[0].content must be a string or an array of text parts")
        );
        assert_eq!(
            with_messages(r#"[{"role":"user","content":{"type":"text","text":"hi"}}]"#).as_deref(),
            Some("messages[0].content must be a string or an array of text parts")
        );
    }

    #[test]
    fn keeps_string_tool_content_and_reasoning_field() {
        let parsed = request(
            r#"{"stream":true,"messages":[{"role":"user","content":"weather?"},{"role":"assistant","content":null,"reasoning":"lookup","tool_calls":[{"id":"call_0","type":"function","function":{"name":"get_weather","arguments":"{}"}}]},{"role":"tool","tool_call_id":"call_0","content":"sunny"}]}"#,
        )
        .unwrap();
        assert_eq!(parsed.messages[1].content, "");
        assert_eq!(parsed.messages[1].reasoning, "lookup");
        assert_eq!(parsed.messages[1].tool_calls.len(), 1);
        assert_eq!(parsed.messages[2].role, "tool");
        assert_eq!(parsed.messages[2].content, "sunny");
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
        assert_eq!(params.tool_schema, None);
        assert!(!params.real);
        let tuned = gen_params(&parsed, false);
        assert!(tuned.real);
    }

    #[test]
    fn converts_openai_tools_into_engine_schema() {
        let parsed = request(
            r#"{"stream":true,"messages":[{"role":"user","content":"weather?"}],"tool_choice":"auto","tools":[{"type":"function","function":{"name":"get_weather","description":"Weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},{"type":"function","function":{"name":"get_time"}}]}"#,
        )
        .unwrap();
        let schema = parsed.tools.as_deref().unwrap();
        assert_eq!(
            schema,
            "{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Weather for a city\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}\n{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"description\":\"\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}\n"
        );
        assert_eq!(gen_params(&parsed, true).tool_schema.as_deref(), Some(schema));
        let absent = request(r#"{"stream":true,"messages":[{"role":"user","content":"hi"}]}"#).unwrap();
        assert_eq!(absent.tools, None);
        let empty = request(r#"{"stream":true,"messages":[{"role":"user","content":"hi"}],"tools":[]}"#).unwrap();
        assert_eq!(empty.tools, None);
    }

    #[test]
    fn rejects_malformed_tools() {
        let with_tools = |tools: &str| {
            let raw = format!(r#"{{"stream":true,"messages":[{{"role":"user","content":"hi"}}],"tools":{tools}}}"#);
            request(&raw).err()
        };
        assert_eq!(with_tools(r#"{"name":"x"}"#).as_deref(), Some("tools must be an array"));
        assert_eq!(with_tools(r#"[{"type":"computer","function":{"name":"x"}}]"#).as_deref(), Some("tools[0].type must be function"));
        assert_eq!(with_tools(r#"[{"type":"function"}]"#).as_deref(), Some("tools[0].function is required"));
        assert_eq!(with_tools(r#"[{"type":"function","function":{"description":"no name"}}]"#).as_deref(), Some("tools[0].function.name is required"));
        assert_eq!(with_tools(r#"[{"type":"function","function":{"name":"x","description":1}}]"#).as_deref(), Some("tools[0].function.description must be a string"));
        assert_eq!(with_tools(r#"[{"type":"function","function":{"name":"x","parameters":[]}}]"#).as_deref(), Some("tools[0].function.parameters must be an object"));
    }

    #[test]
    fn maps_openai_tool_history_to_engine_messages() {
        let parsed = request(
            r#"{"stream":true,"messages":[{"role":"user","content":"Weather in Paris?"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\",\"days\":2}"}},{"id":"call_1","type":"function","function":{"arguments":"{\"city\":\"Rome\"}"}}]},{"role":"tool","tool_call_id":"call_0","content":"sunny, 21 C"},{"role":"assistant","content":"","tool_calls":[{"name":"get_time","args":{"zone":"Europe/Paris"}}]}]}"#,
        )
        .unwrap();
        assert_eq!(parsed.messages.len(), 4);
        assert_eq!(parsed.messages[1].role, "assistant");
        assert_eq!(parsed.messages[1].content, "");
        assert_eq!(parsed.messages[1].tool_calls.len(), 1);
        assert_eq!(parsed.messages[1].tool_calls[0].name, "get_weather");
        assert_eq!(parsed.messages[1].tool_calls[0].args, vec![("city".to_string(), "Paris".to_string()), ("days".to_string(), "2".to_string())]);
        assert_eq!(parsed.messages[2].role, "tool");
        assert_eq!(parsed.messages[2].content, "sunny, 21 C");
        assert_eq!(parsed.messages[3].tool_calls.len(), 1);
        assert_eq!(parsed.messages[3].tool_calls[0].name, "get_time");
        assert_eq!(parsed.messages[3].tool_calls[0].args, vec![("zone".to_string(), "Europe/Paris".to_string())]);
    }

    #[test]
    fn builds_tool_call_sse_chunks_and_finish_reason() {
        let done = json::parse(
            r#"{"type":"done","cancelled":false,"calls":[{"name":"get_weather","args":[["city","Paris"],["days","2"],["metric","true"]]},{"name":"get_time","args":[["zone","Europe/Paris"]]}],"stats":{"tokens":9,"prompt_tokens":30,"context_full":false}}"#,
        )
        .unwrap();
        let calls = calls_from_done(&done);
        assert_eq!(calls.len(), 2);
        let state = StreamState::new("chatcmpl-1".into(), "m".into(), 1700000000);
        let chunks = state.tool_call_chunks(&calls);
        assert_eq!(chunks.len(), 2);
        assert_eq!(
            chunks[0].to_string(),
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\",\"days\":2,\"metric\":true}"}}]},"finish_reason":null}]}"#
        );
        assert_eq!(
            chunks[1].to_string(),
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_1","type":"function","function":{"name":"get_time","arguments":"{\"zone\":\"Europe/Paris\"}"}}]},"finish_reason":null}]}"#
        );
        assert_eq!(finish_reason(&done), "tool_calls");
        let expected = format!(
            "{}{}{}{}",
            sse_data(&chunks[0]),
            sse_data(&chunks[1]),
            sse_data(&state.final_chunk("tool_calls", &usage_of(&done))),
            SSE_DONE
        );
        assert_eq!(closing_sse(&state, &done), expected);
        let plain = json::parse(r#"{"type":"done","calls":[],"stats":{"tokens":4,"prompt_tokens":10,"context_full":false}}"#).unwrap();
        assert!(calls_from_done(&plain).is_empty());
        assert_eq!(finish_reason(&plain), "stop");
        assert_eq!(closing_sse(&state, &plain), format!("{}{}", sse_data(&state.final_chunk("stop", &usage_of(&plain))), SSE_DONE));
        let full = json::parse(r#"{"type":"done","calls":[],"stats":{"context_full":true}}"#).unwrap();
        assert_eq!(finish_reason(&full), "length");
        let full_with_call = json::parse(r#"{"type":"done","calls":[{"name":"get_time","args":[]}],"stats":{"context_full":true}}"#).unwrap();
        assert_eq!(finish_reason(&full_with_call), "tool_calls");
    }
}
