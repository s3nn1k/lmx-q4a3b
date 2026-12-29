use crate::ipc;
use crate::json::{self, Json};
use crate::runtime;
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use super::http;
use super::openai;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Route {
    Models,
    ChatCompletions,
    NotFound,
    MethodNotAllowed,
}

pub fn route(method: &str, path: &str) -> Route {
    match (method, path) {
        ("GET", "/v1/models") => Route::Models,
        ("POST", "/v1/chat/completions") => Route::ChatCompletions,
        (_, "/v1/models") | (_, "/v1/chat/completions") => Route::MethodNotAllowed,
        _ => Route::NotFound,
    }
}

pub struct Server {
    model: String,
    turbo: bool,
    engine: Arc<runtime::Engine>,
    next_id: AtomicU64,
    active: Mutex<()>,
}

impl Server {
    pub fn new(model: String, turbo: bool, engine: Arc<runtime::Engine>) -> Server {
        Server { model, turbo, engine, next_id: AtomicU64::new(0), active: Mutex::new(()) }
    }
}

struct CaptureGuard;

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        ipc::release();
    }
}

pub fn serve(listener: TcpListener, server: Server) {
    let server = Arc::new(server);
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let server = Arc::clone(&server);
                std::thread::spawn(move || {
                    if let Err(e) = handle_connection(stream, &server) {
                        ipc::log("error", format!("api request failed: {e}"));
                    }
                });
            }
            Err(e) => ipc::log("error", format!("api accept failed: {e}")),
        }
    }
}

fn handle_connection(mut stream: TcpStream, server: &Server) -> Result<(), String> {
    let request = match http::read_request(&mut stream) {
        Ok(request) => request,
        Err(message) => {
            http::respond_error(&mut stream, 400, &message).map_err(|e| e.to_string())?;
            return Ok(());
        }
    };
    match route(&request.method, &request.path) {
        Route::Models => http::respond_json(&mut stream, 200, &openai::models_json(&server.model)).map_err(|e| e.to_string())?,
        Route::ChatCompletions => chat(stream, server, &request.body)?,
        Route::NotFound => http::respond_error(&mut stream, 404, "not found").map_err(|e| e.to_string())?,
        Route::MethodNotAllowed => http::respond_error(&mut stream, 405, "method not allowed").map_err(|e| e.to_string())?,
    }
    Ok(())
}

fn respond_failure(stream: &mut Option<TcpStream>, status: u16, message: &str) -> Result<(), String> {
    match stream.as_mut() {
        Some(stream) => http::respond_error(stream, status, message).map_err(|e| e.to_string()),
        None => Ok(()),
    }
}

fn ensure_sse(writer: &mut Option<http::ChunkedWriter<TcpStream>>, stream: &mut Option<TcpStream>, state: &openai::StreamState) -> Result<(), String> {
    if writer.is_some() {
        return Ok(());
    }
    let socket = stream.take().ok_or("connection is already closed")?;
    let mut started = http::ChunkedWriter::start(socket, "text/event-stream").map_err(|e| format!("write failed: {e}"))?;
    let role = openai::sse_data(&state.role_chunk());
    started.write_chunk(role.as_bytes()).map_err(|e| format!("write failed: {e}"))?;
    *writer = Some(started);
    Ok(())
}

fn fail_stream(writer: &mut Option<http::ChunkedWriter<TcpStream>>, stream: &mut Option<TcpStream>, message: &str) -> Result<(), String> {
    match writer.as_mut() {
        Some(writer) => {
            let payload = openai::error_sse(message);
            let _ = writer.write_chunk(payload.as_bytes());
            let _ = writer.finish();
            Ok(())
        }
        None => respond_failure(stream, 500, message),
    }
}

fn drain_generation(events: &mpsc::Receiver<Json>, generation_id: &str) {
    while let Ok(event) = events.recv() {
        if event.str_of("id") == Some(generation_id) && event.str_of("type") == Some("generation_finished") {
            return;
        }
    }
}

fn chat(stream: TcpStream, server: &Server, body: &[u8]) -> Result<(), String> {
    let mut stream = Some(stream);
    let text = match std::str::from_utf8(body) {
        Ok(text) => text,
        Err(_) => return respond_failure(&mut stream, 400, "request body is not utf-8"),
    };
    let payload = match json::parse(text) {
        Ok(payload) => payload,
        Err(e) => return respond_failure(&mut stream, 400, &format!("invalid json: {e}")),
    };
    let request = match openai::parse_chat(&payload) {
        Ok(request) => request,
        Err(e) => return respond_failure(&mut stream, 400, &e),
    };
    let _active = server.active.lock().unwrap_or_else(|e| e.into_inner());
    let sequence = server.next_id.fetch_add(1, Ordering::SeqCst) + 1;
    let generation_id = format!("api-{sequence}");
    let (events_tx, events_rx) = mpsc::channel();
    ipc::capture(events_tx.clone());
    let _capture = CaptureGuard;
    let cancel = Arc::new(AtomicBool::new(false));
    let engine = Arc::clone(&server.engine);
    let params = openai::gen_params(&request, server.turbo);
    let worker_id = generation_id.clone();
    let worker_cancel = Arc::clone(&cancel);
    std::thread::spawn(move || {
        runtime::await_warm(&worker_cancel);
        runtime::generate(engine, worker_id.clone(), request.messages, params, worker_cancel);
        let _ = events_tx.send(Json::obj().set("type", "generation_finished").set("id", worker_id.as_str()));
    });
    let state = openai::StreamState::new(format!("chatcmpl-{sequence}"), server.model.clone(), openai::unix_now());
    let mut writer: Option<http::ChunkedWriter<TcpStream>> = None;
    loop {
        let event = match events_rx.recv() {
            Ok(event) => event,
            Err(_) => return fail_stream(&mut writer, &mut stream, "generation ended unexpectedly"),
        };
        if event.str_of("id") != Some(generation_id.as_str()) {
            continue;
        }
        match event.str_of("type").unwrap_or("") {
            "tokens" => {
                let think = event.bool_of("think").unwrap_or(false);
                let text = event.str_of("text").unwrap_or("");
                let Some(chunk) = state.content_chunk(think, text) else { continue };
                if let Err(e) = ensure_sse(&mut writer, &mut stream, &state) {
                    cancel.store(true, Ordering::Relaxed);
                    drain_generation(&events_rx, &generation_id);
                    return Err(e);
                }
                if let Some(writer) = writer.as_mut() {
                    let payload = openai::sse_data(&chunk);
                    if let Err(e) = writer.write_chunk(payload.as_bytes()) {
                        cancel.store(true, Ordering::Relaxed);
                        drain_generation(&events_rx, &generation_id);
                        return Err(format!("write failed: {e}"));
                    }
                }
            }
            "done" => {
                if let Err(e) = ensure_sse(&mut writer, &mut stream, &state) {
                    cancel.store(true, Ordering::Relaxed);
                    drain_generation(&events_rx, &generation_id);
                    return Err(e);
                }
                if let Some(writer) = writer.as_mut() {
                    let final_chunk = state.final_chunk(openai::finish_reason(&event));
                    let payload = format!("{}{}", openai::sse_data(&final_chunk), openai::SSE_DONE);
                    if let Err(e) = writer.write_chunk(payload.as_bytes()).and_then(|_| writer.finish()) {
                        drain_generation(&events_rx, &generation_id);
                        return Err(format!("write failed: {e}"));
                    }
                }
                return Ok(());
            }
            "error" => {
                let message = event.str_of("message").unwrap_or("generation failed").to_string();
                return fail_stream(&mut writer, &mut stream, &message);
            }
            "generation_finished" => {
                return fail_stream(&mut writer, &mut stream, "generation ended without a response");
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_known_paths_and_methods() {
        assert_eq!(route("GET", "/v1/models"), Route::Models);
        assert_eq!(route("POST", "/v1/chat/completions"), Route::ChatCompletions);
        assert_eq!(route("DELETE", "/v1/models"), Route::MethodNotAllowed);
        assert_eq!(route("GET", "/v1/chat/completions"), Route::MethodNotAllowed);
        assert_eq!(route("GET", "/v1/other"), Route::NotFound);
        assert_eq!(route("POST", "/"), Route::NotFound);
    }
}
