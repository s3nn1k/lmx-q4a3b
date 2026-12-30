use crate::json::Json;
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Mutex;

static OUT: Mutex<()> = Mutex::new(());
static CAPTURE: Mutex<Option<mpsc::Sender<Json>>> = Mutex::new(None);
static SILENT: AtomicBool = AtomicBool::new(false);

#[derive(Debug, PartialEq)]
enum Sink {
    Capture,
    Drop,
    Stdout,
}

fn sink(captured: bool, silent: bool) -> Sink {
    match (captured, silent) {
        (true, _) => Sink::Capture,
        (false, true) => Sink::Drop,
        (false, false) => Sink::Stdout,
    }
}

pub fn capture(events: mpsc::Sender<Json>) {
    *CAPTURE.lock().unwrap_or_else(|e| e.into_inner()) = Some(events);
}

pub fn release() {
    *CAPTURE.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

pub fn silence() {
    SILENT.store(true, Ordering::SeqCst);
}

pub fn send(msg: &Json) {
    {
        let capture = CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
        match sink(capture.is_some(), SILENT.load(Ordering::SeqCst)) {
            Sink::Capture => {
                if let Some(events) = capture.as_ref() {
                    let _ = events.send(msg.clone());
                }
                return;
            }
            Sink::Drop => return,
            Sink::Stdout => {}
        }
    }
    let body = msg.to_string();
    let len = (body.len() as u32).to_le_bytes();
    let _guard = OUT.lock().unwrap_or_else(|e| e.into_inner());
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let _ = out.write_all(&len);
    let _ = out.write_all(body.as_bytes());
    let _ = out.flush();
}

pub fn log(level: &str, msg: impl AsRef<str>) {
    eprintln!("[{level}] {}", msg.as_ref());
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn sink_prefers_capture_over_silence_over_stdout() {
        assert_eq!(sink(true, true), Sink::Capture);
        assert_eq!(sink(true, false), Sink::Capture);
        assert_eq!(sink(false, true), Sink::Drop);
        assert_eq!(sink(false, false), Sink::Stdout);
    }

    #[test]
    fn silent_drops_events_without_capture() {
        silence();
        let (events, received) = mpsc::channel();
        capture(events);
        send(&Json::obj().set("type", "captured"));
        assert_eq!(received.recv_timeout(Duration::from_millis(100)).unwrap().str_of("type"), Some("captured"));
        release();
        send(&Json::obj().set("type", "dropped"));
        assert!(received.recv_timeout(Duration::from_millis(100)).is_err());
        SILENT.store(false, Ordering::SeqCst);
    }
}
