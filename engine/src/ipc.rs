use crate::json::{self, Json};
use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Mutex;

pub const MAX_FRAME: usize = 16 * 1024 * 1024;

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

pub fn read_frame(r: &mut impl Read) -> io::Result<Option<Json>> {
    let mut len = [0u8; 4];
    match r.read_exact(&mut len) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let n = u32::from_le_bytes(len) as usize;
    if n > MAX_FRAME {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "frame too large"));
    }
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf)?;
    let text = String::from_utf8(buf).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "frame is not utf-8"))?;
    json::parse(&text)
        .map(Some)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("bad json: {e}")))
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
