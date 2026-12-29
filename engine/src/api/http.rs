use crate::json::Json;
use std::io::{self, Read, Write};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, PartialEq)]
pub struct Request {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(key, _)| key.eq_ignore_ascii_case(name)).map(|(_, value)| value.as_str())
    }
}

pub fn read_request(reader: &mut impl Read) -> Result<Request, String> {
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        match reader.read(&mut byte) {
            Ok(0) => return Err("connection closed before request headers".into()),
            Ok(_) => head.push(byte[0]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("read failed: {e}")),
        }
        if head.ends_with(b"\r\n\r\n") {
            break;
        }
        if head.len() > MAX_HEADER_BYTES {
            return Err("request headers too large".into());
        }
    }
    let text = std::str::from_utf8(&head).map_err(|_| "request headers are not utf-8".to_string())?;
    let mut lines = text.split("\r\n");
    let start = lines.next().ok_or("missing request line")?;
    let mut parts = start.split(' ');
    let method = parts.next().filter(|part| !part.is_empty()).ok_or("missing method")?.to_string();
    let target = parts.next().filter(|part| !part.is_empty()).ok_or("missing request target")?;
    let version = parts.next().ok_or("missing http version")?;
    if parts.next().is_some() {
        return Err("malformed request line".into());
    }
    if !version.starts_with("HTTP/1.") {
        return Err(format!("unsupported http version '{version}'"));
    }
    let path = target.split('?').next().unwrap_or("").to_string();
    let mut headers = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let (name, value) = line.split_once(':').ok_or_else(|| format!("malformed header line '{line}'"))?;
        headers.push((name.trim().to_string(), value.trim().to_string()));
    }
    let request = Request { method, path, headers, body: Vec::new() };
    let length = match request.header("content-length") {
        Some(value) => value.parse::<usize>().map_err(|_| format!("bad content-length '{value}'"))?,
        None => 0,
    };
    if length > MAX_BODY_BYTES {
        return Err("request body too large".into());
    }
    let mut body = vec![0u8; length];
    reader.read_exact(&mut body).map_err(|e| format!("read body failed: {e}"))?;
    Ok(Request { body, ..request })
}

fn status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        500 => "Internal Server Error",
        _ => "Error",
    }
}

pub fn error_body(status: u16, message: &str) -> Json {
    let kind = if status >= 500 { "server_error" } else { "invalid_request_error" };
    Json::obj().set("error", Json::obj().set("message", message).set("type", kind))
}

pub fn respond_json(writer: &mut impl Write, status: u16, body: &Json) -> io::Result<()> {
    let text = body.to_string();
    write!(writer, "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", status_reason(status), text.len())?;
    writer.write_all(text.as_bytes())?;
    writer.flush()
}

pub fn respond_error(writer: &mut impl Write, status: u16, message: &str) -> io::Result<()> {
    respond_json(writer, status, &error_body(status, message))
}

pub struct ChunkedWriter<W: Write> {
    out: W,
}

impl<W: Write> ChunkedWriter<W> {
    pub fn start(mut out: W, content_type: &str) -> io::Result<ChunkedWriter<W>> {
        write!(out, "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")?;
        out.flush()?;
        Ok(ChunkedWriter { out })
    }

    pub fn write_chunk(&mut self, data: &[u8]) -> io::Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        write!(self.out, "{:x}\r\n", data.len())?;
        self.out.write_all(data)?;
        self.out.write_all(b"\r\n")?;
        self.out.flush()
    }

    pub fn finish(&mut self) -> io::Result<()> {
        self.out.write_all(b"0\r\n\r\n")?;
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(raw: &str) -> Result<Request, String> {
        let mut bytes = raw.as_bytes();
        read_request(&mut bytes)
    }

    #[test]
    fn parses_get_with_query_and_headers() {
        let request = parse("GET /v1/models?limit=5 HTTP/1.1\r\nHost: 127.0.0.1:8090\r\nX-Custom:  value \r\n\r\n").unwrap();
        assert_eq!(request.method, "GET");
        assert_eq!(request.path, "/v1/models");
        assert_eq!(request.header("host"), Some("127.0.0.1:8090"));
        assert_eq!(request.header("x-custom"), Some("value"));
        assert_eq!(request.header("missing"), None);
        assert!(request.body.is_empty());
    }

    #[test]
    fn parses_post_body_by_content_length() {
        let body = r#"{"stream":true}"#;
        let raw = format!("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}", body.len(), body);
        let request = parse(&raw).unwrap();
        assert_eq!(request.method, "POST");
        assert_eq!(request.path, "/v1/chat/completions");
        assert_eq!(String::from_utf8(request.body).unwrap(), body);
    }

    #[test]
    fn rejects_bad_request_line() {
        assert!(parse("GET\r\n\r\n").is_err());
        assert!(parse("GET /v1/models\r\n\r\n").is_err());
        assert!(parse("GET /v1/models HTTP/2.0\r\n\r\n").is_err());
        assert!(parse("GET /v1/models HTTP/1.1 extra\r\n\r\n").is_err());
    }

    #[test]
    fn rejects_malformed_headers_and_length() {
        assert!(parse("GET / HTTP/1.1\r\nBroken\r\n\r\n").is_err());
        assert!(parse("POST / HTTP/1.1\r\nContent-Length: nope\r\n\r\n").is_err());
        assert!(parse("POST / HTTP/1.1\r\nContent-Length: 10\r\n\r\nshort").is_err());
        assert!(parse("GET / HTTP/1.1\r\n").is_err());
        let oversized = format!("GET / HTTP/1.1\r\nX-Pad: {}\r\n\r\n", "a".repeat(MAX_HEADER_BYTES + 10));
        assert_eq!(parse(&oversized).unwrap_err(), "request headers too large");
    }

    #[test]
    fn responds_json_with_content_length() {
        let body = error_body(400, "bad input");
        let mut out = Vec::new();
        respond_json(&mut out, 400, &body).unwrap();
        let mut text = String::from_utf8(out.clone()).unwrap();
        let expected_body = body.to_string();
        let headers_end = text.find("\r\n\r\n").unwrap();
        let headers = text[..headers_end].to_string();
        text = text[headers_end + 4..].to_string();
        assert!(headers.starts_with("HTTP/1.1 400 Bad Request\r\n"));
        assert!(headers.contains("Content-Type: application/json\r\n"));
        assert!(headers.contains(&format!("Content-Length: {}\r\n", expected_body.len())));
        assert!(headers.contains("Connection: close"));
        assert_eq!(text, expected_body);
        assert!(expected_body.contains(r#""type":"invalid_request_error""#));
        assert_eq!(error_body(500, "fail").to_string(), r#"{"error":{"message":"fail","type":"server_error"}}"#);
    }

    #[test]
    fn writes_chunked_stream() {
        let mut out = Vec::new();
        {
            let mut writer = ChunkedWriter::start(&mut out, "text/event-stream").unwrap();
            writer.write_chunk(b"data: one\n\n").unwrap();
            writer.write_chunk(b"").unwrap();
            writer.write_chunk(b"data: two\n\n").unwrap();
            writer.finish().unwrap();
        }
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"));
        let body = &text[text.find("\r\n\r\n").unwrap() + 4..];
        let first = "data: one\n\n";
        let second = "data: two\n\n";
        let expected = format!("{:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n", first.len(), first, second.len(), second);
        assert_eq!(body, expected);
    }
}
