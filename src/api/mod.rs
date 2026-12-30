mod http;
mod openai;
mod server;

use crate::ipc;
use crate::json::Json;
use crate::pool;
use std::io::Write;
use std::net::TcpListener;
use std::sync::Arc;

pub const DEFAULT_CONTEXT: usize = 262144;
pub const USAGE: &str = "usage: lmx [--host H] [--port P] [--context N] [--version]";
const DEFAULT_PORT: u16 = 8090;
const DEFAULT_HOST: &str = "127.0.0.1";
const MIN_CONTEXT: usize = 2048;
const MAX_CONTEXT: usize = 1 << 20;

#[derive(PartialEq, Debug)]
pub struct Config {
    pub context: usize,
    pub port: u16,
    pub host: String,
}

#[derive(PartialEq, Debug)]
pub enum Command {
    Serve(Config),
    Version,
}

pub fn parse_args(args: &[String]) -> Result<Command, String> {
    let mut context = DEFAULT_CONTEXT;
    let mut port = DEFAULT_PORT;
    let mut host = DEFAULT_HOST.to_string();
    let mut version = false;
    let mut index = 0;
    while index < args.len() {
        let flag = args[index].as_str();
        match flag {
            "--version" => {
                version = true;
                index += 1;
                continue;
            }
            "--context" | "--port" | "--host" => {}
            other if other.starts_with("--") => return Err(format!("unknown option '{other}'\n{USAGE}")),
            other => return Err(format!("unexpected argument '{other}'\n{USAGE}")),
        }
        let value = args.get(index + 1).ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
        let text = value.as_str();
        if text.is_empty() || text.starts_with("--") {
            return Err(format!("{flag} needs a value\n{USAGE}"));
        }
        match flag {
            "--context" => {
                let parsed = text.parse::<usize>().map_err(|_| format!("bad --context '{text}'\n{USAGE}"))?;
                context = parsed.clamp(MIN_CONTEXT, MAX_CONTEXT);
            }
            "--port" => port = text.parse::<u16>().map_err(|_| format!("bad --port '{text}'\n{USAGE}"))?,
            _ => host = value.clone(),
        }
        index += 2;
    }
    if version {
        return Ok(Command::Version);
    }
    Ok(Command::Serve(Config { context, port, host }))
}

pub fn run(config: &Config) -> Result<(), String> {
    ipc::silence();
    let threads = crate::compute_threads();
    pool::init(threads);
    let engine = Arc::new(crate::runtime::load(config.context)?);
    let weak = Arc::downgrade(&engine);
    crate::runtime::WARMING.store(true, std::sync::atomic::Ordering::Relaxed);
    std::thread::spawn(move || crate::runtime::warm(weak));
    let listener = TcpListener::bind((config.host.as_str(), config.port)).map_err(|e| format!("cannot listen on {}:{}: {e}", config.host, config.port))?;
    let ready = Json::obj().set("event", "ready").set("host", config.host.as_str()).set("port", config.port as u64).set("model", crate::runtime::MODEL_ID);
    println!("{ready}");
    let _ = std::io::stdout().flush();
    server::serve(listener, server::Server::new(crate::runtime::MODEL_ID.to_string(), engine));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|item| item.to_string()).collect()
    }

    fn serve(list: &[&str]) -> Config {
        match parse_args(&args(list)) {
            Ok(Command::Serve(config)) => config,
            other => panic!("expected serve command, got {other:?}"),
        }
    }

    #[test]
    fn parses_defaults() {
        let config = serve(&[]);
        assert_eq!(config, Config { context: 262144, port: 8090, host: "127.0.0.1".to_string() });
    }

    #[test]
    fn parses_all_options() {
        let config = serve(&["--context", "16384", "--port", "18090", "--host", "0.0.0.0"]);
        assert_eq!(config.context, 16384);
        assert_eq!(config.port, 18090);
        assert_eq!(config.host, "0.0.0.0");
    }

    #[test]
    fn clamps_context_range() {
        assert_eq!(serve(&["--context", "10"]).context, 2048);
        assert_eq!(serve(&["--context", "999999999"]).context, 1 << 20);
    }

    #[test]
    fn parses_version() {
        assert_eq!(parse_args(&args(&["--version"])).unwrap(), Command::Version);
        assert_eq!(parse_args(&args(&["--version", "--port", "18090"])).unwrap(), Command::Version);
    }

    #[test]
    fn rejects_bad_arguments_with_usage() {
        let error = |list: &[&str]| parse_args(&args(list)).err().unwrap();
        assert_eq!(error(&["--bogus"]), format!("unknown option '--bogus'\n{USAGE}"));
        assert_eq!(error(&["--version", "--bogus"]), format!("unknown option '--bogus'\n{USAGE}"));
        assert_eq!(error(&["--model", "qwen4-35b-a3b"]), format!("unknown option '--model'\n{USAGE}"));
        assert_eq!(error(&["--variant", "v"]), format!("unknown option '--variant'\n{USAGE}"));
        assert_eq!(error(&["--turbo", "on"]), format!("unknown option '--turbo'\n{USAGE}"));
        assert_eq!(error(&["api"]), format!("unexpected argument 'api'\n{USAGE}"));
        assert_eq!(error(&["model"]), format!("unexpected argument 'model'\n{USAGE}"));
        assert_eq!(error(&["--port"]), format!("--port needs a value\n{USAGE}"));
        assert_eq!(error(&["--port", "--host", "0.0.0.0"]), format!("--port needs a value\n{USAGE}"));
        assert_eq!(error(&["--port", "nope"]), format!("bad --port 'nope'\n{USAGE}"));
        assert_eq!(error(&["--context", "big"]), format!("bad --context 'big'\n{USAGE}"));
    }

    #[test]
    fn usage_lists_supported_flags() {
        assert_eq!(USAGE, "usage: lmx [--host H] [--port P] [--context N] [--version]");
    }
}
