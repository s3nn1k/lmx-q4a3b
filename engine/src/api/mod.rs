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
const DEFAULT_PORT: u16 = 8090;
const DEFAULT_HOST: &str = "127.0.0.1";
const MIN_CONTEXT: usize = 2048;
const MAX_CONTEXT: usize = 1 << 20;

#[derive(PartialEq, Debug)]
pub struct Config {
    pub model: String,
    pub variant: Option<String>,
    pub context: usize,
    pub port: u16,
    pub host: String,
    pub turbo: bool,
}

pub fn parse_args(args: &[String]) -> Result<Config, String> {
    let mut model: Option<String> = None;
    let mut variant: Option<String> = None;
    let mut context = DEFAULT_CONTEXT;
    let mut port = DEFAULT_PORT;
    let mut host = DEFAULT_HOST.to_string();
    let mut turbo = true;
    let mut index = 0;
    while index < args.len() {
        let flag = args[index].as_str();
        if !flag.starts_with("--") {
            return Err(format!("unexpected argument '{flag}'"));
        }
        let value = args.get(index + 1).ok_or_else(|| format!("{flag} needs a value"))?;
        let text = value.as_str();
        if text.is_empty() || text.starts_with("--") {
            return Err(format!("{flag} needs a value"));
        }
        match flag {
            "--model" => model = Some(value.clone()),
            "--variant" => variant = Some(value.clone()),
            "--context" => {
                let parsed = text.parse::<usize>().map_err(|_| format!("bad --context '{text}'"))?;
                context = parsed.clamp(MIN_CONTEXT, MAX_CONTEXT);
            }
            "--port" => port = text.parse::<u16>().map_err(|_| format!("bad --port '{text}'"))?,
            "--host" => host = value.clone(),
            "--turbo" => {
                turbo = match text {
                    "on" => true,
                    "off" => false,
                    other => return Err(format!("bad --turbo '{other}' (use on or off)")),
                };
            }
            other => return Err(format!("unknown option '{other}'")),
        }
        index += 2;
    }
    let model = model.ok_or("--model is required")?;
    Ok(Config { model, variant, context, port, host, turbo })
}

pub fn run(args: &[String]) -> Result<(), String> {
    let config = match parse_args(args) {
        Ok(config) => config,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    ipc::silence();
    let threads = crate::compute_threads();
    pool::init(threads);
    let engine = Arc::new(crate::runtime::load(&config.model, config.context, config.variant.as_deref(), config.turbo)?);
    let weak = Arc::downgrade(&engine);
    if !cfg!(target_os = "macos") {
        crate::runtime::start_ram_warm(&engine);
    }
    crate::runtime::WARMING.store(true, std::sync::atomic::Ordering::Relaxed);
    std::thread::spawn(move || crate::runtime::warm(weak));
    let listener = TcpListener::bind((config.host.as_str(), config.port)).map_err(|e| format!("cannot listen on {}:{}: {e}", config.host, config.port))?;
    let ready = Json::obj().set("event", "ready").set("host", config.host.as_str()).set("port", config.port as u64).set("model", config.model.as_str());
    println!("{ready}");
    let _ = std::io::stdout().flush();
    server::serve(listener, server::Server::new(config.model, engine));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|item| item.to_string()).collect()
    }

    #[test]
    fn parses_defaults() {
        let config = parse_args(&args(&["--model", "qwen4-35b-a3b"])).unwrap();
        assert_eq!(config.model, "qwen4-35b-a3b");
        assert_eq!(config.variant, None);
        assert_eq!(config.context, 262144);
        assert_eq!(config.port, 8090);
        assert_eq!(config.host, "127.0.0.1");
        assert!(config.turbo);
    }

    #[test]
    fn parses_all_options() {
        let config = parse_args(&args(&["--model", "qwen4-35b-a3b", "--variant", "ud_iq2_xxs", "--context", "16384", "--port", "18090", "--host", "0.0.0.0", "--turbo", "off"])).unwrap();
        assert_eq!(config.variant.as_deref(), Some("ud_iq2_xxs"));
        assert_eq!(config.context, 16384);
        assert_eq!(config.port, 18090);
        assert_eq!(config.host, "0.0.0.0");
        assert!(!config.turbo);
    }

    #[test]
    fn clamps_context_range() {
        let low = parse_args(&args(&["--model", "m", "--context", "10"])).unwrap();
        assert_eq!(low.context, 2048);
        let high = parse_args(&args(&["--model", "m", "--context", "999999999"])).unwrap();
        assert_eq!(high.context, 1 << 20);
    }

    #[test]
    fn rejects_bad_arguments() {
        assert_eq!(parse_args(&args(&[])).err().unwrap(), "--model is required");
        assert_eq!(parse_args(&args(&["--variant", "v"])).err().unwrap(), "--model is required");
        assert_eq!(parse_args(&args(&["--model"])).err().unwrap(), "--model needs a value");
        assert_eq!(parse_args(&args(&["--model", "--port", "1"])).err().unwrap(), "--model needs a value");
        assert_eq!(parse_args(&args(&["--model", "m", "--port", "nope"])).err().unwrap(), "bad --port 'nope'");
        assert_eq!(parse_args(&args(&["--model", "m", "--turbo", "maybe"])).err().unwrap(), "bad --turbo 'maybe' (use on or off)");
        assert_eq!(parse_args(&args(&["--model", "m", "--bogus", "1"])).err().unwrap(), "unknown option '--bogus'");
        assert_eq!(parse_args(&args(&["model"])).err().unwrap(), "unexpected argument 'model'");
        assert_eq!(parse_args(&args(&["--model", "m", "--context", "big"])).err().unwrap(), "bad --context 'big'");
    }
}
