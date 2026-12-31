//! Model backends. A new server that speaks a known protocol only needs config;
//! a new protocol implements `Provider` and gets a `Kind`.
mod ollama;
mod openai;

use crate::config::{Config, Kind};
use crate::types::Message;
use anyhow::Result;
use async_trait::async_trait;
use futures_util::StreamExt;
use serde_json::Value;
use std::sync::Arc;

pub struct Request<'a> {
    pub model: &'a str,
    pub system: &'a str,
    pub messages: &'a [Message],
    /// JSON-schema function definitions (the shape is shared by Ollama and OpenAI).
    pub tools: &'a [Value],
    pub num_ctx: usize,
    /// None when the model has no thinking support.
    pub think: Option<bool>,
    /// Constrain the reply to this JSON schema.
    pub schema: Option<&'a Value>,
    /// Worth thinking about, even if the backend is set not to.
    pub deep: bool,
}

/// Receives the reply's text as it arrives.
pub type OnText<'a> = &'a mut (dyn FnMut(&str) + Send);

#[derive(Default, Debug)]
pub struct Reply {
    pub message: Message,
    pub prompt_tokens: usize,
    pub output_tokens: usize,
    pub tokens_per_sec: Option<f64>,
    /// The reply was cut off by a length limit, or because it only repeated itself.
    pub truncated: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ModelInfo {
    pub name: String,
    pub size: u64,
    pub context: Option<usize>,
    /// None when the backend does not report capabilities.
    pub tools: Option<bool>,
    pub thinking: bool,
}

#[async_trait]
pub trait Provider: Send + Sync {
    async fn chat(&self, req: Request<'_>, on: OnText<'_>) -> Result<Reply>;
    async fn models(&self) -> Result<Vec<ModelInfo>>;
    /// Whether `models` lists exactly what is installed on this machine or LAN,
    /// so that a default can be picked and an unlisted name is an error.
    fn is_local_install(&self) -> bool {
        false
    }
}

pub fn build(cfg: &Config, backend: &str) -> Result<Arc<dyn Provider>> {
    // No total timeout: local models can take minutes to load and read a prompt.
    let http = reqwest::Client::builder().connect_timeout(std::time::Duration::from_secs(10)).build()?;
    let b = cfg.backend(backend)?;
    let (url, key) = (b.url.trim_end_matches('/').to_string(), b.api_key()?);
    Ok(match b.kind {
        Kind::Ollama => Arc::new(ollama::Ollama { http, url, key }),
        Kind::OpenAi => Arc::new(openai::OpenAi { http, url, key, extra: b.extra }),
    })
}

/// Attach the backend's API key, if it has one.
fn auth(r: reqwest::RequestBuilder, key: &Option<String>) -> reqwest::RequestBuilder {
    match key {
        Some(k) => r.bearer_auth(k),
        None => r,
    }
}

/// The backend answered with an HTTP error.
#[derive(Debug)]
pub struct StatusError {
    pub status: u16,
    message: String,
}

#[cfg(test)]
impl StatusError {
    pub fn new(status: u16, message: &str) -> Self {
        Self { status, message: message.into() }
    }
}

impl std::fmt::Display for StatusError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "backend returned {}: {}", self.status, self.message)
    }
}

impl std::error::Error for StatusError {}

/// Notices a model that repeats itself without end, which small ones sometimes do.
#[derive(Default)]
pub struct Loop {
    checked: usize,
}

impl Loop {
    /// Bytes that have to consist of nothing but repetitions, and the longest text that is repeated.
    const LENGTH: usize = 3000;
    const PERIOD: usize = 300;

    /// Whether `text`, which grows from call to call, ends in a loop.
    pub fn is_in(&mut self, text: &str) -> bool {
        if text.len() < (self.checked + 500).max(Self::LENGTH) {
            return false;
        }
        self.checked = text.len();
        let end = &text.as_bytes()[text.len() - Self::LENGTH..];
        (1..=Self::PERIOD).any(|p| end[p..] == end[..end.len() - p])
    }
}

/// The backend stopped in the middle of its answer.
#[derive(Debug)]
pub struct CutOff;

impl std::fmt::Display for CutOff {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the backend closed the connection before it had finished")
    }
}

impl std::error::Error for CutOff {}

/// Whether trying the same request again shortly may work.
pub fn is_transient(e: &anyhow::Error) -> bool {
    match e.downcast_ref::<StatusError>() {
        Some(e) => matches!(e.status, 408 | 429 | 500 | 502 | 503 | 504 | 529),
        // The connection failed, before or during the answer.
        None => e.is::<CutOff>() || e.downcast_ref::<reqwest::Error>().is_some_and(|e| !e.is_builder()),
    }
}

/// Whether the backend understood the request but will not serve it like this.
pub fn is_rejection(e: &anyhow::Error) -> bool {
    e.downcast_ref::<StatusError>().is_some_and(|e| matches!(e.status, 400 | 404 | 422 | 501))
}

/// Time allowed for listing models, unlike chat, which has no limit.
const LIST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(20);

async fn check(resp: reqwest::Response) -> Result<reqwest::Response> {
    if resp.status().is_success() {
        return Ok(resp);
    }
    let status = resp.status();
    let body = resp.text().await.unwrap_or_default();
    let msg = serde_json::from_str::<Value>(&body)
        .ok()
        .and_then(|v| v["error"]["message"].as_str().or(v["error"].as_str()).map(String::from))
        .unwrap_or(body);
    Err(StatusError { status: status.as_u16(), message: msg }.into())
}

/// Feed complete lines of a streaming body to `f`; stops early when it returns false.
async fn each_line(resp: reqwest::Response, mut f: impl FnMut(&str) -> Result<bool>) -> Result<()> {
    let mut stream = resp.bytes_stream();
    let mut buf: Vec<u8> = Vec::new();
    while let Some(chunk) = stream.next().await {
        buf.extend_from_slice(&chunk?);
        while let Some(i) = buf.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = buf.drain(..=i).collect();
            let line = String::from_utf8_lossy(&line);
            if !line.trim().is_empty() && !f(line.trim())? {
                return Ok(());
            }
        }
    }
    let rest = String::from_utf8_lossy(&buf);
    if !rest.trim().is_empty() {
        f(rest.trim())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endless_repetition_is_noticed() {
        let grow = |text: &str| {
            let mut l = Loop::default();
            text.char_indices().any(|(i, _)| l.is_in(&text[..i]))
        };
        assert!(grow(&"I will now fix it.\n".repeat(400)) && grow(&format!("Fine. {}", "é".repeat(4000))));
        let table: String = (0..500).map(|i| format!("| {i} | the same words |\n")).collect();
        assert!(!grow(&table) && !grow(&"-".repeat(2000)));
    }
}
