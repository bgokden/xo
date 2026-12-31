//! Native Ollama backend. Uses /api/chat rather than the OpenAI-compatible
//! endpoint because only the native one lets us set `num_ctx`.
use super::*;
use crate::types::ToolCall;
use anyhow::{Context, bail};
use serde_json::json;

pub struct Ollama {
    pub http: reqwest::Client,
    pub url: String,
    /// Only needed for hosted Ollama.
    pub key: Option<String>,
}

impl Ollama {
    fn hint(&self) -> String {
        format!("cannot reach Ollama at {} (start it with `brew services start ollama` or `ollama serve`)", self.url)
    }
}

fn wire(m: &Message) -> Value {
    let mut v = json!({"role": m.role, "content": m.content});
    if !m.thinking.is_empty() {
        v["thinking"] = json!(m.thinking);
    }
    if !m.tool_calls.is_empty() {
        v["tool_calls"] = m
            .tool_calls
            .iter()
            .map(|c| json!({"id": c.id, "function": {"name": c.name, "arguments": c.arguments}}))
            .collect();
    }
    if let Some(n) = &m.tool_name {
        v["tool_name"] = json!(n);
    }
    if let Some(id) = &m.tool_call_id {
        v["tool_call_id"] = json!(id);
    }
    v
}

#[async_trait]
impl Provider for Ollama {
    async fn chat(&self, req: Request<'_>, on: OnText<'_>) -> Result<Reply> {
        let mut messages = vec![json!({"role": "system", "content": req.system})];
        messages.extend(req.messages.iter().map(wire));
        let mut body = json!({
            "model": req.model, "messages": messages, "stream": true,
            // Without a limit, a model in a loop would go on for ever.
            "keep_alive": "30m", "options": {"num_ctx": req.num_ctx, "num_predict": req.num_ctx / 4},
        });
        if !req.tools.is_empty() {
            body["tools"] = json!(req.tools);
        }
        if let Some(t) = req.think {
            body["think"] = json!(t);
        }
        if let Some(s) = req.schema {
            body["format"] = s.clone();
            body["options"]["temperature"] = json!(0);
        }
        let resp = auth(self.http.post(format!("{}/api/chat", self.url)), &self.key).json(&body).send().await;
        let resp = check(resp.with_context(|| self.hint())?).await?;

        let mut reply = Reply { message: Message::new("assistant", ""), ..Default::default() };
        let mut done = false;
        let (mut thinking, mut content) = (Loop::default(), Loop::default());
        each_line(resp, |line| {
            let v: Value = serde_json::from_str(line).context("invalid JSON from Ollama")?;
            if let Some(e) = v["error"].as_str() {
                bail!("Ollama: {e}");
            }
            let m = &v["message"];
            if let Some(t) = m["thinking"].as_str().filter(|t| !t.is_empty()) {
                reply.message.thinking.push_str(t);
            }
            if let Some(t) = m["content"].as_str().filter(|t| !t.is_empty()) {
                reply.message.content.push_str(t);
                on(t);
            }
            for c in m["tool_calls"].as_array().into_iter().flatten() {
                let n = reply.message.tool_calls.len();
                reply.message.tool_calls.push(ToolCall {
                    id: c["id"].as_str().map(String::from).unwrap_or_else(|| format!("call_{n}")),
                    name: c["function"]["name"].as_str().unwrap_or_default().to_string(),
                    arguments: c["function"]["arguments"].clone(),
                });
            }
            if v["done"].as_bool() == Some(true) {
                done = true;
                let n = |k: &str| v[k].as_u64().unwrap_or(0) as usize;
                reply.prompt_tokens = n("prompt_eval_count");
                reply.output_tokens = n("eval_count");
                reply.truncated = v["done_reason"].as_str() == Some("length");
                let ns = n("eval_duration");
                reply.tokens_per_sec = (ns > 0).then_some(reply.output_tokens as f64 * 1e9 / ns as f64);
            }
            if !done && (thinking.is_in(&reply.message.thinking) || content.is_in(&reply.message.content)) {
                (done, reply.truncated) = (true, true);
            }
            Ok(!done)
        })
        .await?;
        if !done {
            return Err(CutOff.into());
        }
        Ok(reply)
    }

    fn is_local_install(&self) -> bool {
        self.key.is_none()
    }

    async fn models(&self) -> Result<Vec<ModelInfo>> {
        let resp = auth(self.http.get(format!("{}/api/tags", self.url)), &self.key).timeout(LIST_TIMEOUT).send().await;
        let v: Value = check(resp.with_context(|| self.hint())?).await?.json().await?;
        Ok(v["models"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|m| {
                let caps = m["capabilities"].as_array();
                let has = |c: &str| caps.is_some_and(|a| a.iter().any(|x| x == c));
                ModelInfo {
                    name: m["name"].as_str().unwrap_or_default().into(),
                    size: m["size"].as_u64().unwrap_or(0),
                    context: m["details"]["context_length"].as_u64().map(|n| n as usize),
                    tools: caps.map(|_| has("tools")),
                    thinking: has("thinking"),
                }
            })
            .collect())
    }
}
