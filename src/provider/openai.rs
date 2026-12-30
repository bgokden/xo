//! Any OpenAI-compatible chat completions server (LM Studio, llama.cpp, vLLM, OpenRouter, ...).
use super::*;
use crate::types::ToolCall;
use anyhow::{Context, bail};
use serde_json::json;

pub struct OpenAi {
    pub http: reqwest::Client,
    pub url: String,
    pub key: Option<String>,
    pub extra: serde_json::Map<String, Value>,
}

fn wire(m: &Message) -> Value {
    let mut v = json!({"role": m.role, "content": m.content});
    if !m.tool_calls.is_empty() {
        v["tool_calls"] = m
            .tool_calls
            .iter()
            .map(|c| {
                json!({"id": c.id, "type": "function",
                "function": {"name": c.name, "arguments": c.arguments.to_string()}})
            })
            .collect();
    }
    if let Some(id) = &m.tool_call_id {
        v["tool_call_id"] = json!(id);
    }
    v
}

#[async_trait]
impl Provider for OpenAi {
    async fn chat(&self, req: Request<'_>, on: OnText<'_>) -> Result<Reply> {
        let mut messages = vec![json!({"role": "system", "content": req.system})];
        messages.extend(req.messages.iter().map(wire));
        let mut body = json!({"model": req.model, "messages": messages, "stream": true,
            "stream_options": {"include_usage": true}});
        if !req.tools.is_empty() {
            body["tools"] = json!(req.tools);
        }
        if let Some(s) = req.schema {
            body["response_format"] = json!({"type": "json_schema",
                "json_schema": {"name": "reply", "strict": true, "schema": s}});
        }
        let mut extra = self.extra.clone();
        if req.deep {
            // Usually turned off because of the tools, which this request does not have.
            extra.remove("reasoning_effort");
        }
        if let Some(b) = body.as_object_mut() {
            b.extend(extra);
        }
        let resp = auth(self.http.post(format!("{}/chat/completions", self.url)), &self.key).json(&body).send().await;
        let resp = check(resp.with_context(|| format!("cannot reach {}", self.url))?).await?;

        let mut reply = Reply { message: Message::new("assistant", ""), ..Default::default() };
        // Tool calls arrive in fragments: (id, name, argument text), keyed by index.
        let mut calls: Vec<(String, String, String)> = Vec::new();
        let mut finished = false;
        each_line(resp, |line| {
            let Some(data) = line.strip_prefix("data:") else { return Ok(true) };
            let data = data.trim();
            if data == "[DONE]" {
                finished = true;
                return Ok(false);
            }
            let v: Value = serde_json::from_str(data).context("invalid JSON from backend")?;
            if !v["error"].is_null() {
                bail!("backend: {}", v["error"]["message"].as_str().unwrap_or("unknown error"));
            }
            if let Some(n) = v["usage"]["prompt_tokens"].as_u64() {
                reply.prompt_tokens = n as usize;
                reply.output_tokens = v["usage"]["completion_tokens"].as_u64().unwrap_or(0) as usize;
            }
            let choice = &v["choices"][0];
            if let Some(r) = choice["finish_reason"].as_str() {
                finished = true;
                reply.truncated = r == "length";
            }
            let d = &choice["delta"];
            let thinking = d["reasoning_content"].as_str().or(d["reasoning"].as_str());
            if let Some(t) = thinking.filter(|t| !t.is_empty()) {
                reply.message.thinking.push_str(t);
            }
            if let Some(t) = d["content"].as_str().filter(|t| !t.is_empty()) {
                reply.message.content.push_str(t);
                on(t);
            }
            for c in d["tool_calls"].as_array().into_iter().flatten() {
                let i = c["index"].as_u64().map(|i| i as usize).unwrap_or(calls.len());
                if i > 128 {
                    bail!("backend sent an implausible tool call index");
                }
                if calls.len() <= i {
                    calls.resize(i + 1, Default::default());
                }
                calls[i].0.push_str(c["id"].as_str().unwrap_or(""));
                calls[i].1.push_str(c["function"]["name"].as_str().unwrap_or(""));
                calls[i].2.push_str(c["function"]["arguments"].as_str().unwrap_or(""));
            }
            Ok(true)
        })
        .await?;
        if !finished {
            bail!("backend closed the stream before finishing");
        }
        reply.message.tool_calls = calls
            .into_iter()
            .enumerate()
            .filter(|(_, c)| !c.1.is_empty())
            .map(|(i, (id, name, args))| ToolCall {
                id: if id.is_empty() { format!("call_{i}") } else { id },
                name,
                // Left as a string when malformed; the agent reports that to the model.
                arguments: match args.trim() {
                    "" => json!({}),
                    a => serde_json::from_str(a).unwrap_or(Value::String(args.clone())),
                },
            })
            .collect();
        Ok(reply)
    }

    async fn models(&self) -> Result<Vec<ModelInfo>> {
        let resp = auth(self.http.get(format!("{}/models", self.url)), &self.key).timeout(LIST_TIMEOUT).send().await;
        let v: Value = check(resp.with_context(|| format!("cannot reach {}", self.url))?).await?.json().await?;
        Ok(v["data"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|m| ModelInfo {
                name: m["id"].as_str().unwrap_or_default().into(),
                // Extensions of OpenRouter and some others; absent elsewhere.
                context: m["context_length"].as_u64().map(|n| n as usize),
                tools: m["supported_parameters"].as_array().map(|a| a.iter().any(|p| p == "tools")),
                ..Default::default()
            })
            .collect())
    }
}
