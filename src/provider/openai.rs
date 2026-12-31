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

/// Tool calls so far: id, name and argument text.
type Calls = Vec<(String, String, String)>;

/// Add the fragment `c` to the call it belongs to.
fn add_fragment(calls: &mut Calls, c: &Value) {
    let part = |v: &Value| v.as_str().unwrap_or("").to_string();
    let (id, name) = (part(&c["id"]), part(&c["function"]["name"]));
    // Without an index, only a new id starts a new call.
    let last = if id.is_empty() { calls.len().saturating_sub(1) } else { calls.len() };
    let mut i = c["index"].as_u64().map_or(last, |i| i as usize);
    // Some servers give every call the same index. A new id tells them apart.
    let is_other = |call: &(String, String, String)| !id.is_empty() && !call.0.is_empty() && call.0 != id;
    if calls.get(i).is_some_and(is_other) {
        i = calls.iter().position(|call| call.0 == id).unwrap_or(calls.len());
    } else if id.is_empty() && calls.len() > i + 1 && c["index"] == 0 {
        // More text for the latest of those.
        i = calls.len() - 1;
    }
    if calls.len() <= i {
        calls.resize(i + 1, Default::default());
    }
    let call = &mut calls[i];
    // Others repeat the id and the name with every fragment.
    if call.0.is_empty() {
        call.0 = id;
    }
    if call.1 != name {
        call.1 += &name;
    }
    call.2 += c["function"]["arguments"].as_str().unwrap_or("");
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
        // Tool calls arrive in fragments.
        let mut calls = Calls::new();
        let mut finished = false;
        let (mut in_thinking, mut in_content) = (Loop::default(), Loop::default());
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
                if c["index"].as_u64().is_some_and(|i| i > 128) {
                    bail!("backend sent an implausible tool call index");
                }
                add_fragment(&mut calls, c);
            }
            if in_thinking.is_in(&reply.message.thinking) || in_content.is_in(&reply.message.content) {
                (finished, reply.truncated) = (true, true);
                return Ok(false);
            }
            Ok(true)
        })
        .await?;
        if !finished {
            return Err(CutOff.into());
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

#[cfg(test)]
mod tests {
    use super::*;

    fn joined(fragments: Value) -> Vec<(String, String)> {
        let mut calls = Calls::new();
        for c in fragments.as_array().unwrap() {
            add_fragment(&mut calls, c);
        }
        calls.into_iter().map(|(_, name, args)| (name, args)).collect()
    }

    #[tokio::test]
    async fn a_lost_connection_is_worth_another_try() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", server.local_addr().unwrap());
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n";
        let half = "data: {\"choices\":[{\"delta\":{\"content\":\"hal\"}}]}\n\n";
        tokio::spawn(async move {
            // One ends early in good order, the other breaks off. Then nobody listens any more.
            for head in [format!("{head}Connection: close\r\n\r\n"), format!("{head}Content-Length: 999\r\n\r\n")] {
                let (mut s, _) = server.accept().await.unwrap();
                let _ = s.read(&mut [0; 4096]).await;
                s.write_all((head + half).as_bytes()).await.unwrap();
            }
        });
        let backend = OpenAi { http: reqwest::Client::new(), url, key: None, extra: Default::default() };
        for how in ["ended early", "broke off", "refused"] {
            let req = Request {
                model: "m",
                system: "",
                messages: &[],
                tools: &[],
                num_ctx: 4096,
                think: None,
                schema: None,
                deep: false,
            };
            let e = backend.chat(req, &mut |_| {}).await.unwrap_err();
            assert!(is_transient(&e), "{how}: {e:#}");
        }
    }

    #[test]
    fn tool_calls_from_different_servers() {
        let f = |index: Value, id: Value, name: Value, args: &str| json!({"index": index, "id": id, "function": {"name": name, "arguments": args}});
        let none = Value::Null;
        let want = [("read".to_string(), "{\"a\":1}".to_string()), ("read".to_string(), "{\"b\":2}".to_string())];
        let (a, b) = (json!("a"), json!("b"));
        let (zero, one, read) = (json!(0), json!(1), json!("read"));
        let standard = json!([
            f(zero.clone(), a.clone(), read.clone(), "{\"a\""),
            f(zero.clone(), none.clone(), none.clone(), ":1}"),
            f(one.clone(), b.clone(), read.clone(), ""),
            f(one.clone(), none.clone(), none.clone(), "{\"b\":2}"),
        ]);
        assert_eq!(joined(standard), want);
        let repeated = json!([
            f(zero.clone(), a.clone(), read.clone(), "{\"a\""),
            f(zero.clone(), a.clone(), read.clone(), ":1}"),
            f(one.clone(), b.clone(), read.clone(), "{\"b\":2}"),
        ]);
        assert_eq!(joined(repeated), want);
        let same_index = json!([
            f(zero.clone(), a.clone(), read.clone(), "{\"a\":1}"),
            f(zero.clone(), b.clone(), read.clone(), "{\"b\""),
            f(zero.clone(), none.clone(), none.clone(), ":2}"),
        ]);
        assert_eq!(joined(same_index), want);
        let no_index = json!([
            f(none.clone(), a, read.clone(), "{\"a\""),
            f(none.clone(), none.clone(), none.clone(), ":1}"),
            f(none, b, read, "{\"b\":2}"),
        ]);
        assert_eq!(joined(no_index), want);
    }
}
