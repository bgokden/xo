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
            // Ollama holds a tool call back until it is complete, but not this, so a loop inside it is noticed.
            body["logprobs"] = json!(self.is_local_install());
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
        let (mut thinking, mut content, mut tokens) = (Loop::default(), Loop::default(), Loop::default());
        // Everything the model writes, as it writes it.
        let mut written = String::new();
        each_line(resp, |line| {
            let v: Value = serde_json::from_str(line).context("invalid JSON from Ollama")?;
            if let Some(e) = v["error"].as_str() {
                bail!("Ollama: {e}");
            }
            for token in v["logprobs"].as_array().into_iter().flatten() {
                written.push_str(token["token"].as_str().unwrap_or_default());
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
            let loops = thinking.is_in(&reply.message.thinking)
                || content.is_in(&reply.message.content)
                || tokens.is_in(&written);
            if !done && loops {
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

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// Ask a server that answers with `lines` and then keeps the connection open or closes it.
    async fn reply(lines: Vec<Value>, stays_open: bool) -> (Result<Reply>, String) {
        let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", server.local_addr().unwrap());
        tokio::spawn(async move {
            let (mut s, _) = server.accept().await.unwrap();
            let _ = s.read(&mut [0; 4096]).await;
            let body: String = lines.iter().map(|l| format!("{l}\n")).collect();
            let _ = s.write_all(format!("HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{body}").as_bytes()).await;
            if stays_open {
                std::future::pending::<()>().await;
            }
        });
        let ollama = Ollama { http: reqwest::Client::new(), url, key: None };
        let (model, system, messages, tools) = ("m", "", &[][..], &[][..]);
        let req = Request { model, system, messages, tools, num_ctx: 4096, think: None, schema: None, deep: false };
        let mut shown = String::new();
        let mut show = |t: &str| shown.push_str(t);
        let answer = tokio::time::timeout(std::time::Duration::from_secs(20), ollama.chat(req, &mut show)).await;
        (answer.expect("it should not wait for more"), shown)
    }

    #[tokio::test]
    async fn puts_a_reply_together() {
        let call = |name: &str| json!({"function": {"name": name, "arguments": {"path": "a"}}});
        let lines = vec![
            json!({"message": {"thinking": "hm"}}),
            json!({"message": {"content": "Hel"}}),
            json!({"message": {"content": "lo", "tool_calls": [call("read")]}}),
            json!({"message": {"tool_calls": [call("ls")]}}),
            json!({"message": {}, "done": true, "done_reason": "length", "prompt_eval_count": 7, "eval_count": 20,
                "eval_duration": 2_000_000_000u64}),
        ];
        let (reply, shown) = reply(lines, true).await;
        let reply = reply.unwrap();
        assert_eq!((reply.message.content.as_str(), shown.as_str()), ("Hello", "Hello"));
        assert_eq!((reply.message.thinking.as_str(), reply.truncated), ("hm", true));
        let calls: Vec<_> = reply.message.tool_calls.iter().map(|c| (c.id.as_str(), c.name.as_str())).collect();
        assert_eq!(calls, [("call_0", "read"), ("call_1", "ls")]);
        assert_eq!((reply.prompt_tokens, reply.output_tokens, reply.tokens_per_sec), (7, 20, Some(10.0)));
    }

    #[tokio::test]
    async fn does_not_wait_for_a_loop_to_end() {
        for part in ["content", "thinking"] {
            let lines = vec![json!({"message": {part: "I will fix it now. "}}); 1000];
            let (reply, _) = reply(lines, true).await;
            let m = reply.map(|r| (r.truncated, r.message)).unwrap();
            assert!(m.0 && m.1.content.len() + m.1.thinking.len() < 5000, "{part}");
        }
    }

    #[tokio::test]
    async fn notices_a_loop_in_a_tool_call_that_is_held_back() {
        let token = |t: &str| json!({"message": {"content": ""}, "logprobs": [{"token": t, "logprob": -0.1}]});
        let mut lines = vec![token("<tool_call>"), token("{\"name\": \"write\", \"content\": \"")];
        lines.extend(vec![token("x = 1\\n"); 1000]);
        let reply = reply(lines, true).await.0.unwrap();
        assert!(reply.truncated && reply.message.content.is_empty() && reply.message.tool_calls.is_empty());
    }

    #[tokio::test]
    async fn errors_are_told_apart() {
        let (lost, _) = reply(vec![json!({"message": {"content": "Hel"}})], false).await;
        assert!(is_transient(&lost.unwrap_err()));
        let (failed, _) = reply(vec![json!({"error": "model runner has crashed"})], true).await;
        assert!(failed.unwrap_err().to_string().contains("has crashed"));
    }
}
