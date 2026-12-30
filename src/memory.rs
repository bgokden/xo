//! Conversation memory: a rolling summary plus a window of recent messages.
//!
//! ```text
//! 1 2 3      ->  S(1,2) 3
//! S 3 4 5    ->  S'(S,3,4) 5
//! ```
//!
//! The window is measured in tokens. When it overflows, its oldest messages are
//! folded into the summary, so the context stays small however long a session
//! runs. This module is the pure bookkeeping; the agent makes the model call.
use crate::tools::{clip_head, clip_middle};
use crate::types::Message;
use serde_json::Value;

#[derive(Default, Debug, PartialEq)]
pub struct Memory {
    pub summary: String,
    /// The latest user request that was folded away, word for word. A long
    /// tool loop can outgrow the window, and the goal must survive that.
    request: String,
    pub window: Vec<Message>,
}

const MAX_REQUEST: usize = 4000;

impl Memory {
    pub fn window_tokens(&self) -> usize {
        self.window.iter().map(Message::est_tokens).sum()
    }

    /// The messages to send to the model.
    pub fn context(&self) -> Vec<Message> {
        let mut out = Vec::with_capacity(self.window.len() + 1);
        if !self.summary.is_empty() {
            let mut text = format!("[Summary of the conversation so far]\n{}\n[End of summary]", self.summary);
            if !self.request.is_empty() && !self.window.iter().any(|m| m.role == "user") {
                text += &format!("\n\nThe request you are working on:\n{}", self.request);
            }
            out.push(Message::new("user", text));
        }
        out.extend_from_slice(&self.window);
        out
    }

    /// How many of the oldest messages to fold so that at most `keep` tokens
    /// remain, but never fewer than `keep_last` messages. A tool result is never
    /// separated from its call, and the newest exchange always stays because the
    /// model may not have seen it yet.
    pub fn fold_point(&self, keep: usize, keep_last: usize) -> usize {
        let (mut point, mut tokens) = (None, 0);
        let must_keep = self.window.len().saturating_sub(keep_last);
        for (i, m) in self.window.iter().enumerate().rev() {
            tokens += m.est_tokens();
            if tokens > keep && point.is_some_and(|p| p <= must_keep) {
                break;
            }
            if m.role != "tool" {
                point = Some(i);
            }
        }
        point.unwrap_or(0)
    }

    /// Replace the oldest `n` messages with an updated summary that covers them.
    pub fn fold(&mut self, n: usize, summary: String) {
        let mut gone = self.window.drain(..n.min(self.window.len()));
        if let Some(m) = gone.rfind(|m| m.role == "user") {
            self.request = clip_head(&m.content, MAX_REQUEST);
        }
        self.summary = summary;
    }
}

/// Shrink a request until it is at most `budget` tokens. This is the last line
/// of defence: it only changes what is sent, never what is stored. The largest
/// texts lose their middles first; if that is not enough, the oldest messages go.
pub fn fit(messages: &mut Vec<Message>, budget: usize) {
    let total = |m: &[Message]| m.iter().map(Message::est_tokens).sum::<usize>();
    if total(messages) <= budget {
        return;
    }
    messages.iter_mut().for_each(|m| m.thinking.clear());
    let mut cap = messages.iter().map(|m| m.content.len()).max().unwrap_or(0).max(budget * 4);
    while total(messages) > budget && cap > 200 {
        cap = cap * 3 / 4;
        for m in messages.iter_mut() {
            m.content = clip_middle(&m.content, cap);
            m.tool_calls.iter_mut().for_each(|c| clip_json(&mut c.arguments, cap));
        }
    }
    while total(messages) > budget && messages.len() > 1 {
        messages.remove(0);
        while messages.len() > 1 && messages[0].role == "tool" {
            messages.remove(0);
        }
    }
}

fn clip_json(v: &mut Value, cap: usize) {
    match v {
        Value::String(s) => *s = clip_middle(s, cap),
        Value::Array(a) => a.iter_mut().for_each(|v| clip_json(v, cap)),
        Value::Object(o) => o.values_mut().for_each(|v| clip_json(v, cap)),
        _ => {}
    }
}

/// Split text into pieces of at most `max` bytes, at line breaks where possible.
pub fn pieces(text: &str, max: usize) -> Vec<&str> {
    let (mut out, mut rest) = (Vec::new(), text);
    while rest.len() > max {
        let hard = (0..=max).rev().find(|i| rest.is_char_boundary(*i)).filter(|i| *i > 0).unwrap_or(rest.len());
        let cut = rest[..hard].rfind('\n').map_or(hard, |i| i + 1);
        out.push(&rest[..cut]);
        rest = &rest[cut..];
    }
    if !rest.is_empty() {
        out.push(rest);
    }
    out
}

/// A summary made without a model, for when none can be reached: the existing
/// summary plus the first line of each message.
pub fn digest(old: &str, messages: &[Message], max: usize) -> String {
    let line = |m: &Message| {
        let first = m.content.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
        let calls: Vec<_> = m.tool_calls.iter().map(|c| format!("{} {}", c.name, c.arguments)).collect();
        format!("- {}: {}", m.role, clip_head(&format!("{first} {}", calls.join("; ")), 200))
    };
    let lines: Vec<String> = messages.iter().filter(|m| m.role != "tool").map(line).collect();
    clip_middle(&format!("{old}\n{}", lines.join("\n")), max)
}

/// Plain-text rendering of messages for the summarizer. Tool output is clipped
/// hard: what the assistant concluded from it matters more than the raw text.
pub fn transcript(messages: &[Message]) -> String {
    let render = |m: &Message| {
        let max = if m.role == "tool" { 1000 } else { 4000 };
        let mut s = format!("## {}\n{}", m.role, clip_head(&m.content, max));
        for c in &m.tool_calls {
            s += &format!("\n[call {} {}]", c.name, clip_head(&c.arguments.to_string(), 1000));
        }
        s
    };
    messages.iter().map(render).collect::<Vec<_>>().join("\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ToolCall;
    use serde_json::json;

    /// A message of roughly `tokens` tokens.
    fn msg(role: &str, tokens: usize) -> Message {
        Message::new(role, "x".repeat((tokens - 8) * 7 / 2))
    }

    fn memory(roles: &[&str]) -> Memory {
        Memory { window: roles.iter().map(|r| msg(r, 100)).collect(), ..Default::default() }
    }

    #[test]
    fn folds_the_oldest_and_keeps_the_newest() {
        let m = memory(&["user", "assistant", "user"]);
        assert_eq!(m.fold_point(150, 1), 2);
        assert_eq!(m.fold_point(250, 1), 1);
        assert_eq!(m.fold_point(1000, 1), 0);
        assert_eq!(m.fold_point(1, 1), 2, "the newest message stays even when too large");
        assert_eq!(memory(&[]).fold_point(1, 1), 0);
    }

    #[test]
    fn minimum_message_count_beats_the_token_limit() {
        let m = memory(&["user", "assistant", "user", "assistant"]);
        assert_eq!(m.fold_point(1, 3), 1);
        assert_eq!(m.fold_point(1, 99), 0);
        assert_eq!(memory(&["user", "assistant", "tool", "tool"]).fold_point(1, 1), 1);
    }

    #[test]
    fn fit_always_reaches_the_budget() {
        let call = ToolCall { id: "1".into(), name: "write".into(), arguments: json!({"content": "z".repeat(90_000)}) };
        let mut m = memory(&["user", "assistant", "tool", "user", "assistant", "tool"]);
        m.window[1].tool_calls.push(call);
        m.window[3] = msg("user", 50_000);
        m.window[4].thinking = "t".repeat(50_000);
        for budget in [20_000, 1000, 300, 150] {
            let mut sent = m.window.clone();
            fit(&mut sent, budget);
            assert!(sent.iter().map(Message::est_tokens).sum::<usize>() <= budget, "{budget}");
            assert_ne!(sent[0].role, "tool");
        }
        let mut same = m.window.clone();
        fit(&mut same, 1_000_000);
        assert_eq!(same, m.window);
    }

    #[test]
    fn pieces_cover_everything() {
        let text = "ab\ncdé\n".repeat(50) + &"é".repeat(40);
        let p = pieces(&text, 11);
        assert_eq!(p.concat(), text);
        assert!(p.iter().all(|s| s.len() <= 11 && !s.is_empty()));
    }

    #[test]
    fn results_stay_with_their_call() {
        let m = memory(&["user", "assistant", "tool", "tool"]);
        assert_eq!(m.fold_point(250, 1), 1);
        let m = memory(&["user", "assistant", "tool", "assistant", "tool"]);
        assert_eq!(m.fold_point(350, 1), 3);
    }

    #[test]
    fn request_survives_folding() {
        let mut m = memory(&["assistant", "tool"]);
        m.window.insert(0, Message::new("user", "fix the bug"));
        m.fold(1, "S1".into());
        assert!(m.context()[0].content.contains("S1") && m.context()[0].content.contains("fix the bug"));
        // A newer request in the window replaces the pinned one.
        m.window.push(Message::new("user", "now this"));
        assert!(!m.context()[0].content.contains("fix the bug"));
    }
}
