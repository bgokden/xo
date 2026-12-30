//! Conversation types shared by the agent, sessions and providers.
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Backend-neutral message. Providers translate this to their wire format.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub thinking: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

impl Message {
    pub fn new(role: &str, content: impl Into<String>) -> Self {
        Self { role: role.into(), content: content.into(), ..Default::default() }
    }

    pub fn tool_result(call: &ToolCall, content: impl Into<String>) -> Self {
        Self { tool_name: Some(call.name.clone()), tool_call_id: Some(call.id.clone()), ..Self::new("tool", content) }
    }

    pub fn est_tokens(&self) -> usize {
        let calls: usize = self.tool_calls.iter().map(|c| c.name.len() + c.arguments.to_string().len()).sum();
        est_tokens(self.content.len() + self.thinking.len() + calls) + 8
    }
}

/// Rough estimate, slightly pessimistic for code (~3.5 bytes per token).
pub fn est_tokens(bytes: usize) -> usize {
    bytes * 2 / 7
}
