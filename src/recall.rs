//! Finds what was said earlier: in this conversation, after it was folded into the summary, and in earlier sessions.
//!
//! Transcripts keep every message, so nothing has to be saved for this. See docs/DESIGN.md.

use std::path::{Path, PathBuf};

use crate::embed::fitting;
use crate::session::Session;
use crate::tools::clip_head;
use crate::types::Message;

/// Messages with a lower similarity are about something else.
const CLOSE: f32 = 0.35;
/// The latest messages that are searched. More would take too long the first time.
const MAX_SEARCHED: usize = 1500;
/// Bytes of a message that are compared and shown.
const MAX_TEXT: usize = 500;
/// Headings of what xo adds to a message of the user, which is not part of what they said.
pub const EARLIER: &str = "\n\n# Earlier in this conversation\n";
pub const NOTES: &str = "\n\n# Notes from earlier sessions\n";

/// A message from a transcript.
#[derive(Clone, Debug, PartialEq)]
pub struct Said {
    pub session: PathBuf,
    pub user: bool,
    pub text: String,
}

impl Said {
    fn new(session: &Path, m: &Message) -> Option<Self> {
        let text = [EARLIER, NOTES].iter().fold(m.content.as_str(), |t, mark| t.split(mark).next().unwrap_or(t)).trim();
        let user = m.role == "user" && !text.starts_with('[');
        let text = clip_head(text.trim_start_matches("[Message from the manager]").trim(), MAX_TEXT);
        // One or two words, such as "yes", say nothing without what was said before.
        let speaks = m.role != "tool" && text.split_whitespace().nth(2).is_some();
        speaks.then(|| Self { session: session.into(), user, text })
    }

    pub fn line(&self) -> String {
        let who = if self.user { "user" } else { "xo" };
        format!("- {who}: {}", self.text.split_whitespace().collect::<Vec<_>>().join(" "))
    }
}

/// The messages in `path` that are no longer among the last `window` ones.
pub fn folded(path: &Path, window: usize) -> Vec<Said> {
    let mut all = Session::messages(path);
    all.truncate(all.len().saturating_sub(window));
    all.iter().filter_map(|m| Said::new(path, m)).collect()
}

/// What was said in all of `sessions`, which start with the latest.
pub fn everything(sessions: &[PathBuf]) -> Vec<Said> {
    let said = sessions.iter().flat_map(|p| folded(p, 0).into_iter().rev());
    said.take(MAX_SEARCHED).collect()
}

/// The `n` messages closest to `query`, the best first.
pub fn search(query: &str, said: &[Said], n: usize) -> Vec<Said> {
    let said = &said[said.len().saturating_sub(MAX_SEARCHED)..];
    let texts: Vec<_> = said.iter().map(|s| s.text.as_str()).collect();
    let mut found: Vec<Said> = Vec::new();
    for i in fitting(query, &texts, CLOSE) {
        // The same thing said twice is shown once.
        if found.len() < n && !found.iter().any(|f| f.text == said[i].text) {
            found.push(said[i].clone());
        }
    }
    found
}

/// The first thing that the user said in a session, as its title.
pub fn title(session: &Path) -> String {
    let said = folded(session, 0);
    let first = said.iter().find(|s| s.user).or(said.first());
    first.map_or("(nothing said)".into(), |s| s.text.lines().next().unwrap_or("").into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session(dir: &Path, name: &str, said: &[(&str, &str)]) -> PathBuf {
        let mut s = Session::at(dir.join(name));
        said.iter().for_each(|(role, text)| s.append(&Message::new(role, *text)).unwrap());
        s.path
    }

    #[test]
    fn finds_what_was_said() {
        let dir = tempfile::tempdir().unwrap();
        let noted = format!("Commands should run in a sandbox{EARLIER}- user: something about bananas");
        let a = session(
            dir.path(),
            "1.jsonl",
            &[
                ("user", &noted),
                ("tool", "a sandbox for commands and nothing else"),
                ("assistant", "Then the sandbox blocks the internet for every command."),
                ("user", "yes"),
            ],
        );
        let b = session(
            dir.path(),
            "2.jsonl",
            &[("user", "Make the table of prices wider"), ("assistant", "The table is wider now.")],
        );
        let all = everything(&[b.clone(), a.clone()]);
        assert_eq!(all.len(), 4, "{all:?}");
        let found = search("where did we discuss the sandbox?", &all, 5);
        assert!(found.iter().all(|s| s.session == a) && found.len() == 2, "{found:?}");
        assert!(found.iter().any(|s| s.line() == "- user: Commands should run in a sandbox"), "{found:?}");
        assert!(search("a recipe for apple pie", &all, 5).is_empty());
        assert_eq!(title(&b), "Make the table of prices wider");
        assert_eq!(folded(&a, 3).len(), 1, "the last three are still in the window");
    }
}
