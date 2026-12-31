//! The line being typed, with its history.
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::PathBuf;
use unicode_width::UnicodeWidthChar;

#[derive(Default)]
pub struct Input {
    text: Vec<char>,
    /// Cursor position, in characters.
    at: usize,
    history: Vec<String>,
    /// The history entry being shown, and what was typed before.
    browsing: Option<(usize, String)>,
    file: Option<PathBuf>,
}

const MAX_HISTORY: usize = 1000;

fn unescape(line: &str) -> String {
    let (mut out, mut chars) = (String::new(), line.chars());
    while let Some(c) = chars.next() {
        match c {
            '\\' => match chars.next() {
                Some('n') => out.push('\n'),
                other => out.extend(other),
            },
            _ => out.push(c),
        }
    }
    out
}

impl Input {
    /// Read the history, one entry per line with line breaks written as `\n`.
    pub fn open(file: PathBuf) -> Self {
        let saved = std::fs::read(&file).unwrap_or_default();
        let saved = String::from_utf8_lossy(&saved);
        // What people type can be private, and older versions let others read it.
        let _ = std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600));
        let mut history: Vec<String> = saved.lines().filter(|l| !l.starts_with("#V")).map(unescape).collect();
        history.drain(..history.len().saturating_sub(MAX_HISTORY));
        Self { history, file: Some(file), ..Default::default() }
    }

    pub fn text(&self) -> String {
        self.text.iter().collect()
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn set(&mut self, text: &str) {
        self.text = text.chars().collect();
        self.at = self.text.len();
    }

    pub fn insert(&mut self, text: &str) {
        let new: Vec<char> = text.replace("\r\n", "\n").replace('\r', "\n").chars().collect();
        let n = new.len();
        self.text.splice(self.at..self.at, new);
        self.at += n;
    }

    /// Take the text and remember it.
    pub fn submit(&mut self) -> String {
        let text = self.text();
        self.set("");
        self.browsing = None;
        let entry = text.trim();
        if !entry.is_empty() && self.history.last().is_none_or(|l| l != entry) {
            self.history.push(entry.into());
            // Losing the history is no reason to stop.
            if let Some(file) = &self.file {
                let line = entry.replace('\\', "\\\\").replace('\n', "\\n");
                let open = std::fs::OpenOptions::new().create(true).append(true).mode(0o600).open(file);
                let _ = open.and_then(|mut f| writeln!(f, "{line}"));
            }
        }
        text
    }

    pub fn backspace(&mut self) {
        if self.at > 0 {
            self.at -= 1;
            self.text.remove(self.at);
        }
    }

    pub fn delete(&mut self) {
        if self.at < self.text.len() {
            self.text.remove(self.at);
        }
    }

    pub fn left(&mut self) {
        self.at = self.at.saturating_sub(1);
    }

    pub fn right(&mut self) {
        self.at = (self.at + 1).min(self.text.len());
    }

    fn line_start(&self) -> usize {
        self.text[..self.at].iter().rposition(|c| *c == '\n').map_or(0, |i| i + 1)
    }

    fn line_end(&self) -> usize {
        self.text[self.at..].iter().position(|c| *c == '\n').map_or(self.text.len(), |i| self.at + i)
    }

    pub fn home(&mut self) {
        self.at = self.line_start();
    }

    pub fn end(&mut self) {
        self.at = self.line_end();
    }

    pub fn word_left(&mut self) {
        while self.at > 0 && self.text[self.at - 1].is_whitespace() {
            self.at -= 1;
        }
        while self.at > 0 && !self.text[self.at - 1].is_whitespace() {
            self.at -= 1;
        }
    }

    pub fn word_right(&mut self) {
        while self.at < self.text.len() && self.text[self.at].is_whitespace() {
            self.at += 1;
        }
        while self.at < self.text.len() && !self.text[self.at].is_whitespace() {
            self.at += 1;
        }
    }

    pub fn delete_word(&mut self) {
        let end = self.at;
        self.word_left();
        self.text.drain(self.at..end);
    }

    pub fn delete_to_start(&mut self) {
        let start = self.line_start();
        self.text.drain(start..self.at);
        self.at = start;
    }

    pub fn delete_to_end(&mut self) {
        let end = self.line_end();
        self.text.drain(self.at..end);
    }

    /// Up a line, or to the previous entry from the first line.
    pub fn up(&mut self) {
        let start = self.line_start();
        if start > 0 {
            let column = self.at - start;
            self.at = start - 1;
            self.at = (self.line_start() + column).min(self.at);
            return;
        }
        let i = self.browsing.as_ref().map_or(self.history.len(), |(i, _)| *i);
        if i > 0 {
            let draft = self.browsing.take().map_or_else(|| self.text(), |(_, d)| d);
            self.set(&self.history[i - 1].clone());
            self.browsing = Some((i - 1, draft));
        }
    }

    /// Down a line, or to the next entry from the last line.
    pub fn down(&mut self) {
        let end = self.line_end();
        if end < self.text.len() {
            let column = self.at - self.line_start();
            self.at = end + 1;
            self.at = (self.at + column).min(self.line_end());
            return;
        }
        if let Some((i, draft)) = self.browsing.take() {
            match self.history.get(i + 1).cloned() {
                Some(next) => {
                    self.set(&next);
                    self.browsing = Some((i + 1, draft));
                }
                None => self.set(&draft),
            }
        }
    }

    /// The text broken into lines of `width` columns, and the cursor's row and column.
    pub fn layout(&self, width: usize) -> (Vec<String>, (usize, usize)) {
        let (mut lines, mut used, mut cursor) = (vec![String::new()], 0, (0, 0));
        for (i, c) in self.text.iter().chain([&' ']).enumerate() {
            let w = c.width().unwrap_or(0);
            if used + w > width.max(2) {
                lines.push(String::new());
                used = 0;
            }
            if i == self.at {
                cursor = (lines.len() - 1, used);
            }
            if *c == '\n' {
                lines.push(String::new());
                used = 0;
            } else if i < self.text.len() {
                lines.last_mut().unwrap().push(if *c == '\t' { ' ' } else { *c });
                used += w.max(usize::from(*c == '\t'));
            }
        }
        (lines, cursor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edits_and_moves() {
        let mut i = Input::default();
        i.insert("fix the bug");
        i.delete_word();
        i.insert("test\r\nnow");
        assert_eq!(i.text(), "fix the test\nnow");
        i.up();
        i.insert("|");
        assert_eq!(i.text(), "fix| the test\nnow", "same column, one line up");
        i.backspace();
        i.down();
        i.delete_to_start();
        i.home();
        assert_eq!(i.text(), "fix the test\n");
        i.set("ab cd");
        i.home();
        i.word_right();
        i.delete_to_end();
        assert_eq!(i.text(), "ab");
    }

    #[test]
    fn history_survives_and_keeps_the_draft() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("history");
        let mut i = Input::open(file.clone());
        for text in ["one", "two\nlines", "two\nlines", r"C:\new"] {
            i.set(text);
            assert_eq!(i.submit(), text);
        }
        let mut i = Input::open(file);
        i.set("draft");
        i.up();
        assert_eq!(i.text(), r"C:\new");
        i.up();
        assert_eq!(i.text(), "two\nlines");
        i.up();
        i.up();
        assert_eq!(i.text(), "one");
        for _ in 0..4 {
            i.down();
        }
        assert_eq!(i.text(), "draft");
    }

    #[test]
    fn lays_out_the_cursor() {
        let mut i = Input::default();
        i.insert("abcd");
        assert_eq!(i.layout(4), (vec!["abcd".into(), "".into()], (1, 0)));
        i.insert("\n日本");
        assert_eq!(i.layout(4).1, (2, 0));
        i.home();
        assert_eq!(i.layout(10).1, (1, 0));
    }
}
