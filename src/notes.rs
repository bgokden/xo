//! What is worth knowing beyond this session: decisions with their reasons, lasting wishes, and what failed.
//!
//! Notes are short sentences in one file per project, `notes.jsonl` in xo's own folder. Lines are only added: a note, or
//! the number of a note to forget. What the user said is always shown, because a rule such as "no new packages" does not
//! resemble the requests that it matters for. Two ways lead to other notes: their meaning is close to a request, or
//! someone works on a file that they are about. Why notes also name other notes as their reason, and why nothing follows these links yet, is in
//! docs/DESIGN.md.

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::embed::{closest, embed, embed_all, fitting, similarity};
use crate::tools::clip_head;

/// Notes with a lower similarity to the request are about something else.
const CLOSE: f32 = 0.25;
/// Above this, two notes say the same.
const SAME: f32 = 0.94;
/// Notes from earlier work shown at once.
const MAX_SHOWN: usize = 4;
/// Notes from the user shown at once. With more, the closest ones.
const MAX_RULES: usize = 8;
/// Bytes of one note. Longer ones are not notes but reports.
pub const MAX_NOTE: usize = 400;

/// Who a note comes from. The user's word counts more than what xo found out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    User,
    #[default]
    Work,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Note {
    pub id: u32,
    pub text: String,
    pub from: Source,
    /// Files it is about, relative to the project, with a hash of what was in them.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<(String, String)>,
    /// Notes that are the reason for this one.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub because: Vec<u32>,
    /// Notes that no longer hold because of this one.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub replaces: Vec<u32>,
}

#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum Line {
    Forget { forget: u32 },
    Note(Note),
}

pub struct Notes {
    path: PathBuf,
    root: PathBuf,
}

impl Notes {
    pub fn new(root: PathBuf, folder: &Path) -> Self {
        Self { path: folder.join("notes.jsonl"), root }
    }

    /// All notes that still hold. A damaged line costs only that line.
    pub fn all(&self) -> Vec<Note> {
        self.read().1
    }

    /// The highest number ever used, and the notes that still hold. Read every time, because another xo may be running
    /// in the same project.
    fn read(&self) -> (u32, Vec<Note>) {
        let text = std::fs::read(&self.path).unwrap_or_default();
        let (mut last, mut notes) = (0, Vec::<Note>::new());
        // Notes that were replaced, and by which one.
        let mut replaced = Vec::<(u32, Note)>::new();
        for line in String::from_utf8_lossy(&text).lines().filter_map(|l| serde_json::from_str(l).ok()) {
            match line {
                Line::Forget { forget } => {
                    notes.retain(|n| n.id != forget);
                    // It may have replaced them by mistake.
                    notes.extend(replaced.extract_if(.., |(by, _)| *by == forget).map(|(_, n)| n));
                    notes.sort_by_key(|n| n.id);
                }
                Line::Note(note) => {
                    last = last.max(note.id);
                    replaced.extend(notes.extract_if(.., |n| note.replaces.contains(&n.id)).map(|n| (note.id, n)));
                    notes.push(note);
                }
            }
        }
        (last, notes)
    }

    fn append(&self, line: &Line) -> Result<()> {
        if let Some(folder) = self.path.parent() {
            std::fs::create_dir_all(folder)?;
        }
        let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&self.path)?;
        // One call, so that lines of two processes do not mix. The empty line ends one that was cut off by a crash.
        file.write_all(format!("\n{}\n", serde_json::to_string(line)?).as_bytes()).context("could not save the note")
    }

    /// Save a note and return it, or nothing if it is already known. `files` are relative to the project.
    pub fn add(&self, mut note: Note, files: &[String]) -> Result<Option<Note>> {
        note.text = note.text.split_whitespace().collect::<Vec<_>>().join(" ");
        if note.text.is_empty() || note.text.len() > MAX_NOTE {
            bail!("a note has one or two sentences, at most {MAX_NOTE} bytes");
        }
        let (last, known) = self.read();
        let holds = |id: &u32| known.iter().find(|n| n.id == *id);
        note.because.retain(|id| holds(id).is_some());
        // Only the user can take back what the user said.
        note.replaces.retain(|id| holds(id).is_some_and(|n| note.from == Source::User || n.from == Source::Work));
        let vector = embed(&note.text);
        for (old, seen) in known.iter().zip(embed_all(&texts(&known))) {
            if similarity(&vector, &seen) < SAME || note.replaces.contains(&old.id) {
                continue;
            }
            if old.from == Source::User || note.from == Source::Work {
                return Ok(None);
            }
            note.replaces.push(old.id);
        }
        note.id = last + 1;
        let files: HashSet<_> = files.iter().filter_map(|f| self.relative(f)).collect();
        note.files = files.into_iter().filter_map(|f| Some((f.clone(), self.hash(&f)?))).collect();
        note.files.sort();
        self.append(&Line::Note(note.clone()))?;
        Ok(Some(note))
    }

    pub fn forget(&self, id: u32) -> Result<()> {
        if !self.all().iter().any(|n| n.id == id) {
            bail!("there is no note {id}");
        }
        self.append(&Line::Forget { forget: id })
    }

    /// What the user said, and notes that are close to `request` or about one of `files`, the best first.
    pub fn relevant(&self, request: &str, files: &[String]) -> Vec<Note> {
        let notes = self.all();
        if notes.is_empty() || request.trim().is_empty() {
            return self.about(files);
        }
        let (mut rules, work): (Vec<_>, Vec<_>) = notes.into_iter().partition(|n| n.from == Source::User);
        if rules.len() > MAX_RULES {
            let best = closest(request, &texts(&rules), MAX_RULES);
            rules = best.into_iter().map(|(i, _)| rules[i].clone()).collect();
        }
        let mut found: Vec<_> = self.about(files).into_iter().filter(|n| n.from == Source::Work).collect();
        found.truncate(MAX_SHOWN / 2);
        for i in fitting(request, &texts(&work), CLOSE) {
            if found.len() < MAX_SHOWN && !found.iter().any(|n| n.id == work[i].id) {
                found.push(work[i].clone());
            }
        }
        rules.extend(found);
        rules
    }

    /// The latest notes about any of `files`.
    pub fn about(&self, files: &[String]) -> Vec<Note> {
        let files: HashSet<_> = files.iter().filter_map(|f| self.relative(f)).collect();
        if files.is_empty() {
            return vec![];
        }
        let notes = self.all().into_iter().rev();
        notes.filter(|n| n.files.iter().any(|(f, _)| files.contains(f))).take(MAX_SHOWN).collect()
    }

    /// One line per note, with a warning if a file has changed since.
    pub fn list(&self, notes: &[Note]) -> String {
        let line = |n: &Note| {
            let from = if n.from == Source::User { "the user" } else { "earlier work" };
            let (changed, same): (Vec<_>, Vec<_>) =
                n.files.iter().partition(|(f, hash)| self.hash(f).as_ref() != Some(hash));
            let names =
                |files: Vec<&(String, String)>| files.iter().map(|f| f.0.as_str()).collect::<Vec<_>>().join(", ");
            let mut out = format!("{}. {} [from {from}", n.id, clip_head(&n.text, MAX_NOTE));
            if !same.is_empty() {
                out += &format!("; about {}", names(same));
            }
            if !changed.is_empty() {
                out += &format!("; may be outdated, changed since: {}", names(changed));
            }
            out + "]"
        };
        notes.iter().map(line).collect::<Vec<_>>().join("\n")
    }

    /// The part of a message for an agent, or nothing.
    pub fn section(&self, notes: &[Note]) -> String {
        if notes.is_empty() {
            return String::new();
        }
        format!("{}{}\n{}", crate::recall::NOTES, crate::prompt::NOTES, self.list(notes))
    }

    fn relative(&self, file: &str) -> Option<String> {
        let path = self.root.join(file);
        let path = path.canonicalize().unwrap_or(path);
        Some(path.strip_prefix(&self.root).ok()?.to_str()?.to_string()).filter(|p| !p.is_empty())
    }

    /// FNV-1a, because it gives the same result in every version of xo.
    fn hash(&self, file: &str) -> Option<String> {
        let add = |h: u64, b: &u8| (h ^ *b as u64).wrapping_mul(0x100_0000_01b3);
        let bytes = std::fs::read(self.root.join(file)).ok()?;
        Some(format!("{:016x}", bytes.iter().fold(0xcbf2_9ce4_8422_2325, add)))
    }
}

fn texts(notes: &[Note]) -> Vec<&str> {
    notes.iter().map(|n| n.text.as_str()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Desk {
        dir: tempfile::TempDir,
        notes: Notes,
    }

    fn desk() -> Desk {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("a.rs"), "one").unwrap();
        Desk { notes: Notes::new(root, &dir.path().join("own")), dir }
    }

    impl Desk {
        fn add(&self, text: &str, from: Source, files: &[&str], replaces: &[u32]) -> Option<u32> {
            let files: Vec<_> = files.iter().map(|f| f.to_string()).collect();
            let note = Note { text: text.into(), from, replaces: replaces.into(), ..Default::default() };
            self.notes.add(note, &files).unwrap().map(|n| n.id)
        }
        fn ids(&self, request: &str, files: &[&str]) -> Vec<u32> {
            let files: Vec<_> = files.iter().map(|f| f.to_string()).collect();
            self.notes.relevant(request, &files).iter().map(|n| n.id).collect()
        }
    }

    const UNDO: &str = "Undo data is stored outside the project, because the user wants no xo files in it.";

    #[test]
    fn finds_notes_by_meaning_and_by_file() {
        let d = desk();
        assert!(d.ids("anything", &["a.rs"]).is_empty());
        d.add(UNDO, Source::Work, &[], &[]);
        d.add(
            "Colors come from the terminal's theme, because fixed ones were unreadable.",
            Source::Work,
            &["a.rs"],
            &[],
        );
        assert_eq!(d.ids("can we keep the revert history inside the repo?", &[]), [1]);
        assert_eq!(d.ids("bump the version to 0.2", &[]), [0; 0], "nothing fits");
        assert_eq!(d.ids("bump the version to 0.2", &["./a.rs"]), [2]);
        d.add("Never use third-party packages.", Source::User, &[], &[]);
        assert_eq!(d.ids("bump the version to 0.2", &[]), [3], "a rule always counts");
    }

    #[test]
    fn says_when_a_file_has_changed_since() {
        let d = desk();
        d.add("a.rs has one word.", Source::Work, &["a.rs", "../outside", "missing.rs"], &[]);
        let list = || d.notes.list(&d.notes.all());
        assert_eq!(list(), "1. a.rs has one word. [from earlier work; about a.rs]");
        std::fs::write(d.dir.path().join("a.rs"), "two").unwrap();
        assert!(list().contains("may be outdated, changed since: a.rs"), "{}", list());
    }

    #[test]
    fn only_the_user_takes_back_what_the_user_said() {
        let d = desk();
        d.add(UNDO, Source::User, &[], &[]);
        assert_eq!(d.add(UNDO, Source::Work, &[], &[]), None, "it is known already");
        d.add("Undo data is in .xo/.", Source::Work, &[], &[1]);
        assert_eq!(d.notes.all().len(), 2);
        d.add("Undo data may be inside the project after all.", Source::User, &[], &[1, 2, 99]);
        let left = d.notes.all();
        assert_eq!((left.len(), left[0].id, left[0].replaces.clone()), (1, 3, vec![1, 2]));
        let last = d.notes.all()[0].id;
        d.notes.forget(last).unwrap();
        assert_eq!(d.notes.all().len(), 2, "what it replaced is back");
    }

    #[test]
    fn survives_a_damaged_file_and_never_reuses_a_number() {
        let d = desk();
        d.add("The first one.", Source::User, &[], &[]);
        let path = d.dir.path().join("own/notes.jsonl");
        let mut text = std::fs::read(&path).unwrap();
        text.extend(b"{\"id\": 7, \"te\xff");
        std::fs::write(&path, text).unwrap();
        assert_eq!(d.add("Something completely different.", Source::User, &[], &[]), Some(2));
        d.notes.forget(2).unwrap();
        assert!(d.notes.forget(2).is_err());
        assert_eq!(d.add("Bananas are yellow.", Source::User, &[], &[]), Some(3));
        assert!(d.notes.add(Note { text: "x ".repeat(300), ..Default::default() }, &[]).is_err());
    }
}
