//! Append-only JSONL transcripts, one directory per project.
use crate::memory::Memory;
use crate::plan::Plan;
use crate::types::Message;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Record {
    Message(Message),
    /// The oldest `count` messages of the window became part of `summary`.
    /// The messages themselves stay in the file, so nothing is ever lost.
    Fold {
        count: usize,
        summary: String,
    },
    /// The whole plan after a change.
    Plan(Plan),
    /// What the user said about the plan.
    Words(Words),
}

/// What the user asked for, word for word.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Words {
    /// The latest request.
    pub request: String,
    /// Everything since the work began.
    pub asked: String,
}

pub struct Session {
    pub path: PathBuf,
    file: Option<File>,
}

/// Names a file system surely accepts, with room for the hash.
const MAX_NAME: usize = 200;
/// In a project's folder, says which project it is.
const PROJECT: &str = "project";

/// The folder of the project in `cwd`. Its name is readable, so two projects can have the same one, such as `a-b` and
/// `a/b`. The second gets a name of its own.
fn dir_for(base: &Path, cwd: &Path) -> PathBuf {
    let slug: String =
        cwd.to_string_lossy().chars().map(|c| if c.is_alphanumeric() || c == '.' { c } else { '-' }).collect();
    let slug = slug.trim_start_matches('-');
    let dir = base.join("sessions").join(slug);
    let taken = || std::fs::read(dir.join(PROJECT)).is_ok_and(|p| p != cwd.as_os_str().as_encoded_bytes());
    if slug.len() <= MAX_NAME && !taken() {
        return dir;
    }
    // FNV-1a, because it gives the same result in every version of xo.
    let add = |h: u64, b: &u8| (h ^ *b as u64).wrapping_mul(0x100_0000_01b3);
    let hash = cwd.as_os_str().as_encoded_bytes().iter().fold(0xcbf2_9ce4_8422_2325, add);
    let start: String = slug.chars().take(MAX_NAME / 4).collect();
    base.join("sessions").join(format!("{start}-{hash:016x}"))
}

fn private_dir(dir: &Path) -> std::io::Result<()> {
    std::fs::DirBuilder::new().recursive(true).mode(0o700).create(dir)
}

/// A crash can leave half a character at the end, which must not cost the rest.
fn read(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

impl Session {
    /// The file is only created once something is recorded.
    pub fn create(base: &Path, cwd: &Path) -> Self {
        let ms = std::time::UNIX_EPOCH.elapsed().map(|d| d.as_millis()).unwrap_or(0);
        let dir = dir_for(base, cwd);
        // Without this mark, nothing is lost as long as no other project has the same name.
        if private_dir(&dir).is_ok() && !dir.join(PROJECT).exists() {
            let _ = std::fs::write(dir.join(PROJECT), cwd.as_os_str().as_encoded_bytes());
        }
        Self { path: dir.join(format!("{ms:015}-{}.jsonl", std::process::id())), file: None }
    }

    /// A transcript at a given place.
    pub fn at(path: PathBuf) -> Self {
        Self { path, file: None }
    }

    /// The folder for transcripts that belong to this session. `latest` does
    /// not look there, so they are never resumed by themselves.
    pub fn records(&self) -> PathBuf {
        self.path.with_extension("")
    }

    pub fn last_plan(path: &Path) -> Option<Plan> {
        let text = read(path).ok()?;
        text.lines().rev().find_map(|l| match serde_json::from_str(l) {
            Ok(Record::Plan(p)) => Some(p),
            _ => None,
        })
    }

    pub fn last_words(path: &Path) -> Option<Words> {
        let text = read(path).ok()?;
        text.lines().rev().find_map(|l| match serde_json::from_str(l) {
            Ok(Record::Words(w)) => Some(w),
            _ => None,
        })
    }

    /// The conversation that was used last, which may have begun before others.
    pub fn latest(base: &Path, cwd: &Path) -> Option<PathBuf> {
        let used = |p: &PathBuf| p.metadata().and_then(|m| m.modified()).ok();
        // The first of equals is the one that began last.
        Self::all(&dir_for(base, cwd)).into_iter().rev().max_by_key(used)
    }

    /// The conversations in a project's folder, the latest first.
    pub fn all(folder: &Path) -> Vec<PathBuf> {
        let files = std::fs::read_dir(folder).into_iter().flatten().flatten().map(|e| e.path());
        // Their names start with the time; other files there have names in words.
        let named = |p: &PathBuf| p.file_name().is_some_and(|n| n.as_encoded_bytes()[0].is_ascii_digit());
        let mut files: Vec<_> = files.filter(|p| p.extension().is_some_and(|e| e == "jsonl") && named(p)).collect();
        files.sort_by(|a, b| b.cmp(a));
        files
    }

    /// All messages ever recorded, including those that were folded.
    pub fn messages(path: &Path) -> Vec<Message> {
        let records = read(path).unwrap_or_default();
        let message = |l: &str| match serde_json::from_str(l) {
            Ok(Record::Message(m)) => Some(m),
            _ => None,
        };
        records.lines().filter_map(message).collect()
    }

    /// Hours since a session began, from its name.
    pub fn age(path: &Path) -> Option<u64> {
        let began: u128 = path.file_name()?.to_str()?.split('-').next()?.parse().ok()?;
        Some((std::time::UNIX_EPOCH.elapsed().ok()?.as_millis().saturating_sub(began) / 3_600_000) as u64)
    }

    pub fn open(path: PathBuf) -> Result<(Self, Memory)> {
        let text = read(&path)?;
        let mut memory = Memory::default();
        for line in text.lines() {
            // A crash can leave a torn line; skip it rather than lose the session.
            match serde_json::from_str(line) {
                Ok(Record::Message(m)) => memory.window.push(m),
                Ok(Record::Fold { count, summary }) => memory.fold(count, summary),
                Ok(Record::Plan(_) | Record::Words(_)) => {}
                Err(_) => {}
            }
        }
        let mut s = Self { path, file: None };
        if !text.is_empty() && !text.ends_with('\n') {
            s.write("")?;
        }
        Ok((s, memory))
    }

    fn write(&mut self, line: &str) -> Result<()> {
        if self.file.is_none() {
            // Transcripts can contain secrets from files, so keep them private.
            if let Some(dir) = self.path.parent() {
                private_dir(dir)?;
            }
            self.file = Some(OpenOptions::new().create(true).append(true).mode(0o600).open(&self.path)?);
        }
        self.file.as_mut().unwrap().write_all(format!("{line}\n").as_bytes())?;
        Ok(())
    }

    pub fn append(&mut self, m: &Message) -> Result<()> {
        self.write(&serde_json::to_string(&Record::Message(m.clone()))?)
    }

    pub fn plan(&mut self, plan: &Plan) -> Result<()> {
        self.write(&serde_json::to_string(&Record::Plan(plan.clone()))?)
    }

    pub fn words(&mut self, words: Words) -> Result<()> {
        self.write(&serde_json::to_string(&Record::Words(words))?)
    }

    pub fn fold(&mut self, count: usize, summary: &str) -> Result<()> {
        self.write(&serde_json::to_string(&Record::Fold { count, summary: summary.into() })?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_with_fold_and_torn_line() {
        let base = tempfile::tempdir().unwrap();
        let cwd = Path::new("/a/b");
        let mut s = Session::create(base.path(), cwd);
        s.append(&Message::new("user", "old")).unwrap();
        s.append(&Message::new("assistant", "new")).unwrap();
        s.fold(1, "summary").unwrap();
        s.file.as_mut().unwrap().write_all(b"{\"mess\xc3").unwrap();
        let path = Session::latest(base.path(), cwd).unwrap();
        let (mut s, m) = Session::open(path.clone()).unwrap();
        assert_eq!((m.summary.as_str(), &m.window[..]), ("summary", &[Message::new("assistant", "new")][..]));
        s.append(&Message::new("assistant", "x")).unwrap();
        assert_eq!(Session::open(path).unwrap().1.window.len(), 2);
    }

    #[test]
    fn projects_with_similar_paths_do_not_share_a_folder() {
        let base = tempfile::tempdir().unwrap();
        let folder = |cwd: &str| Session::create(base.path(), Path::new(cwd)).path.parent().unwrap().to_path_buf();
        let (one, other) = (folder("/work/my-app"), folder("/work/my/app"));
        assert_ne!(one, other);
        assert_eq!((folder("/work/my-app"), folder("/work/my/app")), (one.clone(), other), "they stay the same");
        assert!(one.ends_with("work-my-app"), "{}", one.display());
        // A folder from before there was a mark belongs to the project that asks for it first.
        let old = base.path().join("sessions/work-old");
        std::fs::create_dir_all(&old).unwrap();
        assert_eq!(folder("/work/old"), old);
        let deep = folder(&"/very-long".repeat(60));
        assert!(deep.is_dir() && deep.file_name().unwrap().len() < 100);
    }

    #[test]
    fn continues_what_was_used_last() {
        let base = tempfile::tempdir().unwrap();
        let cwd = Path::new("/a/b");
        let folder = Session::create(base.path(), cwd).path.parent().unwrap().to_path_buf();
        for (name, minutes) in [("001-1.jsonl", 1), ("002-1.jsonl", 9), ("003-1.jsonl", 5)] {
            let mut s = Session::at(folder.join(name));
            s.append(&Message::new("user", "x")).unwrap();
            let then = std::time::SystemTime::now() - std::time::Duration::from_secs(60 * minutes);
            s.file.unwrap().set_modified(then).unwrap();
        }
        assert!(Session::latest(base.path(), cwd).unwrap().ends_with("001-1.jsonl"));
    }
}
