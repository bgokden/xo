//! A hidden git repository with the state of the project before and after each
//! request, to show what changed and to undo it. It lies in xo's own folder, so
//! it works without git in the project and never touches the user's own.
use crate::tools::{clip_head, project_files_and_links};
use anyhow::{Context, Result, bail};
use std::collections::HashSet;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Mutex;
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

/// Larger files are not saved, and neither is what exceeds the limits together.
const MAX_FILE: u64 = 10 << 20;
const MAX_TOTAL: u64 = 1 << 30;
const MAX_FILES: usize = 50_000;

/// A state of the project: the name of a git tree.
pub type State = String;

struct Change {
    request: String,
    before: State,
    /// Unknown while the work goes on or when it was stopped.
    after: Option<State>,
}

struct Undone {
    change: Change,
    files: Vec<String>,
    /// What `undo` replaced.
    replaced: State,
}

#[derive(Default)]
struct Log {
    done: Vec<Change>,
    undone: Vec<Undone>,
}

/// Files that were there at some point but are missing from the state of that moment. `undo` must not
/// take them for new ones and delete them.
#[derive(Default)]
struct Unsaved {
    names: HashSet<String>,
    /// There were more files than are looked at.
    others: bool,
}

pub struct History {
    repo: PathBuf,
    root: PathBuf,
    /// One git at a time. Says whether the repository is ready.
    ready: tokio::sync::Mutex<bool>,
    log: Mutex<Log>,
    unsaved: Mutex<Unsaved>,
}

fn lines(names: &[String]) -> Vec<u8> {
    names.iter().flat_map(|n| n.bytes().chain([0])).collect()
}

fn names(out: &str) -> Vec<String> {
    out.split('\0').filter(|n| !n.is_empty()).map(String::from).collect()
}

impl History {
    /// `folder` is xo's own folder for this project. Its contents are never saved.
    pub fn new(root: PathBuf, folder: &Path) -> Self {
        Self {
            repo: folder.join("files.git"),
            root,
            ready: Default::default(),
            log: Default::default(),
            unsaved: Default::default(),
        }
    }

    async fn git(&self, args: &[&str], input: Vec<u8>) -> Result<String> {
        let mut c = Command::new("git");
        for name in ["GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY", "GIT_PREFIX"] {
            c.env_remove(name);
        }
        c.arg("--git-dir").arg(&self.repo).arg("--work-tree").arg(&self.root);
        // The user's settings must not run programs or change contents.
        for setting in
            ["core.hooksPath=/dev/null", "core.fsmonitor=false", "core.autocrlf=false", "core.safecrlf=false"]
        {
            c.args(["-c", setting]);
        }
        c.args(args).env("GIT_LITERAL_PATHSPECS", "1").current_dir(&self.root).kill_on_drop(true);
        let mut child = c.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
        let mut stdin = child.stdin.take().context("no input")?;
        let write = async move {
            // It may stop reading early, and then its message says why.
            let _ = stdin.write_all(&input).await;
        };
        let (_, out) = tokio::join!(write, child.wait_with_output());
        let out = out?;
        if !out.status.success() {
            bail!("git {}: {}", args[0], String::from_utf8_lossy(&out.stderr).trim());
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    async fn prepare(&self) -> Result<()> {
        std::fs::DirBuilder::new().recursive(true).mode(0o700).create(&self.repo)?;
        if !self.repo.join("HEAD").exists() {
            // Without the user's template, which may contain hooks.
            let mut init = Command::new("git");
            init.env_remove("GIT_DIR").env_remove("GIT_WORK_TREE");
            let out = init.args(["init", "-q", "--bare", "--template="]).arg(&self.repo).output().await?;
            if !out.status.success() {
                bail!("git init: {}", String::from_utf8_lossy(&out.stderr).trim());
            }
        }
        // Contents stay as they are, whatever the project's own attributes say.
        std::fs::create_dir_all(self.repo.join("info"))?;
        std::fs::write(self.repo.join("info/attributes"), "* -text -filter -ident -working-tree-encoding\n")?;
        // Nothing refers to old states, so this removes them.
        self.git(&["prune", "--expire=2.weeks.ago"], vec![]).await.map(|_| ())
    }

    /// Save the project as it is now.
    pub async fn save(&self) -> Result<State> {
        let mut ready = self.ready.lock().await;
        // A git that was stopped leaves its lock behind.
        let lock = self.repo.join("index.lock");
        let old = |m: std::fs::Metadata| m.modified().ok()?.elapsed().ok();
        if lock.metadata().ok().and_then(old).is_some_and(|age| age > Duration::from_secs(30)) {
            let _ = std::fs::remove_file(&lock);
        }
        if !*ready {
            self.prepare().await?;
            *ready = true;
        }
        let (root, own) = (self.root.clone(), self.repo.parent().and_then(|p| p.canonicalize().ok()));
        let look = move || {
            let mut total = 0;
            let mut fits = |f: &String| {
                let path = root.join(f);
                // A link is saved as a link, wherever it leads.
                let about = path.symlink_metadata();
                let is_link = about.as_ref().is_ok_and(|m| m.is_symlink());
                let size = about.map_or(u64::MAX, |m| m.len());
                let ok =
                    size <= MAX_FILE && total + size <= MAX_TOTAL && !own.as_ref().is_some_and(|o| path.starts_with(o));
                let ok = ok && (is_link || std::fs::File::open(&path).is_ok());
                total += if ok { size } else { 0 };
                ok
            };
            let mut files = project_files_and_links(&root, MAX_FILES + 1);
            let others = files.len() > MAX_FILES;
            files.truncate(MAX_FILES);
            let (files, not): (Vec<_>, Vec<_>) = files.into_iter().partition(|f| fits(f));
            (files, Unsaved { names: not.into_iter().collect(), others })
        };
        let (files, unsaved) = tokio::task::spawn_blocking(look).await?;
        {
            let mut all = self.unsaved();
            all.names.extend(unsaved.names);
            all.others |= unsaved.others;
        }
        let known = names(&self.git(&["ls-files", "-z"], vec![]).await?);
        let current: HashSet<&String> = files.iter().collect();
        let gone: Vec<String> = known.into_iter().filter(|f| !current.contains(f)).collect();
        if !gone.is_empty() {
            self.git(&["update-index", "--force-remove", "-z", "--stdin"], lines(&gone)).await?;
        }
        self.git(&["update-index", "--add", "--remove", "--replace", "-z", "--stdin"], lines(&files)).await?;
        Ok(self.git(&["write-tree"], vec![]).await?.trim().to_string())
    }

    /// Files that differ between two states.
    pub async fn changed(&self, a: &str, b: &str) -> Result<Vec<String>> {
        Ok(names(&self.git(&["diff-tree", "-r", "-z", "--name-only", "--no-renames", a, b], vec![]).await?))
    }

    /// What is different in `files`, in at most about `max` bytes.
    pub async fn diff(&self, a: &str, b: &str, files: &[String], max: usize) -> String {
        let each = max / files.len().max(1);
        let mut text = String::new();
        for f in files {
            let args =
                ["diff-tree", "-p", "--no-renames", "--no-color", "--no-ext-diff", "--no-textconv", a, b, "--", f];
            let diff = self.git(&args, vec![]).await.unwrap_or_default();
            let (head, body) = match diff.find("\n@@") {
                Some(i) => (&diff[..i], &diff[i + 1..]),
                None => (diff.as_str(), "(no text to show)"),
            };
            let kind = match () {
                _ if head.contains("\nnew file mode") => "new",
                _ if head.contains("\ndeleted file mode") => "deleted",
                _ => "changed",
            };
            text += &format!("## {f} ({kind})\n{}\n", clip_head(body, each));
        }
        text
    }

    /// Give `files` the contents they have in `state`. The others stay as they are. Returns those it was
    /// possible for, and those that were there before without being saved.
    async fn put(&self, state: &str, files: &[String]) -> Result<(Vec<String>, Vec<String>)> {
        // First what git ignores, because it decides which files the state could have.
        let (rules, rest): (Vec<_>, Vec<_>) = files.iter().cloned().partition(|f| is_ignore_file(f));
        self.put_now(state, &rules).await?;
        let root = self.root.clone();
        let visible = tokio::task::spawn_blocking(move || project_files_and_links(&root, usize::MAX)).await?;
        let visible: HashSet<String> = visible.into_iter().collect();
        let mut left = Vec::new();
        let there = self.names_in(state).await?;
        let mut rest = rest;
        rest.retain(|f| {
            if there.contains(f) || self.root.join(f).symlink_metadata().is_err() {
                return true;
            }
            let unsaved = self.unsaved();
            let was_there = unsaved.others || unsaved.names.contains(f);
            if was_there {
                left.push(f.clone());
            }
            !was_there && visible.contains(f)
        });
        self.put_now(state, &rest).await?;
        Ok(([rules, rest].concat(), left))
    }

    async fn names_in(&self, state: &str) -> Result<HashSet<String>> {
        let there = self.git(&["ls-tree", "-r", "-z", "--name-only", state], vec![]).await?;
        Ok(names(&there).into_iter().collect())
    }

    async fn put_now(&self, state: &str, files: &[String]) -> Result<()> {
        if files.is_empty() {
            return Ok(());
        }
        let there = self.names_in(state).await?;
        let (back, gone): (Vec<_>, Vec<_>) = files.iter().cloned().partition(|f| there.contains(f));
        for f in gone {
            let path = self.root.join(f);
            match std::fs::remove_file(&path) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                    return Err(e).with_context(|| format!("removing {}", path.display()));
                }
                _ => {}
            }
            // Folders that are empty now. The first one that is not ends this.
            let parents = path.ancestors().skip(1).take_while(|p| *p != self.root);
            for folder in parents {
                if std::fs::remove_dir(folder).is_err() {
                    break;
                }
            }
        }
        if back.is_empty() {
            return Ok(());
        }
        let source = format!("--source={state}");
        let args = ["restore", &source, "--worktree", "--pathspec-from-file=-", "--pathspec-file-nul"];
        self.git(&args, lines(&back)).await.map(|_| ())
    }

    fn unsaved(&self) -> std::sync::MutexGuard<'_, Unsaved> {
        self.unsaved.lock().unwrap()
    }

    fn log(&self) -> std::sync::MutexGuard<'_, Log> {
        self.log.lock().unwrap()
    }

    /// Work on a request starts from `before`.
    pub fn begin(&self, request: &str, before: State) {
        let mut log = self.log();
        log.undone.clear();
        log.done.push(Change { request: request.into(), before, after: None });
    }

    /// Work on the latest request goes on.
    pub fn reopen(&self) {
        if let Some(c) = self.log().done.last_mut() {
            c.after = None;
        }
    }

    /// Nobody works on the latest request any more. Later changes are the user's.
    pub async fn close(&self) {
        let now = self.save().await.ok();
        if let Some(c) = self.log().done.last_mut() {
            c.after = now;
        }
    }

    /// Refuse if the user has changed any of `files` since `then`.
    async fn untouched(&self, then: &str, now: &str, files: &[String], force: bool, command: &str) -> Result<()> {
        let mut edited = self.changed(then, now).await?;
        edited.retain(|f| files.contains(f));
        if !force && !edited.is_empty() {
            bail!("{} changed after that; `{command} anyway` overwrites this too", listed(&edited));
        }
        Ok(())
    }

    /// Take back what the latest request changed. Returns what was done.
    pub async fn undo(&self, force: bool) -> Result<String> {
        let now = self.save().await?;
        loop {
            let Some((request, before, after)) =
                self.log().done.last().map(|c| (c.request.clone(), c.before.clone(), c.after.clone()))
            else {
                bail!("there is nothing to undo in this session");
            };
            let after = after.unwrap_or_else(|| now.clone());
            let files = self.changed(&before, &after).await?;
            if !files.is_empty() {
                self.untouched(&after, &now, &files, force, "/undo").await?;
                let (files, left) = self.put(&before, &files).await?;
                let mut log = self.log();
                if let Some(change) = log.done.pop() {
                    log.undone.push(Undone { change, files: files.clone(), replaced: now });
                }
                let left = match &left[..] {
                    [] => String::new(),
                    left => format!("; not saved before, so left as it is: {}", listed(left)),
                };
                return Ok(format!("undid \"{request}\": {}{left}", listed(&files)));
            }
            // It changed nothing, so the one before it is meant.
            self.log().done.pop();
        }
    }

    /// Put the project back into an earlier state in the middle of the work. Returns the files that this changed.
    pub async fn restore(&self, state: &str) -> Result<Vec<String>> {
        let now = self.save().await?;
        let files = self.changed(state, &now).await?;
        Ok(self.put(state, &files).await?.0)
    }

    /// Take back the latest `undo`.
    pub async fn redo(&self, force: bool) -> Result<String> {
        let now = self.save().await?;
        let Some((before, files, replaced)) =
            self.log().undone.last().map(|u| (u.change.before.clone(), u.files.clone(), u.replaced.clone()))
        else {
            bail!("there is nothing to redo");
        };
        self.untouched(&before, &now, &files, force, "/redo").await?;
        self.put(&replaced, &files).await?;
        let mut log = self.log();
        let Some(u) = log.undone.pop() else { bail!("there is nothing to redo") };
        let text = format!("brought back \"{}\": {}", u.change.request, listed(&files));
        log.done.push(Change { after: Some(replaced), ..u.change });
        Ok(text)
    }
}

fn is_ignore_file(name: &str) -> bool {
    matches!(name.rsplit('/').next(), Some(".gitignore" | ".ignore"))
}

/// Names for a message, not too many.
pub fn listed(files: &[String]) -> String {
    const SHOWN: usize = 10;
    let more = files.len().saturating_sub(SHOWN);
    let names = files[..files.len() - more].join(", ");
    if more > 0 { format!("{names} and {more} more") } else { names }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Project {
        dir: tempfile::TempDir,
        history: History,
    }

    fn project() -> Project {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("p");
        std::fs::create_dir(&root).unwrap();
        let root = root.canonicalize().unwrap();
        Project { history: History::new(root, &dir.path().join("own")), dir }
    }

    impl Project {
        fn put(&self, name: &str, text: &str) {
            let path = self.dir.path().join("p").join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        fn get(&self, name: &str) -> Option<String> {
            std::fs::read_to_string(self.dir.path().join("p").join(name)).ok()
        }
        fn remove(&self, name: &str) {
            std::fs::remove_file(self.dir.path().join("p").join(name)).unwrap();
        }
        async fn begin(&self, request: &str) {
            self.history.begin(request, self.history.save().await.unwrap());
        }
    }

    #[tokio::test]
    async fn undo_and_redo_restore_every_kind_of_change() {
        let p = project();
        p.put(".gitignore", "*.log");
        p.put(".gitattributes", "* text eol=lf");
        p.put("edited", "one\r\ntwo\n");
        p.put("deep/gone", "bye");
        p.put("becomes/folder", "");
        p.put("same [a]*", "x");
        p.begin("first").await;
        p.put("edited", "1");
        p.remove("deep/gone");
        p.put("new/x/y", "new");
        p.remove("becomes/folder");
        p.put("becomes/folder/z", "z");
        p.put("same [a]*", "y");
        p.put("a.log", "ignored");
        p.history.close().await;
        let text = p.history.undo(false).await.unwrap();
        assert!(text.contains("undid \"first\"") && text.contains("deep/gone"), "{text}");
        assert_eq!(p.get("edited").as_deref(), Some("one\r\ntwo\n"), "line ends stay");
        assert_eq!((p.get("deep/gone").as_deref(), p.get("becomes/folder").as_deref()), (Some("bye"), Some("")));
        assert_eq!((p.get("same [a]*").as_deref(), p.get("a.log").as_deref()), (Some("x"), Some("ignored")));
        assert!(!p.dir.path().join("p/new").exists(), "no empty folders stay behind");
        assert!(p.history.undo(false).await.is_err());
        p.history.redo(false).await.unwrap();
        assert_eq!((p.get("edited").as_deref(), p.get("new/x/y").as_deref()), (Some("1"), Some("new")));
        assert_eq!((p.get("becomes/folder/z").as_deref(), p.get("deep/gone")), (Some("z"), None));
    }

    #[tokio::test]
    async fn undo_keeps_files_that_were_there_but_not_saved() {
        let p = project();
        p.put(".gitignore", ".env\nbuild\n");
        p.put(".env", "SECRET");
        p.put("build/out", "slow to make");
        p.put("big", &"x".repeat(MAX_FILE as usize + 1));
        p.begin("ignore less").await;
        p.put(".gitignore", "nothing\n");
        p.put("big", "small now");
        p.put("made", "new");
        p.history.close().await;
        let text = p.history.undo(false).await.unwrap();
        assert_eq!((p.get(".env").as_deref(), p.get("build/out").as_deref()), (Some("SECRET"), Some("slow to make")));
        assert_eq!(p.get("big").as_deref(), Some("small now"), "its old contents are not known");
        assert_eq!((p.get(".gitignore").as_deref(), p.get("made")), (Some(".env\nbuild\n"), None));
        assert!(text.contains(".gitignore") && text.contains("big") && !text.contains(".env"), "{text}");
    }

    #[tokio::test]
    async fn links_come_back_and_are_not_followed() {
        let p = project();
        let (root, outside) = (p.dir.path().join("p"), p.dir.path().join("outside"));
        let link = |to: &Path, name: &str| std::os::unix::fs::symlink(to, root.join(name)).unwrap();
        std::fs::create_dir(&outside).unwrap();
        std::fs::write(outside.join("a"), "theirs").unwrap();
        for name in ["replaced", "deleted", "kept"] {
            link(&outside.join("a"), name);
        }
        link(Path::new("nowhere"), "dangling");
        p.put("folder/a", "mine");
        p.begin("first").await;
        ["replaced", "deleted", "dangling", "folder/a"].iter().for_each(|n| p.remove(n));
        p.put("replaced", "a file");
        std::fs::remove_dir(root.join("folder")).unwrap();
        link(&outside, "folder");
        link(&outside, "new");
        p.history.close().await;
        let target = |name: &str| std::fs::read_link(root.join(name)).ok();
        p.history.undo(false).await.unwrap();
        for name in ["replaced", "deleted", "kept"] {
            assert_eq!(target(name), Some(outside.join("a")), "{name}");
        }
        assert_eq!((target("dangling"), target("new")), (Some("nowhere".into()), None));
        assert_eq!((target("folder"), p.get("folder/a").as_deref()), (None, Some("mine")));
        p.history.redo(false).await.unwrap();
        assert_eq!((target("folder"), target("new")), (Some(outside.clone()), Some(outside.clone())));
        assert_eq!((p.get("replaced").as_deref(), target("deleted")), (Some("a file"), None));
        assert_eq!(std::fs::read_to_string(outside.join("a")).unwrap(), "theirs", "nothing outside is touched");
        assert_eq!(std::fs::read_dir(&outside).unwrap().count(), 1);
    }

    #[tokio::test]
    async fn later_changes_by_the_user_are_safe() {
        let p = project();
        p.put("a", "1");
        p.put("mine", "1");
        p.begin("first").await;
        p.put("a", "2");
        p.history.close().await;
        p.put("mine", "2");
        p.put("a", "3");
        let e = p.history.undo(false).await.unwrap_err().to_string();
        assert!(e.starts_with("a changed after that") && p.get("a").unwrap() == "3", "{e}");
        p.history.undo(true).await.unwrap();
        assert_eq!((p.get("a").unwrap(), p.get("mine").unwrap()), ("1".into(), "2".into()));
        p.history.redo(false).await.unwrap();
        assert_eq!(p.get("a").unwrap(), "3", "what was overwritten can come back");
    }

    #[tokio::test]
    async fn requests_are_undone_one_by_one() {
        let p = project();
        for n in ["1", "2"] {
            p.begin(n).await;
            p.put("a", n);
            p.history.close().await;
        }
        p.begin("changed nothing").await;
        p.history.close().await;
        assert!(p.history.undo(false).await.unwrap().contains("\"2\"") && p.get("a").unwrap() == "1");
        p.history.undo(false).await.unwrap();
        assert_eq!(p.get("a"), None);
        p.history.redo(false).await.unwrap();
        assert_eq!(p.get("a").unwrap(), "1");
        // New work makes a redo meaningless.
        p.begin("3").await;
        assert!(p.history.redo(false).await.is_err());
    }

    #[tokio::test]
    async fn the_users_own_git_is_left_alone() {
        let p = project();
        let git = |args: &[&str]| {
            let c = std::process::Command::new("git").args(args).current_dir(p.dir.path().join("p")).output().unwrap();
            String::from_utf8_lossy(&c.stdout).into_owned()
        };
        git(&["init", "-q"]);
        p.put("a", "staged");
        git(&["add", "a"]);
        p.put("a", "not staged");
        let state = || git(&["status", "--porcelain"]) + &git(&["diff", "--cached"]) + &git(&["diff"]);
        let before = state();
        p.begin("x").await;
        p.put("a", "broken");
        p.history.close().await;
        p.history.undo(false).await.unwrap();
        assert!(before.contains("not staged") && before == state());
    }

    #[tokio::test]
    async fn shows_what_changed() {
        let p = project();
        p.put("a", "one\ntwo\n");
        p.put("gone", "bye\n");
        let before = p.history.save().await.unwrap();
        p.put("a", "one\n2\n");
        p.put("new", "hi\n");
        p.remove("gone");
        let now = p.history.save().await.unwrap();
        let files = p.history.changed(&before, &now).await.unwrap();
        assert_eq!(files, ["a", "gone", "new"]);
        let diff = p.history.diff(&before, &now, &files, 10_000).await;
        assert!(diff.contains("## a (changed)\n@@") && diff.contains("-two\n+2"), "{diff}");
        assert!(diff.contains("## new (new)") && diff.contains("+hi") && diff.contains("## gone (deleted)"), "{diff}");
        assert!(p.history.diff(&before, &now, &files, 40).await.len() < 600);
    }
}
