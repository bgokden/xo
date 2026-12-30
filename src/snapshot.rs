//! What the files of a project look like at one moment, to tell later whether
//! anything changed, no matter who changed it.
use crate::tools::project_files;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::SystemTime;

/// Size and time of every file that git does not ignore. Contents are not
/// read, so this takes a fraction of a second even for a large project.
#[derive(Default, PartialEq)]
pub struct Snapshot(BTreeMap<String, (u64, Option<SystemTime>)>);

const MAX_FILES: usize = 50_000;
/// Names to list before the rest is only counted.
const MAX_NAMES: usize = 20;

impl Snapshot {
    /// `own` is xo's folder. It is only inside the project if someone works in
    /// their home folder, and what xo writes there is not a change.
    pub async fn take(root: PathBuf, own: Option<PathBuf>) -> Self {
        let look = move || {
            let foreign = |f: &String| !own.as_ref().is_some_and(|o| root.join(f).starts_with(o));
            let files = project_files(&root, MAX_FILES).into_iter().filter(foreign);
            files.filter_map(|f| root.join(&f).metadata().ok().map(|m| (f, (m.len(), m.modified().ok())))).collect()
        };
        Self(tokio::task::spawn_blocking(look).await.unwrap_or_default())
    }

    /// The files that differ in `later`.
    fn changed(&self, later: &Self) -> Vec<String> {
        let gone = self.0.keys().filter(|f| !later.0.contains_key(*f));
        let new = later.0.iter().filter(|(f, state)| self.0.get(*f) != Some(state)).map(|(f, _)| f);
        new.chain(gone).cloned().collect()
    }

    /// The same as text. None if there are none.
    pub fn changes(&self, later: &Self) -> Option<String> {
        let all = self.changed(later);
        let more = all.len().saturating_sub(MAX_NAMES);
        let names = all[..all.len() - more].join(", ");
        let more = if more > 0 { format!(" and {more} more") } else { String::new() };
        (!all.is_empty()).then(|| names + &more)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn notices_every_kind_of_change() {
        let dir = tempfile::tempdir().unwrap();
        let put = |name: &str, text: &str| std::fs::write(dir.path().join(name), text).unwrap();
        let take = || Snapshot::take(dir.path().into(), Some(dir.path().join("own")));
        put(".gitignore", "*.log");
        put("same", "1");
        put("edited", "a * b");
        put("deleted", "1");
        let before = take().await;
        put("x.log", "ignored");
        std::fs::create_dir(dir.path().join("own")).unwrap();
        put("own/transcript", "ignored too");
        assert_eq!(before.changes(&take().await), None);
        put("edited", "a + b");
        put("new", "1");
        std::fs::remove_file(dir.path().join("deleted")).unwrap();
        assert_eq!(before.changes(&take().await).unwrap(), "edited, new, deleted");
        (0..30).for_each(|i| put(&format!("n{i}"), ""));
        assert!(before.changes(&take().await).unwrap().ends_with(" and 13 more"));
    }
}
