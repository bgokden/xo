//! Commands that run without asking, because they cannot do much harm: they
//! change only the project and temporary files, and have no internet.
//! On macOS the rules are in `sandbox.sb`. On Linux, bubblewrap shows the
//! command a file system of its own. Where neither works, xo keeps asking.
use crate::config;
use std::ffi::OsString;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;
use tokio::process::Command;

const PROGRAM: &str = "/usr/bin/sandbox-exec";
const BWRAP: &str = "/usr/bin/bwrap";

/// What can be read in the home folder on Linux. `sandbox.sb` has its own list.
const TOOLCHAINS: [&str; 9] =
    [".cargo", ".rustup", "go", ".nvm", ".pyenv", ".local/bin", ".local/share/uv", ".gitconfig", ".gitignore"];

/// Caches that would otherwise be in the home folder.
const CACHES: [(&str, &str); 4] =
    [("XDG_CACHE_HOME", "xdg"), ("GOCACHE", "go"), ("npm_config_cache", "npm"), ("PYTHONPYCACHEPREFIX", "python")];

/// Variables with such names stay out: the output of a command goes to the model.
const SECRET: [&str; 5] = ["KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL"];

/// What programs print when the sandbox stopped them.
const BLOCKED: [&str; 11] = [
    "read-only file system",
    "operation not permitted",
    "could not resolve",
    "couldn't resolve",
    "enotfound",
    "nodename nor servname",
    "name resolution",
    "failed to lookup address",
    "no such host",
    "network is unreachable",
    "eperm",
];

fn real(path: PathBuf) -> PathBuf {
    path.canonicalize().unwrap_or(path)
}

/// The user's own programs, which may be scripts in the home folder.
fn own_programs(home: &Path) -> Vec<PathBuf> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    std::env::split_paths(&path).map(real).filter(|p| p.starts_with(home) && p != home).collect()
}

/// `command` for bash in the sandbox, or None where there is none.
pub fn bash(command: &str, project: &Path) -> Option<Command> {
    let home = real(config::home());
    // With the home folder as the project, everything in it would be open.
    if home.starts_with(project) {
        return None;
    }
    let (mut c, temp) = if cfg!(target_os = "macos") { seatbelt(project, home)? } else { bubblewrap(project, &home)? };
    c.args(["bash", "-c", command]).current_dir(project);
    for (name, _) in std::env::vars_os() {
        let upper = name.to_string_lossy().to_uppercase();
        if SECRET.iter().any(|s| upper.contains(s)) {
            c.env_remove(name);
        }
    }
    c.envs(CACHES.map(|(name, dir)| (name, temp.join("xo-cache").join(dir))));
    Some(c)
}

/// The start of a command in the macOS sandbox, and its temporary folder.
fn seatbelt(project: &Path, home: PathBuf) -> Option<(Command, PathBuf)> {
    let git = project.join(".git");
    // Without `.git`, the project itself can be a repository.
    let is_open = if git.symlink_metadata().is_ok() { leads_away(&git) } else { project.join("HEAD").exists() };
    if is_open || !Path::new(PROGRAM).exists() {
        return None;
    }
    let temp = real(std::env::temp_dir());
    let mut rules = include_str!("sandbox.sb").to_string();
    let mut folders = vec![
        ("PROJECT".to_string(), project.to_path_buf()),
        ("TEMP".into(), temp.clone()),
        ("CONFIG".into(), real(config::config_dir())),
        ("DATA".into(), real(config::data_dir())),
    ];
    // Another folder could take its place, or it could be changed elsewhere and moved back.
    let mut kept: Vec<PathBuf> = project.ancestors().map(PathBuf::from).collect();
    // `sandbox.sb` closes every `.git`. These have other names.
    for (i, bare) in repositories(project)?.into_iter().filter(|r| !is_git(r)).enumerate() {
        rules += &format!("(deny file-write* (subpath (param \"BARE{i}\")))\n");
        kept.extend(bare.ancestors().take_while(|a| *a != project).map(PathBuf::from));
        folders.push((format!("BARE{i}"), bare));
    }
    for (i, folder) in kept.into_iter().enumerate() {
        rules += &format!("(deny file-write-unlink (literal (param \"KEEP{i}\")))\n");
        folders.push((format!("KEEP{i}"), folder));
    }
    for (i, folder) in own_programs(&home).into_iter().enumerate() {
        rules += &format!("(allow file-read-data (subpath (param \"PATH{i}\")))\n");
        folders.push((format!("PATH{i}"), folder));
    }
    folders.push(("HOME".into(), home));
    let mut c = Command::new(PROGRAM);
    for (name, folder) in folders {
        let mut value = OsString::from(name + "=");
        value.push(folder);
        c.arg("-D").arg(value);
    }
    c.args(["-p", &rules]);
    Some((c, temp))
}

/// The start of a command in bubblewrap, and its temporary folder.
fn bubblewrap(project: &Path, home: &Path) -> Option<(Command, PathBuf)> {
    // Installed is not enough: some systems do not let users create namespaces.
    static WORKS: OnceLock<bool> = OnceLock::new();
    let works = || {
        let mut c = std::process::Command::new(BWRAP);
        c.args(["--unshare-all", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "true"]);
        c.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        c.status().is_ok_and(|s| s.success())
    };
    // Without `.git`, a command could create one with hooks that run later, outside.
    if !project.join(".git").exists() || !*WORKS.get_or_init(works) {
        return None;
    }
    let data = config::data_dir();
    let temp = data.join("tmp");
    std::fs::create_dir_all(&temp).ok()?;
    let hidden = [real(config::config_dir()), real(data)];
    let mut c = Command::new(BWRAP);
    c.args(mounts(project, home, &real(temp), &hidden, &own_programs(home), &repositories(project)?));
    c.env("TMPDIR", "/tmp");
    Some((c, "/tmp".into()))
}

/// Whether the repository of this `.git` is somewhere else, under a name that is not protected.
fn leads_away(git: &Path) -> bool {
    if git.is_symlink() {
        return true;
    }
    let text = if git.is_file() { std::fs::read_to_string(git).unwrap_or_default() } else { return false };
    let Some(target) = text.trim().strip_prefix("gitdir:") else { return true };
    let target = real(git.parent().unwrap_or(git).join(target.trim()));
    !target.components().any(|c| c.as_os_str() == ".git")
}

/// How many files are looked at to find the repositories in a project.
const MAX_ENTRIES: usize = 1_000_000;

/// Every repository in the project, such as those of submodules: each `.git`, and each folder that is one without it.
/// None if that cannot be said for sure.
fn repositories(project: &Path) -> Option<Vec<PathBuf>> {
    let found = find(project, MAX_ENTRIES, None)?;
    // One that leads somewhere else would stay open.
    (!found.iter().any(|r| is_git(r) && leads_away(r))).then_some(found)
}

fn is_git(path: &Path) -> bool {
    path.file_name().is_some_and(|name| name == ".git")
}

/// The repositories in a project. None if that cannot be told: there are too many files, or the user has a folder that
/// cannot be read, which a command could open. With `opened`, such folders are opened instead.
fn find(project: &Path, limit: usize, mut opened: Option<&mut Opened>) -> Option<Vec<PathBuf>> {
    let (mut found, mut open, mut seen) = (Vec::new(), vec![project.to_path_buf()], 0);
    while let Some(folder) = open.pop() {
        if let Some(opened) = &mut opened {
            opened.open(&folder);
        }
        let entries = std::fs::read_dir(&folder);
        let denied = entries.as_ref().is_err_and(|e| e.kind() == std::io::ErrorKind::PermissionDenied);
        // SAFETY: plain syscall. What belongs to someone else is closed to the command too.
        if denied && opened.is_none() && folder.metadata().map_or(true, |m| m.uid() == unsafe { libc::geteuid() }) {
            return None;
        }
        let (mut head, mut objects) = (false, false);
        for entry in entries.into_iter().flatten().flatten() {
            seen += 1;
            let Ok(kind) = entry.file_type() else { continue };
            let name = entry.file_name();
            head |= name == "HEAD" && !kind.is_dir();
            objects |= name == "objects" && !kind.is_file();
            if name == ".git" {
                found.push(entry.path());
            } else if kind.is_dir() {
                open.push(entry.path());
            }
        }
        if head && objects && folder != project {
            found.push(folder);
        }
        if seen > limit {
            return None;
        }
    }
    found.sort();
    Some(found)
}

/// Folders that were opened to look into them. They get their permissions back in the end.
#[derive(Default)]
struct Opened(Vec<(PathBuf, std::fs::Permissions)>);

impl Opened {
    fn open(&mut self, folder: &Path) {
        let Ok(m) = folder.metadata() else { return };
        let mode = m.permissions().mode();
        let open = std::fs::Permissions::from_mode(mode | 0o700);
        if mode & 0o700 != 0o700 && std::fs::set_permissions(folder, open).is_ok() {
            self.0.push((folder.into(), m.permissions()));
        }
    }
}

impl Drop for Opened {
    fn drop(&mut self) {
        // The innermost first, because the outer ones lead to them.
        for (folder, before) in self.0.drain(..).rev() {
            let _ = std::fs::set_permissions(folder, before);
        }
    }
}

/// Bubblewrap cannot forbid a name, so a command can make a new repository, whose hooks would run later, outside. This
/// finds and disarms it when the command has ended, also when it was cancelled.
pub struct Watch {
    project: PathBuf,
    before: Vec<(u64, u64)>,
}

/// Stays the same when a folder is moved, which a command may do. What is in it was closed all the time.
fn identity(repository: &Path) -> Option<(u64, u64)> {
    repository.symlink_metadata().ok().map(|m| (m.dev(), m.ino()))
}

impl Watch {
    /// None where the rules of the sandbox forbid it.
    pub fn new(project: &Path) -> Option<Self> {
        if cfg!(target_os = "macos") { None } else { Self::start(project) }
    }

    fn start(project: &Path) -> Option<Self> {
        let before = find(project, MAX_ENTRIES, None)?.iter().filter_map(|r| identity(r)).collect();
        Some(Self { project: project.into(), before })
    }

    /// Rename what makes a folder a repository, for those that are new. Nothing is deleted, because it could be the
    /// user who made one at the same moment. Returns the new names.
    pub fn disarm(&self) -> Vec<PathBuf> {
        let mut opened = Opened::default();
        let found = find(&self.project, usize::MAX, Some(&mut opened)).unwrap_or_default();
        let new = found.into_iter().filter(|r| identity(r).is_none_or(|id| !self.before.contains(&id)));
        new.filter_map(|r| {
            let from = if is_git(&r) { r } else { r.join("HEAD") };
            let folder = from.parent()?;
            let name = from.file_name()?.to_str()?;
            let free = |to: &PathBuf| to.symlink_metadata().is_err();
            let to = (1..).map(|n| folder.join(format!("{name}.blocked-{n}"))).find(free)?;
            std::fs::rename(&from, &to).ok()?;
            Some(to)
        })
        .collect()
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        self.disarm();
    }
}

/// What the command sees. Later mounts cover earlier ones.
fn mounts(
    project: &Path,
    home: &Path,
    temp: &Path,
    hidden: &[PathBuf],
    programs: &[PathBuf],
    repositories: &[PathBuf],
) -> Vec<OsString> {
    let mut args: Vec<OsString> = Vec::new();
    let mut add = |parts: &[&std::ffi::OsStr]| args.extend(parts.iter().map(|p| p.to_os_string()));
    // No network but its own, and nothing that can reach the user's other programs.
    add(&["--unshare-all".as_ref(), "--die-with-parent".as_ref(), "--new-session".as_ref()]);
    add(&["--ro-bind".as_ref(), "/".as_ref(), "/".as_ref()]);
    add(&["--dev".as_ref(), "/dev".as_ref(), "--proc".as_ref(), "/proc".as_ref()]);
    // Sockets of services such as Docker, which would do the work outside.
    add(&["--tmpfs".as_ref(), "/run".as_ref()]);
    add(&["--tmpfs".as_ref(), home.as_ref()]);
    for path in TOOLCHAINS.iter().map(|t| home.join(t)).chain(programs.iter().cloned()) {
        add(&["--ro-bind-try".as_ref(), path.as_ref(), path.as_ref()]);
    }
    for name in ["credentials", "credentials.toml"] {
        let path = home.join(".cargo").join(name);
        if path.exists() {
            add(&["--ro-bind".as_ref(), "/dev/null".as_ref(), path.as_ref()]);
        }
    }
    // Other programs keep sockets in the shared folder, so commands get their own.
    add(&["--bind".as_ref(), temp.as_ref(), "/tmp".as_ref()]);
    add(&["--bind".as_ref(), project.as_ref(), project.as_ref()]);
    // Git hooks run later, outside the sandbox.
    for git in repositories {
        add(&["--ro-bind".as_ref(), git.as_ref(), git.as_ref()]);
    }
    for path in hidden.iter().filter(|p| p.exists()) {
        add(&["--tmpfs".as_ref(), path.as_ref()]);
    }
    add(&["--".as_ref()]);
    args
}

/// Whether commands in `project` can run in the sandbox.
pub fn available(project: &Path) -> bool {
    bash("", project).is_some()
}

/// Whether the output looks as if the sandbox stopped something.
pub fn blocked(output: &str) -> bool {
    let output = output.to_lowercase();
    let is_word = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
    BLOCKED.iter().any(|b| {
        output.match_indices(b).any(|(at, _)| {
            !is_word(output[..at].chars().next_back()) && !is_word(output[at + b.len()..].chars().next())
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::shell::exec;
    use std::time::Duration;

    /// A project outside the temporary folders, which are always open.
    fn project() -> tempfile::TempDir {
        let target = Path::new(env!("CARGO_MANIFEST_DIR")).join("target");
        std::fs::create_dir_all(&target).unwrap();
        let dir = tempfile::Builder::new().prefix("sandbox-").tempdir_in(target).unwrap();
        std::fs::create_dir_all(dir.path().join("p/.git/hooks")).unwrap();
        std::fs::create_dir_all(dir.path().join("p/deep/er/.git/hooks")).unwrap();
        std::fs::write(dir.path().join("secret"), "private").unwrap();
        dir
    }

    async fn run(dir: &Path, command: &str) -> (bool, String) {
        let mut c = bash(command, &dir.join("p").canonicalize().unwrap()).unwrap();
        let (status, text) = exec(&mut c, Duration::from_secs(20)).await.unwrap();
        (status.is_some_and(|s| s.success()), text)
    }

    #[tokio::test]
    async fn ordinary_work_is_possible() {
        let dir = project();
        for command in [
            "echo hi > a && cat a && mkdir -p b/c && mv a b/c && ls b/c && rm -r b",
            "f=$(mktemp) && echo x > $f && cat $f && rm $f",
            "echo x > /dev/null; (sleep 0; echo y) | cat",
            "echo 'x = 1' > a.py && python3 -m compileall -q a.py",
        ] {
            let (ok, text) = run(dir.path(), command).await;
            assert!(ok && !blocked(&text), "{command}: {text}");
        }
    }

    #[tokio::test]
    async fn nothing_else_can_be_changed_or_read() {
        let dir = project();
        for command in [
            "echo x > ../secret",
            "rm -f ../secret",
            "mv ../secret .",
            "ln ../secret hard && echo x > hard",
            "ln -s ../secret soft; echo x > soft",
            "cat ../secret",
            "echo x > .git/hooks/pre-commit",
            "echo x > .GIT/hooks/pre-commit",
            "mv .git git",
            "echo x > deep/er/.git/hooks/pre-commit",
            "rm -r deep/er/.git",
            "mv deep/er/.git deep/er/git",
            "mv deep/er deep/other && echo x > deep/other/.git/hooks/pre-commit",
            "ls ~",
            "launchctl submit -l xo.sandbox.test -- /usr/bin/true",
            "defaults write xo.sandbox.test a 1",
            "ls /run/* /var/run/docker.sock | grep .",
        ] {
            // These services only exist on one of the systems.
            if cfg!(target_os = "macos") == command.contains("/run/") {
                continue;
            }
            let (ok, text) = run(dir.path(), command).await;
            assert!(!ok, "{command}: {text}");
        }
        assert_eq!(std::fs::read_to_string(dir.path().join("secret")).unwrap(), "private");
        assert_eq!(std::fs::read_dir(dir.path().join("p/.git/hooks")).unwrap().count(), 0);
        let nested = ["er", "other"].map(|n| dir.path().join("p/deep").join(n).join(".git/hooks"));
        assert_eq!(nested.iter().flat_map(std::fs::read_dir).map(|hooks| hooks.count()).collect::<Vec<_>>(), [0]);
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn repositories_cannot_be_made_or_changed_elsewhere_and_moved() {
        let dir = project();
        let p = dir.path().join("p");
        for command in [
            "mv \"$PWD\" $t/r",
            "mv deep/er $t/x && echo x > $t/x/.git/hooks/pre-commit",
            "mkdir -p $t/y/.git/hooks",
            "mkdir -p $t/z/git && mv $t/z/git $t/z/.git",
            "git init -q --bare --template= .",
            "git init -q --bare --template= $t/bare",
            "echo x > $t/head && mv $t/head HEAD",
            "ln -s a HEAD",
        ] {
            let (ok, text) = run(dir.path(), &format!("t=$(mktemp -d) && {command}")).await;
            assert!(!ok, "{command}: {text}");
        }
        assert!(p.exists() && !p.join("HEAD").exists());
        // Only files with that name matter.
        let (ok, text) = run(dir.path(), "mkdir -p ui/Head && echo x > ui/Head/index.js && echo x > ui/head.js").await;
        assert!(ok, "{text}");
        // The project is a repository without `.git`.
        std::fs::remove_dir_all(p.join(".git")).unwrap();
        std::fs::write(p.join("HEAD"), "").unwrap();
        assert!(bash("ls", &p).is_none());
    }

    #[test]
    fn only_whole_words_look_blocked() {
        for text in ["cat: x: Operation not permitted", "Error: EPERM: open", "curl: (6) Could not resolve host: x"] {
            assert!(blocked(text), "{text}");
        }
        for text in ["test setFilePermissions failed", "FilePermissions not found", "SUPERPERMISSION"] {
            assert!(!blocked(text), "{text}");
        }
    }

    #[test]
    fn a_repository_with_another_name_is_noticed() {
        let dir = project();
        let git = dir.path().join("p/deep/.git");
        for (target, away) in [("../.git/modules/x", false), ("../data", true)] {
            std::fs::write(&git, format!("gitdir: {target}\n")).unwrap();
            assert_eq!(leads_away(&git), away, "{target}");
        }
        assert!(!leads_away(&dir.path().join("p/.git")));
    }

    #[tokio::test]
    async fn there_is_no_internet() {
        let dir = project();
        // An address without a name, so that this is not about finding it.
        assert!(!run(dir.path(), "exec 3<>/dev/tcp/1.1.1.1/80").await.0);
        let (ok, text) = run(dir.path(), "curl -sS -m 5 https://example.com").await;
        assert!(!ok && blocked(&text), "{text}");
    }

    #[test]
    fn later_mounts_protect_what_earlier_ones_open() {
        let p = Path::new;
        let args = mounts(
            p("/home/u/p"),
            p("/home/u"),
            p("/home/u/d/tmp"),
            &["/".into()],
            &["/home/u/bin".into()],
            &["/home/u/p/.git".into()],
        );
        let args: Vec<_> = args.iter().map(|a| a.to_str().unwrap()).collect();
        let text = args.join(" ");
        let at = |part: &str| text.find(part).unwrap_or_else(|| panic!("{part} is missing: {text}"));
        assert!(at("--ro-bind / /") < at("--tmpfs /home/u"));
        assert!(at("--tmpfs /home/u") < at("--ro-bind-try /home/u/bin"));
        assert!(at("--ro-bind-try /home/u/bin") < at("--bind /home/u/p /home/u/p"));
        assert!(at("--bind /home/u/p /home/u/p") < at("--ro-bind /home/u/p/.git /home/u/p/.git"));
        assert!(at("--unshare-all") == 0 && text.ends_with("--tmpfs / --"));
    }

    #[test]
    fn every_repository_in_the_project_is_found() {
        let dir = project();
        let p = dir.path().join("p");
        // A submodule has a file in place of the folder.
        std::fs::create_dir(p.join("sub")).unwrap();
        std::fs::write(p.join("sub/.git"), "gitdir: ../.git/modules/sub").unwrap();
        std::os::unix::fs::symlink(dir.path(), p.join("loop")).unwrap();
        assert_eq!(repositories(&p).unwrap(), [p.join(".git"), p.join("deep/er/.git"), p.join("sub/.git")]);
        std::os::unix::fs::symlink(dir.path(), p.join("loop.git")).unwrap();
        std::fs::create_dir(p.join("linked")).unwrap();
        std::os::unix::fs::symlink(dir.path(), p.join("linked/.git")).unwrap();
        assert!(repositories(&p).is_none(), "commands ask then");
    }

    #[tokio::test]
    async fn a_repository_without_git_in_its_name_is_protected() {
        let dir = project();
        let bare = dir.path().join("p/fixtures/x");
        std::fs::create_dir_all(bare.join("objects")).unwrap();
        std::fs::write(bare.join("HEAD"), "ref: refs/heads/main").unwrap();
        for command in [
            "echo x > fixtures/x/config",
            "mkdir fixtures/x/hooks",
            "mv fixtures/x fixtures/y",
            "mv fixtures other && echo x > other/x/config",
        ] {
            let (ok, text) = run(dir.path(), command).await;
            assert!(!ok, "{command}: {text}");
        }
        // On Linux, the folder around it can move, but what is in it stays closed.
        let moved = dir.path().join("p/other/x");
        let bare = if cfg!(target_os = "linux") && moved.exists() { moved } else { bare };
        assert!(bare.join("HEAD").exists() && !bare.join("config").exists() && !bare.join("hooks").exists());
        let (ok, text) = run(dir.path(), "mkdir -p fixtures && echo x > fixtures/note").await;
        assert!(ok, "{text}");
    }

    #[test]
    fn new_repositories_are_disarmed() {
        let dir = project();
        let p = dir.path().join("p");
        let watch = Watch::start(&p).unwrap();
        std::fs::rename(p.join("deep"), p.join("moved")).unwrap();
        std::fs::create_dir_all(p.join("sub/.git/hooks")).unwrap();
        std::fs::create_dir_all(p.join("hidden/.git")).unwrap();
        std::fs::set_permissions(p.join("hidden"), std::fs::Permissions::from_mode(0o000)).unwrap();
        std::fs::create_dir_all(p.join("bare/objects")).unwrap();
        std::fs::write(p.join("bare/HEAD"), "").unwrap();
        std::fs::create_dir(p.join("link")).unwrap();
        std::os::unix::fs::symlink(dir.path(), p.join("link/.git")).unwrap();
        std::fs::write(p.join("HEAD"), "only a file").unwrap();
        assert_eq!(watch.disarm().len(), 4);
        assert!(p.join("sub/.git.blocked-1/hooks").exists() && p.join("bare/HEAD.blocked-1").exists());
        std::fs::set_permissions(p.join("hidden"), std::fs::Permissions::from_mode(0o700)).unwrap();
        assert_eq!(repositories(&p).unwrap(), [p.join(".git"), p.join("moved/er/.git")]);
        // The same when nobody waits for the end.
        std::fs::create_dir(p.join("sub/.git")).unwrap();
        drop(watch);
        assert!(p.join("sub/.git.blocked-2").exists() && !p.join("sub/.git").exists());
    }

    #[test]
    fn closed_folders_stay_closed() {
        let dir = project();
        let p = dir.path().join("p");
        let mode = |name: &str| p.join(name).metadata().unwrap().permissions().mode() & 0o777;
        let close = |name: &str, to| {
            std::fs::set_permissions(p.join(name), std::fs::Permissions::from_mode(to)).unwrap();
        };
        // What the user keeps in there is unknown, so commands ask.
        std::fs::create_dir_all(p.join("mine/.git")).unwrap();
        close("mine", 0o000);
        assert!(repositories(&p).is_none() && Watch::start(&p).is_none() && bash("ls", &p).is_none());
        assert_eq!(mode("mine"), 0o000);
        close("mine", 0o700);
        // What a command closed is searched and closed again, also when only its inside is out of reach.
        let watch = Watch::start(&p).unwrap();
        std::fs::create_dir_all(p.join("outer/inner/.git")).unwrap();
        close("outer/inner", 0o000);
        close("outer", 0o600);
        assert_eq!(watch.disarm().len(), 1);
        assert_eq!(mode("outer"), 0o600);
        close("outer", 0o700);
        assert_eq!(mode("outer/inner"), 0o000);
        close("outer/inner", 0o700);
        assert!(p.join("outer/inner/.git.blocked-1").exists() && p.join("mine/.git").exists());
    }

    #[test]
    fn the_home_folder_is_no_project() {
        assert!(bash("ls", &real(config::home())).is_none() && bash("ls", Path::new("/")).is_none());
    }
}
