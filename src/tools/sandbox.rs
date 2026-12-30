//! Commands that run without asking, because they cannot do much harm: they
//! change only the project and temporary files, and have no internet.
//! The rules are in `sandbox.sb`. Only macOS for now; elsewhere xo keeps asking.
use crate::config;
use std::path::{Path, PathBuf};
use tokio::process::Command;

const PROGRAM: &str = "/usr/bin/sandbox-exec";

/// Caches that would otherwise be in the home folder.
const CACHES: [(&str, &str); 4] =
    [("XDG_CACHE_HOME", "xdg"), ("GOCACHE", "go"), ("npm_config_cache", "npm"), ("PYTHONPYCACHEPREFIX", "python")];

/// Variables with such names stay out: the output of a command goes to the model.
const SECRET: [&str; 5] = ["KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL"];

/// What programs print when the sandbox stopped them.
const BLOCKED: [&str; 10] = [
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

/// `command` for bash in the sandbox, or None where there is none.
pub fn bash(command: &str, project: &Path) -> Option<Command> {
    let home = real(config::home());
    // With the home folder as the project, everything in it would be open.
    if !cfg!(target_os = "macos") || !Path::new(PROGRAM).exists() || home.starts_with(project) {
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
    // The user's own programs, which may be scripts in the home folder.
    let path = std::env::var_os("PATH").unwrap_or_default();
    let own = std::env::split_paths(&path).map(real).filter(|p| p.starts_with(&home) && *p != home);
    for (i, folder) in own.enumerate() {
        rules += &format!("(allow file-read-data (subpath (param \"PATH{i}\")))\n");
        folders.push((format!("PATH{i}"), folder));
    }
    folders.push(("HOME".into(), home));
    let mut c = Command::new(PROGRAM);
    for (name, folder) in folders {
        let mut value = std::ffi::OsString::from(name + "=");
        value.push(folder);
        c.arg("-D").arg(value);
    }
    c.args(["-p", &rules, "bash", "-c", command]).current_dir(project);
    for (name, _) in std::env::vars_os() {
        let upper = name.to_string_lossy().to_uppercase();
        if SECRET.iter().any(|s| upper.contains(s)) {
            c.env_remove(name);
        }
    }
    c.envs(CACHES.map(|(name, dir)| (name, temp.join("xo-cache").join(dir))));
    Some(c)
}

/// Whether commands in `project` can run in the sandbox.
pub fn available(project: &Path) -> bool {
    bash("", project).is_some()
}

/// Whether the output looks as if the sandbox stopped something.
pub fn blocked(output: &str) -> bool {
    let output = output.to_lowercase();
    BLOCKED.iter().any(|b| output.contains(b))
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::tools::shell::exec;
    use std::time::Duration;

    /// A project outside the temporary folders, which are always open.
    fn project() -> tempfile::TempDir {
        let target = Path::new(env!("CARGO_MANIFEST_DIR")).join("target");
        let dir = tempfile::Builder::new().prefix("sandbox-").tempdir_in(target).unwrap();
        std::fs::create_dir_all(dir.path().join("p/.git/hooks")).unwrap();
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
            "ls ~",
            "launchctl submit -l xo.sandbox.test -- /usr/bin/true",
            "defaults write xo.sandbox.test a 1",
        ] {
            let (ok, text) = run(dir.path(), command).await;
            assert!(!ok, "{command}: {text}");
        }
        assert_eq!(std::fs::read_to_string(dir.path().join("secret")).unwrap(), "private");
        assert_eq!(std::fs::read_dir(dir.path().join("p/.git/hooks")).unwrap().count(), 0);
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
    fn the_home_folder_is_no_project() {
        assert!(bash("ls", &real(config::home())).is_none() && bash("ls", Path::new("/")).is_none());
    }
}
