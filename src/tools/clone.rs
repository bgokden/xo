//! Downloads repositories to learn from. Nothing in them is ever run.
use super::web::parse;
use super::*;
use reqwest::Url;
use std::time::{Duration, SystemTime};
use tokio::process::Command;

const TIMEOUT: Duration = Duration::from_secs(120);
const MAX_BYTES: u64 = 500_000_000;
/// A copy younger than this is used as it is.
const FRESH: Duration = Duration::from_secs(24 * 3600);
/// Copies older than this are deleted.
const EXPIRED: Duration = Duration::from_secs(7 * 24 * 3600);

/// The address of the repository that `url` belongs to.
fn repository(url: &str) -> Result<Url> {
    let mut url = parse(url)?;
    if url.scheme() != "https" || !url.username().is_empty() || url.password().is_some() {
        bail!("give an https address without a user name, such as https://github.com/owner/name");
    }
    url.set_query(None);
    let mut parts: Vec<String> = url.path().split('/').filter(|p| !p.is_empty()).map(String::from).collect();
    // Pages of a repository, such as /owner/name/blob/main/file, lead to it.
    if matches!(url.host_str(), Some("github.com" | "codeberg.org")) {
        parts.truncate(2);
    }
    if parts.len() < 2 {
        bail!("this is not the address of a repository");
    }
    let path = parts.join("/");
    url.set_path(path.strip_suffix(".git").unwrap_or(&path));
    Ok(url)
}

/// Where the copy goes: one flat directory name per address and revision.
fn directory(repo: &Url, rev: Option<&str>) -> String {
    let name = format!("{}{}", repo.host_str().unwrap_or_default(), repo.path());
    let name = rev.map_or(name.clone(), |r| format!("{name}@{r}"));
    let safe = |c: char| if c.is_ascii_alphanumeric() || "._-@".contains(c) { c } else { '+' };
    name.chars().map(safe).collect()
}

fn age(path: &Path) -> Option<Duration> {
    let changed = path.metadata().ok()?.modified().ok()?;
    Some(SystemTime::now().duration_since(changed).unwrap_or_default())
}

fn size(dir: &Path) -> u64 {
    let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
    entries
        .map(|e| match e.metadata() {
            Ok(m) if m.is_dir() => size(&e.path()),
            Ok(m) => m.len(),
            Err(_) => 0,
        })
        .sum()
}

/// Wait until `dir` holds more than the limit.
async fn outgrown(dir: PathBuf) {
    loop {
        tokio::time::sleep(Duration::from_millis(500)).await;
        let dir = dir.clone();
        if tokio::task::spawn_blocking(move || size(&dir)).await.is_ok_and(|n| n > MAX_BYTES) {
            return;
        }
    }
}

/// Copy one revision of `source` to `dest`, using only the given protocol.
async fn download(source: &str, rev: Option<&str>, dest: &Path, protocol: &str) -> Result<()> {
    let id = std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_nanos());
    // Not in place, so that others never see half a repository.
    let part = Scratch(dest.with_file_name(format!(".part-{}-{id}", std::process::id())));
    let mut git = Command::new("git");
    // The user's settings could rewrite addresses, run hooks or send credentials.
    git.env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_ALLOW_PROTOCOL", protocol)
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_ASKPASS", "true")
        .env("GIT_LFS_SKIP_SMUDGE", "1")
        .args(["-c", "credential.helper=", "clone", "--quiet", "--depth=1", "--single-branch", "--no-tags"]);
    if let Some(r) = rev {
        git.arg(format!("--branch={r}"));
    }
    git.arg("--").arg(source).arg(&part.0);
    let (status, text) = tokio::select! {
        done = exec(&mut git, TIMEOUT) => done?,
        _ = outgrown(part.0.clone()) => bail!("the repository is larger than {} MB", MAX_BYTES / 1_000_000),
    };
    match status {
        None => bail!("the download took longer than {}s", TIMEOUT.as_secs()),
        Some(s) if !s.success() => bail!("could not download it: {}", clip_tail(text.trim(), 500)),
        Some(_) => {}
    }
    // Only the files are of use.
    std::fs::remove_dir_all(part.0.join(".git"))?;
    if dest.exists() {
        std::fs::remove_dir_all(dest)?;
    }
    std::fs::rename(&part.0, dest)?;
    Ok(())
}

/// Delete old copies, and what a crash left behind.
fn prune(repos: &Path) {
    for e in std::fs::read_dir(repos).into_iter().flatten().flatten() {
        if age(&e.path()).is_some_and(|a| a > EXPIRED) {
            let _ = std::fs::remove_dir_all(e.path());
        }
    }
}

/// What an agent needs to start exploring.
fn describe(dir: &Path) -> Result<String> {
    let mut names = Vec::new();
    let mut license = "none found, so assume the code may not be copied".to_string();
    for e in std::fs::read_dir(dir)?.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let upper = name.to_uppercase();
        let is_file = e.file_type().is_ok_and(|t| t.is_file());
        if is_file && ["LICENSE", "LICENCE", "COPYING"].iter().any(|l| upper.starts_with(l)) {
            let text = std::fs::read(e.path()).unwrap_or_default();
            let text = String::from_utf8_lossy(&text);
            let first = text.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or_default();
            license = format!("{name}: {}", clip_head(first, 100));
        }
        names.push(if is_file { name } else { name + "/" });
    }
    names.sort();
    Ok(format!(
        "Files are in {}\nExplore them with find, grep and read, using that path.\nLicense: {license}\n\n{}",
        dir.display(),
        names.join("\n")
    ))
}

pub struct GitClone;

#[async_trait]
impl Tool for GitClone {
    fn name(&self) -> &'static str {
        "git_clone"
    }
    fn description(&self) -> &'static str {
        "Download a public git repository to study how others solve something. It is stored outside the project and \
         nothing in it runs. Learn from the code instead of copying large parts, and respect its license. \
         Find repositories with web_search and site github.com."
    }
    fn params(&self) -> (Value, &'static [&'static str]) {
        (
            json!({
                "url": {"type": "string", "description": "https address of the repository or of a page in it"},
                "rev": {"type": "string", "description": "Branch or tag, such as the version the project uses. Default: the main branch"},
            }),
            &["url"],
        )
    }
    fn read_only(&self) -> bool {
        true
    }
    fn access(&self, args: &Value, ctx: &Ctx) -> Result<Access> {
        let repo = repository(req_str(args, "url")?)?;
        if ctx.links.any(|l| repository(l.as_str()).is_ok_and(|r| r == repo)) {
            return Ok(Access::Free);
        }
        let host = repo.host_str().unwrap_or_default();
        Ok(Access::Ask { key: format!("git_clone:{host}"), preview: format!("download {repo}") })
    }
    async fn run(&self, args: &Value, ctx: &Ctx) -> Result<String> {
        let repo = repository(req_str(args, "url")?)?;
        let rev = opt_str(args, "rev");
        std::fs::create_dir_all(&ctx.repos)?;
        let repos = ctx.repos.canonicalize()?;
        prune(&repos);
        let dest = repos.join(directory(&repo, rev));
        if age(&dest).is_none_or(|a| a > FRESH) {
            download(repo.as_str(), rev, &dest, "https").await?;
        }
        Ok(clip_head(&describe(&dest)?, ctx.max_output))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_lead_to_their_repository() {
        let r = |u: &str| repository(u).map(|u| u.to_string()).ok();
        let want = Some("https://github.com/a/b".to_string());
        for u in
            ["https://github.com/a/b", "https://github.com/a/b.git", "https://github.com/a/b/blob/main/x.rs?q=1#L3"]
        {
            assert_eq!(r(u), want, "{u}");
        }
        assert_eq!(r("https://gitlab.com/group/sub/name").unwrap(), "https://gitlab.com/group/sub/name");
        for u in ["http://github.com/a/b", "https://me:pw@github.com/a/b", "https://github.com/a", "git@github.com:a/b"]
        {
            assert_eq!(r(u), None, "{u}");
        }
        let repo = repository("https://github.com/a/b").unwrap();
        assert_eq!(directory(&repo, Some("../v1")), "github.com+a+b@..+v1");
    }

    #[test]
    fn asks_unless_the_repository_was_supplied() {
        let (_d, ctx) = test_ctx();
        ctx.links.add_from("like https://github.com/a/b/blob/main/examples/x.rs does");
        let free = |u: &str| matches!(GitClone.access(&json!({"url": u}), &ctx).unwrap(), Access::Free);
        assert!(free("https://github.com/a/b"));
        assert!(!free("https://github.com/a/other"));
    }

    #[tokio::test]
    async fn downloads_files_without_history() {
        let (d, mut ctx) = test_ctx();
        let source = ctx.cwd.join("source");
        std::fs::create_dir(&source).unwrap();
        let script = "git init -q . && echo 'MIT License' > LICENSE && echo hi > a.txt && git add . && \
                      git -c user.name=t -c user.email=t@example.com commit -qm x && git tag v1";
        let out = std::process::Command::new("bash")
            .args(["-c", script])
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .current_dir(&source)
            .status()
            .unwrap();
        assert!(out.success());
        ctx.repos = d.path().canonicalize().unwrap().join("repos");
        std::fs::create_dir(&ctx.repos).unwrap();
        let from = format!("file://{}", source.display());
        let dest = ctx.repos.join("copy");
        for rev in [None, Some("v1")] {
            download(&from, rev, &dest, "file").await.unwrap();
        }
        assert!(dest.join("a.txt").exists() && !dest.join(".git").exists());
        assert!(describe(&dest).unwrap().contains("LICENSE: MIT License"));
        assert!(download(&from, Some("nope"), &dest, "file").await.is_err());
        assert!(download(&from, None, &dest, "https").await.is_err(), "other protocols are refused");
        assert!(dest.join("a.txt").exists(), "a failure leaves the old copy");
        assert_eq!(std::fs::read_dir(&ctx.repos).unwrap().count(), 1, "nothing is left behind");
        ctx.cwd = ctx.cwd.join("source");
        let file = dest.join("a.txt");
        assert!(matches!(ctx.read_access("read", file.to_str().unwrap()).unwrap(), Access::Free));
        prune(&ctx.repos);
        assert!(dest.exists());
        let old = std::fs::File::open(&dest).unwrap();
        old.set_modified(SystemTime::now() - EXPIRED - Duration::from_secs(9)).unwrap();
        prune(&ctx.repos);
        assert!(!dest.exists());
    }

    /// Uses the internet: `cargo test -- --ignored`.
    #[tokio::test]
    #[ignore]
    async fn downloads_a_real_repository() {
        let (d, mut ctx) = test_ctx();
        ctx.repos = d.path().join("repos");
        let url = "https://github.com/kkawakam/rustyline/blob/master/examples/external_print.rs";
        let text = GitClone.run(&json!({"url": url}), &ctx).await.unwrap();
        println!("{text}");
        let dir = ctx.repos.join("github.com+kkawakam+rustyline");
        assert!(dir.join("examples/external_print.rs").exists() && text.contains("License: LICENSE: "));
        let missing = "https://github.com/kkawakam/this-does-not-exist-xo";
        let e = GitClone.run(&json!({"url": missing}), &ctx).await.unwrap_err();
        println!("{e:#}");
    }
}
