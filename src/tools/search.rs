//! In-process file search built on the ripgrep crates; respects .gitignore.
use super::*;
use globset::{GlobBuilder, GlobMatcher};
use grep_regex::RegexMatcherBuilder;
use grep_searcher::{BinaryDetection, Searcher, SearcherBuilder, Sink, SinkContext, SinkMatch};
use ignore::WalkBuilder;

/// Up to `max` files of a project, as relative paths.
pub fn project_files(root: &Path, max: usize) -> Vec<String> {
    files(root).take(max).map(|(_, rel)| rel.to_string_lossy().into_owned()).collect()
}

/// The same with symbolic links, which are listed but not followed.
pub fn project_files_and_links(root: &Path, max: usize) -> Vec<String> {
    walk(root, true).take(max).map(|(_, rel)| rel.to_string_lossy().into_owned()).collect()
}

/// A pattern without a slash matches file names at any depth.
fn matcher(pattern: &str) -> Result<GlobMatcher> {
    let p = pattern.trim_start_matches("./");
    let p = if p.contains('/') { p.to_string() } else { format!("**/{p}") };
    Ok(GlobBuilder::new(&p).literal_separator(true).build()?.compile_matcher())
}

/// Regular files under `root`, with their path relative to it.
fn files(root: &Path) -> impl Iterator<Item = (PathBuf, PathBuf)> + use<> {
    walk(root, false)
}

fn walk(root: &Path, links: bool) -> impl Iterator<Item = (PathBuf, PathBuf)> + use<> {
    let root = root.to_path_buf();
    // As in git, ignore files count up to the root of the repository. Without one, those of folders above the project
    // are not about it.
    let in_repository = root.ancestors().any(|d| d.join(".git").exists());
    WalkBuilder::new(&root)
        .hidden(false)
        .require_git(in_repository)
        .parents(in_repository)
        .filter_entry(|e| e.file_name() != ".git")
        .sort_by_file_path(|a, b| a.cmp(b))
        .build()
        .flatten()
        .filter(move |e| e.file_type().is_some_and(|t| t.is_file() || links && t.is_symlink()))
        .map(move |e| {
            let p = e.into_path();
            // The root may be a file itself.
            let rel = p.strip_prefix(&root).ok().filter(|r| !r.as_os_str().is_empty());
            let rel = rel.map_or_else(|| p.file_name().unwrap_or_default().into(), Path::to_path_buf);
            (p, rel)
        })
}

fn root(args: &Value, ctx: &Ctx) -> Result<PathBuf> {
    let p = ctx.resolve(opt_str(args, "path").unwrap_or("."))?;
    if !p.exists() {
        bail!("{} does not exist", p.display());
    }
    Ok(p)
}

pub struct Find;

#[async_trait]
impl Tool for Find {
    fn name(&self) -> &'static str {
        "find"
    }
    fn read_only(&self) -> bool {
        true
    }
    fn description(&self) -> &'static str {
        "Find files by name with a glob, e.g. *.rs or src/**/*.ts. Skips files ignored by git."
    }
    fn params(&self) -> (Value, &'static [&'static str]) {
        (
            json!({
                "pattern": {"type": "string", "description": "Glob pattern"},
                "path": {"type": "string", "description": "Directory to search, default the project root"},
            }),
            &["pattern"],
        )
    }
    fn access(&self, args: &Value, ctx: &Ctx) -> Result<Access> {
        ctx.read_access(self.name(), opt_str(args, "path").unwrap_or("."))
    }
    async fn run(&self, args: &Value, ctx: &Ctx) -> Result<String> {
        let (root, glob) = (root(args, ctx)?, matcher(req_str(args, "pattern")?)?);
        const MAX: usize = 300;
        let mut hits: Vec<String> =
            files(&root).filter(|(_, rel)| glob.is_match(rel)).take(MAX + 1).map(|(p, _)| ctx.show(&p)).collect();
        if hits.is_empty() {
            let name = req_str(args, "pattern")?;
            return Ok(format!("no file has a name like {name}. To search for text inside files, use grep."));
        }
        if hits.len() > MAX {
            hits[MAX] = format!("[stopped at {MAX} files; use a narrower pattern]");
        }
        Ok(clip_head(&hits.join("\n"), ctx.max_output))
    }
}

struct Collect<'a> {
    name: String,
    out: &'a mut String,
    matches: &'a mut usize,
    max_bytes: usize,
}

const MAX_MATCHES: usize = 200;

impl Collect<'_> {
    fn line(&mut self, sep: char, n: Option<u64>, bytes: &[u8]) {
        let text = String::from_utf8_lossy(bytes);
        let text = text.trim_end();
        let end = floor(text, 300);
        let more = if end < text.len() { "…" } else { "" };
        self.out.push_str(&format!("{}{sep}{}{sep}{}{more}\n", self.name, n.unwrap_or(0), &text[..end]));
    }
}

impl Sink for Collect<'_> {
    type Error = std::io::Error;
    fn matched(&mut self, _: &Searcher, m: &SinkMatch<'_>) -> Result<bool, Self::Error> {
        self.line(':', m.line_number(), m.bytes());
        *self.matches += 1;
        Ok(*self.matches < MAX_MATCHES && self.out.len() < self.max_bytes)
    }
    fn context(&mut self, _: &Searcher, c: &SinkContext<'_>) -> Result<bool, Self::Error> {
        self.line('-', c.line_number(), c.bytes());
        Ok(true)
    }
}

pub struct Grep;

#[async_trait]
impl Tool for Grep {
    fn name(&self) -> &'static str {
        "grep"
    }
    fn read_only(&self) -> bool {
        true
    }
    fn description(&self) -> &'static str {
        "Search file contents with a regular expression. Prints path:line:text. Skips files ignored by git."
    }
    fn params(&self) -> (Value, &'static [&'static str]) {
        (
            json!({
                "pattern": {"type": "string", "description": "Regular expression (Rust syntax)"},
                "path": {"type": "string", "description": "File or directory, default the project root"},
                "glob": {"type": "string", "description": "Only search files matching this glob, e.g. *.rs"},
                "ignore_case": {"type": "boolean"},
                "context": {"type": "integer", "description": "Lines of context around each match"},
            }),
            &["pattern"],
        )
    }
    fn access(&self, args: &Value, ctx: &Ctx) -> Result<Access> {
        ctx.read_access(self.name(), opt_str(args, "path").unwrap_or("."))
    }
    async fn run(&self, args: &Value, ctx: &Ctx) -> Result<String> {
        let root = root(args, ctx)?;
        let re = RegexMatcherBuilder::new()
            .case_insensitive(flag(args, "ignore_case"))
            .line_terminator(Some(b'\n'))
            .build(req_str(args, "pattern")?)?;
        let glob = opt_str(args, "glob").map(matcher).transpose()?;
        let context = opt_usize(args, "context").unwrap_or(0).min(10);
        let mut searcher = SearcherBuilder::new()
            .binary_detection(BinaryDetection::quit(0))
            .before_context(context)
            .after_context(context)
            .build();
        let (mut out, mut matches) = (String::new(), 0);
        for (path, rel) in files(&root) {
            if glob.as_ref().is_some_and(|g| !g.is_match(&rel)) {
                continue;
            }
            let sink =
                Collect { name: ctx.show(&path), out: &mut out, matches: &mut matches, max_bytes: ctx.max_output };
            // Unreadable files are skipped, as ripgrep does.
            let _ = searcher.search_path(&re, &path, sink);
            if matches >= MAX_MATCHES || out.len() >= ctx.max_output {
                out.push_str("[more matches not shown; narrow the pattern, path or glob]");
                break;
            }
        }
        Ok(if out.is_empty() { "no matches".into() } else { out })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn find_and_grep_respect_gitignore() {
        let (_d, ctx) = test_ctx();
        for (p, s) in [
            (".gitignore", "target\n"),
            ("target/x.rs", "needle"),
            ("src/a.rs", "one\nNeedle\n"),
            ("b.txt", "needle\n"),
        ] {
            let p = ctx.cwd.join(p);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, s).unwrap();
        }
        assert_eq!(Find.run(&json!({"pattern": "*.rs"}), &ctx).await.unwrap(), "src/a.rs");
        assert_eq!(Find.run(&json!({"pattern": "src/*.rs"}), &ctx).await.unwrap(), "src/a.rs");
        assert_eq!(Grep.run(&json!({"pattern": "needle"}), &ctx).await.unwrap(), "b.txt:1:needle\n");
        let g = json!({"pattern": "needle", "ignore_case": true, "glob": "*.rs", "context": 1});
        assert_eq!(Grep.run(&g, &ctx).await.unwrap(), "src/a.rs-1-one\nsrc/a.rs:2:Needle\n");
        assert_eq!(Grep.run(&json!({"pattern": "one", "path": "src/a.rs"}), &ctx).await.unwrap(), "src/a.rs:1:one\n");
        let one = json!({"pattern": "one", "path": "src/a.rs", "glob": "*.rs"});
        assert_eq!(Grep.run(&one, &ctx).await.unwrap(), "src/a.rs:1:one\n", "a file with a fitting glob");
        assert_eq!(Find.run(&json!({"pattern": "*.rs", "path": "src/a.rs"}), &ctx).await.unwrap(), "src/a.rs");
        let ignored = json!({"pattern": "needle", "path": "target"});
        assert_eq!(Grep.run(&ignored, &ctx).await.unwrap(), "target/x.rs:1:needle\n", "it was asked for by name");
        assert!(Grep.run(&json!({"pattern": "("}), &ctx).await.is_err());
    }
}
