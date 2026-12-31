use super::*;
use similar::TextDiff;

pub fn read_text(path: &Path) -> Result<String> {
    let meta = match std::fs::metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => bail!(missing(path)),
        meta => meta.with_context(|| format!("cannot read {}", path.display()))?,
    };
    if meta.is_dir() {
        bail!("{} is a directory; use ls", path.display());
    }
    if !meta.is_file() {
        bail!("{} is not a regular file", path.display());
    }
    if meta.len() > 20_000_000 {
        bail!("{} is too large ({} bytes); use grep or bash", path.display(), meta.len());
    }
    let bytes = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    if bytes.contains(&0) {
        bail!("{} is a binary file", path.display());
    }
    String::from_utf8(bytes).map_err(|_| anyhow!("{} is not UTF-8 text", path.display()))
}

/// Models guess file names, so say which ones exist.
fn missing(path: &Path) -> String {
    const MAX: usize = 30;
    let there = path.ancestors().skip(1).find(|d| d.is_dir()).unwrap_or(Path::new("/"));
    let mut names: Vec<_> = std::fs::read_dir(there)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned() + if e.path().is_dir() { "/" } else { "" })
        .collect();
    names.sort();
    let more = if names.len() > MAX { ", …" } else { "" };
    names.truncate(MAX);
    format!("{} does not exist. {} contains: {}{more}", path.display(), there.display(), names.join(", "))
}

fn diff(old: &str, new: &str) -> String {
    let d = TextDiff::from_lines(old, new);
    let text = d.unified_diff().context_radius(2).to_string();
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() > 80 {
        return format!("{}\n… {} more diff lines", lines[..80].join("\n"), lines.len() - 80);
    }
    lines.join("\n")
}

pub struct Read;

#[async_trait]
impl Tool for Read {
    fn name(&self) -> &'static str {
        "read"
    }
    fn read_only(&self) -> bool {
        true
    }
    fn description(&self) -> &'static str {
        "Read a text file. For long files, page with offset and limit."
    }
    fn params(&self) -> (Value, &'static [&'static str]) {
        (
            json!({
                "path": {"type": "string", "description": "File path, relative to the project or absolute"},
                "offset": {"type": "integer", "description": "First line to read, starting at 1"},
                "limit": {"type": "integer", "description": "Maximum number of lines"},
            }),
            &["path"],
        )
    }
    fn access(&self, args: &Value, ctx: &Ctx) -> Result<Access> {
        ctx.read_access(self.name(), req_str(args, "path")?)
    }
    async fn run(&self, args: &Value, ctx: &Ctx) -> Result<String> {
        let path = ctx.resolve(req_str(args, "path")?)?;
        let text = read_text(&path)?;
        ctx.seen.note(&path, &text, 0..0);
        if text.is_empty() {
            return Ok("[empty file]".into());
        }
        let total = text.lines().count();
        let start = opt_usize(args, "offset").unwrap_or(1).max(1);
        if start > total {
            bail!("offset {start} is past the end of the file ({total} lines)");
        }
        let limit = opt_usize(args, "limit").unwrap_or(2000).max(1);
        let (mut out, mut last) = (String::new(), start - 1);
        let mut cut = 0; // lines shown only in part
        for line in text.lines().skip(start - 1).take(limit) {
            if out.len() + line.len() > ctx.max_output {
                if out.is_empty() {
                    out = clip_head(line, ctx.max_output) + "\n";
                    last += 1;
                    cut = 1;
                }
                break;
            }
            out.push_str(line);
            out.push('\n');
            last += 1;
        }
        ctx.seen.note(&path, &text, start - 1..last - cut);
        if start > 1 || last < total {
            out.push_str(&format!("[lines {start}-{last} of {total}"));
            if last < total {
                out.push_str(&format!("; continue with offset={}", last + 1));
            }
            out.push(']');
        }
        Ok(out)
    }
}

fn warning(problem: Option<String>) -> String {
    problem.map_or(String::new(), |p| format!("\n\nThis change broke the file. It is {p}\nFix it."))
}

pub struct Write;

/// Replacing a whole file could destroy content that the agent never saw, or
/// undo what others did to it meanwhile. An edit has no such problem: it only
/// applies where the old text still is.
fn check_current(path: &Path, text: &str, ctx: &Ctx) -> Result<()> {
    if !text.is_empty() && !ctx.seen.knows(path) {
        bail!(
            "{} already exists and you have not read it. Read it first, and replace it only if that is asked for",
            ctx.show(path)
        );
    }
    if !ctx.seen.is_current(path, text) {
        bail!("{} has changed since you read it. Read it again, and keep what others changed", ctx.show(path));
    }
    if let Some(line) = ctx.seen.unread(path, text) {
        bail!(
            "{} has {} lines and you have not read all of them. Use edit to change a part, or read on with offset={} first",
            ctx.show(path),
            text.lines().count(),
            line + 1
        );
    }
    Ok(())
}

#[async_trait]
impl Tool for Write {
    fn name(&self) -> &'static str {
        "write"
    }
    fn description(&self) -> &'static str {
        "Create a file or replace its whole content. Parent directories are created. Prefer edit for changing existing files."
    }
    fn params(&self) -> (Value, &'static [&'static str]) {
        (
            json!({
                "path": {"type": "string", "description": "File path"},
                "content": {"type": "string", "description": "The complete new file content"},
            }),
            &["path", "content"],
        )
    }
    fn access(&self, args: &Value, ctx: &Ctx) -> Result<Access> {
        let path = ctx.resolve(req_str(args, "path")?)?;
        ctx.claim(&path)?;
        let content = req_str(args, "content")?;
        if path.is_dir() {
            bail!("{} is a directory", path.display());
        }
        let old = if path.exists() { read_text(&path).context("refusing to overwrite")? } else { String::new() };
        if path.exists() {
            check_current(&path, &old, ctx)?;
        }
        Ok(Access::Ask { key: ctx.write_key(self.name(), &path), preview: diff(&old, content) })
    }
    async fn run(&self, args: &Value, ctx: &Ctx) -> Result<String> {
        let path = ctx.resolve(req_str(args, "path")?)?;
        let content = req_str(args, "content")?;
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let old = std::fs::read_to_string(&path).ok();
        // Approval can take a while.
        if let Some(old) = &old {
            check_current(&path, old, ctx)?;
        }
        let problem = ctx.checks.write(&path, old.as_deref(), content).await?;
        ctx.seen.note_all(&path, content);
        let lines = content.lines().count();
        Ok(format!("wrote {} ({lines} lines){}", ctx.show(&path), warning(problem)))
    }
}

pub struct Edit;

/// Replace `old` with `new`. Falls back to matching whole lines while ignoring
/// trailing whitespace, and to reading `\\n` as a line break. Smaller models
/// often slip in these ways. Without old text, the new text goes at the end.
fn replace(text: &str, old: &str, new: &str, all: bool) -> Result<String> {
    if old.is_empty() {
        if new.trim().is_empty() {
            bail!("old_text and new_text are both empty");
        }
        if text.trim_end().ends_with(new.trim()) {
            bail!("the file already ends with this text");
        }
        let gap = if text.is_empty() || text.ends_with('\n') { "" } else { "\n" };
        let end = if new.ends_with('\n') { "" } else { "\n" };
        return Ok(format!("{text}{gap}{new}{end}"));
    }
    if old == new {
        bail!("old_text and new_text are identical");
    }
    if all && new.contains(old) && old != new && !new.contains('\n') {
        return rename(text, old, new);
    }
    let n = text.matches(old).count();
    if n == 1 || (n > 1 && all) {
        return Ok(text.replace(old, new));
    }
    if n > 1 {
        bail!("old_text occurs {n} times; include more surrounding lines, or set replace_all");
    }
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let want: Vec<&str> = old.lines().map(str::trim_end).collect();
    let hits: Vec<usize> = lines
        .windows(want.len())
        .enumerate()
        .filter(|(_, w)| w.iter().zip(&want).all(|(a, b)| a.trim_end() == *b))
        .map(|(i, _)| i)
        .collect();
    match hits[..] {
        [i] if want.iter().any(|l| !l.is_empty()) => {
            let end = i + want.len();
            let crlf = lines[i].ends_with("\r\n");
            let mut mid = new.replace("\r\n", "\n");
            if lines[end - 1].ends_with('\n') && !mid.is_empty() && !mid.ends_with('\n') {
                mid.push('\n');
            }
            if crlf {
                mid = mid.replace('\n', "\r\n");
            }
            Ok(lines[..i].concat() + &mid + &lines[end..].concat())
        }
        [_, _, ..] => bail!(
            "old_text occurs {} times, apart from spaces at the end of lines; include more surrounding lines",
            hits.len()
        ),
        _ if text.matches(&unescape(old)).count() == 1 => Ok(text.replace(&unescape(old), &unescape(new))),
        _ => bail!("old_text was not found; read the file again and copy the text exactly, including indentation"),
    }
}

/// Replace every `old` that is not part of a `new` already. Models repeat a rename such as `mail` to `email`, and that
/// must not give `eemail`.
fn rename(text: &str, old: &str, new: &str) -> Result<String> {
    let parts: Vec<String> = text.split(new).map(|part| part.replace(old, new)).collect();
    let result = parts.join(new);
    if result == text {
        bail!(match text.contains(new) {
            true => "nothing to replace: every old_text in this file is part of a new_text already",
            false => "old_text was not found; read the file again and copy the text exactly, including indentation",
        });
    }
    Ok(result)
}

fn unescape(s: &str) -> String {
    s.replace("\\n", "\n").replace("\\t", "\t").replace("\\\"", "\"")
}

impl Edit {
    fn plan(&self, args: &Value, ctx: &Ctx) -> Result<(PathBuf, String, String)> {
        let path = ctx.resolve(req_str(args, "path")?)?;
        let old = read_text(&path)?;
        let is_json = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("json"));
        if is_json && !old.trim().is_empty() && args["old_text"] == "" {
            bail!("nothing can follow the end of a JSON file; give the old_text next to which the new text belongs");
        }
        let new = replace(&old, req_str(args, "old_text")?, req_str(args, "new_text")?, flag(args, "replace_all"))?;
        Ok((path, old, new))
    }
}

#[async_trait]
impl Tool for Edit {
    fn name(&self) -> &'static str {
        "edit"
    }
    fn description(&self) -> &'static str {
        "Replace text in an existing file. old_text must match the file exactly and occur once. \
         Leave old_text empty to add new_text at the end. Read the file first."
    }
    fn params(&self) -> (Value, &'static [&'static str]) {
        (
            json!({
                "path": {"type": "string", "description": "File path"},
                "old_text": {"type": "string", "description": "Exact text to replace"},
                "new_text": {"type": "string", "description": "Replacement text"},
                "replace_all": {"type": "boolean", "description": "Replace every occurrence"},
            }),
            &["path", "old_text", "new_text"],
        )
    }
    fn access(&self, args: &Value, ctx: &Ctx) -> Result<Access> {
        // Check the location first so a failed match cannot probe files outside the project.
        let path = ctx.resolve(req_str(args, "path")?)?;
        ctx.claim(&path)?;
        let key = ctx.write_key(self.name(), &path);
        match self.plan(args, ctx) {
            Ok((_, old, new)) => Ok(Access::Ask { key, preview: diff(&old, &new) }),
            Err(_) if key.starts_with("outside:") => {
                Ok(Access::Ask { key, preview: format!("{} is outside the project", path.display()) })
            }
            Err(e) => Err(e),
        }
    }
    async fn run(&self, args: &Value, ctx: &Ctx) -> Result<String> {
        let (path, old, new) = self.plan(args, ctx)?;
        let problem = ctx.checks.write(&path, Some(&old), &new).await?;
        ctx.seen.note_edit(&path, &old, &new);
        let shown = surroundings(&old, &new);
        Ok(format!("edited {}. It now reads:\n{shown}{}", ctx.show(&path), warning(problem)))
    }
}

/// The changed lines of `new` and a few around them, so that a slip such as a
/// leftover line is noticed at once.
fn surroundings(old: &str, new: &str) -> String {
    const AROUND: usize = 3;
    const MAX_LINES: usize = 40;
    let (a, b): (Vec<_>, Vec<_>) = (old.lines().collect(), new.lines().collect());
    let same = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let rest = a.len().min(b.len()) - same;
    let same_end = a.iter().rev().zip(b.iter().rev()).take(rest).take_while(|(x, y)| x == y).count();
    let (from, to) = (same.saturating_sub(AROUND), (b.len() - same_end + AROUND).min(b.len()));
    let mut out: Vec<_> =
        (from..to).take(MAX_LINES).map(|i| format!("{:>5}  {}", i + 1, clip_head(b[i], 200))).collect();
    if to - from > MAX_LINES {
        out.push(format!("[{} more lines]", to - from - MAX_LINES));
    }
    if out.is_empty() { "[empty file]".into() } else { out.join("\n") }
}

pub struct Ls;

#[async_trait]
impl Tool for Ls {
    fn name(&self) -> &'static str {
        "ls"
    }
    fn read_only(&self) -> bool {
        true
    }
    fn description(&self) -> &'static str {
        "List one directory. Directories end with /."
    }
    fn params(&self) -> (Value, &'static [&'static str]) {
        (json!({"path": {"type": "string", "description": "Directory, default the project root"}}), &[])
    }
    fn access(&self, args: &Value, ctx: &Ctx) -> Result<Access> {
        ctx.read_access(self.name(), opt_str(args, "path").unwrap_or("."))
    }
    async fn run(&self, args: &Value, ctx: &Ctx) -> Result<String> {
        let path = ctx.resolve(opt_str(args, "path").unwrap_or("."))?;
        if path.is_file() {
            return Ok(format!("{} is a file; use read to see it", ctx.show(&path)));
        }
        let dir = std::fs::read_dir(&path).with_context(|| format!("cannot list {}", path.display()))?;
        let mut names: Vec<String> = dir
            .flatten()
            .map(|e| {
                let slash = if e.path().is_dir() { "/" } else { "" };
                format!("{}{slash}", e.file_name().to_string_lossy())
            })
            .collect();
        names.sort();
        if names.is_empty() {
            return Ok("[empty directory]".into());
        }
        Ok(clip_head(&names.join("\n"), ctx.max_output))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replace_rules() {
        assert_eq!(replace("a b a", "b", "c", false).unwrap(), "a c a");
        assert!(replace("a a", "a", "b", false).unwrap_err().to_string().contains("2 times"));
        assert_eq!(replace("a a", "a", "b", true).unwrap(), "b b");
        assert!(replace("abc", "zzz", "b", false).is_err());
        // The same rename again, also when only some of it is done.
        assert_eq!(replace("mail, email, has_mail", "mail", "email", true).unwrap(), "email, email, has_email");
        assert!(replace("email", "mail", "email", true).unwrap_err().to_string().contains("already"));
        assert!(replace("x", "mail", "email", true).unwrap_err().to_string().contains("not found"));
        assert_eq!(replace("}\n}", "}", "}\n}", true).unwrap(), "}\n}\n}\n}", "more lines are not a rename");
        // Trailing whitespace is forgiven; indentation is not.
        assert_eq!(replace("x  \n  y\nz\n", "x\n  y", "q", false).unwrap(), "q\nz\n");
        assert!(replace("  y\n", "y \n", "q", false).is_err());
        let twice = replace("x  \ny\nx \ny\n", "x\ny", "q", false).unwrap_err().to_string();
        assert!(twice.contains("2 times"), "{twice}");
        // Line breaks written as \\n count only when that finds the text.
        assert_eq!(replace("a\nb\nc\n", "a\\nb", "a\\nq", false).unwrap(), "a\nq\nc\n");
        assert_eq!(replace("print('\\n')\n", "'\\n'", "'\\n\\n'", false).unwrap(), "print('\\n\\n')\n");
        assert_eq!(replace("a", "", "b", false).unwrap(), "a\nb\n");
        assert!(replace("a\nb\n", "", "b", false).is_err(), "added already");
        assert_eq!(replace("x\r\ny\r\nz\r\n", "x\ny", "1\n2", false).unwrap(), "1\r\n2\r\nz\r\n");
    }

    #[tokio::test]
    async fn only_files_that_were_read_are_replaced() {
        let (_dir, ctx) = crate::tools::test_ctx();
        let old = ctx.cwd.join("data.txt");
        std::fs::write(&old, "precious").unwrap();
        let args = json!({"path": "data.txt", "content": "new"});
        let refused = |r: Result<String>| r.unwrap_err().to_string().contains("have not read it");
        assert!(Write.access(&args, &ctx).is_err_and(|e| e.to_string().contains("have not read it")));
        assert!(refused(Write.run(&args, &ctx).await));
        assert_eq!(std::fs::read_to_string(&old).unwrap(), "precious");
        Read.run(&args, &ctx).await.unwrap();
        Write.run(&args, &ctx).await.unwrap();
        // Its own files and empty ones are fine.
        Write.run(&args, &ctx).await.unwrap();
        std::fs::write(ctx.cwd.join("empty"), "").unwrap();
        Write.run(&json!({"path": "empty", "content": "x"}), &ctx).await.unwrap();
    }

    #[tokio::test]
    async fn a_file_is_only_replaced_once_all_of_it_was_read() {
        let (_dir, mut ctx) = crate::tools::test_ctx();
        ctx.max_output = 100;
        let file = ctx.cwd.join("a.txt");
        let write = json!({"path": "a.txt", "content": "new\n"});
        let read = |offset: usize, limit: usize| json!({"path": "a.txt", "offset": offset, "limit": limit});
        let edit = |old: &str, new: &str| json!({"path": "a.txt", "old_text": old, "new_text": new});
        let refused = |ctx: &Ctx| Write.access(&write, ctx).err().map(|e| e.to_string()).unwrap_or_default();
        let text = (1..=30).map(|i| format!("line {i}\n")).collect::<String>();
        std::fs::write(&file, &text).unwrap();

        // The output limit cuts it off, although the whole file was asked for.
        let shown = Read.run(&json!({"path": "a.txt"}), &ctx).await.unwrap();
        assert!(shown.ends_with("[lines 1-13 of 30; continue with offset=14]"), "{shown}");
        assert!(refused(&ctx).contains("offset=14"), "{}", refused(&ctx));
        assert!(Write.run(&write, &ctx).await.is_err());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), text);

        // Parts add up in any order, but not across a gap.
        Read.run(&read(25, 6), &ctx).await.unwrap();
        assert!(refused(&ctx).contains("offset=14"));
        Read.run(&read(14, 11), &ctx).await.unwrap();
        assert_eq!(refused(&ctx), "");
        // An edit keeps that, and a change by someone else ends it.
        Edit.run(&edit("line 3\n", "three\n"), &ctx).await.unwrap();
        assert_eq!(refused(&ctx), "");
        std::fs::write(&file, &text).unwrap();
        assert!(refused(&ctx).contains("has changed"));
        assert_eq!(ctx.seen.outdated(), std::slice::from_ref(&file));
        assert!(refused(&ctx).contains("offset=1 "), "being told is not reading");

        // An edit does not need the whole file, and does not show it either.
        let (_dir, mut ctx) = crate::tools::test_ctx();
        ctx.max_output = 100;
        std::fs::write(ctx.cwd.join("a.txt"), &text).unwrap();
        Edit.run(&edit("line 3\n", "three\n"), &ctx).await.unwrap();
        assert!(refused(&ctx).contains("not read all"));
        // Nor does a line that is too long to be shown.
        std::fs::write(ctx.cwd.join("a.txt"), "x".repeat(500)).unwrap();
        Read.run(&json!({"path": "a.txt"}), &ctx).await.unwrap();
        assert!(refused(&ctx).contains("not read all"));
    }

    #[test]
    fn edits_show_their_surroundings() {
        let old = (1..=20).map(|i| format!("line {i}\n")).collect::<String>();
        let shown = surroundings(&old, &old.replace("line 10\n", "new\nleftover\n"));
        let lines: Vec<_> = shown.lines().collect();
        assert_eq!((lines[0], lines[3], lines[4]), ("    7  line 7", "   10  new", "   11  leftover"));
        assert_eq!(lines.last(), Some(&"   14  line 13"));
        assert!(surroundings("a\nb\n", "a\n").contains("1  a"));
        assert_eq!(surroundings("a\n", ""), "[empty file]");
        assert!(surroundings("a\n", &"x\n".repeat(100)).ends_with("[60 more lines]"));
    }

    #[test]
    fn a_wrong_name_is_answered_with_the_right_ones() {
        let (_d, ctx) = test_ctx();
        std::fs::write(ctx.cwd.join("store.py"), "x").unwrap();
        let e = read_text(&ctx.cwd.join("nowhere/some_file.py")).unwrap_err().to_string();
        assert!(e.contains("does not exist") && e.contains("contains: store.py"), "{e}");
    }

    #[tokio::test]
    async fn a_broken_file_is_reported_with_the_edit() {
        let (_d, ctx) = test_ctx();
        let path = ctx.cwd.join("c.json");
        std::fs::write(&path, "{\n  \"a\": 1\n}\n").unwrap();
        let edit = |old: &str, new: &str| json!({"path": "c.json", "old_text": old, "new_text": new});
        assert!(Edit.access(&edit("", "\"b\": 2"), &ctx).is_err());
        let out = Edit.run(&edit("1", "1 \"b\": 2"), &ctx).await.unwrap();
        assert!(out.contains("broke the file") && ctx.checks.is_broken(&path), "{out}");
        let out = Edit.run(&edit("1 ", "1, "), &ctx).await.unwrap();
        assert!(!out.contains("broke") && !ctx.checks.is_broken(&path), "{out}");
    }

    #[tokio::test]
    async fn write_edit_read() {
        let (_d, ctx) = test_ctx();
        Write.run(&json!({"path": "a/b.txt", "content": "1\n2\n3\n"}), &ctx).await.unwrap();
        Edit.run(&json!({"path": "a/b.txt", "old_text": "2", "new_text": "two"}), &ctx).await.unwrap();
        let out = Read.run(&json!({"path": "a/b.txt", "offset": "2", "limit": 1}), &ctx).await.unwrap();
        assert_eq!(out, "two\n[lines 2-2 of 3; continue with offset=3]");
        assert!(Read.run(&json!({"path": "a"}), &ctx).await.unwrap_err().to_string().contains("directory"));
        assert_eq!(Ls.run(&json!({}), &ctx).await.unwrap(), "a/");
    }
}
