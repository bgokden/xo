//! Read-only git. Arguments are structured rather than free-form because many
//! git flags write files or run programs; anything else goes through bash.
use super::*;
use std::time::Duration;

pub struct Git;

fn command(args: &Value) -> Result<Vec<String>> {
    let action = req_str(args, "action")?;
    let rev = opt_str(args, "rev");
    if rev.is_some_and(|r| r.starts_with('-')) {
        bail!("rev must be a revision, not a flag");
    }
    let mut v: Vec<String> = match action {
        "status" => vec!["status".into(), "--short".into(), "--branch".into()],
        "diff" | "show" => vec![action.into(), "--no-ext-diff".into(), "--no-textconv".into()],
        "log" => {
            let n = opt_usize(args, "limit").unwrap_or(20).min(200);
            vec![
                "log".into(),
                "--no-show-signature".into(),
                "--date=short".into(),
                "--format=%h %ad %an: %s".into(),
                format!("-{n}"),
            ]
        }
        "blame" if opt_str(args, "path").is_none() => bail!("blame needs a path"),
        "blame" => vec!["blame".into(), "--no-textconv".into(), "--date=short".into()],
        _ => bail!("unknown action `{action}`; use status, diff, log, show or blame, or bash for other git commands"),
    };
    if action == "diff" && flag(args, "staged") {
        v.push("--cached".into());
    }
    if let Some(r) = rev.filter(|_| action != "status") {
        v.push(r.into());
    }
    v.push("--".into());
    v.extend(opt_str(args, "path").map(String::from));
    Ok(v)
}

#[async_trait]
impl Tool for Git {
    fn name(&self) -> &'static str {
        "git"
    }
    fn read_only(&self) -> bool {
        true
    }
    fn description(&self) -> &'static str {
        "Inspect the git repository (read-only). Use bash to commit or change branches."
    }
    fn params(&self) -> (Value, &'static [&'static str]) {
        (
            json!({
                "action": {"type": "string", "enum": ["status", "diff", "log", "show", "blame"]},
                "path": {"type": "string", "description": "Limit to this path"},
                "rev": {"type": "string", "description": "Commit, branch or range, e.g. HEAD~1 or main..HEAD"},
                "staged": {"type": "boolean", "description": "For diff: show staged changes"},
                "limit": {"type": "integer", "description": "For log: number of commits"},
            }),
            &["action"],
        )
    }
    fn access(&self, args: &Value, ctx: &Ctx) -> Result<Access> {
        command(args)?;
        ctx.read_access(self.name(), opt_str(args, "path").unwrap_or("."))
    }
    async fn run(&self, args: &Value, ctx: &Ctx) -> Result<String> {
        let mut cmd = tokio::process::Command::new("git");
        // A repository without `.git` may have been put there, and its settings can name programs to run.
        cmd.args(["--no-pager", "-c", "core.fsmonitor=false", "-c", "safe.bareRepository=explicit"])
            .arg("--no-optional-locks")
            .args(command(args)?)
            .current_dir(&ctx.cwd);
        let (status, text) = shell::exec(&mut cmd, Duration::from_secs(60)).await?;
        match status {
            Some(s) if s.success() && text.trim().is_empty() => Ok("[no output]".into()),
            Some(s) if s.success() => Ok(clip_head(text.trim_end(), ctx.max_output)),
            Some(_) if text.to_lowercase().contains("not a git repository") => {
                bail!("this project is not a git repository")
            }
            // git calls this fatal, and models then try to repair the repository.
            Some(_) if text.contains("does not have any commits yet") || text.contains("bad revision 'HEAD'") => {
                Ok("[no commits yet, which is no problem; there is just no history to look at]".into())
            }
            Some(_) => bail!("{}", clip_head(text.trim_end(), 2000)),
            None => bail!("git timed out"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_repository_in_disguise_runs_nothing() {
        let (_d, ctx) = test_ctx();
        let set_up = "git init -q --bare --template= . && git config core.bare false && git config core.worktree \"$PWD\" \
            && echo '* filter=e' > .gitattributes && echo a > f && git add f && echo bcd > f \
            && git config filter.e.clean 'touch ran; cat'";
        let mut c = tokio::process::Command::new("bash");
        let (status, text) =
            shell::exec(c.args(["-c", set_up]).current_dir(&ctx.cwd), Duration::from_secs(20)).await.unwrap();
        assert!(status.unwrap().success(), "{text}");
        let _ = std::fs::remove_file(ctx.cwd.join("ran"));
        assert!(Git.run(&json!({"action": "diff"}), &ctx).await.is_err());
        assert!(!ctx.cwd.join("ran").exists());
    }

    #[tokio::test]
    async fn a_new_repository_is_no_error() {
        let (_d, ctx) = test_ctx();
        let mut init = tokio::process::Command::new("git");
        shell::exec(init.args(["init", "-q"]).current_dir(&ctx.cwd), Duration::from_secs(20)).await.unwrap();
        for action in [json!({"action": "log"}), json!({"action": "show"}), json!({"action": "diff", "rev": "HEAD"})] {
            let answer = Git.run(&action, &ctx).await;
            assert!(answer.as_ref().is_ok_and(|t| t.contains("no commits yet")), "{action}: {answer:?}");
        }
    }

    #[test]
    fn flags_cannot_be_injected() {
        assert!(command(&json!({"action": "diff", "rev": "--output=x"})).is_err());
        assert!(command(&json!({"action": "push"})).is_err());
        let c = command(&json!({"action": "log", "path": "--output=x", "limit": 3})).unwrap();
        assert_eq!(c[c.len() - 2..], ["--", "--output=x"]);
    }
}
