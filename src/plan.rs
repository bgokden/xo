//! The plan: a graph of steps with dependencies and results.
//!
//! A simplified agentplan. This module is pure bookkeeping, including the rules
//! for which steps may run at the same time; `team` does the running.
use crate::tools::clip_head;
use anyhow::{Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// How much work a step is, as estimated by the planner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Size {
    Small,
    #[default]
    Medium,
    Large,
}

impl Size {
    /// Model calls a worker may use.
    pub fn max_steps(self) -> usize {
        match self {
            Size::Small => 15,
            Size::Medium => 30,
            Size::Large => 60,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    #[default]
    Pending,
    Active,
    Done,
    Failed,
}

/// What a step may touch, which decides what can run beside it.
#[derive(Clone, Debug, PartialEq)]
pub enum Reach {
    /// Reads only. Runs beside anything.
    Nothing,
    /// Edits only these files or directories, and has no shell. Runs beside
    /// steps that edit other files.
    Files(Vec<String>),
    /// Anything, including shell commands. No other changes run beside it.
    Everything,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Step {
    pub key: String,
    pub title: String,
    pub description: String,
    pub depends_on: Vec<String>,
    pub size: Size,
    pub read_only: bool,
    /// Paths this step changes; empty means it could be anything. While it runs,
    /// no other step may change them.
    pub files: Vec<String>,
    pub status: Status,
    /// What later steps need to know, or why it failed.
    pub result: String,
    pub failures: u32,
    /// The report of the previous attempt, which failed.
    #[serde(default)]
    pub previous: String,
    /// A command that has to succeed before the step counts as done.
    #[serde(default)]
    pub check: String,
    /// The whole request, given to one worker without a plan.
    #[serde(default)]
    pub whole: bool,
    /// The check passed before and only has to be run again.
    #[serde(default)]
    pub recheck: bool,
    /// The step has a check, but the user did not let it run.
    #[serde(default)]
    pub unverified: bool,
    /// Which attempt at passing the check this is, counted from 1.
    #[serde(default)]
    pub round: usize,
}

impl Step {
    pub fn reach(&self) -> Reach {
        if !self.check.is_empty() {
            // The check is a command, and it should not see half-finished work.
            Reach::Everything
        } else if self.read_only {
            Reach::Nothing
        } else if self.files.is_empty() {
            Reach::Everything
        } else {
            Reach::Files(self.files.clone())
        }
    }
}

fn within(path: &str, dir: &str) -> bool {
    dir == "." || Path::new(path).starts_with(dir)
}

impl Reach {
    fn conflicts(&self, other: &Reach) -> bool {
        match (self, other) {
            (Reach::Nothing, _) | (_, Reach::Nothing) => false,
            (Reach::Files(a), Reach::Files(b)) => a.iter().any(|a| b.iter().any(|b| within(a, b) || within(b, a))),
            _ => true,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    steps: Vec<Step>,
}

const MAX_STEPS: usize = 40;
pub const MAX_RESULT: usize = 3000;
/// Failures after which the same step may not be tried again.
const MAX_FAILURES: u32 = 3;
/// The plan is part of every request, so its rendering stays small.
const MAX_RENDER: usize = 3000;

impl Plan {
    pub fn steps(&self) -> &[Step] {
        &self.steps
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    pub fn is_complete(&self) -> bool {
        self.steps.iter().all(|s| s.status == Status::Done)
    }

    pub fn get(&self, key: &str) -> Option<&Step> {
        self.steps.iter().find(|s| s.key == key)
    }

    fn get_mut(&mut self, key: &str) -> Result<&mut Step> {
        self.steps.iter_mut().find(|s| s.key == key).ok_or_else(|| anyhow!("there is no step `{key}`"))
    }

    fn keys(&self) -> String {
        let keys: Vec<_> = self.steps.iter().map(|s| s.key.as_str()).collect();
        if keys.is_empty() { "no steps".into() } else { keys.join(", ") }
    }

    /// Whether `a` comes before `b`, directly or through other steps.
    fn precedes(&self, a: &str, b: &str) -> bool {
        let mut before: Vec<&str> = Vec::new();
        let mut open = vec![b];
        while let Some(key) = open.pop() {
            for d in self.get(key).into_iter().flat_map(|s| &s.depends_on) {
                if d == a {
                    return true;
                }
                if !before.contains(&d.as_str()) {
                    before.push(d);
                    open.push(d);
                }
            }
        }
        false
    }

    /// Limiting a step to its files only helps when another change could run
    /// beside it. Otherwise it would just suffer if the planner guessed wrong.
    fn lift_needless_limits(&mut self) {
        let open = |s: &&Step| !s.read_only && matches!(s.status, Status::Pending | Status::Active);
        let alone = |s: &Step| {
            let others = self.steps.iter().filter(open).filter(|o| o.key != s.key);
            others.into_iter().all(|o| self.precedes(&o.key, &s.key) || self.precedes(&s.key, &o.key))
        };
        let lift: Vec<bool> = self.steps.iter().map(|s| s.status == Status::Pending && alone(s)).collect();
        for (s, _) in self.steps.iter_mut().zip(lift).filter(|(_, lift)| *lift) {
            s.files.clear();
        }
    }

    pub fn count(&self, status: Status) -> usize {
        self.steps.iter().filter(|s| s.status == status).count()
    }

    /// Add steps, or replace waiting ones with the same key; a failed step
    /// becomes pending again. All or nothing.
    pub fn add(&mut self, steps: Vec<Step>) -> Result<()> {
        let mut next = self.clone();
        let refers_back = steps.iter().any(|s| s.depends_on.iter().any(|d| self.get(d).is_some()));
        if self.is_complete() && !refers_back {
            // New work; the finished plan is history.
            next.steps.clear();
        }
        for mut step in steps {
            match next.steps.iter_mut().find(|s| s.key == step.key) {
                Some(s) if s.status == Status::Done => {
                    bail!("step `{}` is already done; add a step with a new key", s.key)
                }
                Some(s) if s.status == Status::Active => {
                    bail!("step `{}` is running; remove it first to replace it", s.key)
                }
                Some(s) if s.failures >= MAX_FAILURES => {
                    bail!("step `{}` failed {} times; try another approach or tell the user", s.key, s.failures)
                }
                Some(s) => {
                    step.failures = s.failures;
                    // A waiting step that is revised again keeps what it knows.
                    step.previous = std::mem::take(if s.result.is_empty() { &mut s.previous } else { &mut s.result });
                    *s = step;
                }
                None => next.steps.push(step),
            }
        }
        if next.steps.len() > MAX_STEPS {
            bail!("a plan can have at most {MAX_STEPS} steps");
        }
        for s in &next.steps {
            if let Some(d) = s.depends_on.iter().find(|d| next.get(d).is_none()) {
                bail!(
                    "step `{}` depends on `{d}`, which is neither in the plan nor in this call. Nothing was changed; \
                     send all the steps together. In the plan now: {}",
                    s.key,
                    self.keys()
                );
            }
        }
        next.check_cycles()?;
        next.lift_needless_limits();
        *self = next;
        Ok(())
    }

    fn check_cycles(&self) -> Result<()> {
        // Repeatedly set aside steps whose dependencies are all set aside.
        let mut clear: Vec<&str> = Vec::new();
        loop {
            let before = clear.len();
            for s in &self.steps {
                if !clear.contains(&s.key.as_str()) && s.depends_on.iter().all(|d| clear.contains(&d.as_str())) {
                    clear.push(&s.key);
                }
            }
            if clear.len() == self.steps.len() {
                return Ok(());
            }
            if clear.len() == before {
                let stuck: Vec<_> = self.steps.iter().map(|s| s.key.as_str()).filter(|k| !clear.contains(k)).collect();
                bail!("these steps depend on each other in a cycle: {}", stuck.join(", "));
            }
        }
    }

    /// Remove steps. Whatever depended on them inherits their dependencies, so
    /// the order of the remaining work is unchanged.
    pub fn remove(&mut self, keys: &[String]) -> Result<()> {
        if let Some(k) = keys.iter().find(|k| self.get(k).is_none()) {
            bail!("there is no step `{k}` to remove. Nothing was changed. In the plan now: {}", self.keys());
        }
        for key in keys {
            let Some(i) = self.steps.iter().position(|s| s.key == *key) else { continue };
            let gone = self.steps.remove(i);
            for s in self.steps.iter_mut().filter(|s| s.depends_on.contains(key)) {
                s.depends_on.retain(|d| d != key);
                for d in &gone.depends_on {
                    if !s.depends_on.contains(d) {
                        s.depends_on.push(d.clone());
                    }
                }
            }
        }
        Ok(())
    }

    pub fn finish(&mut self, key: &str, ok: bool, result: &str) -> Result<()> {
        let s = self.get_mut(key)?;
        s.status = if ok { Status::Done } else { Status::Failed };
        s.failures += u32::from(!ok);
        s.recheck = false;
        s.result = clip_head(result.trim(), MAX_RESULT);
        Ok(())
    }

    pub fn set_unverified(&mut self, key: &str, unverified: bool) {
        if let Ok(s) = self.get_mut(key) {
            s.unverified = unverified;
        }
    }

    /// Finished steps whose check was not run.
    pub fn unverified(&self) -> Vec<&str> {
        self.steps.iter().filter(|s| s.status == Status::Done && s.unverified).map(|s| s.key.as_str()).collect()
    }

    /// Once all steps are done, have checks run again that are out of date. Of
    /// several steps with the same check, the last one runs it.
    pub fn reopen(&mut self, is_outdated: impl Fn(&str) -> bool) {
        if !self.is_complete() {
            return;
        }
        let mut seen: Vec<String> = Vec::new();
        for s in self.steps.iter_mut().rev().filter(|s| !s.check.is_empty() && !s.unverified) {
            if !seen.contains(&s.check) && is_outdated(&s.check) {
                (s.status, s.recheck) = (Status::Pending, true);
            }
            seen.push(s.check.clone());
        }
    }

    /// Give the running step `key` one more path to change. If another running
    /// step has it, the error is that step's key.
    pub fn claim(&mut self, key: &str, path: &str) -> Result<(), String> {
        let Some(step) = self.get(key) else { return Ok(()) };
        let Reach::Files(own) = step.reach() else { return Ok(()) };
        if own.iter().any(|dir| within(path, dir)) {
            return Ok(());
        }
        let wanted = Reach::Files(vec![path.into()]);
        let mut others = self.steps.iter().filter(|s| s.key != key && s.status == Status::Active);
        if let Some(holder) = others.find(|s| s.reach().conflicts(&wanted)) {
            return Err(holder.key.clone());
        }
        self.get_mut(key).unwrap().files.push(path.into());
        Ok(())
    }

    /// Stop a running step and start it again when nobody else changes `path`.
    /// It gives up its paths meanwhile, so two steps cannot wait for each other.
    pub fn postpone(&mut self, key: &str, path: &str, report: &str) {
        if let Ok(s) = self.get_mut(key) {
            s.status = Status::Pending;
            s.files.push(path.into());
            s.previous = clip_head(report.trim(), MAX_RESULT);
        }
    }

    /// Why this plan would leave something behind: a failed step that nobody
    /// deals with, or the same work twice.
    pub fn leftovers(&self) -> Option<String> {
        if let Some(s) = self.steps.iter().find(|s| s.status == Status::Failed) {
            let again =
                if s.failures < MAX_FAILURES { "Give it again under its key with another task, or l" } else { "L" };
            let needed: Vec<_> =
                self.steps.iter().filter(|o| o.depends_on.contains(&s.key)).map(|o| o.key.as_str()).collect();
            let needed = if needed.is_empty() {
                String::new()
            } else {
                format!(
                    " These steps wait for it; if other work replaces it, give them again too: {}.",
                    needed.join(", ")
                )
            };
            return Some(format!(
                "the failed step `{}` would stay in the plan. {again}ist it in remove.{needed}",
                s.key
            ));
        }
        let open: Vec<_> = self.steps.iter().filter(|s| s.status != Status::Done).collect();
        let same = |a: &Step, b: &Step| a.description.trim().eq_ignore_ascii_case(b.description.trim());
        let twice = open.iter().enumerate().find_map(|(i, a)| Some((a, open[i + 1..].iter().find(|b| same(a, b))?)));
        twice.map(|(a, b)| format!("the steps `{}` and `{}` have the same task; keep one", a.key, b.key))
    }

    /// Unfinished, but nothing runs and nothing can start.
    pub fn is_stuck(&self) -> bool {
        !self.is_complete() && self.count(Status::Active) == 0 && !self.has_ready()
    }

    pub fn set_round(&mut self, key: &str, round: usize) {
        if let Ok(s) = self.get_mut(key) {
            s.round = round;
        }
    }

    /// Steps that were running when work was stopped, or xo exited, start over.
    pub fn reset_active(&mut self) {
        for s in self.steps.iter_mut().filter(|s| s.status == Status::Active) {
            s.status = Status::Pending;
        }
    }

    /// Steps whose dependencies are done.
    fn ready(&self) -> Vec<&Step> {
        let done = |d: &String| self.get(d).is_some_and(|d| d.status == Status::Done);
        self.steps.iter().filter(|s| s.status == Status::Pending && s.depends_on.iter().all(done)).collect()
    }

    pub fn has_ready(&self) -> bool {
        !self.ready().is_empty()
    }

    /// Mark steps as running and return them: those that are ready and do not
    /// conflict with what already runs, up to `limit` running at once.
    pub fn start_next(&mut self, limit: usize) -> Vec<Step> {
        let mut running: Vec<Reach> =
            self.steps.iter().filter(|s| s.status == Status::Active).map(Step::reach).collect();
        let mut chosen = Vec::new();
        // A step that has to wait also holds back later changes. Otherwise a
        // step that needs to run alone could wait forever.
        let mut waiting = false;
        for s in self.ready() {
            let reach = s.reach();
            let blocked = reach != Reach::Nothing && (waiting || running.iter().any(|r| r.conflicts(&reach)));
            if blocked {
                waiting = true;
            } else if running.len() < limit {
                running.push(reach);
                chosen.push(s.key.clone());
            }
        }
        for s in self.steps.iter_mut().filter(|s| chosen.contains(&s.key)) {
            s.status = Status::Active;
        }
        self.steps.iter().filter(|s| chosen.contains(&s.key)).cloned().collect()
    }

    /// One sentence on the state of the work.
    pub fn outlook(&self) -> String {
        let keys = |status| {
            let of: Vec<_> = self.steps.iter().filter(|s| s.status == status).map(|s| s.key.as_str()).collect();
            of.join(", ")
        };
        if self.is_empty() {
            "There is no plan.".into()
        } else if self.is_complete() {
            let open = self.unverified().join(", ");
            let open =
                if open.is_empty() { open } else { format!(" Not checked, so nobody knows if it works: {open}.") };
            format!("All steps are done.{open}")
        } else if self.count(Status::Active) > 0 {
            format!("Running: {}.", keys(Status::Active))
        } else if self.has_ready() {
            "Waiting to start.".into()
        } else {
            format!("Held up by failed steps: {}.", keys(Status::Failed))
        }
    }

    pub fn render(&self) -> String {
        let full = self.render_with(150);
        if full.len() <= MAX_RENDER { full } else { clip_head(&self.render_with(0), 2 * MAX_RENDER) }
    }

    fn render_with(&self, result_len: usize) -> String {
        let mut out = String::new();
        for s in &self.steps {
            let mark = match s.status {
                Status::Pending => ' ',
                Status::Active => '>',
                Status::Done => 'x',
                Status::Failed => '!',
            };
            out += &format!("[{mark}] {}: {}", s.key, s.title.lines().next().unwrap_or(""));
            if !s.depends_on.is_empty() {
                out += &format!(" (after {})", s.depends_on.join(", "));
            }
            if s.round > 1 {
                out += &format!(" (round {})", s.round);
            }
            if s.status == Status::Done && !s.check.is_empty() {
                out += if s.unverified { " (NOT CHECKED)" } else { " (check passed)" };
            }
            let result = s.result.lines().next().unwrap_or("");
            if result_len > 0 && !result.is_empty() {
                out += &format!(" -> {}", result.chars().take(result_len).collect::<String>());
            }
            out.push('\n');
        }
        out + &self.outlook()
    }

    /// The prompt for the worker that carries out `step`.
    pub fn worker_prompt(&self, step: &Step, request: &str) -> String {
        if step.whole && step.previous.is_empty() {
            return format!("{}\n{}", step.description, crate::prompt::WHOLE);
        }
        let mut out = format!(
            "The user's overall request, for context only:\n{}\n\n# Your step: {}\n{}\n",
            clip_head(request, 1500),
            step.key,
            step.description
        );
        match step.reach() {
            Reach::Nothing => out += "\nThis step only investigates; you cannot change anything.\n",
            Reach::Files(f) => {
                out += &format!(
                    "\nThis step is about: {}. Others are editing other files at the same time, so you have no shell. If \
                     your task needs a change in another file, just make it; you are told if someone else has that file.\n",
                    f.join(", ")
                )
            }
            Reach::Everything => {}
        }
        if !step.check.is_empty() {
            out += &format!(
                "\nThe step is done when this command succeeds. It is run for you after your report:\n{}\n",
                step.check
            );
        }
        if step.recheck {
            out += &format!(
                "\n# What happened since\n{}\n\nFind out why. If a later change broke this step by accident, repair it. If the \
                 change was made on purpose and the check no longer fits, do not undo it: start your report with FAILED and \
                 say so.\n",
                step.previous
            );
        } else if !step.previous.is_empty() {
            out += &format!(
                "\n# An earlier attempt at this step\nIt did not finish, and unless it says otherwise, its changes are still in the files. Do not \
                 repeat what did not work.\n{}\n",
                step.previous
            );
        }
        for d in step.depends_on.iter().filter_map(|d| self.get(d)) {
            out += &format!("\n# Result of the earlier step `{}` ({})\n{}\n", d.key, d.title, d.result);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(key: &str, deps: &[&str]) -> Step {
        let depends_on = deps.iter().map(|d| d.to_string()).collect();
        Step { key: key.into(), title: key.into(), depends_on, ..Default::default() }
    }

    fn reader(key: &str, deps: &[&str]) -> Step {
        Step { read_only: true, ..step(key, deps) }
    }

    fn editor(key: &str, files: &[&str]) -> Step {
        Step { files: files.iter().map(|f| f.to_string()).collect(), ..step(key, &[]) }
    }

    fn plan(steps: Vec<Step>) -> Plan {
        let mut p = Plan::default();
        p.add(steps).unwrap();
        p
    }

    fn start(p: &mut Plan, limit: usize) -> Vec<String> {
        p.start_next(limit).into_iter().map(|s| s.key).collect()
    }

    #[test]
    fn many_dependencies_do_not_take_forever() {
        // Every step waits for all steps before it, as small models like to write it.
        let keys: Vec<String> = (0..MAX_STEPS).map(|i| format!("s{i}")).collect();
        let deps = |i: usize| keys[..i].iter().map(String::as_str).collect::<Vec<_>>();
        let started = std::time::Instant::now();
        let p = plan((0..keys.len()).map(|i| step(&keys[i], &deps(i))).collect());
        assert!(p.precedes("s0", "s39") && !p.precedes("s39", "s0"));
        assert!(started.elapsed().as_secs() < 2);
    }

    #[test]
    fn steps_start_as_soon_as_their_own_dependencies_finish() {
        let mut p = plan(vec![reader("slow", &[]), reader("quick", &[]), reader("next", &["quick"])]);
        assert_eq!(start(&mut p, 9), ["slow", "quick"]);
        p.finish("quick", true, "found it").unwrap();
        assert_eq!(start(&mut p, 9), ["next"], "does not wait for slow");
        assert!(p.worker_prompt(p.get("next").unwrap(), "r").contains("found it"));
    }

    #[test]
    fn only_steps_that_cannot_collide_run_together() {
        let mut p = plan(vec![
            editor("api", &["src/api"]),
            editor("ui", &["src/ui.rs"]),
            editor("api2", &["src/api/users.rs"]),
            reader("look", &[]),
        ]);
        assert_eq!(start(&mut p, 9), ["api", "ui", "look"]);
        p.finish("api", true, "").unwrap();
        assert_eq!(start(&mut p, 9), ["api2"]);

        let mut p = plan(vec![editor("a", &["a"]), step("build", &[]), editor("b", &["b"]), reader("look", &[])]);
        assert_eq!(start(&mut p, 9), ["a", "look"], "b must not overtake build");
        p.finish("a", true, "").unwrap();
        assert_eq!(start(&mut p, 9), ["build"]);
        assert!(start(&mut p, 9).is_empty());
        p.finish("build", true, "").unwrap();
        assert_eq!(start(&mut p, 9), ["b"]);
    }

    #[test]
    fn respects_the_limit() {
        let mut p = plan((0..5).map(|i| reader(&i.to_string(), &[])).collect());
        assert_eq!(start(&mut p, 2), ["0", "1"]);
        assert!(start(&mut p, 2).is_empty());
        p.reset_active();
        assert_eq!(start(&mut p, 1), ["0"]);
    }

    #[test]
    fn failures_block_until_revised_and_are_limited() {
        let mut p = plan(vec![step("a", &[]), step("b", &["a"])]);
        for _ in 0..MAX_FAILURES {
            assert_eq!(start(&mut p, 9), ["a"]);
            p.finish("a", false, "oops").unwrap();
            assert!(start(&mut p, 9).is_empty() && p.outlook().contains("failed steps: a"));
            let _ = p.add(vec![step("a", &[])]);
        }
        assert!(p.add(vec![step("a", &[])]).unwrap_err().to_string().contains("another approach"));
    }

    #[test]
    fn bad_changes_leave_the_plan_untouched() {
        let mut p = plan(vec![step("a", &[])]);
        let before = p.clone();
        assert!(p.add(vec![step("b", &["nope"])]).is_err());
        assert!(p.add(vec![step("a", &["b"]), step("b", &["a"])]).unwrap_err().to_string().contains("cycle"));
        assert!(p.remove(&["a".into(), "nope".into()]).is_err());
        assert_eq!(p, before);
        start(&mut p, 1);
        assert!(p.add(vec![step("a", &[])]).unwrap_err().to_string().contains("running"));
    }

    #[test]
    fn finished_plans_make_way_for_new_work() {
        let mut p = plan(vec![step("a", &[])]);
        p.finish("a", true, "").unwrap();
        p.add(vec![step("b", &["a"])]).unwrap();
        assert!(p.get("a").is_some(), "kept while something builds on it");
        p.finish("b", true, "").unwrap();
        p.add(vec![step("a", &[])]).unwrap();
        assert!(p.get("b").is_none() && !p.is_complete());
    }

    #[test]
    fn removing_a_step_keeps_the_order() {
        let mut p = plan(vec![step("a", &[]), step("b", &["a"]), step("c", &["b"])]);
        p.remove(&["b".into()]).unwrap();
        assert_eq!(p.get("c").unwrap().depends_on, ["a"]);
    }

    #[test]
    fn running_steps_can_claim_free_files() {
        let mut p = plan(vec![editor("a", &["a"]), editor("b", &["b"]), editor("c", &["c"])]);
        assert_eq!(start(&mut p, 2), ["a", "b"]);
        assert_eq!(p.claim("a", "a/x.rs"), Ok(()));
        assert_eq!(p.claim("a", "c"), Ok(()), "c does not run yet");
        assert_eq!(p.claim("b", "c/y"), Err("a".into()));
        assert_eq!(p.claim("a", "b"), Err("b".into()));
        // Both want what the other has. One steps back, so the other can go on.
        p.postpone("a", "b", "half done");
        assert_eq!(p.claim("b", "a"), Ok(()));
        assert!(start(&mut p, 9).is_empty(), "everything a and c want is taken");
        p.finish("b", true, "").unwrap();
        assert_eq!(start(&mut p, 9), ["a"]);
        assert!(p.worker_prompt(p.get("a").unwrap(), "r").contains("half done"));
        p.finish("a", true, "").unwrap();
        assert_eq!(start(&mut p, 9), ["c"]);
    }

    #[test]
    fn outdated_checks_run_again() {
        let checked = |key: &str, check: &str| Step { check: check.into(), ..step(key, &[]) };
        let mut p =
            plan(vec![checked("a", "test"), checked("b", "test"), checked("c", "lint"), checked("d", "skipped")]);
        p.reopen(|_| true);
        assert!(p.get("b").is_some_and(|s| !s.recheck), "only when everything is done");
        ["a", "b", "c", "d"].iter().for_each(|k| p.finish(k, true, "fine").unwrap());
        p.set_unverified("d", true);
        assert!(p.render().contains("a: a (check passed)") && p.render().contains("d: d (NOT CHECKED)"));
        assert!(p.outlook().contains("Not checked, so nobody knows if it works: d"));
        p.reopen(|check| check != "lint");
        assert_eq!(start(&mut p, 9), ["b"]);
        p.finish("b", true, "fine").unwrap();
        assert!(p.is_complete() && !p.get("b").unwrap().recheck);
    }

    #[test]
    fn names_what_would_be_left_behind() {
        let task = |key: &str, after: &[&str]| Step { description: format!("do {key}"), ..step(key, after) };
        let mut p = plan(vec![task("a", &[]), task("b", &["a"])]);
        assert_eq!(p.leftovers(), None);
        p.finish("a", false, "oops").unwrap();
        assert!(p.is_stuck());
        p.add(vec![task("c", &[])]).unwrap();
        let problem = p.leftovers().unwrap();
        assert!(problem.contains("failed step `a`") && problem.contains("give them again too: b"), "{problem}");
        p.remove(&["a".into()]).unwrap();
        assert_eq!(p.leftovers(), None);
        p.add(vec![Step { description: "Do c ".into(), ..step("d", &[]) }]).unwrap();
        assert!(p.leftovers().unwrap().contains("same task"));
    }

    #[test]
    fn rendering_is_bounded() {
        let long = |i: usize| Step { title: "t".repeat(400), ..step(&format!("s{i}"), &[]) };
        assert!(plan((0..MAX_STEPS).map(long).collect()).render().len() < 2 * MAX_RENDER + 100);
    }

    #[test]
    fn file_limits_only_apply_beside_other_changes() {
        let step = |key: &str, after: &[&str], read_only: bool| Step {
            key: key.into(),
            depends_on: after.iter().map(|s| s.to_string()).collect(),
            files: vec![format!("{key}.rs")],
            read_only,
            ..Default::default()
        };
        let mut p = Plan::default();
        p.add(vec![step("look", &[], true), step("fix", &["look"], false), step("test", &["fix"], false)]).unwrap();
        assert!(p.get("fix").unwrap().files.is_empty() && p.get("test").unwrap().files.is_empty());
        let mut p = Plan::default();
        p.add(vec![step("a", &[], false), step("b", &[], false), step("test", &["a", "b"], false)]).unwrap();
        assert!(p.get("a").unwrap().files == ["a.rs"] && p.get("b").unwrap().files == ["b.rs"]);
        assert!(p.get("test").unwrap().files.is_empty());
    }
}
