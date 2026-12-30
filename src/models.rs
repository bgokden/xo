//! Which model does which job.
//!
//! Each role has an ordered list of candidates, possibly on different backends.
//! The first one that works is used. Backends are only contacted when needed,
//! so one that is down does not get in the way of the others.
use crate::config::Config;
use crate::target::{Candidate, Target};
use anyhow::{Context, Result};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    /// Stands in for every role without its own list.
    Main,
    /// Talks to the user.
    Interface,
    /// Plans and handles problems.
    Manager,
    /// Carries out steps.
    Worker,
    /// Gets small steps first; the worker model takes over if it struggles.
    Light,
    /// Compares finished work with the user's words.
    Reviewer,
    /// Folds old messages into the summary. Unset means the agent's own model.
    Summary,
}

impl Role {
    pub const ALL: [Role; 7] =
        [Role::Main, Role::Interface, Role::Manager, Role::Worker, Role::Light, Role::Reviewer, Role::Summary];
}

#[derive(Clone)]
pub struct Models {
    cfg: Config,
    roles: HashMap<Role, Vec<Candidate>>,
    resolved: HashMap<Candidate, Target>,
}

impl Models {
    pub fn new(cfg: Config) -> Result<Self> {
        let m = &cfg.models;
        let lists = [&m.main, &m.interface, &m.manager, &m.worker, &m.light, &m.reviewer, &m.summary];
        let mut roles = HashMap::new();
        for (role, list) in Role::ALL.into_iter().zip(lists) {
            let parsed = list.iter().map(|s| Candidate::parse(&cfg, s)).collect::<Result<Vec<_>>>();
            roles.insert(role, parsed.with_context(|| format!("in [models], {role:?}"))?);
        }
        if roles[&Role::Main].is_empty() {
            let only = Candidate { backend: cfg.backend.clone(), model: cfg.model.clone() };
            cfg.backend(&only.backend)?;
            roles.insert(Role::Main, vec![only]);
        }
        Ok(Self { cfg, roles, resolved: HashMap::new() })
    }

    pub fn candidates(&self, role: Role) -> &[Candidate] {
        let own = &self.roles[&role];
        match role {
            _ if !own.is_empty() => own,
            Role::Main | Role::Summary => own,
            Role::Light | Role::Reviewer => self.candidates(Role::Worker),
            _ => &self.roles[&Role::Main],
        }
    }

    /// The first choice for each role: what the user deliberately configured,
    /// as opposed to a fallback that xo picks when something fails.
    pub fn first_choices(&self) -> Vec<Candidate> {
        self.roles.values().filter_map(|list| list.first().cloned()).collect()
    }

    /// Use `candidate` for everything.
    pub fn use_only(&mut self, candidate: Candidate) {
        self.roles.values_mut().for_each(Vec::clear);
        self.roles.insert(Role::Main, vec![candidate]);
    }

    pub fn is_hosted(&self, c: &Candidate) -> bool {
        c.is_hosted(&self.cfg)
    }

    /// Look the model up on its backend, once.
    pub async fn resolve(&mut self, c: &Candidate) -> Result<Target> {
        if let Some(t) = self.resolved.get(c) {
            return Ok(t.clone());
        }
        let target = Target::resolve(&self.cfg, c).await?;
        self.resolved.insert(c.clone(), target.clone());
        Ok(target)
    }

    pub fn set_think(&mut self, on: bool) {
        self.cfg.think = on;
        for t in self.resolved.values_mut() {
            t.think = t.think.map(|_| on);
        }
    }

    #[cfg(test)]
    pub fn add_for_test(&mut self, role: Role, t: Target) {
        let c = Candidate { backend: t.backend.clone(), model: Some(t.model.clone()) };
        self.roles.entry(role).or_default().push(c.clone());
        self.resolved.insert(c, t);
    }

    #[cfg(test)]
    pub fn for_test(cfg: Config, targets: Vec<(Role, Target)>) -> Self {
        let mut roles: HashMap<_, _> = Role::ALL.into_iter().map(|r| (r, vec![])).collect();
        let mut resolved = HashMap::new();
        for (role, t) in targets {
            let c = Candidate { backend: t.backend.clone(), model: Some(t.model.clone()) };
            roles.get_mut(&role).unwrap().push(c.clone());
            resolved.insert(c, t);
        }
        Self { cfg, roles, resolved }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roles_come_from_config_with_defaults() {
        let cfg = |s: &str| toml::from_str::<Config>(s).unwrap();
        let m = Models::new(cfg("model = 'x'")).unwrap();
        assert_eq!(m.candidates(Role::Main)[0].to_string(), "ollama/x");
        assert_eq!(m.candidates(Role::Manager), m.candidates(Role::Main));
        assert!(m.candidates(Role::Summary).is_empty());
        let mut m = Models::new(cfg("[models]\nmain = ['ollama/a', 'ollama/b']\nworker = 'ollama/c'")).unwrap();
        assert_eq!(m.candidates(Role::Interface).len(), 2);
        assert_eq!(m.candidates(Role::Light), m.candidates(Role::Worker));
        assert_eq!(m.candidates(Role::Reviewer), m.candidates(Role::Worker));
        let one = m.candidates(Role::Worker)[0].clone();
        m.use_only(one.clone());
        assert_eq!(m.candidates(Role::Interface), [one]);
        assert!(Models::new(cfg("[models]\nmain = 'nowhere/a'")).is_err());
    }
}
