//! One agent that does everything itself, to compare the team with.
use crate::agent::{Agent, Outcome};
use crate::memory::Memory;
use crate::models::Role;
use crate::prompt;
use crate::session::Session;
use crate::team::Setup;
use crate::ui::{AgentUi, Voice};

/// As many model calls as the largest step of a plan.
const MAX_STEPS: usize = 60;

/// Returns whether the agent came to an end by itself.
pub async fn run(setup: Setup, session: Session, memory: Memory, request: &str) -> bool {
    let mut ui = AgentUi::new(setup.screen.clone(), Voice::Interface);
    let mut agent = Agent {
        shared: setup.shared,
        role: Role::Worker,
        target: setup.target,
        system: format!("{}{}{}", prompt::SOLO, prompt::CODING, setup.context),
        tools: setup.tools,
        ctx: setup.ctx,
        session,
        memory,
        density: 1.0,
        max_steps: MAX_STEPS,
        work: Default::default(),
        turn_over: false,
        inbox: None,
        pinned: None,
    };
    let problem = match agent.run(request, &mut ui).await {
        Ok(Outcome::Answer(_)) => None,
        Ok(Outcome::Stopped(why)) => Some(why),
        Err(e) => Some(format!("{e:#}")),
    };
    ui.flush();
    problem.iter().for_each(|p| ui.error(p));
    problem.is_none()
}
