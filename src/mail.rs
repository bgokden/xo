//! Messages between agents, and knowing when everyone is done.
use std::collections::VecDeque;
use std::sync::Arc;
use tokio::sync::{mpsc, watch};

/// Counts work in progress: unhandled messages, busy agents, running steps.
#[derive(Clone)]
pub struct Activity(Arc<watch::Sender<usize>>);

/// Work in progress for as long as it exists.
pub struct Busy(Activity);

/// Suspends one `Busy` for as long as it exists.
pub struct Waiting(Activity);

impl Default for Activity {
    fn default() -> Self {
        Self(Arc::new(watch::Sender::new(0)))
    }
}

impl Activity {
    pub fn start(&self) -> Busy {
        self.0.send_modify(|n| *n += 1);
        Busy(self.clone())
    }

    /// Someone counted as busy is only waiting for others.
    pub fn wait(&self) -> Waiting {
        self.0.send_modify(|n| *n -= 1);
        Waiting(self.clone())
    }

    /// Wait until nobody has anything left to do.
    pub async fn settled(&self) {
        // The sender lives in `self`, so the channel cannot close.
        let _ = self.0.subscribe().wait_for(|n| *n == 0).await;
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        self.0.0.send_modify(|n| *n += 1);
    }
}

impl Drop for Busy {
    fn drop(&mut self) {
        self.0.0.send_modify(|n| *n -= 1);
    }
}

struct Mail {
    text: String,
    busy: Busy,
}

/// The address of an agent.
#[derive(Clone)]
pub struct Outbox {
    tx: mpsc::UnboundedSender<Mail>,
    activity: Activity,
}

impl Outbox {
    pub fn send(&self, text: impl Into<String>) {
        // Only fails while shutting down, when nobody needs the message.
        let _ = self.tx.send(Mail { text: text.into(), busy: self.activity.start() });
    }
}

pub struct Inbox {
    rx: mpsc::UnboundedReceiver<Mail>,
    peeked: VecDeque<Mail>,
    /// Messages being handled count as activity until `done`.
    handling: Vec<Busy>,
}

pub fn channel(activity: &Activity) -> (Outbox, Inbox) {
    let (tx, rx) = mpsc::unbounded_channel();
    (Outbox { tx, activity: activity.clone() }, Inbox { rx, peeked: VecDeque::new(), handling: vec![] })
}

impl Inbox {
    fn accept(&mut self, m: Mail) -> String {
        self.handling.push(m.busy);
        m.text
    }

    /// Wait for a message. None when nobody can send any more.
    pub async fn next(&mut self) -> Option<String> {
        let m = match self.peeked.pop_front() {
            Some(m) => m,
            None => self.rx.recv().await?,
        };
        Some(self.accept(m))
    }

    pub fn try_next(&mut self) -> Option<String> {
        let m = self.peeked.pop_front().or_else(|| self.rx.try_recv().ok())?;
        Some(self.accept(m))
    }

    pub fn has_next(&mut self) -> bool {
        self.look();
        !self.peeked.is_empty()
    }

    fn look(&mut self) {
        self.peeked.extend(std::iter::from_fn(|| self.rx.try_recv().ok()));
    }

    /// Whether this message has arrived but nobody has read it yet.
    pub fn is_waiting(&mut self, text: &str) -> bool {
        self.look();
        self.peeked.iter().any(|m| m.text == text)
    }

    /// Everything received so far has been dealt with.
    pub fn done(&mut self) {
        self.handling.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn settles_only_when_mail_is_handled() {
        let activity = Activity::default();
        let (tx, mut rx) = channel(&activity);
        activity.settled().await;
        tx.send("a");
        tx.send("b");
        assert_eq!(rx.next().await.unwrap(), "a");
        assert!(rx.has_next());
        assert_eq!(rx.try_next().unwrap(), "b");
        let pending = tokio::time::timeout(std::time::Duration::from_millis(20), activity.settled());
        assert!(pending.await.is_err());
        rx.done();
        activity.settled().await;
    }
}
