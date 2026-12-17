//! What the requests of a model that arrive together read once: the head of a prompt (the
//! system prompt and tools) or a whole prompt that several of them start with.
//!
//! The sessions of a model ([`crate::engine::EnginePool`]) each read their request's prompt,
//! one after the other. Requests that come together with the same system prompt (agents
//! started at once, a batch of questions over one document) each read it again: the session
//! that holds it is busy with the first of them, and a prompt cache on disk has it only for
//! the models whose snapshots are written at a prompt's cuts, once the first one is through.
//! Here a request says what it is about to read before it waits for the model's turn
//! ([`PromptShare::wait`]); a session that has read its prompt up to a cut
//! ([`crate::generate::prompt_cuts`]) that another waiting request's prompt starts with keeps
//! its state there in memory ([`PromptShare::publish`]: the session's snapshot, as the prompt
//! cache writes it), and that request restores it instead of reading the tokens
//! ([`PromptShare::states`]). The state goes when no waiting request starts with it.
//!
//! What a request restores is what it would have computed: a state is taken only up to a cut
//! of the request's own prompt that the state was read to in the same passes (the rule of
//! `prompt_reuse=exact`, the one a snapshot of the prompt cache is taken by), so a reply does
//! not depend on whether the request came alone.

use std::sync::{Arc, Mutex};

/// A session's state at a cut of its prompt, for the requests that start with the same tokens.
pub struct State {
    /// What it is a state of (the engine's prompt-cache fingerprint: the model, its options,
    /// the adapter).
    pub model: String,
    /// The tokens read.
    pub tokens: Vec<u32>,
    /// The soft tokens among them ([`crate::snapshot::MediaMarks`]).
    pub media: crate::snapshot::MediaMarks,
    /// Where the passes that read them ended, and the renderings behind the cuts.
    pub passes: Vec<usize>,
    pub pass_keys: Vec<(usize, u64)>,
    /// The session's snapshot ([`crate::snapshot::SnapWriter`]).
    pub bytes: Arc<[u8]>,
}

struct Waiting {
    key: u64,
    /// The request in its model's group ([`crate::batch::member_id`]).
    member: Option<u64>,
    model: String,
    ids: Arc<[u32]>,
}

#[derive(Default)]
struct St {
    waiting: Vec<Waiting>,
    states: Vec<Arc<State>>,
    next: u64,
    /// States published and restored, for tests and the trace.
    published: u64,
    restored: u64,
}

/// The states the sessions of one model keep for each other's waiting requests.
#[derive(Default)]
pub struct PromptShare {
    st: Mutex<St>,
}

/// A request's entry among the waiting ones ([`PromptShare::wait`]); dropping it removes the
/// request, and the states no other waiting request starts with.
pub struct Ticket<'a> {
    share: &'a PromptShare,
    key: u64,
}

impl Drop for Ticket<'_> {
    fn drop(&mut self) {
        let mut st = self.share.lock();
        st.waiting.retain(|w| w.key != self.key);
        let St { waiting, states, .. } = &mut *st;
        states.retain(|s| {
            waiting
                .iter()
                .any(|w| w.model == s.model && w.ids.len() > s.tokens.len() && w.ids.starts_with(&s.tokens))
        });
    }
}

impl PromptShare {
    fn lock(&self) -> std::sync::MutexGuard<'_, St> {
        self.st.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// A request of `model` (a fingerprint) is about to read the prompt `ids`, as `member` of
    /// its group: until the ticket drops (the prompt is in its session), sessions that read
    /// what it starts with keep it for it.
    pub fn wait(&self, model: &str, ids: &[u32], member: Option<u64>) -> Ticket<'_> {
        let mut st = self.lock();
        st.next += 1;
        let key = st.next;
        st.waiting.push(Waiting {
            key,
            member,
            model: model.to_string(),
            ids: ids.into(),
        });
        Ticket { share: self, key }
    }

    /// The other waiting requests of `model` whose prompts start with the `at` first tokens of
    /// `ids` and go on after them, when no state of those tokens is kept yet: their group
    /// members and the tokens each has left after `at` (empty: nothing to keep a state for).
    ///
    /// `more`: the reader goes on to a later cut of `ids`. The requests of the very same
    /// prompt are then left out, they take the state of that cut (the same prompt has the
    /// same cuts): a state kept at each cut for them was a copy for nothing (163 MB and 98 ms
    /// at the system prompt's end of Qwen3.8-27B on a DGX Spark, with 7 requests of one prompt).
    pub fn wanted(&self, me: &Ticket<'_>, model: &str, ids: &[u32], at: usize, more: bool) -> Vec<(Option<u64>, usize)> {
        let st = self.lock();
        let head = &ids[..at];
        if st.states.iter().any(|s| s.model == model && s.tokens == head) {
            return Vec::new();
        }
        st.waiting
            .iter()
            .filter(|w| w.key != me.key && w.model == model && w.ids.len() > at && w.ids.starts_with(head))
            .filter(|w| !(more && *w.ids == *ids))
            .map(|w| (w.member, w.ids.len() - at))
            .collect()
    }

    /// Requests waiting now.
    pub fn waiting(&self) -> usize {
        self.lock().waiting.len()
    }

    /// Bytes of the states kept now.
    pub fn bytes(&self) -> usize {
        self.lock().states.iter().map(|s| s.bytes.len()).sum()
    }

    /// Keeps `state` for the waiting requests that start with its tokens.
    pub fn publish(&self, state: State) {
        let mut st = self.lock();
        st.published += 1;
        st.states.push(Arc::new(state));
    }

    /// The states of `model` kept now.
    pub fn states(&self, model: &str) -> Vec<Arc<State>> {
        self.lock().states.iter().filter(|s| s.model == model).cloned().collect()
    }

    /// A request restored a state.
    pub fn restored(&self) {
        self.lock().restored += 1;
    }

    /// States kept and states restored since the model was loaded.
    pub fn counts(&self) -> (u64, u64) {
        let st = self.lock();
        (st.published, st.restored)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(model: &str, tokens: &[u32]) -> State {
        State {
            model: model.into(),
            tokens: tokens.to_vec(),
            media: Default::default(),
            passes: vec![tokens.len()],
            pass_keys: Vec::new(),
            bytes: Arc::from(&[0u8; 4][..]),
        }
    }

    #[test]
    fn a_state_is_wanted_by_the_requests_that_start_with_it_and_goes_with_them() {
        let share = PromptShare::default();
        let a = share.wait("m", &[1, 2, 3, 4], Some(1));
        // (Alone: nobody to keep a state for.)
        assert!(share.wanted(&a, "m", &[1, 2, 3, 4], 2, false).is_empty());
        let b = share.wait("m", &[1, 2, 3, 9, 9], Some(2));
        let c = share.wait("m", &[1, 2], Some(3));
        let d = share.wait("other", &[1, 2, 3, 4], Some(4));
        // b goes on after [1, 2] and after [1, 2, 3]; c ends at [1, 2]; d is another model's.
        assert_eq!(share.wanted(&a, "m", &[1, 2, 3, 4], 2, true), vec![(Some(2), 3)]);
        assert_eq!(share.wanted(&a, "m", &[1, 2, 3, 4], 3, false), vec![(Some(2), 2)]);
        assert!(share.wanted(&a, "m", &[1, 2, 3, 4], 4, false).is_empty());
        // A request of the same prompt waits for the reader's last cut.
        let e = share.wait("m", &[1, 2, 3, 4], Some(5));
        assert_eq!(share.wanted(&a, "m", &[1, 2, 3, 4], 2, true), vec![(Some(2), 3)]);
        assert_eq!(share.wanted(&a, "m", &[1, 2, 3, 4], 3, false), vec![(Some(2), 2), (Some(5), 1)]);
        drop(e);
        share.publish(state("m", &[1, 2]));
        // (Kept once.)
        assert!(share.wanted(&a, "m", &[1, 2, 3, 4], 2, false).is_empty());
        assert_eq!(share.states("m").len(), 1);
        assert_eq!(share.states("other").len(), 0);
        assert_eq!(share.bytes(), 4);
        // The reader leaves: b still starts with the state.
        drop(a);
        assert_eq!(share.states("m").len(), 1);
        drop(c);
        drop(d);
        assert_eq!(share.states("m").len(), 1);
        // The last request that starts with it has read its prompt: the state goes.
        drop(b);
        assert_eq!(share.states("m").len(), 0);
        assert_eq!(share.counts(), (1, 0));
    }
}
