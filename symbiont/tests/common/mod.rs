// SPDX-License-Identifier: MPL-2.0
//! Shared agent test doubles for the integration tests.
//!
//! [`ScriptedAgent`] replays a fixed sequence of [`Turn`]s and records the
//! exact prompt and chat-history length it receives on every call, so each
//! test can assert on the precise feedback the runtime generated.
//!
//! [`RoutedAgent`] instead answers based on what the prompt *contains*. Batch
//! lanes run concurrently and finish in nondeterministic order, so a FIFO
//! script cannot address a particular lane — routing on prompt content can.
#![allow(
    dead_code,
    reason = "Each integration test binary only uses a subset of these helpers"
)]

use std::{
    collections::VecDeque,
    future::Future,
    pin::Pin,
    sync::Mutex,
};

use rig_agent::completion::PromptError;
use rig_core::{
    completion::Usage,
    message::Message,
};
use symbiont::{
    AgentRun,
    CompletionCall,
    EvolutionAgent,
    PartialRun,
    RunError,
};

/// What a [`Turn::WithTools`] runs inside the agent run: the tool calls the
/// model would make, ending in the text of its reply.
pub(crate) type ToolTurn = Box<dyn FnOnce() -> Pin<Box<dyn Future<Output = String> + Send>> + Send>;

/// A single scripted agent turn.
#[expect(
    clippy::large_enum_variant,
    reason = "a script holds a handful of turns; rig's error keeps the provider's whole reply"
)]
pub(crate) enum Turn {
    /// Respond with this canned assistant text.
    Reply(String),
    /// Call tools inside the run, as rig would between two requests, and
    /// respond with the text the closure returns. The closure runs on the
    /// run's task, which is where the revision tools find their lane.
    WithTools(ToolTurn),
    /// Respond with this canned assistant text and this token usage.
    ReplyWithUsage(String, Usage),
    /// Fail the run with this error.
    Fail(PromptError),
    /// Fail the run with this error after it produced this much: the shape
    /// of a real agent whose request died on a later tool turn.
    FailAfter(PromptError, PartialRun),
}

impl Turn {
    /// Convenience constructor for a canned reply.
    pub(crate) fn reply(text: &str) -> Self {
        Self::Reply(text.to_string())
    }

    /// Convenience constructor for a canned reply with explicit token usage.
    pub(crate) fn reply_with_usage(text: &str, usage: Usage) -> Self {
        Self::ReplyWithUsage(text.to_string(), usage)
    }

    /// Convenience constructor for a turn that calls tools before it replies.
    pub(crate) fn with_tools<F, Fut>(f: F) -> Self
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = String> + Send + 'static,
    {
        Self::WithTools(Box::new(move || Box::pin(f())))
    }
}

/// Deterministic [`EvolutionAgent`] test double.
///
/// Pops one scripted [`Turn`] per [`EvolutionAgent::run`] call. Panics if the
/// runtime asks for more turns than were scripted, so a misbehaving retry
/// loop fails the test loudly instead of looping forever.
pub(crate) struct ScriptedAgent {
    /// Remaining scripted turns.
    script: Mutex<VecDeque<Turn>>,
    /// Prompts received, in call order.
    prompts: Mutex<Vec<String>>,
    /// Chat-history length received on each call, in call order.
    history_lens: Mutex<Vec<usize>>,
    /// Full chat history received on each call, in call order.
    histories: Mutex<Vec<Vec<Message>>>,
    /// Whether each call allowed tools (`run`) or not (`run_without_tools`),
    /// in call order.
    tools_allowed: Mutex<Vec<bool>>,
}

impl ScriptedAgent {
    /// Create an agent that replays `turns` in order.
    pub(crate) fn new(turns: impl IntoIterator<Item = Turn>) -> Self {
        Self {
            script: Mutex::new(VecDeque::from_iter(turns)),
            prompts: Mutex::new(Vec::new()),
            history_lens: Mutex::new(Vec::new()),
            histories: Mutex::new(Vec::new()),
            tools_allowed: Mutex::new(Vec::new()),
        }
    }

    /// Whether call `idx` (0-based) came through `run` (`true`) or
    /// `run_without_tools` (`false`).
    pub(crate) fn tools_allowed(&self, idx: usize) -> bool {
        self.tools_allowed.lock().expect("Mutex is not poisoned")[idx]
    }

    async fn scripted(
        &self,
        prompt: &str,
        history: Vec<Message>,
        tools: bool,
    ) -> Result<AgentRun, RunError> {
        self.tools_allowed
            .lock()
            .expect("Mutex is not poisoned")
            .push(tools);
        self.prompts
            .lock()
            .expect("Mutex is not poisoned")
            .push(prompt.to_string());
        self.history_lens
            .lock()
            .expect("Mutex is not poisoned")
            .push(history.len());
        self.histories
            .lock()
            .expect("Mutex is not poisoned")
            .push(history.clone());

        let turn = self
            .script
            .lock()
            .expect("Mutex is not poisoned")
            .pop_front()
            .expect("ScriptedAgent ran out of scripted turns — unexpected extra retry");

        let (text, usage) = match turn {
            Turn::Reply(text) => (text, Usage::new()),
            Turn::WithTools(f) => (f().await, Usage::new()),
            Turn::ReplyWithUsage(text, usage) => (text, usage),
            Turn::Fail(err) => return Err(err.into()),
            Turn::FailAfter(error, partial) => {
                return Err(RunError {
                    error: Box::new(error),
                    partial: Some(Box::new(partial)),
                });
            }
        };
        let new_messages = vec![Message::user(prompt), Message::assistant(text.as_str())];
        Ok(AgentRun {
            output: text,
            new_messages,
            usage,
            completion_calls: vec![CompletionCall::new(0, usage, serde_json::Value::Null)],
            timings: symbiont::RunTimings::default(),
        })
    }

    /// Number of times the runtime invoked this agent.
    pub(crate) fn calls(&self) -> usize {
        self.prompts.lock().expect("Mutex is not poisoned").len()
    }

    /// The prompt received on call `idx` (0-based).
    pub(crate) fn prompt(&self, idx: usize) -> String {
        self.prompts.lock().expect("Mutex is not poisoned")[idx].clone()
    }

    /// The chat-history length received on call `idx` (0-based).
    pub(crate) fn history_len(&self, idx: usize) -> usize {
        self.history_lens.lock().expect("Mutex is not poisoned")[idx]
    }

    /// The full chat history received on call `idx` (0-based).
    pub(crate) fn history(&self, idx: usize) -> Vec<Message> {
        self.histories.lock().expect("Mutex is not poisoned")[idx].clone()
    }
}

impl EvolutionAgent for ScriptedAgent {
    async fn run(&self, prompt: &str, history: Vec<Message>) -> Result<AgentRun, RunError> {
        self.scripted(prompt, history, true).await
    }

    async fn run_without_tools(
        &self,
        prompt: &str,
        history: Vec<Message>,
    ) -> Result<AgentRun, RunError> {
        self.scripted(prompt, history, false).await
    }

    fn system_prompt(&self) -> String {
        String::new()
    }

    fn provider(&self) -> &str {
        "scripted"
    }

    fn model(&self) -> &str {
        "model"
    }
}

/// An [`EvolutionAgent`] that answers by matching the prompt against a routing
/// table, rather than by position in a script.
///
/// Concurrent batch lanes interleave their calls in nondeterministic order, so
/// "the n-th call" is not a stable way to address a lane. Each route is a
/// `(needle, reply)` pair: the first route whose `needle` appears in the prompt
/// wins. A lane can therefore be given a deterministic answer no matter when it
/// happens to run.
///
/// Replies are consumed in order per route, so a route can hand out a broken
/// answer first and a good one on the retry.
///
/// Note that the runtime's correction prompts replace the base prompt rather
/// than extending it, so a lane's retries no longer carry its distinguishing
/// hint. Give such a lane the [`ANY_PROMPT`] catch-all route, placed last.
pub(crate) struct RoutedAgent {
    /// Routing table: prompt needle -> remaining replies for that route.
    routes: Mutex<Vec<(String, VecDeque<String>)>>,
    /// Prompts received, in call order.
    prompts: Mutex<Vec<String>>,
}

/// Needle that matches every prompt: every string contains the empty string.
/// Use it as the last route of a [`RoutedAgent`] to catch retries, whose
/// correction prompts no longer carry the lane's distinguishing hint.
pub(crate) const ANY_PROMPT: &str = "";

impl RoutedAgent {
    /// Build an agent from `(needle, replies)` routes. Routes are matched in
    /// the given order, so put more specific needles first and
    /// [`ANY_PROMPT`] last.
    pub(crate) fn new<N, R>(routes: impl IntoIterator<Item = (N, R)>) -> Self
    where
        N: Into<String>,
        R: IntoIterator,
        R::Item: Into<String>,
    {
        Self {
            routes: Mutex::new(Vec::from_iter(routes.into_iter().map(
                |(needle, replies)| {
                    (
                        needle.into(),
                        VecDeque::from_iter(replies.into_iter().map(Into::into)),
                    )
                },
            ))),
            prompts: Mutex::new(Vec::new()),
        }
    }

    /// Number of times the runtime invoked this agent, across all lanes.
    pub(crate) fn calls(&self) -> usize {
        self.prompts.lock().expect("Mutex is not poisoned").len()
    }

    /// Every prompt received, in (nondeterministic) call order.
    pub(crate) fn prompts(&self) -> Vec<String> {
        self.prompts.lock().expect("Mutex is not poisoned").clone()
    }
}

impl EvolutionAgent for RoutedAgent {
    async fn run(&self, prompt: &str, _history: Vec<Message>) -> Result<AgentRun, RunError> {
        self.prompts
            .lock()
            .expect("Mutex is not poisoned")
            .push(prompt.to_string());

        let text = {
            let mut routes = self.routes.lock().expect("Mutex is not poisoned");
            let (_, replies) = routes
                .iter_mut()
                .find(|(needle, _)| prompt.contains(needle.as_str()))
                .expect("RoutedAgent received a prompt matching no route");
            replies
                .pop_front()
                .expect("RoutedAgent route ran out of replies — unexpected extra retry")
        };

        let new_messages = vec![Message::user(prompt), Message::assistant(text.as_str())];
        Ok(AgentRun {
            output: text,
            new_messages,
            usage: Usage::new(),
            completion_calls: vec![CompletionCall::new(
                0,
                Usage::new(),
                serde_json::Value::Null,
            )],
            timings: symbiont::RunTimings::default(),
        })
    }

    async fn run_without_tools(
        &self,
        prompt: &str,
        history: Vec<Message>,
    ) -> Result<AgentRun, RunError> {
        self.run(prompt, history).await
    }

    fn system_prompt(&self) -> String {
        String::new()
    }

    fn provider(&self) -> &str {
        "routed"
    }

    fn model(&self) -> &str {
        "model"
    }
}
