// SPDX-License-Identifier: MPL-2.0
//! The [`EvolutionAgent`] trait: the minimal contract the [`crate::Runtime`]
//! requires from an agent.
//!
//! One call to [`EvolutionAgent::run`] is one complete agentic run: the
//! implementation is responsible for any tool-calling turns and returns only
//! the final text alongside the new messages and token usage.
//!
//! An implementation is provided for [`crate::Agent`], which delegates to
//! rig's `AgentRunner` so rig owns the tool-calling loop
//! (multi-turn depth, tool dispatch, invalid-tool-call retries, hooks).
//!
//! A run that fails part-way is not a run that did nothing. A request that
//! times out on the twentieth turn follows nineteen turns of tool exchanges
//! the model paid for; rig reports the transcript for some of those failures
//! (`MaxTurns`) and for none of the transport ones, and never the token
//! usage. [`RunError`] therefore pairs the error with a [`PartialRun`]: what
//! the run produced before it failed, so the caller can keep the exchanges in
//! its history and the tokens in its accounting. [`crate::Agent`] fills it
//! from a hook that watches every request the run makes.

use std::{
    collections::HashMap,
    sync::{
        Arc,
        Mutex,
    },
    time::{
        Duration,
        Instant,
    },
};

use rig_agent::{
    agent::{
        AgentHook,
        CompletionCall,
        CompletionCallAction,
        CompletionCallEvent,
        DispatchAction,
        DispatchEvent,
        HookContext,
        ModelTurnAction,
        ModelTurnFinished,
        OutcomeAction,
        OutcomeEvent,
        runner::AgentRunner,
    },
    completion::PromptError,
};
use rig_core::{
    completion::Usage,
    effect::{
        EffectId,
        EffectKind,
    },
    message::{
        Message,
        ToolChoice,
    },
};

use crate::{
    CallTiming,
    RunTimings,
    ToolTiming,
};

/// The result of one complete agentic run.
#[derive(Debug, Clone)]
pub struct AgentRun {
    /// The final assistant text of the run.
    pub output: String,
    /// New messages produced during this run (the prompt, assistant turns and
    /// any tool exchanges), ready to be appended to the chat history.
    pub new_messages: Vec<Message>,
    /// Aggregated token usage across all turns of the run.
    pub usage: Usage,
    /// One entry per HTTP completion request that the run made. This includes
    /// any retry of an invalid tool call that rig makes internally.
    /// [`Self::usage`] stays the aggregate. These entries are the breakdown
    /// per request, each with its own token usage, provider ids and finish
    /// reason.
    ///
    /// The blanket implementation for [`Agent`] clears the `raw` field of each
    /// entry, which holds the verbatim response body of the provider. The
    /// assistant text in that body is already in [`Self::new_messages`] and
    /// [`Self::output`]. To keep it stores the largest string of the run a
    /// third time and gives no more information. An implementor that needs the
    /// wire payload can fill the field.
    pub completion_calls: Vec<CompletionCall>,
    /// When each request and each tool execution of the run happened. The
    /// blanket implementation for [`Agent`] measures it with a hook; an
    /// implementor that cannot leaves it empty, and exports then fall back
    /// to spreading the run's total time evenly.
    pub timings: RunTimings,
}

/// What a failed run produced before it failed.
///
/// `new_messages` is the run's own transcript up to and including the last
/// request that was sent: the prompt, then every accepted assistant turn and
/// tool exchange. The turn that failed is not in it - there is no response
/// to record - but its request's tool results are, because they were the
/// prompt of that request. `usage` and `completion_calls` cover the requests
/// that were answered.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PartialRun {
    /// The run's messages so far, in the shape of [`AgentRun::new_messages`].
    pub new_messages: Vec<Message>,
    /// Token usage of the answered requests.
    pub usage: Usage,
    /// One entry per answered request.
    pub completion_calls: Vec<CompletionCall>,
    /// When the answered requests and the finished tool executions happened.
    pub timings: RunTimings,
}

impl PartialRun {
    /// Did the model answer at least once? A partial run that holds only the
    /// prompt is a run that never got going, and there is nothing to keep.
    #[must_use]
    pub fn made_progress(&self) -> bool {
        !self.completion_calls.is_empty()
    }
}

/// A failed run: why, and what it produced first.
#[derive(Debug)]
pub struct RunError {
    /// The error that ended the run. Boxed: rig's `PromptError` variants are
    /// large, and an error type the size of the largest one would make every
    /// `Result<_, RunError>` on the success path pay for a failure that
    /// usually does not happen.
    pub error: Box<PromptError>,
    /// What the run produced before the error, when the implementation can
    /// tell. `None` from an implementation that does not track it; the
    /// runtime then falls back to the transcript some rig errors carry.
    /// Boxed so the partial output does not inflate the error either.
    pub partial: Option<Box<PartialRun>>,
}

impl From<PromptError> for RunError {
    fn from(error: PromptError) -> Self {
        Self {
            error: Box::new(error),
            partial: None,
        }
    }
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.error.fmt(f)
    }
}

impl std::error::Error for RunError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&*self.error)
    }
}

/// The minimal contract that the [`crate::Runtime`] requires from an agent:
/// one complete agentic run per call.
///
/// An implementation handles any tool-calling turns internally. The runtime
/// reads only the final text, the new messages for its chat history, and the
/// token usage.
pub trait EvolutionAgent {
    /// Run the agent once with `prompt` and the earlier chat `history`. The
    /// implementation drives any tool-calling turns to completion.
    fn run(
        &self,
        prompt: &str,
        history: Vec<Message>,
    ) -> impl Future<Output = Result<AgentRun, RunError>> + Send;

    /// Like [`Self::run`], but the model may not call tools: the request
    /// asks for a plain answer and a tool call in the reply is an error.
    ///
    /// The runtime uses this after a run exhausted its tool-call turn budget
    /// without producing code. Nudging such a run to "answer now" while its
    /// tools stay available does not work: a model that spent fifty turns
    /// looking up documentation resumes looking it up. Withdrawing the tools
    /// leaves it one thing to do.
    ///
    /// There is no default: the runtime relies on this request carrying no
    /// tools, and a default that forwarded to [`Self::run`] would silently
    /// void that for any implementation that registers tools. An agent that
    /// has no tools implements this by forwarding to [`Self::run`].
    fn run_without_tools(
        &self,
        prompt: &str,
        history: Vec<Message>,
    ) -> impl Future<Output = Result<AgentRun, RunError>> + Send;

    /// The agent's system prompt (preamble).
    ///
    /// The runtime records it in the [`EvolutionTrace`](crate::EvolutionTrace)
    /// of every lane it runs, so an exported session shows which prompt drove
    /// it.
    fn system_prompt(&self) -> String;

    /// The base URL of the inference endpoint this agent talks to.
    fn provider(&self) -> &str;

    /// The model the Agent uses.
    fn model(&self) -> &str;
}

/// Clear the `raw` wire body of a completion call.
///
/// The verbatim response of the provider repeats text that the run already
/// carries in `new_messages` and `output`.
fn drop_raw(call: CompletionCall) -> CompletionCall {
    CompletionCall {
        raw: serde_json::Value::Null,
        ..call
    }
}

/// A hook that keeps what a run has produced so far, so a run that dies
/// mid-loop can still report it.
///
/// Every request rig sends fires `on_completion_call` with the transcript it
/// is about to send (the input history, then the run's own messages so far,
/// then this turn's prompt); the hook keeps the part after the input. Every
/// answered request fires `on_model_turn_finished` with its usage. On success
/// rig's own response supersedes all of this; on failure it is all there is.
///
/// The hook also keeps the clock of the run, which rig does not: when each
/// request went out and came back, and when each tool started and finished.
/// Rig's response carries no timing, so these are the run's timings on
/// success as well.
///
/// With a code deadline, the hook also stops a run that spends that many
/// turns in a row without writing code (see
/// [`crate::Agent::with_code_deadline`]), and with a wall deadline a run
/// that is still calling tools when it passes (see
/// [`crate::Agent::with_wall_deadline`]).
struct Recorder {
    input_len: usize,
    deadlines: Deadlines,
    /// The instant the run started; every timing is an offset from it.
    origin: Instant,
    partial: Arc<Mutex<PartialRun>>,
    /// The clock of what is in flight.
    pending: Mutex<Pending>,
}

/// Requests and tool executions that started but did not finish yet.
#[derive(Default)]
struct Pending {
    /// The request in flight: rig sends one at a time within a run.
    call_sent: Option<Duration>,
    /// The tools executing, by rig's effect id: rig may run the tool calls
    /// of one turn concurrently.
    tools: HashMap<EffectId, Duration>,
    /// The requests sent since the run last wrote code.
    turns_without_code: usize,
}

/// When the [`Recorder`] stops a run's tool-call turns.
#[derive(Debug, Clone, Copy, Default)]
struct Deadlines {
    /// Turns in a row without writing code.
    code: Option<usize>,
    /// The wall-clock instant.
    wall: Option<Instant>,
}

/// The prefix of the reason a run stops with at its code deadline; the
/// number of turns follows it (see [`crate::error::code_deadline_turns`]).
pub(crate) const CODE_DEADLINE_REASON: &str = "code deadline after";

/// The reason a run stops with at its wall deadline (see
/// [`crate::error::wall_deadline_reached`]).
pub(crate) const WALL_DEADLINE_REASON: &str = "wall deadline reached";

/// The tools that write code: a call to one of them resets the code deadline.
const CODE_TOOLS: [&str; 2] = [
    <crate::BuildRevisionTool as rig_core::tool::Tool>::NAME,
    <crate::EditRevisionTool as rig_core::tool::Tool>::NAME,
];

impl Recorder {
    fn new(input_len: usize, deadlines: Deadlines) -> (Self, Arc<Mutex<PartialRun>>) {
        let origin = Instant::now();
        let partial = Arc::new(Mutex::new(PartialRun {
            timings: RunTimings::started_at(origin),
            ..PartialRun::default()
        }));
        (
            Self {
                input_len,
                deadlines,
                origin,
                partial: Arc::clone(&partial),
                pending: Mutex::new(Pending::default()),
            },
            partial,
        )
    }

    fn now(&self) -> Duration {
        self.origin.elapsed()
    }
}

impl AgentHook for Recorder {
    async fn on_completion_call(
        &self,
        _ctx: &HookContext,
        event: CompletionCallEvent<'_>,
    ) -> CompletionCallAction {
        // Checked before the request goes out, like the code deadline: the
        // run ends between turns, never inside a request or a tool call.
        if self
            .deadlines
            .wall
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            return CompletionCallAction::Stop(WALL_DEADLINE_REASON.to_owned());
        }
        if let Ok(mut pending) = self.pending.lock() {
            if let Some(deadline) = self.deadlines.code
                && pending.turns_without_code >= deadline
            {
                return CompletionCallAction::Stop(format!(
                    "{CODE_DEADLINE_REASON} {}",
                    pending.turns_without_code
                ));
            }
            pending.turns_without_code += 1;
            pending.call_sent = Some(self.now());
        }
        if let Ok(mut partial) = self.partial.lock() {
            let mut messages: Vec<Message> = event
                .history
                .get(self.input_len..)
                .unwrap_or_default()
                .iter()
                .map(|message| message.as_ref().clone())
                .collect();
            messages.push(event.prompt.clone());
            partial.new_messages = messages;
        }
        CompletionCallAction::Continue
    }

    async fn on_model_turn_finished(
        &self,
        _ctx: &HookContext,
        event: ModelTurnFinished<'_>,
    ) -> ModelTurnAction {
        let answered = self.now();
        let sent = self
            .pending
            .lock()
            .ok()
            .and_then(|mut pending| pending.call_sent.take())
            .unwrap_or(answered);
        if let Ok(mut partial) = self.partial.lock() {
            partial.usage += event.usage;
            let index = partial.completion_calls.len();
            // The wire body is dropped like `drop_raw` does on success.
            partial.completion_calls.push(CompletionCall {
                identity: event.identity.clone(),
                finish_reason: event.finish_reason.cloned(),
                ..CompletionCall::new(index, event.usage, serde_json::Value::Null)
            });
            partial.timings.calls.push(CallTiming { sent, answered });
        }
        ModelTurnAction::Continue
    }

    async fn on_dispatch(&self, _ctx: &HookContext, event: DispatchEvent<'_>) -> DispatchAction {
        // Completions go through the bus too; only tool executions are timed.
        let EffectKind::ToolCall { name, .. } = event.kind else {
            return DispatchAction::Proceed;
        };
        if let Ok(mut pending) = self.pending.lock() {
            pending.tools.insert(event.id, self.now());
            if CODE_TOOLS.contains(&name.as_str()) {
                pending.turns_without_code = 0;
            }
        }
        DispatchAction::Proceed
    }

    async fn on_outcome(&self, _ctx: &HookContext, event: OutcomeEvent<'_>) -> OutcomeAction {
        let EffectKind::ToolCall { name, .. } = event.kind else {
            return OutcomeAction::Proceed;
        };
        let finished = self.now();
        let started = self
            .pending
            .lock()
            .ok()
            .and_then(|mut pending| pending.tools.remove(&event.id))
            .unwrap_or(finished);
        if let Ok(mut partial) = self.partial.lock() {
            partial.timings.tools.push(ToolTiming {
                call_id: event.call_id.map(ToString::to_string).unwrap_or_default(),
                name: name.clone(),
                started,
                finished,
            });
        }
        OutcomeAction::Proceed
    }
}

/// Drive a prepared request to completion and shape its response. On
/// failure the error carries what `recorded` saw of the run.
async fn send(
    request: AgentRunner,
    recorded: Arc<Mutex<PartialRun>>,
) -> Result<AgentRun, RunError> {
    match request.run().await {
        Ok(response) => Ok(AgentRun {
            output: response.output(),
            new_messages: response.messages,
            usage: response.usage,
            completion_calls: response
                .completion_calls
                .into_iter()
                .map(drop_raw)
                .collect(),
            // Rig's response carries no timing: the hook's clock is all there
            // is.
            timings: recorded
                .lock()
                .map(|partial| partial.timings.clone())
                .unwrap_or_default(),
        }),
        Err(error) => Err(RunError {
            error: Box::new(error),
            partial: recorded
                .lock()
                .ok()
                .filter(|partial| partial.made_progress())
                .map(|partial| Box::new(partial.clone())),
        }),
    }
}

impl EvolutionAgent for crate::Agent {
    fn run(
        &self,
        prompt: &str,
        history: Vec<Message>,
    ) -> impl Future<Output = Result<AgentRun, RunError>> + Send {
        // `AgentRunner` clones the agent's internals, so the returned future
        // does not borrow `self`. Rig runs the tool-calling loop inside
        // `send()`, bounded by the agent's `default_max_turns`.
        let deadlines = Deadlines {
            code: self.code_deadline,
            wall: self.wall_deadline,
        };
        let (recorder, recorded) = Recorder::new(history.len(), deadlines);
        send(
            self.inner
                .prompt(prompt)
                .history(history)
                .add_hook(recorder),
            recorded,
        )
    }

    fn run_without_tools(
        &self,
        prompt: &str,
        history: Vec<Message>,
    ) -> impl Future<Output = Result<AgentRun, RunError>> + Send {
        // `tool_choice: none` goes out on the wire, so a compliant server
        // never returns a tool call; should one arrive anyway, rig refuses
        // to dispatch it and reports `PromptError::UnknownToolCall` with the
        // transcript, which the runtime turns into one more nudge.
        // No tools, so no tool-call turns: neither deadline has anything to
        // stop. The wall deadline must not apply here: this is how a lane
        // past it still answers with its code.
        let (recorder, recorded) = Recorder::new(history.len(), Deadlines::default());
        send(
            self.inner
                .prompt(prompt)
                .history(history)
                .tool_choice(ToolChoice::None)
                .add_hook(recorder),
            recorded,
        )
    }

    fn system_prompt(&self) -> String {
        self.inner.run_spec().preamble.clone().unwrap_or_default()
    }

    fn provider(&self) -> &str {
        &self.provider
    }

    fn model(&self) -> &str {
        &self.model
    }
}

#[cfg(test)]
mod tests {
    use rig_core::completion::Usage;

    use super::*;

    /// The function removes the wire body. Every field that the transcript
    /// cannot give stays.
    #[test]
    fn drop_raw_keeps_everything_but_the_wire_body() {
        let call = CompletionCall::new(
            3,
            Usage::new(),
            serde_json::json!({ "choices": [{ "message": "…" }] }),
        );
        assert!(!call.raw.is_null(), "precondition: the call carries a body");

        let stripped = drop_raw(call.clone());

        assert!(stripped.raw.is_null(), "the wire body is dropped");
        assert_eq!(stripped.call_index, call.call_index);
        assert_eq!(stripped.usage, call.usage);
        assert_eq!(stripped.finish_reason, call.finish_reason);
        assert_eq!(stripped.identity, call.identity);
    }

    /// The production `run` against rig's mock model: the recorder rides on
    /// the real agent loop, so what it keeps of a run that dies on its
    /// second request is what a real lane gets.
    mod recorder {
        // The `#[tokio::test]`s below drive rig's agent loop, which does not
        // terminate under Miri since the rig 0.47 bump: each spins forever
        // where it passes natively in milliseconds, and completed under Miri
        // with rig 0.44 (~2 min each). The loop is rig's, not symbiont's — a
        // minimal self-waking `poll_fn` under `#[tokio::test]` passes under
        // Miri, and pinning tokio back to 1.53 changes nothing — so the
        // divergence is inside rig 0.47's drive machinery. Ignored until rig
        // or Miri fixes it; the unsafe code this Miri job guards (unwind.rs,
        // the dylib preamble) is covered by the tests that do run.
        use rig_agent::{
            agent::AgentBuilder,
            completion::PromptError,
            test_utils::{
                MockAddTool,
                MockCompletionModel,
                MockTurn,
            },
        };
        use rig_core::message::{
            AssistantContent,
            Message,
            UserContent,
        };
        use serde_json::json;

        use super::*;

        fn usage(input: u64, output: u64) -> Usage {
            Usage::new().input_tokens(input).output_tokens(output)
        }

        fn agent(turns: impl IntoIterator<Item = MockTurn>) -> crate::Agent {
            let inner = AgentBuilder::new(MockCompletionModel::from_turns(turns))
                .tool(MockAddTool)
                .default_max_turns(5)
                .build();
            crate::Agent::new(inner, "mock", "mock-model")
        }

        fn is_tool_call(message: &Message) -> bool {
            matches!(message, Message::Assistant(assistant)
                if assistant.content.iter().any(|c| matches!(c, AssistantContent::ToolCall(_))))
        }

        fn is_tool_result(message: &Message) -> bool {
            matches!(message, Message::User { content }
                if content.iter().any(|c| matches!(c, UserContent::ToolResult(_))))
        }

        /// One answered tool turn, then the provider goes away. The partial
        /// run is the prompt, the tool call and its result - the input
        /// history is not in it, the prompt is in it once - with the usage
        /// and the one completion call of the answered turn.
        // ponytail: does not terminate under Miri; see the note at the top of this module.
        #[cfg_attr(miri, ignore)]
        #[tokio::test]
        async fn a_run_that_fails_after_a_tool_turn_reports_what_it_had() {
            let agent = agent([
                MockTurn::tool_call("call-1", "add", json!({"x": 1, "y": 2}))
                    .with_usage(usage(100, 7)),
                MockTurn::request_error("connection reset"),
            ]);
            let history = vec![Message::user("earlier"), Message::assistant("ok")];

            let RunError { error, partial } = agent
                .run("add one and two", history)
                .await
                .expect_err("the second request fails");
            assert!(
                matches!(&*error, PromptError::Provider(_) | PromptError::Report(_)),
                "{error:?}"
            );
            let partial = *partial.expect("the run answered once");

            assert_eq!(partial.new_messages.len(), 3, "{:?}", partial.new_messages);
            assert_eq!(partial.new_messages[0], Message::user("add one and two"));
            assert!(is_tool_call(&partial.new_messages[1]));
            assert!(is_tool_result(&partial.new_messages[2]));
            assert_eq!(partial.usage, usage(100, 7));
            assert_eq!(partial.completion_calls.len(), 1);
            assert_eq!(partial.completion_calls[0].usage, usage(100, 7));
        }

        /// A failure on the first request answered nothing: no partial, so
        /// the runtime resends the prompt instead of appending a duplicate.
        // ponytail: does not terminate under Miri; see the note at the top of this module.
        #[cfg_attr(miri, ignore)]
        #[tokio::test]
        async fn a_run_that_fails_at_once_reports_nothing() {
            let agent = agent([MockTurn::request_error("connection reset")]);
            let RunError { partial, .. } = agent
                .run("add one and two", Vec::new())
                .await
                .expect_err("the first request fails");
            assert!(partial.is_none());
        }

        /// A run that finishes carries rig's own account; the recorder
        /// changes nothing about it.
        // ponytail: does not terminate under Miri; see the note at the top of this module.
        #[cfg_attr(miri, ignore)]
        #[tokio::test]
        async fn a_finished_run_is_reported_by_rig() {
            let agent = agent([
                MockTurn::tool_call("call-1", "add", json!({"x": 1, "y": 2}))
                    .with_usage(usage(100, 7)),
                MockTurn::text("3").with_usage(usage(120, 1)),
            ]);
            let run = agent
                .run("add one and two", Vec::new())
                .await
                .expect("the run finishes");
            assert_eq!(run.output, "3");
            assert_eq!(run.usage, usage(220, 8));
            assert_eq!(run.completion_calls.len(), 2);
            assert_eq!(run.new_messages.len(), 4, "{:?}", run.new_messages);
        }

        /// The recorder keeps the run's clock: one timing per answered
        /// request, one per tool execution under the id the transcript uses,
        /// and all of them in the order they happened.
        // ponytail: does not terminate under Miri; see the note at the top of this module.
        #[cfg_attr(miri, ignore)]
        #[tokio::test]
        async fn a_finished_run_carries_the_clock_of_its_requests_and_tools() {
            let agent = agent([
                MockTurn::tool_call("call-1", "add", json!({"x": 1, "y": 2})),
                MockTurn::text("3"),
            ]);
            let run = agent
                .run("add one and two", Vec::new())
                .await
                .expect("the run finishes");
            let timings = &run.timings;
            assert_eq!(timings.calls.len(), 2, "{timings:?}");
            assert_eq!(timings.tools.len(), 1, "{timings:?}");
            let tool = timings
                .tool("call-1")
                .expect("the tool is timed by its call id");
            assert_eq!(tool.name, "add");
            let [first, second] = [timings.calls[0], timings.calls[1]];
            assert!(first.sent <= first.answered);
            assert!(
                first.answered <= tool.started,
                "the tool runs after the call"
            );
            assert!(tool.started <= tool.finished);
            assert!(
                tool.finished <= second.sent,
                "the next call follows the tool"
            );
            assert!(second.sent <= second.answered);
            assert!(
                timings.origin().is_some(),
                "the run's start travels with it"
            );
        }

        /// A run that dies still reports the clock of what it got done.
        // ponytail: does not terminate under Miri; see the note at the top of this module.
        #[cfg_attr(miri, ignore)]
        #[tokio::test]
        async fn a_failed_run_carries_the_clock_of_what_it_did() {
            let agent = agent([
                MockTurn::tool_call("call-1", "add", json!({"x": 1, "y": 2})),
                MockTurn::request_error("connection reset"),
            ]);
            let RunError { partial, .. } = agent
                .run("add one and two", Vec::new())
                .await
                .expect_err("the second request fails");
            let timings = partial.expect("the run answered once").timings;
            assert_eq!(timings.calls.len(), 1, "{timings:?}");
            assert_eq!(timings.tools.len(), 1, "{timings:?}");
        }

        /// Under `run_without_tools` the wire request carries
        /// `tool_choice: none`, and a tool call that comes back anyway is
        /// refused. rig refuses it before the response is observed, so the
        /// recorder sees no answered request and reports no partial; the
        /// error itself carries the transcript, which is the runtime's
        /// fallback (`Error::aborted_run_messages`).
        // ponytail: does not terminate under Miri; see the note at the top of this module.
        #[cfg_attr(miri, ignore)]
        #[tokio::test]
        async fn without_tools_a_tool_call_is_refused() {
            let model = MockCompletionModel::from_turns([
                MockTurn::tool_call("call-1", "add", json!({"x": 1, "y": 2}))
                    .with_usage(usage(50, 3)),
                MockTurn::text("never requested"),
            ]);
            let recorded = model.clone();
            let inner = AgentBuilder::new(model)
                .tool(MockAddTool)
                .default_max_turns(5)
                .build();
            let agent = crate::Agent::new(inner, "mock", "mock-model");

            let RunError { error, partial } = agent
                .run_without_tools("answer now", Vec::new())
                .await
                .expect_err("a tool call under tool_choice none is refused");
            assert!(
                matches!(&*error, PromptError::UnknownToolCall { tool_name, .. } if tool_name == "add"),
                "{error:?}"
            );
            let requests = recorded.requests();
            assert_eq!(requests.len(), 1);
            assert_eq!(requests[0].tool_choice, Some(ToolChoice::None));
            assert!(partial.is_none(), "{partial:?}");
            let PromptError::UnknownToolCall { chat_history, .. } = &*error else {
                unreachable!()
            };
            assert_eq!(chat_history[0], Message::user("answer now"));
            assert!(is_tool_call(&chat_history[1]));
        }

        /// Stands in for `edit_revision`: the code deadline only looks at
        /// the name.
        struct FakeEdit;

        impl rig_core::tool::Tool for FakeEdit {
            const NAME: &'static str = "edit_revision";
            type Args = serde_json::Value;
            type Output = String;
            type Error = std::convert::Infallible;

            fn description(&self) -> String {
                "edit".to_string()
            }

            fn parameters(&self) -> serde_json::Value {
                json!({ "type": "object" })
            }

            async fn call(
                &self,
                _: &mut rig_core::tool::ToolContext,
                _: Self::Args,
            ) -> Result<Self::Output, Self::Error> {
                Ok("edited".to_string())
            }
        }

        fn agent_with_deadline(
            turns: impl IntoIterator<Item = MockTurn>,
            deadline: usize,
        ) -> (crate::Agent, MockCompletionModel) {
            let model = MockCompletionModel::from_turns(turns);
            let inner = AgentBuilder::new(model.clone())
                .tool(MockAddTool)
                .tool(FakeEdit)
                .default_max_turns(10)
                .build();
            (
                crate::Agent::new(inner, "mock", "mock-model").with_code_deadline(deadline),
                model,
            )
        }

        /// Two turns without code, then the third request never goes out:
        /// the run stops with the deadline's reason and its transcript, and
        /// the runtime reads that as an exhausted turn budget.
        // ponytail: does not terminate under Miri; see the note at the top of this module.
        #[cfg_attr(miri, ignore)]
        #[tokio::test]
        async fn a_run_without_code_stops_at_its_deadline() {
            let add = || MockTurn::tool_call("call", "add", json!({"x": 1, "y": 2}));
            let (agent, model) =
                agent_with_deadline([add(), add(), add(), MockTurn::text("never")], 2);

            let RunError { error, partial } = agent
                .run("add", Vec::new())
                .await
                .expect_err("the deadline stops the run");
            assert_eq!(model.requests().len(), 2);
            let PromptError::Cancelled {
                reason,
                chat_history,
            } = &*error
            else {
                panic!("{error:?}");
            };
            assert_eq!(crate::error::code_deadline_turns(reason), Some(2));
            assert_eq!(chat_history.len(), 5, "{chat_history:?}");
            assert_eq!(
                partial.expect("two answered turns").completion_calls.len(),
                2
            );

            let error = crate::Error::from(*error);
            assert!(error.exhausted_tool_turns());
            let mut prompt = String::new();
            error.nudge(&mut prompt).expect("the deadline has a nudge");
            assert!(prompt.contains("2 tool-call turns"), "{prompt}");
        }

        /// Writing code resets the count, so a run that keeps editing is
        /// bounded by its turn budget alone.
        // ponytail: does not terminate under Miri; see the note at the top of this module.
        #[cfg_attr(miri, ignore)]
        #[tokio::test]
        async fn writing_code_resets_the_deadline() {
            let add = || MockTurn::tool_call("call-a", "add", json!({"x": 1, "y": 2}));
            let edit = MockTurn::tool_call("call-e", "edit_revision", json!({}));
            let (agent, model) =
                agent_with_deadline([add(), edit, add(), MockTurn::text("done")], 2);

            let run = agent
                .run("add", Vec::new())
                .await
                .expect("the edit keeps the run below its deadline");
            assert_eq!(run.output, "done");
            assert_eq!(model.requests().len(), 4);
        }

        /// Without a deadline, only the turn budget bounds the run.
        // ponytail: does not terminate under Miri; see the note at the top of this module.
        #[cfg_attr(miri, ignore)]
        #[tokio::test]
        async fn without_a_deadline_the_run_goes_on() {
            let add = || MockTurn::tool_call("call", "add", json!({"x": 1, "y": 2}));
            let run = agent([add(), add(), add(), MockTurn::text("3")])
                .run("add", Vec::new())
                .await
                .expect("no deadline");
            assert_eq!(run.output, "3");
        }

        fn agent_with_wall_deadline(
            turns: impl IntoIterator<Item = MockTurn>,
            remaining: Duration,
        ) -> (crate::Agent, MockCompletionModel) {
            let model = MockCompletionModel::from_turns(turns);
            let inner = AgentBuilder::new(model.clone())
                .tool(MockAddTool)
                .default_max_turns(10)
                .build();
            (
                crate::Agent::new(inner, "mock", "mock-model").with_wall_deadline(remaining),
                model,
            )
        }

        /// A passed wall deadline stops the run before its next request, and
        /// the runtime reads that as an exhausted turn budget with its own
        /// nudge. Without tools the same agent still answers: that is how a
        /// lane past its deadline gives its code.
        // ponytail: does not terminate under Miri; see the note at the top of this module.
        #[cfg_attr(miri, ignore)]
        #[tokio::test]
        async fn a_passed_wall_deadline_stops_the_tool_turns_but_not_the_answer() {
            let add = || MockTurn::tool_call("call", "add", json!({"x": 1, "y": 2}));
            let (agent, model) =
                agent_with_wall_deadline([add(), MockTurn::text("fn f() {}")], Duration::ZERO);

            let RunError { error, partial } = agent
                .run("add", Vec::new())
                .await
                .expect_err("the deadline has passed");
            assert!(model.requests().is_empty(), "no request goes out");
            assert!(partial.is_none(), "{partial:?}");
            let PromptError::Cancelled {
                reason,
                chat_history,
            } = &*error
            else {
                panic!("{error:?}");
            };
            assert!(crate::error::wall_deadline_reached(reason), "{reason}");
            assert_eq!(crate::error::code_deadline_turns(reason), None);
            assert_eq!(chat_history.first(), Some(&Message::user("add")));

            let error = crate::Error::from(*error);
            assert!(error.exhausted_tool_turns());
            let mut prompt = String::new();
            error.nudge(&mut prompt).expect("the deadline has a nudge");
            assert!(prompt.contains("The time for this task is up"), "{prompt}");
            assert!(prompt.contains("`revision: N`"), "{prompt}");

            // The first scripted turn is a tool call: answered without tools,
            // rig refuses it. The point is that the request goes out.
            let _ = agent.run_without_tools("answer now", Vec::new()).await;
            assert_eq!(model.requests().len(), 1, "the tool-less request is sent");
        }

        /// The deadline is checked between turns: a run that finishes before
        /// it is untouched, and one that passes it mid-run stops at the next
        /// request.
        // ponytail: does not terminate under Miri; see the note at the top of this module.
        #[cfg_attr(miri, ignore)]
        #[tokio::test]
        async fn a_wall_deadline_stops_the_run_between_turns() {
            let add = || MockTurn::tool_call("call", "add", json!({"x": 1, "y": 2}));
            let (agent, model) =
                agent_with_wall_deadline([add(), MockTurn::text("3")], Duration::from_secs(600));
            let run = agent.run("add", Vec::new()).await.expect("well before");
            assert_eq!(run.output, "3");
            assert_eq!(model.requests().len(), 2);

            // The tool outlives the deadline: it finishes, and the request
            // that would follow it never goes out.
            let model = MockCompletionModel::from_turns([
                MockTurn::tool_call("call", "slow", json!({})),
                MockTurn::text("never"),
            ]);
            let inner = AgentBuilder::new(model.clone())
                .tool(SlowTool)
                .default_max_turns(10)
                .build();
            let agent = crate::Agent::new(inner, "mock", "mock-model")
                .with_wall_deadline(Duration::from_millis(50));
            let RunError { error, partial } = agent
                .run("slow", Vec::new())
                .await
                .expect_err("past the deadline");
            assert!(
                matches!(&*error, PromptError::Cancelled { reason, .. }
                    if crate::error::wall_deadline_reached(reason)),
                "{error:?}"
            );
            assert_eq!(model.requests().len(), 1);
            let partial = partial.expect("one answered turn and its tool");
            assert_eq!(partial.completion_calls.len(), 1);
            assert_eq!(partial.timings.tools.len(), 1, "the tool call finished");
        }

        /// A tool that takes longer than the wall deadline of the test.
        struct SlowTool;

        impl rig_core::tool::Tool for SlowTool {
            const NAME: &'static str = "slow";
            type Args = serde_json::Value;
            type Output = String;
            type Error = std::convert::Infallible;

            fn description(&self) -> String {
                "slow".to_string()
            }

            fn parameters(&self) -> serde_json::Value {
                json!({ "type": "object" })
            }

            async fn call(
                &self,
                _: &mut rig_core::tool::ToolContext,
                _: Self::Args,
            ) -> Result<Self::Output, Self::Error> {
                tokio::time::sleep(Duration::from_millis(100)).await;
                Ok("done".to_string())
            }
        }

        /// A `remaining` the clock cannot represent is no deadline.
        #[test]
        fn an_unrepresentable_wall_deadline_is_none() {
            let (agent, _) = agent_with_wall_deadline([], Duration::MAX);
            assert!(agent.wall_deadline.is_none());
            let (agent, _) = agent_with_wall_deadline([], Duration::from_secs(1));
            assert!(agent.wall_deadline.is_some());
        }
    }
}
