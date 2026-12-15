// SPDX-License-Identifier: MPL-2.0
//! Module containing inference related functions.
//!
//! The core constructors ([`agent_builder`], [`init_agent`]) take the
//! inference endpoint, credentials, and model explicitly — the library never
//! reads configuration from the process environment. The `*_from_env`
//! variants are thin conveniences for binaries that follow the
//! `BASE_URL`/`API_KEY` env-var convention.

use std::{
    env::var,
    sync::Arc,
    time::Duration,
};

use rig_core::providers::openai::{
    OpenAIConfig,
    wire::OPENROUTER,
};
use rig_reqwest::{
    ReqwestClient,
    reqwest,
};

use crate::{
    Agent,
    ApiDocTool,
    ApiIndexTool,
    BuildRevisionTool,
    DocIndex,
    DocMode,
    EditRevisionTool,
    Error,
    MeteredHttpClient,
    Result,
    RevisionSourceTool,
    Runtime,
    SubmitRevisionTool,
    ThinkingLevel,
    system_prompt::revision_tools_section,
};

/// Total time budget for one completion request, from send until the
/// response body is fully read.
///
/// A hung endpoint (accepted connection, no response) must not stall an
/// evolution lane forever. Past the deadline the request fails with a
/// connection-level error, which
/// [`Runtime::MAX_TRANSIENT_RETRIES`](crate::Runtime::MAX_TRANSIENT_RETRIES)
/// classifies as transient: it is retried with backoff and does *not* count
/// against the lane's self-healing attempt budget. A permanently hung
/// endpoint therefore costs at most this timeout times the transient retry
/// budget before the lane gives up.
pub const INFERENCE_REQUEST_TIMEOUT: Duration = Duration::from_secs(15 * 60);

/// The turn budget that [`agent_builder`] sets when the [`DocMode`] registers
/// the documentation tools.
pub const DOC_TOOLS_MAX_TURNS: usize = 50;

/// Initialize a pre-configured [`crate::AgentBuilder`] for `model`.
///
/// The returned builder already has the inference client (talking to `model`
/// at `base_url`) and the symbiont system prompt attached. Customize it with
/// the full `rig` builder API — most notably tool registration — before
/// calling `.build()`:
///
/// ```no_run
/// use rig_core::tool::Tool;
/// use symbiont::{DocMode, ThinkingLevel};
///
/// #[derive(Debug, thiserror::Error)]
/// #[error("running the tests failed")]
/// struct RunTestsError;
///
/// struct RunTests;
///
/// impl Tool for RunTests {
///     const NAME: &'static str = "run_tests";
///
///     type Error = RunTestsError;
///     type Args = ();
///     type Output = String;
///
///     fn description(&self) -> String {
///         "Run the host crate's test suite and return its output".to_string()
///     }
///
///     fn parameters(&self) -> serde_json::Value {
///         serde_json::json!({ "type": "object", "properties": {} })
///     }
///
///     async fn call(
///         &self,
///         _context: &mut rig_core::tool::ToolContext,
///         (): Self::Args,
///     ) -> Result<Self::Output, Self::Error> {
///         Ok("all tests passed".to_string())
///     }
/// }
///
/// # async fn example() -> symbiont::Result<()> {
/// let agent = symbiont::agent_builder(
///     Some("my-crate"),
///     DocMode::default(),
///     "http://127.0.0.1:8321/v1",
///     "",
///     "qwen3.6",
///     ThinkingLevel::Disabled,
/// )
/// .await?
/// .tool(RunTests)
/// .default_max_turns(10)
/// .build();
/// # Ok(())
/// # }
/// ```
///
/// Rig drives the tool-calling loop internally during [`crate::Runtime::evolve`].
/// When `doc_mode` registers the documentation tools, the builder gets a
/// `default_max_turns` of [`DOC_TOOLS_MAX_TURNS`]. When you register your own
/// tools, set `.default_max_turns(n)` with room for both: the budget counts
/// every model call of a run, and rig's default of `1` allows only the first,
/// so the run returns `PromptError::MaxTurns` as soon as the model calls a
/// tool.
///
/// The builder builds a bare `rig_agent::Agent`. Before handing it to the
/// runtime, wrap it with [`crate::Agent::new`], passing the same `base_url`.
///
/// # Arguments:
/// - `opt_crate_name`: The crate whose API the evolved code can use, usually
///   `Some(env!("CARGO_PKG_NAME"))`. With `None`, no host API is documented
///   and `doc_mode` must be `DocMode::Inline`.
/// - `doc_mode`: How the agent gets the host API documentation: inline in
///   the system prompt, or on demand through the `api_index` and `api_doc`
///   tools.
/// - `base_url`: The inference endpoint for `/v1/chat/completions` based requests.
/// - `api_key`: The API key for authenticating the requests, if any. Can be empty.
/// - `model`: The model slug served at `base_url`.
/// - `thinking`: The [`ThinkingLevel`] configuring reasoning effort across inference providers
///   (vLLM, llama-server, OpenRouter, OpenAI, etc.). Can also be passed as `bool` (`false` -> `Disabled`, `true` -> `Medium`).
///   Keep this [`ThinkingLevel::Disabled`] for thinking models (e.g. Qwen3, DeepSeek) in latency-sensitive loops.
///
/// # Errors
///
/// Returns [`Error::InvalidDocMode`] if `doc_mode` registers tools but
/// `opt_crate_name` is `None`. Also returns errors from building the
/// inference client or the host API documentation.
///
pub async fn agent_builder(
    opt_crate_name: Option<&str>,
    doc_mode: DocMode,
    base_url: &str,
    api_key: &str,
    model: &str,
    thinking: impl Into<ThinkingLevel>,
) -> Result<crate::AgentBuilder> {
    // The OpenRouter dialect of rig's OpenAI-shaped client: it is the one
    // that speaks the `/v1/chat/completions` of vLLM and llama-server too.
    let client = OpenAIConfig::with_key(&OPENROUTER, api_key)
        .with_base_url(base_url)
        // Replaces rig's shared backend with a `reqwest::Client` that has a
        // deadline, wrapped so every outbound prompt payload is measured
        // (`observability::REQUEST_BODY_BYTES`).
        .connect(MeteredHttpClient::new(ReqwestClient::from(
            reqwest::Client::builder()
                .timeout(INFERENCE_REQUEST_TIMEOUT)
                .build()
                .map_err(std::io::Error::other)?,
        )));

    let system_prompt = crate::system_prompt::system_prompt(opt_crate_name, doc_mode).await?;
    let thinking_level: ThinkingLevel = thinking.into();

    let builder = rig_agent::AgentBuilder::new(client.chat(model))
        .preamble(&system_prompt)
        .additional_params(thinking_level.to_additional_params());

    // The builder always transitions to the tool state so the return type
    // does not depend on the doc mode.
    let builder = match (opt_crate_name, doc_mode.uses_tools()) {
        (Some(crate_name), true) => {
            let index = DocIndex::host(crate_name).await?;
            builder
                .tool(ApiIndexTool::new(Arc::clone(&index)))
                .tool(ApiDocTool::new(index))
                .default_max_turns(DOC_TOOLS_MAX_TURNS)
        }
        (None, true) => return Err(Error::InvalidDocMode),
        _ => builder.dynamic_tools(Vec::new()),
    };
    Ok(builder)
}

/// Register the revision tools on `builder`: `build_revision`,
/// `edit_revision`, `submit_revision` and `revision_source` over `runtime`
/// (see [`crate::tools`]), with the prompt section that explains them
/// appended to the preamble and a turn budget of [`DOC_TOOLS_MAX_TURNS`].
///
/// With these the agent can build several candidates, read the compiler's
/// verdict on each inside the same run, repair by editing, and end the run
/// by choosing one, instead of answering with one code block per attempt.
/// The evaluation that would tell the candidates apart is the host's: add
/// an [`EvaluateRevisionTool`](crate::EvaluateRevisionTool) with `.tool(..)`
/// to let the agent compare them itself.
///
/// The tools need the runtime, so the agent is built after
/// [`Runtime::new`]:
///
/// ```no_run
/// # use symbiont::{DocMode, Profile, Runtime, ThinkingLevel};
/// # async fn example() -> symbiont::Result<()> {
/// symbiont::evolvable! {
///     fn step(x: f64) -> f64 { x }
/// };
/// let rt = Runtime::new(SYMBIONT_DECLS, SYMBIONT_PRELUDE, Profile::Debug).await?;
/// let builder = symbiont::agent_builder(
///     None,
///     DocMode::Inline,
///     "http://127.0.0.1:8321/v1",
///     "",
///     "qwen3.6",
///     ThinkingLevel::Disabled,
/// )
/// .await?;
/// let agent = symbiont::with_revision_tools(builder, rt).build();
/// # let _ = agent;
/// # Ok(())
/// # }
/// ```
///
/// The turn budget replaces whatever the builder had; set your own with
/// `.default_max_turns(n)` after this call if you need a different one.
/// A reply with a code block and no `submit_revision` call is built as
/// before, so an agent that ignores the tools loses nothing.
#[must_use]
pub fn with_revision_tools(
    builder: crate::AgentBuilder,
    runtime: &'static Runtime,
) -> crate::AgentBuilder {
    builder
        .tool(BuildRevisionTool::new(runtime))
        .tool(EditRevisionTool::new(runtime))
        .tool(SubmitRevisionTool)
        .tool(RevisionSourceTool::new(runtime))
        .append_preamble(&revision_tools_section(Runtime::MAX_TOOL_BUILDS))
        .default_max_turns(DOC_TOOLS_MAX_TURNS)
}

/// Create an `Agent` with the endpoint and credentials read from the
/// environment: `BASE_URL` and `API_KEY` (both may be absent or empty).
pub async fn agent_from_env(
    opt_crate_name: Option<&str>,
    doc_mode: DocMode,
    model: &str,
    thinking: impl Into<ThinkingLevel>,
) -> Result<Agent> {
    let base_url = var("BASE_URL").unwrap_or_default();
    let api_key = var("API_KEY").unwrap_or_default();
    agent_builder(
        opt_crate_name,
        doc_mode,
        &base_url,
        &api_key,
        model,
        thinking,
    )
    .await
    .map(|v| Agent::new(v.build(), base_url, model))
}

/// Initialize the agent for `model`.
///
/// Convenience wrapper around [`agent_builder`] for agents without tools.
/// To register tools or customize the agent (temperature, max turns, hooks),
/// use [`agent_builder`] instead.
///
/// # Arguments:
/// - `opt_crate_name`: The crate whose API the evolved code can use, usually
///   `Some(env!("CARGO_PKG_NAME"))`. With `None`, no host API is documented
///   and `doc_mode` must be `DocMode::Inline`.
/// - `doc_mode`: How the agent gets the host API documentation. See [`agent_builder`].
/// - `base_url`: The inference endpoint for `/v1/chat/completions` based requests.
/// - `api_key`: The API key for authenticating the requests, if any. Can be empty.
/// - `model`: The model slug served at `base_url`.
/// - `thinking`: The [`ThinkingLevel`] configuring reasoning effort. See [`agent_builder`].
///
/// # Errors
///
/// Returns the errors that [`agent_builder`] returns, in particular
/// [`Error::InvalidDocMode`] if `doc_mode` registers tools but
/// `opt_crate_name` is `None`.
///
pub async fn init_agent(
    opt_crate_name: Option<&str>,
    doc_mode: DocMode,
    base_url: &str,
    api_key: &str,
    model: &str,
    thinking: impl Into<ThinkingLevel>,
) -> Result<Agent> {
    let agent = agent_builder(opt_crate_name, doc_mode, base_url, api_key, model, thinking)
        .await?
        .build();
    Ok(Agent::new(agent, base_url, model))
}

#[cfg(test)]
mod tests {
    use super::*;

    // ponytail: building the real reqwest client initializes aws-lc-rs via FFI,
    // which Miri cannot execute; runs fine under a normal test.
    #[cfg_attr(miri, ignore)]
    #[tokio::test]
    async fn init_agent_carries_the_base_url_as_provider() {
        let agent = init_agent(
            None,
            DocMode::Inline,
            "http://127.0.0.1:8321/v1",
            "",
            "model",
            ThinkingLevel::Disabled,
        )
        .await
        .expect("building a local agent needs no network");
        assert_eq!(agent.provider(), "http://127.0.0.1:8321/v1");
    }

    // ponytail: building the real reqwest client initializes aws-lc-rs via FFI,
    // which Miri cannot execute; runs fine under a normal test.
    #[cfg_attr(miri, ignore)]
    #[tokio::test]
    async fn agent_builder_rejects_tool_doc_modes_without_crate() {
        for doc_mode in [DocMode::IndexAndTools, DocMode::Tools] {
            assert!(
                matches!(
                    agent_builder(
                        None,
                        doc_mode,
                        "http://127.0.0.1:8321/v1",
                        "",
                        "model",
                        ThinkingLevel::Disabled,
                    )
                    .await,
                    Err(Error::InvalidDocMode)
                ),
                "tool doc modes need a crate, got doc_mode {doc_mode:?}"
            );
        }
    }
}
