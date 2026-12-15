// SPDX-License-Identifier: MPL-2.0
//! The `api_index` and `api_doc` tools: on-demand access to the host API
//! documentation for the evolution agent.

use std::sync::Arc;

use rig_core::tool::{
    Tool,
    ToolExecutionError,
};
use serde::Deserialize;

use crate::doc_index::{
    DocIndex,
    DocIndexError,
};

/// Make the text of a query error visible to the model.
///
/// The default of [`Tool::map_error`] is
/// [`ToolExecutionError::from_error`], which hides the text of the source and
/// shows the model the string "the tool failed". That string does not tell
/// the agent what to do next. The explicit constructors keep the message,
/// so the agent reads which path failed and which tool to call after it.
fn model_visible(error: DocIndexError) -> ToolExecutionError {
    match error {
        // The item exists, so a `not_found` answer would contradict
        // `api_index`. Tell the model the tool failed to render it instead.
        DocIndexError::RenderFailed(_) => {
            ToolExecutionError::other(error.to_string()).with_retryable(false)
        }
        _ => ToolExecutionError::not_found(error.to_string()).with_retryable(false),
    }
}

/// The `api_index` tool: list the public items of a host API module.
///
/// [`crate::agent_builder`] registers this tool when the
/// [`DocMode`](crate::DocMode) includes tools. Register it by hand on a
/// custom agent with `.tool(ApiIndexTool::new(index))`.
#[derive(Clone)]
pub struct ApiIndexTool {
    index: Arc<DocIndex>,
}

impl ApiIndexTool {
    /// Create the tool from a shared doc index.
    pub fn new(index: Arc<DocIndex>) -> Self {
        Self { index }
    }
}

/// The arguments of [`ApiIndexTool`].
#[derive(Debug, Deserialize)]
pub struct ApiIndexArgs {
    /// The `::`-separated path of the module to list. Omit to list the
    /// prelude.
    module: Option<String>,
}

impl Tool for ApiIndexTool {
    const NAME: &'static str = "api_index";
    type Args = ApiIndexArgs;
    type Output = String;
    type Error = DocIndexError;

    fn description(&self) -> String {
        "List the public items of a host API module as `kind name` lines. \
         Call without arguments to list the prelude. \
         Pass a name that a listing shows, for example `indicators`, to list that module. \
         Call `api_doc` with a path to get the full definition of an item."
            .to_string()
    }

    fn map_error(&self, error: Self::Error) -> ToolExecutionError {
        model_visible(error)
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "module": {
                    "type": "string",
                    "description": "A module name from a listing, for example `indicators`, or a `::`-separated path, for example `prelude::indicators`. Omit to list the prelude."
                }
            }
        })
    }

    async fn call(
        &self,
        _rig_context: &mut rig_core::tool::ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        let listing = self.index.render_index(args.module.as_deref())?;
        if listing.is_empty() {
            return Ok("The module exposes no public items.".to_string());
        }
        Ok(listing)
    }
}

/// The `api_doc` tool: get the full definition of one host API item or
/// module.
///
/// [`crate::agent_builder`] registers this tool when the
/// [`DocMode`](crate::DocMode) includes tools. Register it by hand on a
/// custom agent with `.tool(ApiDocTool::new(index))`.
#[derive(Clone)]
pub struct ApiDocTool {
    index: Arc<DocIndex>,
}

impl ApiDocTool {
    /// Create the tool from a shared doc index.
    pub fn new(index: Arc<DocIndex>) -> Self {
        Self { index }
    }
}

/// The arguments of [`ApiDocTool`].
#[derive(Debug, Deserialize)]
pub struct ApiDocArgs {
    /// The `::`-separated path of the item or module.
    path: String,
}

impl Tool for ApiDocTool {
    const NAME: &'static str = "api_doc";
    type Args = ApiDocArgs;
    type Output = String;
    type Error = DocIndexError;

    fn description(&self) -> String {
        "Get the full definition of a host API item or module: the declaration, \
         the inherent methods, and the operator impls. \
         Pass a `::`-separated path like `prelude::Order` or a single name from the prelude."
            .to_string()
    }

    fn map_error(&self, error: Self::Error) -> ToolExecutionError {
        model_visible(error)
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "The `::`-separated path of the item or module, for example `prelude::Order` or `Order`."
                }
            },
            "required": ["path"]
        })
    }

    async fn call(
        &self,
        _rig_context: &mut rig_core::tool::ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        self.index.render_doc(&args.path)
    }
}

#[cfg(test)]
mod tests {
    use rig_core::tool::ToolErrorKind;

    use super::*;
    use crate::doc_index::Closest;

    #[tokio::test(flavor = "current_thread")]
    async fn api_index_lists_prelude_and_modules() {
        let tool = ApiIndexTool::new(Arc::new(crate::doc_index::tests::fixture_index()));

        let listing = Tool::call(
            &tool,
            &mut rig_core::tool::ToolContext::new(),
            ApiIndexArgs { module: None },
        )
        .await
        .expect("prelude exists");
        assert!(listing.contains("fn submit_order"));

        let listing = Tool::call(
            &tool,
            &mut rig_core::tool::ToolContext::new(),
            ApiIndexArgs {
                module: Some("prelude::indicators".to_string()),
            },
        )
        .await
        .expect("module exists");
        assert_eq!(listing, "fn zscore\n");

        let err = Tool::call(
            &tool,
            &mut rig_core::tool::ToolContext::new(),
            ApiIndexArgs {
                module: Some("nope".to_string()),
            },
        )
        .await
        .expect_err("the path does not resolve");
        assert!(matches!(err, DocIndexError::ModuleNotFound(..)));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn api_doc_renders_definitions_and_reports_unknown_paths() {
        let tool = ApiDocTool::new(Arc::new(crate::doc_index::tests::fixture_index()));

        let doc = Tool::call(
            &tool,
            &mut rig_core::tool::ToolContext::new(),
            ApiDocArgs {
                path: "decimal".to_string(),
            },
        )
        .await
        .expect("re-export resolves");
        assert!(doc.contains("macro_rules! decimal"));

        let err = Tool::call(
            &tool,
            &mut rig_core::tool::ToolContext::new(),
            ApiDocArgs {
                path: "nope".to_string(),
            },
        )
        .await
        .expect_err("the path does not resolve");
        assert!(matches!(err, DocIndexError::ItemNotFound(..)));
    }

    /// The model must read the text of the query error, not the redacted
    /// default of `ToolExecutionError::from_error`.
    #[test]
    fn query_errors_stay_visible_to_the_model() {
        let index = Arc::new(crate::doc_index::tests::fixture_index());
        let index_tool = ApiIndexTool::new(Arc::clone(&index));
        let doc_tool = ApiDocTool::new(index);

        let mapped = index_tool.map_error(DocIndexError::ModuleNotFound(
            "nope".to_string(),
            Closest::default(),
        ));
        let feedback = mapped.model_feedback().expect("the feedback is text");
        assert!(feedback.contains("nope"), "{feedback}");
        assert!(feedback.contains("api_index"), "{feedback}");
        assert_ne!(feedback, "the tool failed");

        let mapped = doc_tool.map_error(DocIndexError::ItemNotFound(
            "Order".to_string(),
            Closest::default(),
        ));
        let feedback = mapped.model_feedback().expect("the feedback is text");
        assert!(feedback.contains("Order"), "{feedback}");
        assert!(feedback.contains("api_index"), "{feedback}");
        assert_eq!(mapped.retryable(), Some(false));
    }

    /// An item that resolves but does not render is not a missing item: the
    /// listing shows it, so the error keeps the `other` kind and says the
    /// item exists.
    #[test]
    fn a_resolved_item_that_cannot_render_is_not_reported_missing() {
        let doc_tool = ApiDocTool::new(Arc::new(crate::doc_index::tests::fixture_index()));

        let mapped = doc_tool.map_error(DocIndexError::RenderFailed("Candle".to_string()));
        let feedback = mapped.model_feedback().expect("the feedback is text");
        assert!(feedback.contains("Candle"), "{feedback}");
        assert!(feedback.contains("exists"), "{feedback}");
        assert_eq!(mapped.kind(), ToolErrorKind::Other);
        assert_eq!(mapped.retryable(), Some(false));

        // A missing item still maps to `not_found`.
        let mapped = doc_tool.map_error(DocIndexError::ItemNotFound(
            "Candle".to_string(),
            Closest::default(),
        ));
        assert_eq!(mapped.kind(), ToolErrorKind::NotFound);
    }
}
