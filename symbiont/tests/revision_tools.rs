// SPDX-License-Identifier: MPL-2.0
//! The revision tools: the pipeline as tool calls, inside one agent run.
//!
//! One test per binary: [`symbiont::Runtime`] is a process-wide singleton,
//! so every scenario runs in sequence in the one test below.
mod common;

use std::sync::{
    Arc,
    Mutex,
};

use common::{
    ScriptedAgent,
    Turn,
};
use rig_core::tool::Tool;
use symbiont::{
    BuildRecord,
    BuildRevisionArgs,
    BuildRevisionTool,
    DocMode,
    EditRevisionArgs,
    EditRevisionTool,
    EvaluateRevisionArgs,
    EvaluateRevisionError,
    EvaluateRevisionTool,
    Evaluation,
    Profile,
    Revision,
    RevisionToolError,
    Runtime,
    SubmitRevisionArgs,
    SubmitRevisionTool,
    ThinkingLevel,
    ToolBuildOutcome,
};

/// What the scripted model read back from its tool calls, in call order.
type Verdicts = Arc<Mutex<Vec<String>>>;

async fn build(rt: &'static Runtime, code: &str) -> Result<String, RevisionToolError> {
    Tool::call(
        &BuildRevisionTool::new(rt),
        &mut rig_core::tool::ToolContext::new(),
        BuildRevisionArgs::new(code),
    )
    .await
}

async fn edit(rt: &'static Runtime, args: EditRevisionArgs) -> Result<String, RevisionToolError> {
    Tool::call(
        &EditRevisionTool::new(rt),
        &mut rig_core::tool::ToolContext::new(),
        args,
    )
    .await
}

async fn submit(revision: u64) -> Result<String, RevisionToolError> {
    Tool::call(
        &SubmitRevisionTool,
        &mut rig_core::tool::ToolContext::new(),
        SubmitRevisionArgs::new(Revision::new(revision)),
    )
    .await
}

/// The model's first run: it builds through the tool, reads each verdict,
/// and answers with the code that built.
async fn build_reject_repeat_register(rt: &'static Runtime, seen: Verdicts) -> String {
    let record = |verdict: String| seen.lock().expect("not poisoned").push(verdict);
    // An invented helper: a compile error rustc has no fix for.
    let broken = "fn tool_step(x: f64) -> f64 { triple(x) }";
    record(build(rt, broken).await.expect("a rejection is an answer"));
    // The same code again is answered from memory.
    record(build(rt, broken).await.expect("a repeat is an answer"));
    // A parse failure costs no build.
    record(
        build(rt, "fn tool_step(x: f64) -> f64 { x * ")
            .await
            .expect("a parse rejection is an answer"),
    );
    // A fenced candidate is unwrapped; this one builds.
    record(
        build(rt, "```rust\nfn tool_step(x: f64) -> f64 { x * 3.0 }\n```")
            .await
            .expect("a registration is an answer"),
    );
    // From now on the lane changes what it has: a complete candidate is
    // refused by either tool, before any build.
    record(
        build(rt, "fn tool_step(x: f64) -> f64 { x * 3.0 }")
            .await
            .expect_err("a complete candidate after a registration is refused")
            .to_string(),
    );
    record(
        edit(
            rt,
            EditRevisionArgs::new("fn tool_step(x: f64) -> f64 { x * 4.0 }"),
        )
        .await
        .expect_err("a complete candidate is no edit")
        .to_string(),
    );
    // The model answers with the code it built: the response path finds it
    // registered already.
    "Built and checked.\n```rust\nfn tool_step(x: f64) -> f64 { x * 3.0 }\n```".to_string()
}

#[tokio::test]
#[cfg_attr(
    miri,
    ignore = "compiles and dlopens dylibs, which Miri does not support"
)]
#[tracing_test::traced_test]
#[expect(
    clippy::too_many_lines,
    reason = "The Runtime singleton allows one runtime per process, so every scenario lives in one sequential test"
)]
async fn revision_tools_drive_the_pipeline_from_inside_a_run() {
    symbiont::evolvable! {
        fn tool_step(x: f64) -> f64 {
            x
        }
    };
    let rt = Runtime::new(SYMBIONT_DECLS, SYMBIONT_PRELUDE, Profile::Debug)
        .await
        .expect("Can init");

    // -- Outside an evolution the tools have no lane and refuse -------------

    let err = build(rt, "fn tool_step(x: f64) -> f64 { x * 2.0 }")
        .await
        .expect_err("no lane is attached outside `evolve`");
    assert_eq!(err, RevisionToolError::OutsideEvolve);
    assert_eq!(rt.revision_count(), 1, "nothing was built");

    // -- `build_revision`: reject, remember, register, then answer ----------

    let verdicts: Verdicts = Arc::default();
    let seen = Arc::clone(&verdicts);
    let agent = ScriptedAgent::new([Turn::with_tools(move || {
        build_reject_repeat_register(rt, seen)
    })]);
    let info = rt
        .evolve(&agent, "Triple the input.")
        .await
        .expect("the run ends in a registered revision");
    assert_eq!(info.revision(), Revision::new(1));
    assert_eq!(rt.active_revision(), Revision::new(1));
    assert_eq!(tool_step(2.0), 6.0, "the tool-built revision is active");
    assert_eq!(rt.revision_count(), 2, "one revision, built once");

    let verdicts = verdicts.lock().expect("not poisoned").clone();
    assert_eq!(verdicts.len(), 6);
    assert!(
        verdicts[0].contains("failed to compile") && verdicts[0].contains("[E1]"),
        "the compile verdict is the response nudge: {}",
        verdicts[0]
    );
    assert!(
        verdicts[1].starts_with("You already sent this exact code"),
        "{}",
        verdicts[1]
    );
    assert!(
        verdicts[1].ends_with(&verdicts[0]),
        "the repeat quotes the earlier verdict"
    );
    assert!(
        verdicts[2].contains("not valid Rust"),
        "the parse verdict is the response nudge: {}",
        verdicts[2]
    );
    assert!(
        verdicts[3].starts_with("Registered revision 1.\n"),
        "{}",
        verdicts[3]
    );
    assert!(
        verdicts[3].contains("Revisions built in this lane: 1. Build budget: 2 of 10 used."),
        "the repeat and the parse failure spent no build: {}",
        verdicts[3]
    );
    for refusal in &verdicts[4..] {
        assert!(
            refusal.starts_with("send a change, not a complete candidate")
                && refusal.contains("revisions 1 are registered")
                && refusal.contains("`base` = 1"),
            "a complete candidate after a registration is refused: {refusal}"
        );
    }

    // The trace records every tool build under the attempt whose run made
    // it, and the response's own build as a deduplication.
    let trace = info.trace();
    assert_eq!(trace.attempts().len(), 1);
    let stages = trace.attempts()[0].stages();
    let outcomes: Vec<&ToolBuildOutcome> = stages
        .tool_builds()
        .iter()
        .map(|build| build.outcome())
        .collect();
    // The refused complete candidates never entered the pipeline, but the
    // trace shows them.
    assert_eq!(outcomes.len(), 6);
    assert!(
        matches!(outcomes[0], ToolBuildOutcome::Rejected { kind, .. } if kind == "compile"),
        "{outcomes:?}"
    );
    assert_eq!(outcomes[1], &ToolBuildOutcome::Repeated);
    assert!(
        matches!(outcomes[2], ToolBuildOutcome::Rejected { kind, .. } if kind == "parse"),
        "{outcomes:?}"
    );
    assert_eq!(
        outcomes[3],
        &ToolBuildOutcome::Registered {
            revision: Revision::new(1)
        }
    );
    for refused in &outcomes[4..] {
        assert!(
            matches!(refused, ToolBuildOutcome::Rejected { kind, .. } if kind == "edit_required"),
            "{outcomes:?}"
        );
    }
    assert_eq!(
        stages
            .tool_builds()
            .iter()
            .map(|build| build.tool().as_str())
            .collect::<Vec<_>>(),
        [
            "build_revision",
            "build_revision",
            "build_revision",
            "build_revision",
            "build_revision",
            "edit_revision"
        ],
        "{stages:?}"
    );
    assert!(
        matches!(
            stages.build(),
            Some(BuildRecord::Deduped { revision, .. }) if *revision == Revision::new(1)
        ),
        "the response's code was the tool-built revision: {:?}",
        stages.build()
    );

    // -- `submit_revision`: two candidates, a choice, no code in the reply --

    let verdicts: Verdicts = Arc::default();
    let seen = Arc::clone(&verdicts);
    let agent = ScriptedAgent::new([Turn::with_tools(move || build_two_and_choose(rt, seen))]);
    let info = rt
        .evolve(&agent, "Try two variants and keep the better one.")
        .await
        .expect("the choice is the answer");
    assert_eq!(
        info.revision(),
        Revision::new(3),
        "the chosen one, not the last built"
    );
    assert_eq!(tool_step(2.0), 12.0, "the chosen revision is active");
    assert_eq!(rt.revision_count(), 4);
    let verdicts = verdicts.lock().expect("not poisoned").clone();
    assert!(
        matches!(&verdicts[..], [_, _, refused, chosen]
            if refused.contains("not built in this lane") && chosen.starts_with("Revision 3 is chosen.")),
        "{verdicts:#?}"
    );
    let stages = info.trace().attempts()[0].stages();
    assert_eq!(stages.tool_builds().len(), 2);
    assert!(
        stages.build().is_none(),
        "a chosen revision spends no build in the response path: {:?}",
        stages.build()
    );

    // -- A run that builds but does not choose is nudged for the choice ----

    let agent = ScriptedAgent::new([
        Turn::with_tools(move || build_and_forget(rt)),
        // The nudge names the text form; the model uses it.
        Turn::reply("Keeping the faster one.\nrevision: 4"),
    ]);
    let info = rt
        .evolve(&agent, "Halve the input.")
        .await
        .expect("the text form of the choice is accepted");
    assert_eq!(info.revision(), Revision::new(4));
    assert_eq!(agent.calls(), 2);
    let nudge = agent.prompt(1);
    assert!(
        nudge.contains("You built revisions 4 with the tools but did not choose one"),
        "{nudge}"
    );
    assert!(nudge.contains("`revision: N`"), "{nudge}");
    assert!(
        matches!(
            info.trace().attempts()[0].ladder(),
            symbiont::LadderEvent::SelfHeal { kind, .. } if kind == "unsubmitted"
        ),
        "{:?}",
        info.trace().attempts()[0].ladder()
    );

    // -- `edit_revision`: anchors on the last verdict, hunks on a revision --

    let verdicts: Verdicts = Arc::default();
    let seen = Arc::clone(&verdicts);
    let agent = ScriptedAgent::new([Turn::with_tools(move || edit_repair_and_vary(rt, seen))]);
    let info = rt
        .evolve(&agent, "Scale the input.")
        .await
        .expect("the edited candidate is chosen");
    assert_eq!(info.revision(), Revision::new(6));
    assert_eq!(tool_step(1.0), 8.0);
    let verdicts = verdicts.lock().expect("not poisoned").clone();
    assert_eq!(verdicts.len(), 7, "{verdicts:#?}");
    assert!(verdicts[0].contains("nothing to edit"), "{}", verdicts[0]);
    assert!(
        verdicts[1].contains("[E1] replaces `scale`"),
        "the verdict names the anchor: {}",
        verdicts[1]
    );
    assert!(
        verdicts[2].starts_with("Registered revision 5."),
        "the anchor repaired the last candidate: {}",
        verdicts[2]
    );
    assert!(
        verdicts[3].starts_with("Registered revision 6."),
        "the hunk edited a registered revision: {}",
        verdicts[3]
    );
    assert!(
        verdicts[4].contains("could not be applied"),
        "a search without a match is the edit nudge: {}",
        verdicts[4]
    );
    assert!(
        verdicts[5].contains("revision 99 is not registered"),
        "{}",
        verdicts[5]
    );
    assert_eq!(
        rt.revision_code(Revision::new(6)).as_deref(),
        Some("fn tool_step(x: f64) -> f64 { x * 8.0 }")
    );
    let stages = info.trace().attempts()[0].stages();
    let tools: Vec<&str> = stages
        .tool_builds()
        .iter()
        .map(|build| build.tool().as_str())
        .collect();
    assert_eq!(
        tools,
        [
            "build_revision",
            "edit_revision",
            "edit_revision",
            "edit_revision"
        ],
        "a refused call is no build"
    );
    assert_eq!(
        stages.tool_builds()[1]
            .stages()
            .edits()
            .map(|edits| edits.anchors),
        Some(1)
    );
    assert_eq!(
        stages.tool_builds()[2]
            .stages()
            .edits()
            .map(|edits| edits.hunks),
        Some(1)
    );

    // -- `evaluate_revision`: the host's score closes the loop --------------

    // The host's fitness: distance from `x * 10` over a few inputs, run
    // against the revision under test through the typed handle.
    let evaluate = EvaluateRevisionTool::new(
        rt,
        "Score a revision: the summed distance from the target over ten inputs. Lower is better",
        async |revision: Revision| {
            let f = tool_step_fn(revision).ok_or("the revision is not registered")?;
            let distance: f64 = (1..=10)
                .map(|i| (f.get()(f64::from(i)) - 10.0 * f64::from(i)).abs())
                .sum();
            // The leaderboard ranks higher scores first.
            Ok(Evaluation::new(format!("distance: {distance:.1}")).with_score(100.0 - distance))
        },
    )
    .with_stopping_rule(3);
    let verdicts: Verdicts = Arc::default();
    let seen = Arc::clone(&verdicts);
    let agent = ScriptedAgent::new([Turn::with_tools(move || {
        build_evaluate_and_choose(rt, evaluate, seen)
    })]);
    let info = rt
        .evolve(&agent, "Get as close to ten times the input as you can.")
        .await
        .expect("the better candidate is chosen");
    assert_eq!(info.revision(), Revision::new(8));
    assert_eq!(tool_step(1.0), 10.0);
    let verdicts = verdicts.lock().expect("not poisoned").clone();
    assert_eq!(verdicts.len(), 6, "{verdicts:#?}");
    assert!(
        verdicts[2].starts_with("Revision 7:\ndistance: 55.0\n\nLeaderboard of this task"),
        "a scored report ends with the leaderboard: {}",
        verdicts[2]
    );
    assert!(
        verdicts[3].starts_with("Revision 8:\ndistance: 0.0\n")
            && verdicts[3].contains("1. revision 8: 100.0000  <- best")
            && verdicts[3].contains("2. revision 7: 45.0000"),
        "{}",
        verdicts[3]
    );
    assert!(
        verdicts[4].starts_with("Revision 6 (active):\n") && verdicts[4].contains("reference only"),
        "omitting the revision evaluates the active one, listed for reference: {}",
        verdicts[4]
    );

    // -- `with_revision_tools` registers the set and explains it -----------

    let builder = symbiont::agent_builder(
        None,
        DocMode::Inline,
        "http://127.0.0.1:8321/v1",
        "",
        "model",
        ThinkingLevel::Disabled,
    )
    .await
    .expect("building a local agent needs no network");
    let agent = symbiont::with_revision_tools(builder, rt).build();
    let mut names: Vec<String> = agent
        .tool_definitions(None)
        .await
        .expect("the tool server answers")
        .into_iter()
        .map(|def| def.name.to_string())
        .collect();
    names.sort();
    assert_eq!(
        names,
        [
            "build_revision",
            "edit_revision",
            "revision_source",
            "submit_revision"
        ]
    );
    let spec = agent.run_spec();
    let preamble = spec.preamble.expect("the builder set a preamble");
    assert!(
        preamble.contains("# Output contract"),
        "the base prompt stays"
    );
    assert!(preamble.contains("# Revision tools"), "{preamble}");
    assert!(
        preamble.contains("at most 10 candidates to the\ncompiler per task"),
        "the budget is the runtime's: {preamble}"
    );
    assert_eq!(spec.max_turns, Some(symbiont::DOC_TOOLS_MAX_TURNS));
}

/// Two variants, both evaluated with the host's tool, then the better one.
async fn build_evaluate_and_choose<F, Fut>(
    rt: &'static Runtime,
    evaluate: EvaluateRevisionTool<F>,
    seen: Verdicts,
) -> String
where
    F: Fn(Revision) -> Fut + Send + Sync,
    Fut: Future<Output = Result<Evaluation, String>> + Send,
{
    let record = |verdict: String| seen.lock().expect("not poisoned").push(verdict);
    record(
        build(rt, "fn tool_step(x: f64) -> f64 { x * 9.0 }")
            .await
            .expect("registered"),
    );
    record(
        edit(
            rt,
            EditRevisionArgs::new("<<<<<<< SEARCH\n9.0\n=======\n10.0\n>>>>>>> REPLACE"),
        )
        .await
        .expect("registered"),
    );
    for revision in [Some(7), Some(8), None] {
        record(
            Tool::call(
                &evaluate,
                &mut rig_core::tool::ToolContext::new(),
                EvaluateRevisionArgs::new(revision.map(Revision::new)),
            )
            .await
            .expect("registered revisions evaluate"),
        );
    }
    let err = Tool::call(
        &evaluate,
        &mut rig_core::tool::ToolContext::new(),
        EvaluateRevisionArgs::new(Some(Revision::new(99))),
    )
    .await
    .expect_err("not registered");
    assert!(
        matches!(err, EvaluateRevisionError::UnknownRevision { requested, .. } if requested == Revision::new(99)),
        "{err:?}"
    );
    record(submit(8).await.expect("built here"));
    "Revision 8 hits the target exactly.".to_string()
}

/// A broken candidate, repaired by an anchor on its verdict, then varied
/// by a hunk against the registered revision; two refusals on the way.
async fn edit_repair_and_vary(rt: &'static Runtime, seen: Verdicts) -> String {
    let record = |verdict: String| seen.lock().expect("not poisoned").push(verdict);
    // A fresh lane has nothing to edit yet.
    record(
        edit(rt, EditRevisionArgs::new("E1 => 7.0"))
            .await
            .expect_err("no base yet")
            .to_string(),
    );
    // An undefined name: the compiler underlines exactly `scale`.
    record(
        build(rt, "fn tool_step(x: f64) -> f64 { x * scale }")
            .await
            .expect("rejected"),
    );
    record(
        edit(rt, EditRevisionArgs::new("E1 => 7.0"))
            .await
            .expect("registered"),
    );
    record(
        edit(
            rt,
            EditRevisionArgs::against(
                Revision::new(5),
                "<<<<<<< SEARCH\n7.0\n=======\n8.0\n>>>>>>> REPLACE",
            ),
        )
        .await
        .expect("registered"),
    );
    record(
        edit(
            rt,
            EditRevisionArgs::new("<<<<<<< SEARCH\n9.0\n=======\n10.0\n>>>>>>> REPLACE"),
        )
        .await
        .expect("a failed edit is an answer"),
    );
    record(
        edit(
            rt,
            EditRevisionArgs::against(Revision::new(99), "E1 => 1.0"),
        )
        .await
        .expect_err("not registered")
        .to_string(),
    );
    record(submit(6).await.expect("built here"));
    "Revision 6 scales by eight.".to_string()
}

/// Two candidates through the tool; the model then tries to choose a
/// revision it did not build, and chooses one it did.
async fn build_two_and_choose(rt: &'static Runtime, seen: Verdicts) -> String {
    let record = |verdict: String| seen.lock().expect("not poisoned").push(verdict);
    record(
        build(rt, "fn tool_step(x: f64) -> f64 { x * 5.0 }")
            .await
            .expect("registered"),
    );
    record(
        edit(
            rt,
            EditRevisionArgs::new("<<<<<<< SEARCH\n5.0\n=======\n6.0\n>>>>>>> REPLACE"),
        )
        .await
        .expect("registered"),
    );
    record(
        submit(1)
            .await
            .expect_err("revision 1 belongs to the earlier lane")
            .to_string(),
    );
    record(submit(3).await.expect("built here"));
    "Revision 3 multiplies by six, which the task asked for.".to_string()
}

/// One candidate through the tool, then a reply that neither chooses it
/// nor carries code.
async fn build_and_forget(rt: &'static Runtime) -> String {
    build(rt, "fn tool_step(x: f64) -> f64 { x / 2.0 }")
        .await
        .expect("registered");
    "I built a candidate that halves the input.".to_string()
}
