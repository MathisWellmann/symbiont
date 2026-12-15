// Cordis plugin for CI PR reviews under DeepSeek Harness (`dsh`): injects the
// concatenated skill and reference markdown from `$DSH_REVIEW_SYSTEM_PROMPT_FILE`
// into the assembled system prompt with `interpolate: false` so literal
// `{{...}}` sequences in skills (such as GitHub/Forgejo `${{ secrets.* }}`
// examples) never trip `dsh-system-prompt`'s template validator.
import { readFileSync } from "node:fs";

export const name = "review-system-prompt";
export const inject = ["systemPrompt"];

export function apply(ctx) {
  const file = process.env.DSH_REVIEW_SYSTEM_PROMPT_FILE;
  if (!file) return;
  const text = readFileSync(file, "utf8");
  if (!text) return;
  ctx.systemPrompt.section({
    name: "review:skill",
    order: ctx.systemPrompt.getSectionOrder("DEPLOYMENT_PERSONA_SUFFIX") - 1,
    text,
    interpolate: false,
  });
}
