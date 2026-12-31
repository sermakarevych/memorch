import { execFileSync } from "node:child_process";

/**
 * MemOrch OpenCode plugin.
 *
 * On each system-prompt transform, invokes `memorch hook pre --harness opencode`
 * via child_process with a JSON payload on stdin and pushes any returned
 * `system_blocks` into `output.system`.
 *
 * Set MEMORCH_BYPASS=1 in judge subprocess environments so MemOrch's own
 * judge calls never recurse back into this plugin. Fails open on any error.
 */

interface SystemTransformInput {
  sessionID?: string;
  session_id?: string;
  prompt?: string;
  cwd?: string;
  [key: string]: unknown;
}

interface SystemTransformOutput {
  system: string[];
}

export const MemOrchPlugin = async (): Promise<{
  "experimental.chat.system.transform": (
    input: SystemTransformInput,
    output: SystemTransformOutput,
  ) => Promise<void>;
}> => {
  return {
    "experimental.chat.system.transform": async (
      input: SystemTransformInput,
      output: SystemTransformOutput,
    ): Promise<void> => {
      if (process.env.MEMORCH_BYPASS === "1") {
        return;
      }
      try {
        const sessionId = input.sessionID ?? input.session_id ?? "default";
        const payload = {
          session_id: sessionId,
          sessionID: sessionId,
          prompt: typeof input.prompt === "string" ? input.prompt : "",
          cwd:
            typeof input.cwd === "string" && input.cwd ? input.cwd : process.cwd(),
        };
        const stdout = execFileSync(
          "memorch",
          ["hook", "pre", "--harness", "opencode"],
          {
            input: JSON.stringify(payload),
            encoding: "utf-8",
            timeout: 10_000,
          },
        );
        const parsed = JSON.parse(stdout) as { system_blocks?: unknown };
        if (Array.isArray(parsed.system_blocks)) {
          for (const block of parsed.system_blocks) {
            if (typeof block === "string" && block) {
              output.system.push(block);
            }
          }
        }
      } catch {
        return;
      }
    },
  };
};

export default MemOrchPlugin;
