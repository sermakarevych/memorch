import { execFileSync } from "node:child_process";

const HOOK_TIMEOUT_MS = 10_000;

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

interface CachedSystemBlocks {
  prompt: string;
  blocks: string[];
}

interface SystemTransformHook {
  "experimental.chat.system.transform": (
    input: SystemTransformInput,
    output: SystemTransformOutput,
  ) => Promise<void>;
}

const cachedSystemBlocksBySessionId = new Map<string, CachedSystemBlocks>();

export const MemOrchPlugin = async (): Promise<SystemTransformHook> => {
  return {
    "experimental.chat.system.transform": async (
      input: SystemTransformInput,
      output: SystemTransformOutput,
    ): Promise<void> => {
      const memorchIsBypassed = process.env.MEMORCH_BYPASS === "1";
      if (memorchIsBypassed) {
        return;
      }
      const sessionId = sessionIdFromInput(input);
      const prompt = promptFromInput(input);
      try {
        const blocks = systemBlocksForTurn(sessionId, prompt, input);
        appendSystemBlocks(output, blocks);
      } catch (error) {
        process.stderr.write(hookFailureDiagnostic(sessionId, error));
        return;
      }
    },
  };
};

function sessionIdFromInput(input: SystemTransformInput): string {
  if (typeof input.sessionID === "string" && input.sessionID !== "") {
    return input.sessionID;
  }
  if (typeof input.session_id === "string" && input.session_id !== "") {
    return input.session_id;
  }
  return "default";
}

function promptFromInput(input: SystemTransformInput): string {
  if (typeof input.prompt === "string") {
    return input.prompt;
  }
  return "";
}

function systemBlocksForTurn(
  sessionId: string,
  prompt: string,
  input: SystemTransformInput,
): string[] {
  const cachedBlocks = cachedSystemBlocksForPrompt(sessionId, prompt);
  if (cachedBlocks !== undefined) {
    return cachedBlocks;
  }
  const cwd = cwdFromInput(input);
  const fetchedBlocks = fetchSystemBlocksFromHook(sessionId, prompt, cwd);
  rememberSystemBlocksForSession(sessionId, prompt, fetchedBlocks);
  return fetchedBlocks;
}

function cachedSystemBlocksForPrompt(sessionId: string, prompt: string): string[] | undefined {
  const cachedSystemBlocks = cachedSystemBlocksBySessionId.get(sessionId);
  if (cachedSystemBlocks === undefined) {
    return undefined;
  }
  const cachedPromptDoesNotMatchPrompt = cachedSystemBlocks.prompt !== prompt;
  if (cachedPromptDoesNotMatchPrompt) {
    return undefined;
  }
  return cachedSystemBlocks.blocks;
}

function cwdFromInput(input: SystemTransformInput): string {
  if (typeof input.cwd === "string" && input.cwd !== "") {
    return input.cwd;
  }
  return process.cwd();
}

function fetchSystemBlocksFromHook(sessionId: string, prompt: string, cwd: string): string[] {
  const payload = hookPrePayload(sessionId, prompt, cwd);
  const stdout = runMemorchHookPre(payload);
  return extractSystemBlocks(stdout);
}

interface HookPrePayload {
  sessionID: string;
  session_id: string;
  prompt: string;
  cwd: string;
}

function hookPrePayload(sessionId: string, prompt: string, cwd: string): HookPrePayload {
  return {
    session_id: sessionId,
    sessionID: sessionId,
    prompt: prompt,
    cwd: cwd,
  };
}

function runMemorchHookPre(payload: HookPrePayload): string {
  return execFileSync("$memorch_bin", ["hook", "pre", "--harness", "opencode"], {
    input: JSON.stringify(payload),
    encoding: "utf-8",
    timeout: HOOK_TIMEOUT_MS,
  });
}

function extractSystemBlocks(raw: string): string[] {
  const parsed: unknown = JSON.parse(raw);
  if (typeof parsed !== "object" || parsed === null) {
    return [];
  }
  if (!("system_blocks" in parsed)) {
    return [];
  }
  const systemBlocks: unknown = parsed.system_blocks;
  if (!Array.isArray(systemBlocks)) {
    return [];
  }
  return systemBlocks.filter(
    (block: unknown): block is string => typeof block === "string" && block !== "",
  );
}

function rememberSystemBlocksForSession(
  sessionId: string,
  prompt: string,
  blocks: string[],
): void {
  cachedSystemBlocksBySessionId.set(sessionId, { prompt: prompt, blocks: blocks });
}

function appendSystemBlocks(output: SystemTransformOutput, blocks: string[]): void {
  for (const block of blocks) {
    output.system.push(block);
  }
}

function hookFailureDiagnostic(sessionId: string, error: unknown): string {
  const errorMessage = errorMessageFrom(error);
  return (
    "memorch opencode plugin: hook pre failed for session " +
    sessionId +
    ": " +
    errorMessage +
    "\n"
  );
}

function errorMessageFrom(error: unknown): string {
  if (error instanceof Error) {
    return error.message;
  }
  return String(error);
}
