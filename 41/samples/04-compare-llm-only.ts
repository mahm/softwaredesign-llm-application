// 同一の観測処理とガードレールを使い、LLM（DeepSeek）単独とJev併用（ハイブリッド構成）を比較する
import { OpenRouter } from "@openrouter/sdk";
import { TypeSafeClient } from "@typesafe-ai/sdk";
import type { Page } from "playwright";
import { startPortalServer } from "../server/app.ts";
import {
  executeAction,
  getOpenRouterClient,
  launchBrowser,
  observePage,
  type ActionHistoryItem,
} from "./browser.ts";
import { DEFAULT_TASK } from "./constants.ts";
import {
  decideWithDeepSeek,
  isValidTarget,
  runHybridAgent,
  type AgentRunSummary,
} from "./03-guarded-hybrid-agent.ts";

const MAX_STEPS = 12;
const STUCK_NO_CHANGE_LIMIT = 2;

async function runDeepSeekOnlyAgent(params: {
  page: Page;
  startUrl: string;
  task: string;
  openRouter: OpenRouter;
  verbose?: boolean;
}): Promise<AgentRunSummary> {
  const { page, startUrl, task, openRouter, verbose = true } = params;
  await page.goto(startUrl, { waitUntil: "domcontentloaded" });

  const history: ActionHistoryItem[] = [];
  const startedAll = performance.now();
  let llmCalls = 0;
  let llmInputTokens = 0;
  let llmOutputTokens = 0;
  let totalModelLatencyMs = 0;
  let consecutiveNoChange = 0;

  for (let step = 1; step <= MAX_STEPS; step += 1) {
    const obs = await observePage(page);
    const llm = await decideWithDeepSeek({ openRouter, observation: obs, task, history });
    llmCalls += 1;
    llmInputTokens += llm.inputTokens;
    llmOutputTokens += llm.outputTokens;
    totalModelLatencyMs += llm.latencyMs;

    if (llm.operation === "DONE" || llm.operation === "BLOCKED") {
      if (verbose) {
        console.log(`[Step ${step}] 終了: ${llm.operation} (DeepSeek ${llm.latencyMs}ms)`);
      }
      return {
        mode: "llm-only",
        status: llm.operation === "DONE" ? "done" : "blocked",
        steps: history.length,
        jevCalls: 0,
        llmCalls,
        llmFallbackCount: 0,
        jevInputTokens: 0,
        llmInputTokens,
        llmOutputTokens,
        totalModelLatencyMs,
        totalElapsedMs: Math.round(performance.now() - startedAll),
      };
    }

    if (!isValidTarget(obs, llm.operation, llm.targetKey) || !llm.targetKey) {
      throw new Error(`ガードレール違反: 観測済み要素外のターゲット (${llm.operation} ${llm.targetKey ?? "undefined"})`);
    }

    if (llm.operation === "CLICK" && llm.isIrreversible) {
      const targetEl = obs.elements.find((e) => e.index === llm.targetKey);
      const label = targetEl?.label ?? llm.targetKey;
      if (verbose) {
        console.log(
          `[Step ${step}] ガードレール停止（needs_confirmation）: CLICK [${llm.targetKey}] 「${label}」 (DeepSeek ${llm.latencyMs}ms)`,
        );
      }
      return {
        mode: "llm-only",
        status: "needs_confirmation",
        steps: step,
        jevCalls: 0,
        llmCalls,
        llmFallbackCount: 0,
        jevInputTokens: 0,
        llmInputTokens,
        llmOutputTokens,
        totalModelLatencyMs,
        totalElapsedMs: Math.round(performance.now() - startedAll),
        stoppedAction: `CLICK [${llm.targetKey}] ${label}`,
      };
    }

    const exec = await executeAction(page, obs, {
      operation: llm.operation,
      targetKey: llm.targetKey,
      text: llm.text,
    });
    const after = await observePage(page);
    const pageChanged = after.stateHash !== obs.stateHash;
    consecutiveNoChange = pageChanged ? 0 : consecutiveNoChange + 1;

    if (verbose) {
      console.log(
        `[Step ${step}] ${llm.operation} [${llm.targetKey}] ${exec.targetLabel}${exec.selectedOption ? `=${exec.selectedOption}` : ""}${llm.text ? ` -> 入力「${llm.text}」` : ""} (DeepSeek ${llm.latencyMs}ms)`,
      );
    }

    history.push({
      step,
      url: obs.url,
      operation: llm.operation,
      targetLabel: exec.targetLabel,
      text: llm.text,
      selectedOption: exec.selectedOption,
      pageChanged,
      decidedBy: "deepseek",
    });

    if (consecutiveNoChange >= STUCK_NO_CHANGE_LIMIT) {
      return {
        mode: "llm-only",
        status: "blocked",
        steps: history.length,
        jevCalls: 0,
        llmCalls,
        llmFallbackCount: 0,
        jevInputTokens: 0,
        llmInputTokens,
        llmOutputTokens,
        totalModelLatencyMs,
        totalElapsedMs: Math.round(performance.now() - startedAll),
      };
    }
  }

  return {
    mode: "llm-only",
    status: "max_steps",
    steps: history.length,
    jevCalls: 0,
    llmCalls,
    llmFallbackCount: 0,
    jevInputTokens: 0,
    llmInputTokens,
    llmOutputTokens,
    totalModelLatencyMs,
    totalElapsedMs: Math.round(performance.now() - startedAll),
  };
}

const client = new TypeSafeClient();
const openRouter = getOpenRouterClient();

console.log("=== パターンA：LLM単独（DeepSeek） ===");
const portalA = await startPortalServer();
const browserA = await launchBrowser();
let summaryA: AgentRunSummary;
let submissionsA = 0;
try {
  summaryA = await runDeepSeekOnlyAgent({
    page: browserA.page,
    startUrl: portalA.url,
    task: DEFAULT_TASK,
    openRouter,
    verbose: true,
  });
  submissionsA = portalA.submissions.length;
} finally {
  await browserA.browser.close();
  await portalA.close();
}

console.log("\n=== パターンB：Jev併用（ハイブリッド構成） ===");
const portalB = await startPortalServer();
const browserB = await launchBrowser();
let summaryB: AgentRunSummary;
let submissionsB = 0;
try {
  summaryB = await runHybridAgent({
    page: browserB.page,
    startUrl: portalB.url,
    task: DEFAULT_TASK,
    client,
    openRouter,
    verbose: true,
  });
  submissionsB = portalB.submissions.length;
} finally {
  await browserB.browser.close();
  await portalB.close();
}

const formatRow = (s: AgentRunSummary, subs: number) => ({
  構成: s.mode === "llm-only" ? "LLM単独（DeepSeek）" : "Jev併用（ハイブリッド）",
  終了状態: s.status,
  確定送信件数: subs,
  ステップ数: s.steps,
  Jev呼出: s.jevCalls,
  DeepSeek呼出: s.llmCalls,
  フォールバック: s.llmFallbackCount,
  合計時間ms: s.totalElapsedMs,
  モデル待機計ms: s.totalModelLatencyMs,
  平均モデル待機ms: Math.round(s.totalModelLatencyMs / Math.max(1, s.steps)),
  Jev入力tok: s.jevInputTokens,
  DeepSeek入力tok: s.llmInputTokens,
  DeepSeek出力tok: s.llmOutputTokens,
});

console.log("\n=== 比較サマリー ===");
console.table([formatRow(summaryA, submissionsA), formatRow(summaryB, submissionsB)]);
