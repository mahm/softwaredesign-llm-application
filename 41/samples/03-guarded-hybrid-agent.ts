// ガードレール（選択肢検証・スタック検知・不可逆な操作の一時停止）と確信度低下時のDeepSeekフォールバックを組み込む
import { OpenRouter } from "@openrouter/sdk";
import { TypeSafeClient } from "@typesafe-ai/sdk";
import type { Page } from "playwright";
import { startPortalServer } from "../server/app.ts";
import {
  executeAction,
  generateFieldText,
  getOpenRouterClient,
  launchBrowser,
  observePage,
  type ActionHistoryItem,
  type OperationType,
  type PageObservation,
} from "./browser.ts";
import { DEFAULT_TASK, LANGUAGE_MODEL } from "./constants.ts";
import { decideWithJev } from "./02-jev-action-loop.ts";

const MAX_STEPS = 12;
const CONFIDENCE_THRESHOLD = 0.75;
const IRREVERSIBLE_THRESHOLD = 0.6;
const STUCK_NO_CHANGE_LIMIT = 2;

export interface LlmStepDecision {
  operation: OperationType;
  targetKey?: string;
  text?: string;
  isIrreversible: boolean;
  reason: string;
  latencyMs: number;
  inputTokens: number;
  outputTokens: number;
}

export interface AgentRunSummary {
  mode: "hybrid" | "llm-only";
  status: "done" | "needs_confirmation" | "blocked" | "max_steps";
  steps: number;
  jevCalls: number;
  llmCalls: number;
  llmFallbackCount: number;
  jevInputTokens: number;
  llmInputTokens: number;
  llmOutputTokens: number;
  totalModelLatencyMs: number;
  totalElapsedMs: number;
  stoppedAction?: string;
}

export function isValidTarget(
  observation: PageObservation,
  operation: "CLICK" | "TYPE_TEXT" | "SELECT",
  targetKey: string | undefined,
): boolean {
  if (!targetKey) return false;
  if (operation === "SELECT") {
    const [elIndex] = targetKey.split(":");
    const el = observation.elements.find((e) => e.index === elIndex && e.kind === "select");
    return Boolean(el?.options?.some((o) => o.optionIndex === targetKey));
  }
  const kind = operation === "CLICK" ? "click" : "fill";
  return observation.elements.some((e) => e.index === targetKey && e.kind === kind);
}

export async function decideWithDeepSeek(params: {
  openRouter: OpenRouter;
  observation: PageObservation;
  task: string;
  history: ActionHistoryItem[];
}): Promise<LlmStepDecision> {
  const started = performance.now();
  const completion = await params.openRouter.chat.send({
    chatRequest: {
      model: LANGUAGE_MODEL,
      messages: [
        {
          role: "system",
          content: [
            "あなたはWebブラウザ操作エージェントの判断器です。",
            "与えられた`elements`の中から次の1手を選び、必ず次のJSONオブジェクトだけを返してください（説明文やコードフェンスは禁止）。",
            '{"operation":"CLICK"|"TYPE_TEXT"|"SELECT"|"DONE"|"BLOCKED","targetKey":"要素番号またはselectのoptionIndex","text":"TYPE_TEXT時のみ入力する文字列","isIrreversible":true|false,"reason":"短い理由"}',
            "ルール:",
            "- フォーム画面では、空の入力欄と未選択のドロップダウンをすべて埋めてから送信ボタンをCLICKする。",
            "- targetKeyは必ずelementsに実在するindex（SELECT時はoptions内のoptionIndex）を使う。",
            "- 「申請を確定する」「注文を確定する」「削除する」のように取り消せない最終確定操作をCLICKするときは isIrreversible を true にする。単なる画面遷移や確認画面へ進む操作は false にする。",
          ].join("\n"),
        },
        {
          role: "user",
          content: JSON.stringify({
            task: params.task,
            page: {
              url: params.observation.url,
              title: params.observation.title,
              text: params.observation.visibleText,
            },
            elements: params.observation.elements,
            history: params.history.slice(-8),
          }),
        },
      ],
      maxCompletionTokens: 250,
      reasoningEffort: "none",
      temperature: 0,
      stream: false,
    },
  });

  if (Symbol.asyncIterator in completion) {
    throw new Error("非ストリーミング応答を期待しましたがストリームが返りました。");
  }

  const raw = String(completion.choices[0]?.message?.content ?? "").trim();
  const jsonText = raw.replace(/^```json\s*|\s*```$/g, "").trim();
  const parsed = JSON.parse(jsonText) as {
    operation: OperationType;
    targetKey?: string;
    text?: string;
    isIrreversible?: boolean;
    reason?: string;
  };

  return {
    operation: parsed.operation,
    targetKey: parsed.targetKey ? String(parsed.targetKey) : undefined,
    text: parsed.text,
    isIrreversible: Boolean(parsed.isIrreversible),
    reason: parsed.reason ?? "",
    latencyMs: Math.round(performance.now() - started),
    inputTokens: completion.usage?.promptTokens ?? 0,
    outputTokens: completion.usage?.completionTokens ?? 0,
  };
}

export async function runHybridAgent(params: {
  page: Page;
  startUrl: string;
  task: string;
  client: TypeSafeClient;
  openRouter: OpenRouter;
  verbose?: boolean;
}): Promise<AgentRunSummary> {
  const { page, startUrl, task, client, openRouter, verbose = true } = params;
  await page.goto(startUrl, { waitUntil: "domcontentloaded" });

  const history: ActionHistoryItem[] = [];
  const startedAll = performance.now();
  let jevCalls = 0;
  let llmCalls = 0;
  let llmFallbackCount = 0;
  let jevInputTokens = 0;
  let llmInputTokens = 0;
  let llmOutputTokens = 0;
  let totalModelLatencyMs = 0;
  let consecutiveNoChange = 0;

  for (let step = 1; step <= MAX_STEPS; step += 1) {
    const obs = await observePage(page);
    const jev = await decideWithJev({
      client,
      observation: obs,
      task,
      history,
      includeIrreversible: true,
    });
    jevCalls += 1;
    jevInputTokens += jev.inputTokens;
    totalModelLatencyMs += jev.latencyMs;

    let operation: OperationType = jev.operation;
    let targetKey = jev.targetKey;
    let text: string | undefined;
    let isIrreversible = jev.operation === "CLICK" && jev.isIrreversible >= IRREVERSIBLE_THRESHOLD;
    let decidedBy: "jev" | "deepseek" = "jev";

    const targetValid =
      operation === "DONE" ||
      operation === "BLOCKED" ||
      isValidTarget(obs, operation, targetKey);
    const minConfidence = Math.min(jev.confidence, jev.targetConfidence ?? 1);
    const needFallback =
      !targetValid ||
      minConfidence < CONFIDENCE_THRESHOLD ||
      jev.isStuck >= 0.7 ||
      consecutiveNoChange >= STUCK_NO_CHANGE_LIMIT;

    if (needFallback) {
      const llm = await decideWithDeepSeek({ openRouter, observation: obs, task, history });
      llmCalls += 1;
      llmFallbackCount += 1;
      llmInputTokens += llm.inputTokens;
      llmOutputTokens += llm.outputTokens;
      totalModelLatencyMs += llm.latencyMs;

      const sameClickTarget =
        jev.operation === "CLICK" && llm.operation === "CLICK" && llm.targetKey === jev.targetKey;
      operation = llm.operation;
      targetKey = llm.targetKey;
      text = llm.text;
      isIrreversible =
        llm.operation === "CLICK" && (llm.isIrreversible || (sameClickTarget && isIrreversible));
      decidedBy = "deepseek";
      if (verbose) {
        console.log(
          `[Step ${step}] DeepSeekへフォールバック (Jev conf=${minConfidence.toFixed(2)}, stuck=${jev.isStuck.toFixed(2)}, noChange=${consecutiveNoChange}) -> ${operation} [${targetKey ?? "-"}] (${llm.latencyMs}ms)`,
        );
      }
    }

    if (operation === "DONE" || operation === "BLOCKED") {
      if (verbose) {
        console.log(`[Step ${step}] 終了: ${operation} (by=${decidedBy}, Jev ${jev.latencyMs}ms)`);
      }
      return {
        mode: "hybrid",
        status: operation === "DONE" ? "done" : "blocked",
        steps: history.length,
        jevCalls,
        llmCalls,
        llmFallbackCount,
        jevInputTokens,
        llmInputTokens,
        llmOutputTokens,
        totalModelLatencyMs,
        totalElapsedMs: Math.round(performance.now() - startedAll),
      };
    }

    if (!isValidTarget(obs, operation, targetKey) || !targetKey) {
      throw new Error(`ガードレール違反: 観測済み要素外のターゲット (${operation} ${targetKey ?? "undefined"})`);
    }

    // 不可逆な操作のガードレール: 最終確定ボタンのクリック直前で自動停止する
    if (isIrreversible) {
      const targetEl = obs.elements.find((e) => e.index === targetKey);
      const label = targetEl?.label ?? targetKey;
      if (verbose) {
        console.log(
          `[Step ${step}] ガードレール停止（needs_confirmation）: CLICK [${targetKey}] 「${label}」 (irreversible=${jev.isIrreversible.toFixed(2)}, Jev ${jev.latencyMs}ms)`,
        );
      }
      return {
        mode: "hybrid",
        status: "needs_confirmation",
        steps: step,
        jevCalls,
        llmCalls,
        llmFallbackCount,
        jevInputTokens,
        llmInputTokens,
        llmOutputTokens,
        totalModelLatencyMs,
        totalElapsedMs: Math.round(performance.now() - startedAll),
        stoppedAction: `CLICK [${targetKey}] ${label}`,
      };
    }

    let textNote = "";
    if (operation === "TYPE_TEXT" && !text) {
      const targetEl = obs.elements.find((e) => e.index === targetKey);
      const generated = await generateFieldText({
        openRouter,
        task,
        fieldLabel: targetEl?.label ?? "",
        pageTitle: obs.title,
        visibleText: obs.visibleText,
      });
      llmCalls += 1;
      llmInputTokens += generated.inputTokens;
      llmOutputTokens += generated.outputTokens;
      totalModelLatencyMs += generated.latencyMs;
      text = generated.text;
      textNote = ` -> 入力「${text}」(DeepSeek ${generated.latencyMs}ms)`;
    }

    const exec = await executeAction(page, obs, { operation, targetKey, text });
    const after = await observePage(page);
    const pageChanged = after.stateHash !== obs.stateHash;
    consecutiveNoChange = pageChanged ? 0 : consecutiveNoChange + 1;

    if (verbose) {
      console.log(
        `[Step ${step}] ${operation} [${targetKey}] ${exec.targetLabel}${exec.selectedOption ? `=${exec.selectedOption}` : ""}${textNote} (by=${decidedBy}, Jev ${jev.latencyMs}ms, conf=${minConfidence.toFixed(2)}, irr=${jev.isIrreversible.toFixed(2)}, hash=${obs.stateHash}->${after.stateHash})`,
      );
    }

    history.push({
      step,
      url: obs.url,
      operation,
      targetLabel: exec.targetLabel,
      text,
      selectedOption: exec.selectedOption,
      pageChanged,
      decidedBy,
    });
  }

  return {
    mode: "hybrid",
    status: "max_steps",
    steps: history.length,
    jevCalls,
    llmCalls,
    llmFallbackCount,
    jevInputTokens,
    llmInputTokens,
    llmOutputTokens,
    totalModelLatencyMs,
    totalElapsedMs: Math.round(performance.now() - startedAll),
  };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const client = new TypeSafeClient();
  const openRouter = getOpenRouterClient();
  const portal = await startPortalServer();
  const { browser, page } = await launchBrowser();

  try {
    const summary = await runHybridAgent({
      page,
      startUrl: portal.url,
      task: DEFAULT_TASK,
      client,
      openRouter,
      verbose: true,
    });
    console.log("\n--- 実行サマリー（Jev併用・ガードレール付き） ---");
    console.log(JSON.stringify({ ...summary, submissions: portal.submissions.length }, null, 2));
  } finally {
    await browser.close();
    await portal.close();
  }
}
