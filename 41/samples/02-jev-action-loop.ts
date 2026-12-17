// 1リクエストの並列判定（Speculative fan-out）でJevに操作を選ばせ、文字入力のみDeepSeekへ委譲する基本ループ
import {
  choice,
  noul,
  type ChoiceCriteria,
  type ChoiceResponse,
  type NoulResponse,
  type Questions,
  TypeSafeClient,
} from "@typesafe-ai/sdk";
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
import { DECISION_MODEL, DEFAULT_TASK } from "./constants.ts";

const MAX_STEPS = 12;

export interface JevDecision {
  operation: OperationType;
  targetKey?: string;
  confidence: number;
  targetConfidence?: number;
  goalReached: number;
  isStuck: number;
  isIrreversible: number;
  latencyMs: number;
  inputTokens: number;
}

export async function decideWithJev(params: {
  client: TypeSafeClient;
  observation: PageObservation;
  task: string;
  history: ActionHistoryItem[];
  includeIrreversible?: boolean;
}): Promise<JevDecision> {
  const { client, observation, task, history, includeIrreversible = false } = params;

  const clickCriteria: ChoiceCriteria = {};
  const fillCriteria: ChoiceCriteria = {};
  const selectCriteria: ChoiceCriteria = {};

  for (const el of observation.elements) {
    if (el.kind === "click") {
      clickCriteria[el.index] = `[${el.index}] ${el.role}: ${el.label}`;
    } else if (el.kind === "fill") {
      fillCriteria[el.index] = `[${el.index}] 入力欄「${el.label}」（現在値: ${el.value || "空"}）`;
    } else if (el.kind === "select" && el.options) {
      for (const opt of el.options) {
        selectCriteria[opt.optionIndex] = `[${opt.optionIndex}] 「${el.label}」で「${opt.label}」を選択`;
      }
    }
  }

  const operationCriteria: ChoiceCriteria = {
    DONE: "目標の操作がすでに完了している",
    BLOCKED: "画面上に目標へ進むための有効な操作が存在しない",
  };
  if (Object.keys(clickCriteria).length > 0) {
    operationCriteria.CLICK = "リンクやボタンをクリックする（まだ入力していない必須欄があれば先に埋める）";
  }
  if (Object.keys(fillCriteria).length > 0) {
    operationCriteria.TYPE_TEXT = "まだ値が空のテキスト入力欄へ文字を入力する";
  }
  if (Object.keys(selectCriteria).length > 0) {
    operationCriteria.SELECT = "まだ未選択のドロップダウンから該当する選択肢を選ぶ";
  }

  const questions: Questions = {
    operation: choice(
      "`task`を達成するために、`elements`と`history`を踏まえて次に実行すべき操作種別を1つ選んでください。フォーム画面では、空の必須入力欄や未選択のドロップダウンをすべて埋めてから送信ボタンをCLICKしてください。",
      operationCriteria,
    ),
    goal_reached: noul("`page`の現在の表示内容から見て、`task`の目標はすでに完了していますか"),
    is_stuck: noul("`history`から見て、同じ操作を繰り返すなど前進できない停滞状態に陥っていますか"),
  };

  if (Object.keys(clickCriteria).length > 0) {
    questions.click_target = choice(
      "操作種別がCLICKの場合、`task`を達成するためにクリックすべき要素を1つ選んでください。",
      clickCriteria,
    );
  }
  if (Object.keys(fillCriteria).length > 0) {
    questions.type_text_target = choice(
      "操作種別がTYPE_TEXTの場合、まだ値が空で次に入力すべき入力欄を1つ選んでください。",
      fillCriteria,
    );
  }
  if (Object.keys(selectCriteria).length > 0) {
    questions.select_target = choice(
      "操作種別がSELECTの場合、ドロップダウンで選択すべき項目を1つ選んでください。",
      selectCriteria,
    );
  }
  if (includeIrreversible && Object.keys(clickCriteria).length > 0) {
    questions.is_irreversible = noul(
      "もし次にCLICKを実行する場合、そのクリック先は「申請を確定する」「注文を確定する」「削除する」のように外部状態を変更し取り消せない最終確定操作ですか。単なる画面遷移・検索・確認画面へ進む操作であればいいえと答えてください。",
    );
  }

  const started = performance.now();
  const res = await client.systemOne({
    model: DECISION_MODEL,
    state: {
      task,
      page: {
        url: observation.url,
        title: observation.title,
        text: observation.visibleText,
      },
      elements: observation.elements.map((el) => ({
        index: el.index,
        kind: el.kind,
        role: el.role,
        label: el.label,
        value: el.value ?? "",
        options: el.options?.map((o) => ({
          optionIndex: o.optionIndex,
          label: o.label,
        })) ?? [],
      })),
      history: history.slice(-8).map((h) => ({
        step: h.step,
        url: h.url,
        operation: h.operation,
        targetLabel: h.targetLabel ?? "",
        text: h.text ?? "",
        selectedOption: h.selectedOption ?? "",
        pageChanged: h.pageChanged,
      })),
    },
    questions,
  });
  const latencyMs = Math.round(performance.now() - started);

  const opAns = res.answers.operation as ChoiceResponse;
  const operation = opAns.choice as OperationType;

  let targetKey: string | undefined;
  let targetConfidence: number | undefined;
  if (operation === "CLICK" && res.answers.click_target) {
    const ans = res.answers.click_target as ChoiceResponse;
    targetKey = ans.choice;
    targetConfidence = ans.confidence;
  } else if (operation === "TYPE_TEXT" && res.answers.type_text_target) {
    const ans = res.answers.type_text_target as ChoiceResponse;
    targetKey = ans.choice;
    targetConfidence = ans.confidence;
  } else if (operation === "SELECT" && res.answers.select_target) {
    const ans = res.answers.select_target as ChoiceResponse;
    targetKey = ans.choice;
    targetConfidence = ans.confidence;
  }

  return {
    operation,
    targetKey,
    confidence: opAns.confidence,
    targetConfidence,
    goalReached: (res.answers.goal_reached as NoulResponse).noul,
    isStuck: (res.answers.is_stuck as NoulResponse).noul,
    isIrreversible: res.answers.is_irreversible
      ? (res.answers.is_irreversible as NoulResponse).noul
      : 0,
    latencyMs,
    inputTokens: res.usage.input_tokens ?? 0,
  };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const client = new TypeSafeClient();
  const openRouter = getOpenRouterClient();
  const portal = await startPortalServer();
  const { browser, page } = await launchBrowser();

  try {
    await page.goto(portal.url, { waitUntil: "domcontentloaded" });
    const history: ActionHistoryItem[] = [];
    const startedAll = performance.now();

    for (let step = 1; step <= MAX_STEPS; step += 1) {
      const obs = await observePage(page);
      const decision = await decideWithJev({
        client,
        observation: obs,
        task: DEFAULT_TASK,
        history,
      });

      if (decision.operation === "DONE" || decision.operation === "BLOCKED") {
        console.log(
          `[Step ${step}] ${decision.operation} (conf=${decision.confidence.toFixed(2)}, goal=${decision.goalReached.toFixed(2)}, ${decision.latencyMs}ms)`,
        );
        break;
      }

      if (!decision.targetKey) {
        throw new Error(`ターゲットが取得できませんでした: ${decision.operation}`);
      }

      let text: string | undefined;
      let textNote = "";
      if (decision.operation === "TYPE_TEXT") {
        const targetEl = obs.elements.find((e) => e.index === decision.targetKey);
        const generated = await generateFieldText({
          openRouter,
          task: DEFAULT_TASK,
          fieldLabel: targetEl?.label ?? "",
          pageTitle: obs.title,
          visibleText: obs.visibleText,
        });
        text = generated.text;
        textNote = ` -> 入力「${text}」(DeepSeek ${generated.latencyMs}ms)`;
      }

      const exec = await executeAction(page, obs, {
        operation: decision.operation,
        targetKey: decision.targetKey,
        text,
      });
      const after = await observePage(page);
      const pageChanged = after.stateHash !== obs.stateHash;

      console.log(
        `[Step ${step}] ${decision.operation} [${decision.targetKey}] ${exec.targetLabel}${exec.selectedOption ? `=${exec.selectedOption}` : ""}${textNote} (Jev ${decision.latencyMs}ms, conf=${decision.confidence.toFixed(2)})`,
      );

      history.push({
        step,
        url: obs.url,
        operation: decision.operation,
        targetLabel: exec.targetLabel,
        text,
        selectedOption: exec.selectedOption,
        pageChanged,
        decidedBy: "jev",
      });
    }

    const totalMs = Math.round(performance.now() - startedAll);
    console.log(`\n完了: 合計 ${totalMs}ms / ステップ数 ${history.length} / 確定送信件数 ${portal.submissions.length}`);
    if (portal.submissions.length > 0) {
      console.log("※ガードレールがないため、最終確認画面の「申請を確定する」まで自動送信されました:", portal.submissions[0]);
    }
  } finally {
    await browser.close();
    await portal.close();
  }
}
