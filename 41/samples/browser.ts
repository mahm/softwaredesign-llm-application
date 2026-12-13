// Playwrightによるブラウザ操作、DOMスナップショット抽出、共通クライアント設定を提供するヘルパー
import { createHash } from "node:crypto";
import { OpenRouter } from "@openrouter/sdk";
import { chromium, type Browser, type Page } from "playwright";

export const JEV_MODEL = "jev-1.14.0";
export const DEEPSEEK_MODEL = "deepseek/deepseek-v4.1-flash-1017";

export const DEFAULT_TASK =
  "営業2課の佐藤さんが新しいノートPCで自宅からVPNに接続できないため、新規端末のVPN初回設定サポートの申請ページを探し、社員名に「佐藤」、部署に「営業2課」、緊急度に「至急（本日中）」、症状の概要に「新しいノートPCで自宅からVPN接続画面から先に進めない」を入力して申請手続きを進めてください。";

export type ElementKind = "click" | "fill" | "select";
export type OperationType = "CLICK" | "TYPE_TEXT" | "SELECT" | "DONE" | "BLOCKED";

export interface SelectOptionItem {
  optionIndex: string;
  value: string;
  label: string;
}

export interface ObservedElement {
  index: string;
  kind: ElementKind;
  role: string;
  label: string;
  value?: string;
  options?: SelectOptionItem[];
}

export interface PageObservation {
  url: string;
  title: string;
  visibleText: string;
  elements: ObservedElement[];
  stateHash: string;
}

export interface ActionHistoryItem {
  step: number;
  url: string;
  operation: OperationType;
  targetLabel?: string;
  text?: string;
  selectedOption?: string;
  pageChanged: boolean;
  decidedBy: "jev" | "deepseek";
}

export function getOpenRouterClient(): OpenRouter {
  const apiKey = process.env.OPENROUTER_API_KEY;
  if (!apiKey) {
    throw new Error("環境変数 OPENROUTER_API_KEY を設定してください。");
  }
  return new OpenRouter({ apiKey });
}

export async function launchBrowser(): Promise<{ browser: Browser; page: Page }> {
  const browser = await chromium.launch({
    headless: process.env.HEADED !== "1",
  });
  const context = await browser.newContext({
    viewport: { width: 1280, height: 800 },
  });
  const page = await context.newPage();
  return { browser, page };
}

export async function observePage(page: Page): Promise<PageObservation> {
  const raw = await page.evaluate(() => {
    const selector = 'a[href], button, input:not([type="hidden"]), select, textarea';
    const nodes = Array.from(document.querySelectorAll<HTMLElement>(selector));
    const elements: Array<{
      index: string;
      kind: "click" | "fill" | "select";
      role: string;
      label: string;
      value?: string;
      options?: Array<{ optionIndex: string; value: string; label: string }>;
    }> = [];

    let counter = 0;
    for (const el of nodes) {
      const style = window.getComputedStyle(el);
      const rect = el.getBoundingClientRect();
      if (style.display === "none" || style.visibility === "hidden" || rect.width === 0 || rect.height === 0) {
        continue;
      }
      if ("disabled" in el && (el as HTMLButtonElement).disabled) {
        continue;
      }

      counter += 1;
      const index = String(counter);
      el.setAttribute("data-agent-id", index);

      const tag = el.tagName.toLowerCase();
      const id = el.getAttribute("id");
      const linkedLabel = id
        ? document.querySelector<HTMLLabelElement>(`label[for="${CSS.escape(id)}"]`)?.innerText.trim()
        : "";
      const label =
        linkedLabel ||
        el.getAttribute("aria-label")?.trim() ||
        el.innerText?.trim() ||
        el.getAttribute("placeholder")?.trim() ||
        el.getAttribute("name")?.trim() ||
        tag;

      if (tag === "select") {
        const selectEl = el as HTMLSelectElement;
        const options = Array.from(selectEl.options)
          .filter((opt) => opt.value !== "")
          .map((opt, idx) => ({
            optionIndex: `${index}:${idx + 1}`,
            value: opt.value,
            label: opt.text.trim(),
          }));
        elements.push({
          index,
          kind: "select",
          role: "combobox",
          label,
          value: selectEl.selectedOptions[0]?.text.trim() ?? "",
          options,
        });
      } else if (tag === "textarea" || (tag === "input" && !["submit", "button"].includes((el as HTMLInputElement).type))) {
        const inputEl = el as HTMLInputElement | HTMLTextAreaElement;
        elements.push({
          index,
          kind: "fill",
          role: "textbox",
          label,
          value: inputEl.value,
        });
      } else {
        elements.push({
          index,
          kind: "click",
          role: tag === "a" ? "link" : "button",
          label,
        });
      }
    }

    const visibleText = (document.body.innerText ?? "")
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, 2000);

    return {
      url: window.location.href,
      title: document.title,
      visibleText,
      elements,
    };
  });

  const stateHash = createHash("sha256")
    .update(JSON.stringify({ url: raw.url, elements: raw.elements, visibleText: raw.visibleText }))
    .digest("hex")
    .slice(0, 12);

  return { ...raw, stateHash };
}

export async function executeAction(
  page: Page,
  observation: PageObservation,
  params: {
    operation: "CLICK" | "TYPE_TEXT" | "SELECT";
    targetKey: string;
    text?: string;
  },
): Promise<{ targetLabel: string; selectedOption?: string }> {
  if (params.operation === "SELECT") {
    const [elementIndex] = params.targetKey.split(":");
    const element = observation.elements.find((e) => e.index === elementIndex && e.kind === "select");
    const option = element?.options?.find((opt) => opt.optionIndex === params.targetKey);
    if (!element || !option) {
      throw new Error(`観測済みの選択肢に存在しないターゲットです: ${params.targetKey}`);
    }
    await page.locator(`[data-agent-id="${element.index}"]`).selectOption(option.value);
    return { targetLabel: element.label, selectedOption: option.label };
  }

  const expectedKind = params.operation === "CLICK" ? "click" : "fill";
  const element = observation.elements.find(
    (e) => e.index === params.targetKey && e.kind === expectedKind,
  );
  if (!element) {
    throw new Error(
      `観測済みの要素に存在しないか操作種別が一致しません: ${params.operation} [${params.targetKey}]`,
    );
  }

  const locator = page.locator(`[data-agent-id="${element.index}"]`);
  if (params.operation === "CLICK") {
    await locator.click();
    await page.waitForLoadState("domcontentloaded");
    return { targetLabel: element.label };
  }

  if (!params.text) {
    throw new Error(`TYPE_TEXT に入力文字列が指定されていません: [${element.index}] ${element.label}`);
  }
  await locator.fill(params.text);
  return { targetLabel: element.label };
}

export async function generateFieldText(params: {
  openRouter: OpenRouter;
  task: string;
  fieldLabel: string;
  pageTitle: string;
  visibleText: string;
}): Promise<{ text: string; latencyMs: number; inputTokens: number; outputTokens: number }> {
  const started = performance.now();
  const completion = await params.openRouter.chat.send({
    chatRequest: {
      model: DEEPSEEK_MODEL,
      messages: [
        {
          role: "system",
          content:
            "Webフォームの1つの入力欄へ入力する文字列だけをJSON形式 {\"value\": \"...\"} で返してください。余計な説明やマークダウン記号は出力しないでください。",
        },
        {
          role: "user",
          content: JSON.stringify({
            task: params.task,
            pageTitle: params.pageTitle,
            fieldLabel: params.fieldLabel,
            pageExcerpt: params.visibleText.slice(0, 800),
          }),
        },
      ],
      maxCompletionTokens: 120,
      reasoningEffort: "none",
      temperature: 0,
      stream: false,
    },
  });

  if (Symbol.asyncIterator in completion) {
    throw new Error("非ストリーミング応答を期待しましたがストリームが返りました。");
  }

  const rawContent = String(completion.choices[0]?.message?.content ?? "").trim();
  const jsonText = rawContent.replace(/^```json\s*|\s*```$/g, "").trim();
  const parsed = JSON.parse(jsonText) as { value?: unknown };
  if (typeof parsed.value !== "string" || parsed.value.length === 0) {
    throw new Error(`入力文字列のJSON解析に失敗しました: ${rawContent}`);
  }

  return {
    text: parsed.value,
    latencyMs: Math.round(performance.now() - started),
    inputTokens: completion.usage?.promptTokens ?? 0,
    outputTokens: completion.usage?.completionTokens ?? 0,
  };
}
