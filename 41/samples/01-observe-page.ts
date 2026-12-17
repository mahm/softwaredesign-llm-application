// PlaywrightでローカルWebサイトを開き、操作可能要素を番号付き一覧とハッシュ値へ構造化する
import { startPortalServer } from "../server/app.ts";
import { launchBrowser, observePage } from "./browser.ts";

const portal = await startPortalServer();
const { browser, page } = await launchBrowser();

try {
  for (const path of ["/", "/forms/vpn-setup"]) {
    await page.goto(`${portal.url}${path}`, { waitUntil: "domcontentloaded" });
    const rawHtmlLength = (await page.content()).length;
    const obs = await observePage(page);

    console.log(`\n=== ${obs.title} (${path}) ===`);
    console.log(`stateHash: ${obs.stateHash} / HTML: ${rawHtmlLength}文字 → 表示テキスト: ${obs.visibleText.length}文字`);
    console.log("操作可能な要素一覧:");
    for (const el of obs.elements) {
      const val = el.value ? ` (値: "${el.value}")` : "";
      const opts = el.options
        ? ` [選択肢: ${el.options.map((o) => `${o.optionIndex}=${o.label}`).join(", ")}]`
        : "";
      console.log(`  [${el.index}] ${el.kind.padEnd(6)} ${el.role.padEnd(8)} ${el.label}${val}${opts}`);
    }
  }
} finally {
  await browser.close();
  await portal.close();
}
