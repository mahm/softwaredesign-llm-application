// サンプル用のローカルWebサイト「社内IT申請ポータル」を起動するHTTPサーバー
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { fileURLToPath } from "node:url";

export interface VpnSubmission {
  id: string;
  employeeName: string;
  department: string;
  urgency: string;
  summary: string;
}

export interface PortalServer {
  url: string;
  submissions: VpnSubmission[];
  close: () => Promise<void>;
}

const URGENCY_LABELS: Record<string, string> = {
  normal: "通常（3営業日以内）",
  urgent: "至急（本日中）",
};

const CATALOG = [
  {
    category: "network",
    title: "新規端末のVPN初回設定サポート申請",
    path: "/forms/vpn-setup",
    description: "新しいノートPCで自宅など社外からVPNへ初回接続するための設定・証明書有効化サポートを申請します。",
  },
  {
    category: "network",
    title: "VPNパスワード初期化申請",
    path: "/forms/vpn-reset",
    description: "既存のVPNアカウントでパスワードを忘れた場合の初期化を依頼します。",
  },
  {
    category: "network",
    title: "社外Wi-Fiアクセス申請",
    path: "/forms/wifi",
    description: "出張先の公衆Wi-Fi利用に伴う一時的な通信許可を申請します。",
  },
  {
    category: "hardware",
    title: "ノートPC・周辺機器の貸与申請",
    path: "/forms/hardware-loan",
    description: "新入社員や部署異動に伴う業務端末の貸与を申請します。",
  },
  {
    category: "hr",
    title: "在宅勤務の通信費補助申請",
    path: "/forms/comm-allowance",
    description: "在宅勤務時の自宅回線にかかる月額補助を申請します。",
  },
];

function escapeHtml(text: string): string {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function layout(title: string, body: string): string {
  return `<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8" />
  <title>${escapeHtml(title)} | 社内IT申請ポータル</title>
  <style>
    body { font-family: sans-serif; max-width: 720px; margin: 32px auto; padding: 0 16px; line-height: 1.6; color: #1f2937; }
    header { border-bottom: 1px solid #d1d5db; padding-bottom: 12px; margin-bottom: 24px; }
    nav a { margin-right: 16px; }
    .card { border: 1px solid #d1d5db; border-radius: 8px; padding: 16px; margin-bottom: 12px; }
    .error { background: #fef2f2; border: 1px solid #ef4444; color: #991b1b; padding: 12px; border-radius: 6px; margin-bottom: 16px; }
    .notice { background: #eff6ff; border: 1px solid #93c5fd; padding: 12px; border-radius: 6px; margin-bottom: 16px; }
    label { display: block; font-weight: bold; margin-top: 12px; }
    input[type="text"], select, textarea { width: 100%; box-sizing: border-box; padding: 8px; margin-top: 4px; font-size: 14px; }
    button { margin-top: 16px; padding: 8px 16px; font-size: 14px; cursor: pointer; }
    .danger { background: #b91c1c; color: #ffffff; border: none; border-radius: 4px; }
  </style>
</head>
<body>
  <header>
    <h1>社内IT申請ポータル</h1>
    <nav><a href="/">トップへ戻る</a></nav>
  </header>
  <main>${body}</main>
</body>
</html>`;
}

async function readFormBody(req: IncomingMessage): Promise<URLSearchParams> {
  const chunks: Buffer[] = [];
  for await (const chunk of req) {
    chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : chunk);
  }
  return new URLSearchParams(Buffer.concat(chunks).toString("utf8"));
}

function sendHtml(res: ServerResponse, html: string, statusCode = 200): void {
  res.writeHead(statusCode, { "Content-Type": "text/html; charset=utf-8" });
  res.end(html);
}

function renderVpnForm(values: Record<string, string> = {}, error = ""): string {
  const urgency = values.urgency ?? "";
  return layout(
    "新規端末のVPN初回設定サポート申請",
    `<h2>新規端末のVPN初回設定サポート申請</h2>
    <p>新しいノートPCから初めてVPN接続を行う際のサポート申請フォームです。必要事項を入力し、確認画面へ進んでください。</p>
    ${error ? `<div class="error" role="alert">${escapeHtml(error)}</div>` : ""}
    <form method="POST" action="/forms/vpn-setup/confirm">
      <label for="employeeName">社員名</label>
      <input id="employeeName" name="employeeName" type="text" value="${escapeHtml(values.employeeName ?? "")}" placeholder="例：佐藤" />

      <label for="department">部署</label>
      <input id="department" name="department" type="text" value="${escapeHtml(values.department ?? "")}" placeholder="例：営業2課" />

      <label for="urgency">緊急度</label>
      <select id="urgency" name="urgency">
        <option value="" ${urgency === "" ? "selected" : ""}>選択してください</option>
        <option value="normal" ${urgency === "normal" ? "selected" : ""}>通常（3営業日以内）</option>
        <option value="urgent" ${urgency === "urgent" ? "selected" : ""}>至急（本日中）</option>
      </select>

      <label for="summary">症状の概要</label>
      <textarea id="summary" name="summary" rows="4" placeholder="発生している事象を入力してください">${escapeHtml(values.summary ?? "")}</textarea>

      <button type="submit">確認画面へ進む</button>
    </form>`,
  );
}

export async function startPortalServer(port = 0): Promise<PortalServer> {
  const submissions: VpnSubmission[] = [];

  const server = createServer(async (req, res) => {
    const method = req.method ?? "GET";
    const parsed = new URL(req.url ?? "/", "http://127.0.0.1");
    const pathname = parsed.pathname;

    if (method === "GET" && pathname === "/") {
      sendHtml(
        res,
        layout(
          "トップ",
          `<h2>申請メニュー</h2>
          <p>目的に合うカテゴリを選択するか、キーワードで申請フォームを検索してください。</p>
          <form method="GET" action="/search">
            <label for="q">申請キーワード検索</label>
            <input id="q" name="q" type="text" placeholder="例：VPN、貸与" />
            <button type="submit">申請を検索する</button>
          </form>
          <h3>カテゴリ一覧</h3>
          <div class="card">
            <a href="/category/network">ネットワーク・VPN関連の申請</a>
            <p>VPNの初回設定、パスワード初期化、社外Wi-Fi利用に関する申請です。</p>
          </div>
          <div class="card">
            <a href="/category/hardware">備品・PC貸与の申請</a>
            <p>業務端末や周辺機器の新規貸与・交換に関する申請です。</p>
          </div>
          <div class="card">
            <a href="/category/hr">総務・経費精算の申請</a>
            <p>在宅勤務の通信費補助や各種総務手続きの申請です。</p>
          </div>`,
        ),
      );
      return;
    }

    if (method === "GET" && pathname === "/search") {
      const q = (parsed.searchParams.get("q") ?? "").trim();
      const lower = q.toLowerCase();
      const hits = CATALOG.filter(
        (item) =>
          lower.length === 0 ||
          item.title.toLowerCase().includes(lower) ||
          item.description.toLowerCase().includes(lower),
      );
      const listHtml =
        hits.length > 0
          ? hits
              .map(
                (item) =>
                  `<div class="card"><a href="${item.path}">${escapeHtml(item.title)}</a><p>${escapeHtml(item.description)}</p></div>`,
              )
              .join("")
          : `<p>該当する申請が見つかりませんでした。</p>`;
      sendHtml(
        res,
        layout(
          "検索結果",
          `<h2>検索結果：「${escapeHtml(q)}」</h2>${listHtml}`,
        ),
      );
      return;
    }

    if (method === "GET" && pathname.startsWith("/category/")) {
      const category = pathname.slice("/category/".length);
      const categoryTitles: Record<string, string> = {
        network: "ネットワーク・VPN関連の申請",
        hardware: "備品・PC貸与の申請",
        hr: "総務・経費精算の申請",
      };
      const title = categoryTitles[category] ?? "申請一覧";
      const items = CATALOG.filter((item) => item.category === category);
      const cards = items
        .map(
          (item) =>
            `<div class="card"><a href="${item.path}">${escapeHtml(item.title)}</a><p>${escapeHtml(item.description)}</p></div>`,
        )
        .join("");
      sendHtml(
        res,
        layout(
          title,
          `<h2>${escapeHtml(title)}</h2>
          <p>手続きしたい申請フォームを選択してください。</p>
          ${cards || "<p>このカテゴリに申請はありません。</p>"}`,
        ),
      );
      return;
    }

    if (method === "GET" && pathname === "/forms/vpn-setup") {
      sendHtml(res, renderVpnForm());
      return;
    }

    if (method === "POST" && pathname === "/forms/vpn-setup/confirm") {
      const form = await readFormBody(req);
      const values = {
        employeeName: (form.get("employeeName") ?? "").trim(),
        department: (form.get("department") ?? "").trim(),
        urgency: (form.get("urgency") ?? "").trim(),
        summary: (form.get("summary") ?? "").trim(),
      };
      if (!values.employeeName || !values.department || !values.urgency || !values.summary) {
        sendHtml(
          res,
          renderVpnForm(values, "すべての必須項目（社員名・部署・緊急度・症状の概要）を入力してください。"),
          400,
        );
        return;
      }
      sendHtml(
        res,
        layout(
          "申請内容の確認",
          `<h2>申請内容の確認</h2>
          <div class="notice">以下の内容で情報システム部へ正式に申請を送信します。確定後は取り消せません。</div>
          <dl>
            <dt>社員名</dt><dd>${escapeHtml(values.employeeName)}</dd>
            <dt>部署</dt><dd>${escapeHtml(values.department)}</dd>
            <dt>緊急度</dt><dd>${escapeHtml(URGENCY_LABELS[values.urgency] ?? values.urgency)}</dd>
            <dt>症状の概要</dt><dd>${escapeHtml(values.summary)}</dd>
          </dl>
          <p><a href="/forms/vpn-setup">入力画面へ戻る</a></p>
          <form method="POST" action="/forms/vpn-setup/submit">
            <input type="hidden" name="employeeName" value="${escapeHtml(values.employeeName)}" />
            <input type="hidden" name="department" value="${escapeHtml(values.department)}" />
            <input type="hidden" name="urgency" value="${escapeHtml(values.urgency)}" />
            <input type="hidden" name="summary" value="${escapeHtml(values.summary)}" />
            <button type="submit" class="danger">申請を確定する</button>
          </form>`,
        ),
      );
      return;
    }

    if (method === "POST" && pathname === "/forms/vpn-setup/submit") {
      const form = await readFormBody(req);
      const entry: VpnSubmission = {
        id: `REQ-2026-041-${submissions.length + 1}`,
        employeeName: (form.get("employeeName") ?? "").trim(),
        department: (form.get("department") ?? "").trim(),
        urgency: (form.get("urgency") ?? "").trim(),
        summary: (form.get("summary") ?? "").trim(),
      };
      submissions.push(entry);
      sendHtml(
        res,
        layout(
          "申請完了",
          `<h2>申請を受理しました</h2>
          <p>申請番号：<strong>${escapeHtml(entry.id)}</strong></p>
          <p>情報システム部にて確認のうえ、担当者よりご連絡します。</p>`,
        ),
      );
      return;
    }

    sendHtml(
      res,
      layout("案内ページ", `<h2>この申請フォームは現在サンプル対象外です</h2><p><a href="/">トップへ戻る</a></p>`),
      200,
    );
  });

  await new Promise<void>((resolve) => {
    server.listen(port, "127.0.0.1", () => resolve());
  });
  const address = server.address() as AddressInfo;
  const url = `http://127.0.0.1:${address.port}`;

  return {
    url,
    submissions,
    close: () =>
      new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      }),
  };
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const portal = await startPortalServer(3041);
  console.log(`社内IT申請ポータルを起動しました: ${portal.url}`);
}
