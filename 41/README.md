# 第41回 サンプルコード実行ガイド

本ディレクトリには、Software Design連載「実践LLMアプリケーション開発」第41回で解説しているサンプルコードを収録しています。
ローカル起動のサンプル用Webサイト「社内IT申請ポータル」を対象に、Playwrightによる観測と操作候補の限定、TypeSafeの意思決定モデルJevによる1リクエスト並列判定、コード側のガードレールとDeepSeekへのフォールバック、さらにLLM（DeepSeek）単独で実行した場合との比較を確認できます。

## 動作環境

- ランタイム: Node.js 26.13.1
- 言語: TypeScript 7.0.2
- 主要ライブラリ: `@typesafe-ai/sdk` 0.7.0, `@openrouter/sdk` 1.5.100, `playwright` 1.65.2
- 使用モデル:
  - 意思決定モデル: `jev-1.14.0`（TypeSafe）
  - テキスト生成・フォールバック・比較対象モデル: `deepseek/deepseek-v4.1-flash-1017`（OpenRouter経由）

Node.jsのTypeScript実行機能で、各サンプルを直接実行します。

## 準備

依存パッケージとPlaywright用Chromiumをインストールします。

```bash
cd 41
npm ci
npx playwright install chromium
```

型を検査して問題がないことを確認します。

```bash
npm run check
```

環境変数 `TYPESAFE_API_KEY` にTypeSafeのAPIキー、`OPENROUTER_API_KEY` にOpenRouterのAPIキーを設定します（`01-observe-page.ts` はAPIキーなしで実行できます）。
`02`〜`04` の実行には、TypeSafeおよびOpenRouterの利用料金がかかります。ブラウザの動作を画面で見たい場合は `HEADED=1` を付けて実行してください。

## サンプルコード一覧と実行方法

以下のコマンドは `41/` ディレクトリで実行します。ファイル名の番号は、記事で紹介する順序です。

| ファイル名 | 概要 | 実行コマンド例 |
|---|---|---|
| [`server/app.ts`](server/app.ts) | Node.js標準 `http` で動作するローカルWebサイト「社内IT申請ポータル」 | （各サンプルから自動起動。単体確認は `npm run portal`） |
| [`samples/browser.ts`](samples/browser.ts) | Playwright起動、操作可能要素の番号付き抽出、ページ状態のハッシュ値算出、アクション実行ヘルパー | （各サンプルから呼び出し） |
| [`samples/01-observe-page.ts`](samples/01-observe-page.ts) | 画面上の操作可能要素を番号付き一覧と表示テキストへ構造化して確認 | `node samples/01-observe-page.ts` |
| [`samples/02-jev-action-loop.ts`](samples/02-jev-action-loop.ts) | 1リクエストの並列判定でJevが操作を選び、文字入力のみDeepSeekへ委譲する基本ループ | `node samples/02-jev-action-loop.ts` |
| [`samples/03-guarded-hybrid-agent.ts`](samples/03-guarded-hybrid-agent.ts) | 選択肢検証、画面変化の監視、不可逆な操作の一時停止、確信度低下時のDeepSeekフォールバックを組み込んだハイブリッド構成 | `node samples/03-guarded-hybrid-agent.ts` |
| [`samples/04-compare-llm-only.ts`](samples/04-compare-llm-only.ts) | 同一の観測処理とガードレール条件で、DeepSeek単独とJev併用の速度・トークン数・挙動を比較 | `node samples/04-compare-llm-only.ts` |

同じ入力に対するモデルの判断と確率の変動によって、実行結果が記事の掲載内容と異なる場合があります。
