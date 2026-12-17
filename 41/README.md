# 第41回 サンプルコード実行ガイド

本ディレクトリには、Software Design連載「実践LLMアプリケーション開発」第41回で解説しているサンプルコードを収録しています。
ローカルで起動するWebサイト「社内IT申請ポータル」を対象に、Playwrightと意思決定モデルJev、DeepSeekを組み合わせたブラウジングエージェントを動かします。

## 動作環境

- ランタイム: Node.js 26.13.1
- 言語: TypeScript 7.0.2
- 主要ライブラリ: `@typesafe-ai/sdk` 0.7.0、`@openrouter/sdk` 1.5.100、`playwright` 1.65.2
- 使用モデル:
  - 意思決定モデル: `jev-1.14.0`（TypeSafe）
  - 生成モデル（LLM）: `deepseek/deepseek-v4.1-flash-1017`（OpenRouter経由。文字入力、フォールバック、LLM単独での比較に使用）

Node.jsのTypeScript実行機能を使って、各サンプルを直接実行します。

## 準備

依存パッケージと、Playwrightで使うChromiumをインストールします。

```bash
cd 41
npm ci
npx playwright install chromium
```

型チェックを実行して、エラーがないことを確認します。

```bash
npm run check
```

環境変数`TYPESAFE_API_KEY`にTypeSafeのAPIキー、`OPENROUTER_API_KEY`にOpenRouterのAPIキーを設定します（`01-observe-page.ts`はAPIキーなしで実行できます）。
なお、`02-jev-action-loop.ts`以降のサンプルを実行すると、TypeSafeとOpenRouterのAPI利用料金がかかります。

## サンプルコード一覧と実行方法

以下のコマンドは`41/`ディレクトリで実行します。ファイル名の番号は、記事で紹介する順序です。

| ファイル名 | 概要 | 実行コマンド例 |
|---|---|---|
| [`server/app.ts`](server/app.ts) | Node.js標準の`http`モジュールで起動するローカルWebサイト「社内IT申請ポータル」 | （各サンプルから自動起動。単体で確認するときは`npm run portal`） |
| [`samples/browser.ts`](samples/browser.ts) | Playwrightの起動、操作できる要素の抽出、画面状態のハッシュ値算出、ブラウザ操作の実行をまとめた共通処理 | （各サンプルから呼び出し） |
| [`samples/constants.ts`](samples/constants.ts) | 各サンプルで共通して使うモデル名とタスク定義 | （各サンプルから読み込み） |
| [`samples/01-observe-page.ts`](samples/01-observe-page.ts) | 操作できる要素を番号付きの一覧として抽出し、表示テキストやハッシュ値とあわせて出力 | `node samples/01-observe-page.ts` |
| [`samples/02-jev-action-loop.ts`](samples/02-jev-action-loop.ts) | 1回のリクエストでJevに次の操作を選ばせ、文字入力が必要なときだけDeepSeekを呼び出す基本ループ | `node samples/02-jev-action-loop.ts` |
| [`samples/03-guarded-hybrid-agent.ts`](samples/03-guarded-hybrid-agent.ts) | 要素の実在確認、画面変化の監視、取り消せない操作の一時停止、DeepSeekへのフォールバックを組み込んだ実装 | `node samples/03-guarded-hybrid-agent.ts` |
| [`samples/04-compare-llm-only.ts`](samples/04-compare-llm-only.ts) | 同じ観測処理とガードレール条件のもとで、DeepSeek単独とJev併用の処理時間やトークン数を比較 | `node samples/04-compare-llm-only.ts` |

ブラウザの画面を表示しながら動かしたい場合は、`HEADED=1`を付けて実行してください（例：`HEADED=1 node samples/03-guarded-hybrid-agent.ts`）。

モデルの応答や確率は実行ごとに変動するため、実行結果が記事の掲載内容と異なる場合があります。
