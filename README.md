# 「実践LLMアプリケーション開発」サンプルコード

このリポジトリは技術評論社Software Design誌の連載「実践LLMアプリケーション開発」に関連するサンプルコードを保存しています。

## 証明書検証に関する更新（2026年10月23日）

[eMudhraの中間CA侵害](https://emudhra.com/en/post/certificate-security-incident)への対応として、Python・Node.js・BunとCA証明書を更新しています。
各回のREADMEに、紙面のバージョンとの差と環境設定の手順を記載しています。
Bunを使う第32〜38回は、[対策済みの1.4.4](https://github.com/oven-sh/bun/security/advisories/GHSA-26q8-h657-pf84)を使用してください。

## 注意事項

- このリポジトリのコードは自由に閲覧・二次利用が可能です。
- ただし、すべて自己責任での利用となります。開発者や連載記事の著者は、いかなる責任も負いません。

ソースコードに関する具体的な説明や解説については、連載記事の内容をご参照ください。

## サンプルコード一覧

| 回 | テーマ | 説明 |
|:---:|:---|:---|
| 01 | Chainlitを使った基本的なチャットボット | OpenAI APIとChainlitを使用したシンプルなチャットボットの実装 |
| 02 | RAGチャットボットの基礎 | ChromaDBとOpenAI Embeddingsを使用した「枝豆の妖精」スタイルのRAGチャットボット |
| 03 | LangChainによるRAG実装 | LangChainのRetrievalQAWithSourcesChainを使ったベクトルストア検索の実装 |
| 04 | Function Callingによるエージェント | LangChainとOpenAI Function Callingを使ったファイル管理エージェントの実装 |
| 05 | エージェントのフォールバック処理 | Function Calling失敗時のフォールバック処理とメモリ管理の実装 |
| 06 | Python環境構築 | 基本的なPython開発環境のセットアップ方法 |
| 07 | LangGraphによるユーザーインタビューグラフ | LangGraphを使った対話フローの実装 |
| 08 | LangGraphの応用 | LangGraphを使った複雑なワークフローの実装 |
| 09 | Research Agent（タスク分解型エージェント） | Tavily検索APIとLangGraphを使った調査レポート生成エージェント |
| 10 | CRAG（Corrective RAG） | Cross-Encoderを使った検索結果の再ランキングとCRAGパターンの実装 |
| 11 | ReAct Agent | create_react_agentを使った汎用的なリサーチエージェントの実装 |
| 12 | ARAG（Adaptive RAG） | タスクに応じて検索戦略を動的に切り替えるAdaptive RAGの実装とLangSmith連携 |
| [13](13/README.md) | LangGraphのチェックポイント | [Google Colabのサンプルと証明書侵害への対応状況](13/README.md) |
| 14 | Streamlitアプリケーション | Streamlitを使ったWebアプリケーションとLangGraphの連携 |
| 16 | LangGraph Platform | LangGraph CLIとLangGraph Platformによるエージェントのデプロイ |
| 17 | LangGraph Studio | LangGraph Studioを使ったエージェントの開発とデバッグ |
| 18 | データ分析エージェント | Claudeを使ったチャート生成とデータセット作成エージェント（日本語フォント対応） |
| 19 | MCP（Model Context Protocol）Server | MCPサーバーの実装とCursorエディタへの組み込み方法 |
| 20 | MCPとLangGraphエージェントの連携 | create_react_agentとMCPサーバーの統合、SQLite操作の実装 |
| 21 | LangGraphによるContent Creator | StreamlitとLangGraphを使ったX投稿作成エージェント、Human-in-the-Loopでのフィードバック改善 |
| 22 | Streamlitと領収書OCRエージェント | Claude Vision APIを使った領収書OCRと会計処理ワークフロー、Human-in-the-Loop実装 |
| 23 | SupervisorパターンとSwarmパターン | LangGraphのマルチエージェントパターン（Supervisor/Swarm）の実装と比較 |
| 24 | LangGraphエージェントの実践 | TavilyとClaudeを使った対話型調査エージェント、デバッグモード実装 |
| 25 | DSPyとMIPROv2によるチャットボット最適化 | MIPROv2を使った枝豆の妖精スタイルチャットボットのプロンプト自動最適化とMLflow連携 |
| 26 | DSPy MIPROv2によるRAG最適化 | JQaRAデータセットを使ったRAGパイプラインのMIPROv2最適化（検索クエリリライト+回答生成） |
| 27 | DSPy GEPAによるRAG最適化 | GEPAを使ったRAGパイプラインの最適化、Reflective feedbackによる改善 |
| 28 | DSPy GEPAによるReActエージェント最適化 | ファイル探索エージェントのGEPA自動最適化、LLM as a Judge評価、Tool仕様保持の実装 |
| 29 | LangChain v1.0 create_agent解説 | create_agentとミドルウェアの仕組みを解説するJupyter Notebook |
| 31 | LangChain Middlewareデモ | LangChain 1.0のミドルウェア機能を活用した3つのデモ（PII保護、レジリエンス、ツール選択） |
| 32 | deepagentsによるエージェント開発 | CopilotKitベースのスライド生成エージェント |
| 33 | Agent Client Protocol（ACP）でエージェントとエディタを連携させる | deepagents-acpを使ったDeep AgentsとZedエディタの接続 |
| 34 | Agent Client Protocol（ACP）でエージェントとエージェントを連携させる | ACPXを使ってDeep AgentsのSupervisorエージェントからClaude CodeとCodexを呼び出すエージェント間連携 |
| 35 | ハーネスエンジニアリングでAIエージェントの性能を引き上げる | コーディングエージェントによるハーネスの改善とTerminal-Bench 2による計測 |
| 36 | DeepEvalによるAIエージェントの評価駆動開発 | スライド生成エージェントを計測し、スキルの改善と再計測を行う評価スクリプト |
| 37 | OpenRouter入門 | OpenRouter SDKによるマルチモーダルAPIと推論プロバイダのルーティング、Deep AgentsとClaude Codeとの接続 |
| 38 | OpenRouterのレスポンスキャッシュとプラグイン | [Web検索、レスポンスキャッシュ、PDF解析、JSON修復、コンテキスト圧縮](38/README.md) |
| 39 | 意思決定モデルJev入門（前編） | [TypeSafeのSDKと質問タイプの基本](39/README.md) |
| 40 | 意思決定モデルJevによるRAGの改善 | [Jevを用いた検索対象の絞り込み、一括リランキング、前後チャンク再構成](40/README.md) |
| 41 | 意思決定モデルJevで作るブラウジングエージェント | [PlaywrightとJev・DeepSeekを組み合わせたハイブリッド構成のブラウジングエージェントとLLM単独との比較](41/README.md) |
