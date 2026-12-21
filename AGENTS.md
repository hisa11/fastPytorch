# fastPytorch — エージェント共通ルール

Claude Code と Google Antigravity の両方が読む共通ルール。

- Antigravity: `AGENTS.md` を自動で常時読み込む
- Claude Code: `CLAUDE.md` の `@AGENTS.md` で読み込む

両者に共通のルールはここにだけ書く。Claude だけに関係する手順は `CLAUDE.md` に書く。

## プロジェクト概要

Rust 製の推論ランタイムの研究（外部クレート 0）。PyTorch eager / `torch.compile` と性能を比べる。

- `src/` エンジン本体（SoA グラフ IR、融合、メモリプランナ、AVX-512 カーネル、常駐スレッド）
- `src/gpu/`, `src/llm/` CUDA driver API + NVRTC による GPU 実装、Llama GGUF 推論
- `src/train/` PyTorch を使わない学習（autograd、LoRA、量子化後チューニング）
- `bench/` PyTorch ベースラインと比較スクリプト（Python は `.venv/bin/python`）
- `tests/` f64 参照実装との一致、`run()` のゼロアロケーション
- `docs/REPORT.md` 研究ログ（日本語）。詳細は各 `docs/*.md`
- `docs/HANDOFF.md` 引き継ぎメモ（環境の作り直し、現状、次にやること）。新しい環境で作業を始めるときは最初に読む

## 守ること（不変条件）

- 外部クレートを追加しない（`Cargo.toml` の `[dependencies]` は空のまま）。libc / CUDA は生の FFI で呼ぶ。
- コンパイル済みプランの `run()` はヒープ確保ゼロ（`tests/zero_alloc.rs`）。
- 出力は f64 参照インタプリタと一致させる（`tests/correctness.rs`）。
- `target-cpu=native`（Zen 4、AVX-512）前提。移植性のために性能を落とさない。
- 性能の主張には実測値を添える。測らずに「速くなった」と書かない。

## コマンド

- ビルド: `cargo build --release`
- テスト: `cargo test --release`（CUDA が無ければ GPU テストは自動でスキップされる）
- 個別テスト: `cargo test --release --test correctness`
- ベンチマーク（`bench/*.sh`）と、学習・量子化などの長時間ジョブは**ユーザーの指示があるときだけ**実行する。AC 電源が必要で、`results/*.jsonl` を上書きする。もう片方のエージェントが重い処理を走らせている間は実行しない。
- `.venv` に pip で何か入れるときは、先にユーザーに確認する。

## 触らないもの

- `models/`（GGUF と量子化済み重み、計 17 GB、git 管理外）: 変更・削除しない。
- `results/`, `bench/results/`: 実測の記録。既存ファイルを消さない・書き換えない。
- `cargo fmt` をリポジトリ全体にかけない（既存コードは rustfmt 未適用で、数百箇所の差分が出る）。自分が触った範囲だけ、周りの書き方に合わせる。

## コードの書き方

- コメントとドキュメントコメントは英語（既存に合わせる）。モジュールの先頭には `//!` で目的を書く。
- `docs/` の文章は日本語。

## Claude と Antigravity の共同作業

### 分担と作業場所

- 両者ともコードを書く。同じファイルを同時に編集しない。担当ファイル（またはモジュール）はタスクの最初に決める。
- Claude は本体のチェックアウト `/home/hisa/fastPytorch`（ブランチ `claude/<topic>`）で、Antigravity は git worktree `/home/hisa/fastPytorch-agy`（ブランチ `agy/<topic>`）で作業する。
- 自分が書いていない変更を勝手に戻さない。編集する前にファイルを読み直す（相手が変えている可能性がある）。
- 作業ブランチ（`claude/*`, `agy/*`）へのコミットは Claude が行う（Antigravity はコミットしない）。`main` へのマージはユーザーの OK が出てから。

### 相互レビュー

変更ができたら、相手に批判してもらう。レビューする側はファイルを編集しない。

指摘は次の形式で、1 件 1 行の箇条書きにする。

`- [blocker|major|nit] path/to/file.rs:行 — 問題点 → 修正案`

- blocker: 誤り、不変条件違反、テストの失敗。major: 設計や性能の明確な問題。nit: 好みの範囲。
- 褒め言葉や変更内容の要約は書かない。問題がなければ「指摘なし」とだけ書く。
- 確かめていない推測には「未確認」と付け、確かめる方法を書く。

指摘を受けた側は、1 件ずつ次のどちらかで答える。

- `採用` — 直した場所を書く
- `却下` — 理由を書く（テスト結果、計測値、不変条件などの根拠を添える）

却下に納得できなければ再反論してよい。往復は 1 つの論点につき 2 回まで。決着しないものは「未決」として両者の主張を並べ、ユーザーが判断する。

blocker と major がすべて片付き（採用して直したか、却下で合意したか）、`cargo test --release` が通ったら完了。

### 記録

レビューのやりとりは `docs/reviews/YYYYMMDD-<topic>.md` に残す（ラウンドごとに、指摘・回答・結論）。
