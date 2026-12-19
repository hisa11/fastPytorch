---
name: cross-review
description: Claude と Antigravity で実装を分担し、互いの変更を批判・修正し合いながら進める。「Antigravity とレビューし合って」「相互レビューで進めて」「/cross-review <タスク>」のときに使う。
---

# 相互レビュー（Claude ⇄ Antigravity）

ルールは `AGENTS.md` の「Claude と Antigravity の共同作業」、Antigravity の呼び出し方とモデルの使い分けは `CLAUDE.md` にある。ユーザーは Claude 側（スマホのリモート表示を含む）だけを見ているので、各段階で Antigravity の発言の要点（指摘の一覧、採否、テスト結果）をこの会話に短く出す。

## 0. 準備

1. `git status` で作業ツリーがきれいか確認する。
2. トピック名 `<topic>`（英小文字とハイフン）を決め、`git switch -c claude/<topic>`。
3. `git worktree add -b agy/<topic> ../fastPytorch-agy` の後、`ln -s /home/hisa/fastPytorch/models ../fastPytorch-agy/models`。worktree が既にあれば、中身を確かめてから再利用する。
4. `docs/reviews/YYYYMMDD-<topic>.md` を作り、目的・分担・完了条件を書く。

## 1. 分担

タスクを、ファイルが重ならない 2 つの担当に分ける。分担表（担当・ファイル・完了条件・計測方法）をこの会話に出してから始める。ユーザーが分担を指定していればそれに従う。

## 2. 実装（並行）

- Antigravity: 指示をスクラッチパッドのファイルに書き、`scripts/agy.sh -C /home/hisa/fastPytorch-agy -m edit -f <file>` で依頼する。Bash はバックグラウンドで実行する。指示には次を入れる。
  - 担当ファイルと、触ってはいけないファイル
  - 完了条件（テスト、計測値）
  - 最後に `cargo test --release` を走らせ、結果と変更点の要約を報告すること
- Claude: 自分の担当を本体のチェックアウトで実装し、`cargo test --release` を通す。軽い作業は Sonnet のサブエージェントに任せ、結果を確認する。

## 3. 相互レビュー

- Claude の変更 → Antigravity: `git diff main...HEAD`（未コミットなら `git diff`）をファイルに書き出し、`scripts/agy.sh -C /home/hisa/fastPytorch -m plan -f <file>` でレビューを頼む。`AGENTS.md` の指摘形式で答えるよう明記する。
- Antigravity の変更 → Claude: `git -C ../fastPytorch-agy diff` を読み、`AGENTS.md` の形式で指摘を書く。その指摘を `-r <Antigravity の conversation_id> -m edit` で渡し、採否と修正を求める。
- 受けた指摘には 1 件ずつ採用／却下で答え、採用した分を直す。却下の理由は Antigravity に返す（`-r`）。
- 論点ごとに往復 2 回まで。残ったものは「未決」としてまとめる。
- 各ラウンドの指摘・回答・結論を `docs/reviews/...md` に追記し、この会話には表で要約する。

## 4. 統合

1. blocker と major がなくなり、両方のツリーで `cargo test --release` が通ったことを確認する。
2. worktree の変更を `agy/<topic>` にコミットし、`claude/<topic>` にマージして、もう一度テストする。
3. 計測が必要なら AC 電源を確認してから行い、結果を `docs/` に記録する。
4. 未決事項と統合結果をユーザーに報告する。`main` へのマージと worktree の削除は、ユーザーの OK が出てから。
