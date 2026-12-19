@AGENTS.md

# Claude Code 向けの追加ルール

ユーザーは主に Claude 側の画面を見ている。Antigravity とのやりとりは Claude が `agy` CLI で行い、相手の発言の要点（指摘の一覧、採否、テスト結果）をこの会話に出す。相互レビューで進める手順は `/cross-review` スキル（`.claude/skills/cross-review/SKILL.md`）にある。

## モデルの使い分け（ユーザー指定）

- Claude: 設計・判断・レビュー・難しい実装は Opus（このメインセッション）。軽いコーディング（定型的な修正、テストやスクリプトの追加、ドキュメント更新）は Agent ツールに `model: "sonnet"` を付けたサブエージェントに任せ、結果は Opus が確認する。
- Antigravity: レビュー・設計など考える作業は `gemini-helium-xhigh`（`-m plan` の既定）、コーディングは `gemini-helium-high`（`-m edit` の既定）。

## Antigravity の呼び出し方

必ず `scripts/agy.sh` を使う。Claude のセッションの環境変数（トークンなど）を渡さないよう、環境を空にしてから `agy` を起動する。

    scripts/agy.sh -C <作業フォルダ> -m plan|edit [-r <conversation_id>] (-f <プロンプトのファイル> | "プロンプト")

- `-m plan`: 読み取りのみ（レビュー、調査）。git の参照系コマンドだけ実行できる。
- `-m edit`: ファイル編集を許可し、`cargo build/check/test` と git の参照系コマンドだけ実行を許可する。
- 出力 1 行目の `conversation_id:` を控え、同じ相手と話を続けるときは `-r` で渡す（文脈が引き継がれる）。
- `denied:` が出たら、Antigravity が許可されていない操作を試みて拒否された。必要ならユーザーに確認してから `AGY_ALLOW='"command(<先頭の語>)"'` を付けて再実行する。`--dangerously-skip-permissions` は使わない。
- 非対話モードなので、Antigravity からの質問には答えられない。必要な情報（担当ファイル、完了条件、触ってはいけないもの）はすべてプロンプトに入れる。
- 差分などの長いプロンプトは、スクラッチパッドのファイルに書いて `-f` で渡す。
- 実装を頼む呼び出しは長くかかるので、Bash をバックグラウンドで実行し、その間に自分の担当を進める。

## Antigravity 用の worktree

- 作成: `git worktree add -b agy/<topic> ../fastPytorch-agy` の後に `ln -s /home/hisa/fastPytorch/models ../fastPytorch-agy/models`（`.venv` が要るときも同じようにリンクする）。
- worktree はビルド先の `target/` が別になるので、初回の `cargo test --release` は時間がかかる。
- 片付け（ユーザーの OK の後）: `git worktree remove ../fastPytorch-agy` と `git branch -d agy/<topic>`。
