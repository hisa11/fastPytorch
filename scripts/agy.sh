#!/usr/bin/env bash
# Run the Antigravity CLI (agy) headless, for Claude <-> Antigravity collaboration.
# agy is started with an emptied environment so the caller's session variables
# (tokens etc.) are not passed on to it.
#
#   scripts/agy.sh [-C dir] [-m plan|edit] [-M model] [-r conversation_id] [-t seconds] (-f prompt-file | "prompt")
#
#   -m plan   read-only: review / design / investigation (default)
#             model: gemini-helium-xhigh ($AGY_PLAN_MODEL)
#   -m edit   coding: file edits allowed; only the commands in ALLOW (+ $AGY_ALLOW) may run
#             model: gemini-helium-high ($AGY_EDIT_MODEL)
#   -M MODEL  override the model (`agy models` lists the ids)
#   -r ID     continue an earlier conversation (its context is kept)
#   -t SEC    give up after SEC seconds (default $AGY_TIMEOUT or 1800)
#
# Prints "conversation_id: ...", "status: ...", "denied: ..." (only when agy was
# refused a permission), then Antigravity's response.
set -euo pipefail

usage() { sed -n '2,17p' "$0" >&2; exit 2; }
dir=$PWD mode=plan model="" conv="" timeout=${AGY_TIMEOUT:-1800} prompt_file=""
while getopts "C:m:M:r:t:f:h" o; do
  case $o in
    C) dir=$OPTARG ;;
    m) mode=$OPTARG ;;
    M) model=$OPTARG ;;
    r) conv=$OPTARG ;;
    t) timeout=$OPTARG ;;
    f) prompt_file=$OPTARG ;;
    *) usage ;;
  esac
done
shift $((OPTIND - 1))
if [ -n "$prompt_file" ]; then prompt=$(cat "$prompt_file"); else prompt=${1:-}; fi
[ -n "$prompt" ] || usage

# Rules match command prefixes word by word: "command(cargo test)" allows any
# "cargo test ...".  Globs such as "command(cargo *)" do NOT match.  In print mode a
# denied command cancels the whole run, so the usual read-only tools are allowed.
READ_ONLY='"command(git status)","command(git diff)","command(git log)","command(git show)","command(git grep)","command(git ls-files)"'
READ_ONLY="$READ_ONLY"',"command(ls)","command(cat)","command(head)","command(tail)","command(wc)","command(grep)","command(rg)","command(pwd)","command(nvidia-smi)"'
ALLOW="$READ_ONLY"',"command(cargo build)","command(cargo check)","command(cargo test)"'
[ -n "${AGY_ALLOW:-}" ] && ALLOW="$ALLOW,$AGY_ALLOW"

case $mode in
  plan) args=(--mode plan --settings "{\"permissions\":{\"allow\":[$READ_ONLY]}}")
        model=${model:-${AGY_PLAN_MODEL:-gemini-helium-xhigh}} ;;
  edit) args=(--mode accept-edits --settings "{\"permissions\":{\"allow\":[$ALLOW]}}")
        model=${model:-${AGY_EDIT_MODEL:-gemini-helium-high}} ;;
  *) echo "agy.sh: -m must be plan or edit" >&2; exit 2 ;;
esac
args+=(--model "$model")

# Every prompt starts with the command rules: in print mode one denied command ends the
# run with nothing to show, and agents otherwise reach for pipes and "&&" chains.
if [ "$mode" = plan ]; then rules=$READ_ONLY; else rules=$ALLOW; fi
list=$(printf '%s' "$rules" | sed 's/"command(\([^)]*\))"/`\1`/g; s/,/, /g')
preamble="【実行環境の制約（scripts/agy.sh が自動で付けています）】
- 非対話モードです。許可されていないシェルコマンドを 1 つでも実行しようとすると、その時点で作業全体が打ち切られ、結果が何も残りません。
- シェルで実行してよいのは、次の語で始まる単独のコマンドだけです: $list
- パイプ（|）、&&、||、;、リダイレクト（>、<）、\$( )、cd、行頭の環境変数の代入は使わないでください（上の一覧に完全な形で書かれた行は除く）。1 回の実行は 1 コマンドだけにしてください。
- ファイルを読む・探すときは、内蔵のファイル閲覧・検索ツールを優先してください。
- ファイルを削除しないでください（削除にはユーザーの事前の許可が要ります）。"
[ "$mode" = plan ] && preamble="$preamble
- これは読み取り専用の作業です。ファイルを編集・作成しないでください。"
prompt="$preamble

$prompt"
[ -n "$conv" ] && args+=(-r "$conv")
echo "agy.sh: mode=$mode model=$model dir=$dir" >&2

out=$(cd "$dir" && env -i \
  HOME="$HOME" USER="${USER:-$(id -un)}" LANG="${LANG:-C.UTF-8}" TERM=dumb \
  PATH="$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/bin:/usr/bin:/bin" \
  XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-}" DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-}" \
  agy -p "$prompt" "${args[@]}" --output-format json --print-timeout "${timeout}s")

printf '%s' "$out" | /usr/bin/python3 -I -c '
import json, sys
raw = sys.stdin.read()
try:
    d = json.loads(raw)
except ValueError:
    print(raw)
    sys.exit(1)
print("conversation_id:", d.get("conversation_id"))
print("status:", d.get("status"))
if d.get("denied_actions"):
    print("denied:", json.dumps(d["denied_actions"], ensure_ascii=False))
print()
print(d.get("response") or "(empty response)")
sys.exit(0 if d.get("status") == "SUCCESS" else 1)
'
