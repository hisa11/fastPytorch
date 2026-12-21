# 引き継ぎメモ（2026-12-21、OS のクリーンインストール前）

新しい OS で作業を再開するための手順、現状、次にやること、それに Claude と Antigravity への指示文です。

## 1. 新しい OS での環境構築

前の環境: Ubuntu 24.04.5、RTX 4060 Laptop（8 GB）、Ryzen（Zen 4、AVX-512）、RAM 14 GB。

1. NVIDIA ドライバ（前は 580.196.07）。CUDA ツールキットは要りません。`libcuda.so.1` はドライバに含まれます。NVRTC は `.venv` の pip パッケージ `nvidia-cuda-nvrtc` から読みます（`src/gpu/cuda.rs`）。別の場所にあるなら `FPT_NVRTC=/path/libnvrtc.so.13` を設定します。
2. Rust（前は 1.98.1）。`.cargo/config.toml` が `target-cpu=native` を指定しています。
3. リポジトリ: `git clone git@github.com:hisa11/fastPytorch.git`。最新の作業はブランチ `claude/lowbit` にあります。
4. Python（比較用の PyTorch ベースラインと NVRTC のため）:

    ```bash
    python3 -m venv .venv && .venv/bin/pip install torch numpy   # 前は Python 3.12.3、torch 2.15.0（CUDA 13 版）
    ```

5. Antigravity CLI（`agy`、前は 1.6.1、`~/.local/bin/agy`）を入れてログインします。呼び出しは必ず `scripts/agy.sh` を使います（`CLAUDE.md`）。
6. モデルは GitHub にありません（次の 2 章）。`models/` を外付けの記憶装置などから戻し、`sha256sum -c models/SHA256SUMS` で照合します。
7. 確認: `cargo build --release && cargo test --release`（前回はすべて通りました）。

## 2. GitHub に無いもの

`models/`（28 GB）は、GitHub の 1 ファイル 100 MB の制限を超えるので git の外です。

| ファイル | 大きさ | 作り直し方 |
|---|---|---|
| `meta-llama-3.1-8b-instruct-q4_0.gguf` | 6.04 GB | 配布元から再ダウンロード（`SHA256SUMS` で照合） |
| `Llama-3.2-1B-Instruct-Q4_0.gguf` | 0.77 GB | 同上 |
| `q/w3hf.fptq`, `q/w2hf.fptq` | 2.73 / 1.85 GB | `FPT_GPTQ_SCALE=hf fpt-llm quantize <8B gguf> bench/data/rust_book.txt --w 3 --out models/q/w3hf.fptq --alt 2=models/q/w2hf.fptq`（約 20 分） |
| `q/plan_kl.fptq` | 2.49 GB | `fpt-llm wq-mix <8B gguf> --plan bench/results/wq_plan_op_kl_20261219.txt --out models/q/plan_kl.fptq models/q/w3hf.fptq models/q/w2hf.fptq`（プランの書式は `docs/reviews/20261219-lowbit.md`） |
| `q/plan_kl_qft.fptq` | 2.49 GB | `fpt-train qft <8B gguf> models/q/plan_kl.fptq bench/data/rust_book.txt models/q/plan_kl_qft.fptq`（層ごと、約 36 分。設定はログ `bench/results/qft_plan_kl_20261220-023003.log` の時のもの） |
| **`q/plan_kl_qftkl.fptq`（最新、最良）** | 2.49 GB | `fpt-train qft-kl <8B gguf> models/q/plan_kl_qft.fptq bench/data/rust_book.txt models/q/plan_kl_qftkl.fptq --windows 32 --epochs 2 --lr 2e-4 --val-skip 60 --val-windows 4 --eval-every 8`（約 45 分） |
| `q/w3.fptq`, `q/w2.fptq`, `q/mix_3332*.fptq` | | 旧版（`docs/WEIGHTS.md` の再現手順） |
| `lora_*.lora`, `small/*` | | `docs/TRAINING.md` の手順で再学習 |

作り直すと時間がかかるので、`models/` は丸ごと外付けにコピーしておくのが確実です。

Claude のメモリ（`~/.claude/projects/-home-hisa-fastPytorch/memory/`）も消えます。中身は 5 章に書き写しました。

## 3. 現状（12/21）

最新のコードはブランチ `claude/lowbit` にあります。どのブランチも、まだ `main` にマージしていません（マージはユーザーの OK の後）。

| ブランチ | 内容 |
|---|---|
| `claude/lowbit` | 低ビット重み、全層 KL qft、int8 プロンプト処理、幅広バッチ、プロファイラ（最新） |
| `agy/lowbit` | Antigravity 側の低ビットの作業（`claude/lowbit` に取り込み済み） |
| `claude/train-speed`, `agy/train-speed` | 学習の高速化（Iteration 4） |

実測した値（RTX 4060 Laptop、8B）:

- メモリ: 2.84 GB（目標の 2.87 GB 以下を達成。PyTorch int4 は 5.73 GB）。
- int8 のプロンプト処理（`--pf-i8`）:
  - 低ビットの重み: 1,505 → 3,020 トークン/秒。
  - Q4_0: 1,686 → 2,660 トークン/秒。ppl は 3.6075 → 3.6096。
- サービング（1 分、低ビット + `--kv q3 --lm-bits 2 --pf-i8`）:
  - 16 スロットで 1,916 トークン/秒（PyTorch int4 の 160.48 の 11.9 倍）。
  - 32 スロットで 1,853、48 スロットで 1,973 トークン/秒。
- 全層 KL qft（学習率 2e-4）: 検証の KL は 0.10399 → 0.09600 で、最後まで下がり続けていた。
  - 出力は `plan_kl_qftkl.fptq`。
  - 学習にも検証にも使っていない窓での評価は、まだしていない。

## 4. 未計測の変更と次にやること

### 4.1 コミットしたが、まだ一度も実行していない変更（`src/llm/kernels.rs`, `engine.rs`）

既定の経路（`--pf-i8` のとき）に入っているもの:

1. 整数から浮動小数への変換を、定数の加算に置き換えた（`W8_BIAS`、`w8_f`）。sm_89 の変換命令は積和の 1/8 の速さなので、その分を減らす狙い。結果はビット単位で同じになるはず。
2. 読み込み（cp.async）の計画を、スレッドごとに最初に 1 回だけ計算するようにした。スケールは、変換で使う小ブロックの分だけ読む。

環境変数で切り替える実験（既定では無効）:

- `FPT_W8_V2=1`: 128 行×128 トークンのブロックを SM に 1 つずつ置く版（動的共有メモリ）。段数は `FPT_W8_ST2`（既定 3）、1 段の k ブロック数は `FPT_I8_KS`（既定 4）。
- `FPT_W8_TILE=1`: warp のタイルを 16×64 にする版。
- `FPT_W8_DIAG=2/3/4`: 律速の切り分け用。2 は逆量子化なし、3 は最初の段の後は読み込みなし、4 は活性の断片を 1 回だけ読む。
- `FPT_A_QMAX` / `FPT_A_QMAX_O` / `FPT_A_QMAX_DN` = 7、`FPT_XG` = 2 か 4: 活性を 4 ビットにしたときの精度の模擬。それぞれ qkv と gate/up、o、down に効く。

### 4.2 最初に流す計測（まず正しさ、次に速さ）

```bash
G=models/meta-llama-3.1-8b-instruct-q4_0.gguf
W="--kv q3 --wq models/q/plan_kl_qft.fptq --pf-i8"
# 正しさ: 3.6096 のままか（変換の置き換えはビット単位で同じはず）
target/release/fpt-llm ppl $G bench/data/rust_book.txt --windows 20 --pf-i8
cargo test --release
# 速さ（8 塊のプロファイル。前回は低ビットで 3,020 トークン/秒、pgu 33.6 ms）
target/release/fpt-llm profile $G --prefill 8 $W
FPT_W8_V2=1 target/release/fpt-llm profile $G --prefill 8 $W
FPT_W8_DIAG=3 target/release/fpt-llm profile $G --prefill 8 $W     # 2, 4 も
# int4 の活性の精度（前回の基準: KL 0.0856、kv fp16）
FPT_A_QMAX=7 FPT_A_QMAX_O=7 FPT_XG=2 target/release/fpt-llm ppl $G bench/data/rust_book.txt --skip 40 --windows 16 --teacher-k 64 $W
# 新しい重みの評価（窓 40..55 は学習にも検証にも使っていない）
target/release/fpt-llm ppl $G bench/data/rust_book.txt --skip 40 --windows 16 --teacher-k 64 --kv q3 --wq models/q/plan_kl_qftkl.fptq --pf-i8
```

### 4.3 行列積を速くする方針（Antigravity の分析、12/20）

- 律速はテンソルコアではない。テンソルコアの命令を抜いても速くならなかった（33.6 ms 中の約 18 ms が演算以外）。
  - 疑わしいのは、整数演算と並べ替え命令（逆量子化）、読み込みのアドレス計算、共有メモリの帯域、データ待ち。
  - 同期の待ち合わせは 4 ms 程度にすぎない。
- 理論値の 70% 以上を狙う構成:
  - SM に 1 ブロック（レジスタ 255 個、動的共有メモリ 100 KB）にし、warp のタイルを 2 倍にする（64×32 か 32×64）。これは `FPT_W8_V2` で試作済み。
  - 断片をレジスタで二重バッファにする。
  - 活性の断片を ldmatrix で読む（XOR swizzle で衝突を避ける）。
  - `WqMat::to_mma` の nibble の並びを入れ替え、`cb_s8` の並べ替え命令を半分にする。
  - 後処理をレジスタの中で済ませる。
- int4 × int4（`mma.m16n8k64.s4`、ピーク 251 TOPS）:
  - 64 入力単位の命令なので、活性のスケールは 64 か 128 入力ごとにする。
  - down_proj の入力（次に o_proj）は int8 のまま残すのがよい。
  - 3 ビットの符号表は、整数の格子（`w_uniform`）なら int4 にそのまま載る。

### 4.4 100 倍の目標について（正直な見積もりと、その先の手）

- 10 分のサービングベンチでは、処理するトークンの 83% がプロンプトです（平均 1,248 トークンのプロンプトと 256 トークンの生成）。
  - 生成を無限に速くしても、100 倍（16,048 トークン/秒）にはプロンプト処理が約 13,300 トークン/秒要ります。
  - それは約 213 TOPS に当たり、int8 の理論ピーク（125）を超えます。int4 でもピークの 85% が要ります。
- 進め方（諦めずに方式を変える。ユーザーの方針）:
  - int8 行列積の効率を上げる。
  - 幅広バッチを効かせる。
  - W4A4 にする。
  - 生成をプロンプト処理の行列積に相乗りさせる（Antigravity の設計が `docs/reviews/20261220-speed-ideas.md` にある）。
  - 投機的デコード、構造的スパース性。
- このベンチは 40 件のプロンプトを約 19 周繰り返します。vLLM のようなプロンプト KV の再利用を入れると大きく伸びますが、それはベンチの繰り返しに頼った数字です。入れるなら、再利用なしの数字と並べて書きます。

### 4.5 ほかの残り

- `docs/WEIGHTS.md`、`docs/TRAINING.md`（qft-kl の章）、`docs/REPORT.md`（Iteration 5: 低ビット、int8、幅広バッチ、100 倍への道筋）を更新する。
- 新しい重みの評価が良ければ、qft-kl をエポックを増やして続ける（最後まで下がり続けていた）。
- 実験用の環境変数は、結論が出たら削除するか、正式なオプションにする。

## 5. ユーザーの方針（Claude のメモリから書き写したもの）

- 返事はすべて日本語で書く（最後のまとめと質問も）。コード、識別子、コミットメッセージは英語のまま。
- ベンチマークは AC 電源のときだけ実行する（`/sys/class/power_supply/ACAD/online` が 1）。報告する数値は必ず AC で測る。
  - 12/19 から「このPCの計算資源は勝手に使いまくってください」なので、長い GPU の処理に許可は要らない。
  - 10 分のサービングベンチと `bench/*.sh` 一式は、念のため実行前に聞く。
- 何かを削除する前に、必ず許可を取る。成果物（コード、文書、結果、モデル、計測のログ）は消さない。環境（パッケージ、設定）は壊れてもよい。
- 本当の対象は 8B の Llama-3 系（32 層、D 4096、GQA 32/8、FFN 14336、語彙 128k、文脈 8k〜128k）。ベンチは時間を区切って（10 分程度）、どこまで進んだかを報告する。
- 目標:
  - 12/11 に、既知の問題（メモリ、遅延、精度評価、128k、フレームワークからの独立）の解決を優先すると決めた。
  - 12/20 から、初期目標（10 分のサービングベンチで PyTorch int4 の 100 倍）を再び視野に入れている。
- 事前の考察（物理的な上限の見積もり）は歓迎。ただし、それを理由に諦めるのは不可。上限を報告したら、方式（アルゴリズム、データ形式、構造、フレームワーク）を変えて攻め続ける。
- ユーザーは主にスマートフォンから見ている。報告は短く。
- `main` へのマージは、ユーザーの OK が出てから。

## 6. Claude への指示文（新しい OS で最初に貼る）

```text
fastPytorch の作業を再開してください。OS をクリーンインストールしたので、前の会話とメモリは残っていません。
1. AGENTS.md、CLAUDE.md、docs/HANDOFF.md を読んでください。HANDOFF.md の 5 章（ユーザーの方針）を、メモリ（~/.claude/projects/<このプロジェクト>/memory/）に 1 項目 1 ファイルで保存し直してください。
2. HANDOFF.md の 1 章で環境を確かめてください（cargo build --release、cargo test --release、models/ の sha256sum -c）。足りないものがあれば、何が足りないかを報告してください。pip install は先に私に聞いてください。
3. ブランチ claude/lowbit で、HANDOFF.md 4.2 の計測から始めてください（まず正しさ、次に速さ）。そのあと 4.3〜4.5 を、Antigravity との相互レビュー（.claude/skills/cross-review）で進めてください。
返事は日本語で、短くお願いします。
```

## 7. Antigravity への指示文

Antigravity は `AGENTS.md` を自動で読みます。Claude が `scripts/agy.sh` で呼ぶときは、各プロンプトの先頭にこれを付けます。

```text
fastPytorch（Rust の推論ランタイム、外部クレート 0）の共同開発です。AGENTS.md の規則に従ってください（同じファイルを同時に編集しない、コミットは Claude が行う、models/ と results/ は変更しない、レビューは「- [blocker|major|nit] path:行 — 問題 → 修正案」の形式）。現状と次の課題は docs/HANDOFF.md の 3〜4 章にあります。12/20 に、int8 プロンプト処理の行列積 w8_gemm（src/llm/kernels.rs）の律速の分析を担当しました（要点は HANDOFF.md 4.3）。作業用の worktree は /home/hisa/fastPytorch-agy（ブランチ agy/<topic>）です。
```

Antigravity 用の worktree は作り直しが要ります（`CLAUDE.md` の「Antigravity 用の worktree」）。
