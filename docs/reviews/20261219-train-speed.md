# 学習側の高速化（Iteration 4）— Claude ⇄ Antigravity 相互レビュー記録

## 目的

29M モデル（8 層、d 512、8/4 ヘッド × 64、FFN 1536、語彙 8192、バッチ 16 × 256）の学習速度を、PyTorch 2.15 の bf16 autocast（73,601 tok/s）以上にする。開始時点は 38,500 tok/s（TF32）。

## 開始時点のプロファイル（`fpt-train train ... --profile`、12 ステップ + 評価）

| 区分 | 割合 | 主な内訳 |
|---|---|---|
| 線形層の GEMM | 約 67% | 最大は 4096×3072×512（10.3 TFLOPS、TF32 上限の約 6 割） |
| 注意（S×S の GEMM、softmax） | 約 13% | P（b·h·s·s）を毎層書き出す |
| 要素ごとの処理 | 約 16% | SwiGLU と逆伝播、RMSNorm 逆伝播、AdamW、add、RoPE |

GPU（RTX 4060 Laptop）の実測上限: fp16/bf16 テンソルコア 31.95 TFLOPS、DRAM 250 GB/s、L2 約 1.4 TB/s。

## 分担（ラウンド 1）

| 担当 | 内容 | ファイル | 完了条件 |
|---|---|---|---|
| Claude（Opus） | bf16 テンソルコア GEMM（fp32 の入出力のまま、共有メモリに置くときに bf16 へ丸める）、小さい出力向けの split-K | `src/train/kernels.rs`, `src/train/dev.rs` | GEMM 単体の誤差検証、100 ステップの損失が TF32 とほぼ一致、tok/s |
| Antigravity（Helium） | Flash Attention 型の順伝播・逆伝播（因果マスク、GQA、hd 16〜128） | `src/train/flash.rs`, `src/train/autograd.rs`（attn 部分） | gradcheck、`FPT_ATTN=naive` と損失一致、tok/s |

## ラウンド記録

### 進め方で起きたこと

- Antigravity の 1 回目は、許可していないシェルコマンドを使おうとして、何も変えずに止まった。非対話モードでは、拒否されたコマンドが 1 つでもあると実行全体が打ち切られる。→ `scripts/agy.sh` で読み取り系のコマンド（ls, cat, grep など）を許可し、守るべき制約をプロンプトの先頭に自動で付けるようにした。
- worktree に `.venv` のリンクが無く、Antigravity は NVRTC を読み込めなかった。そのため GPU で動かさないまま 1 回目を報告した。→ リンクを作った（CLAUDE.md の手順どおり）。

### Claude → Antigravity（flash attention）

| 回 | 指摘 | 回答 | 結果 |
|---|---|---|---|
| 1 | [blocker] flash.rs のテンプレート引数 `BM`/`BN` が kernels.rs のマクロと衝突し、NVRTC のコンパイルが失敗する | 採用: 識別子をすべて `fa_`/`FA_` 接頭辞に変更。そのついでに `fa_bwd_dq_body` で `* scale_log2` が抜けていたのも直した | build・gradcheck --exact 3.57e-5 PASS |
| 2 | [major] attention の精度が `FPT_GEMM_EXACT` だけで決まる。TF32 の gradcheck が 1.51e-2 PASS から 5.79e-2 FAIL に悪化 | 採用: 両方の精度のカーネルを常にコンパイルし、`dev.gemm_is_bf16()` で選ぶ | gradcheck 6.91e-3 PASS |
| 2 | [major] flash カーネルを直接確かめるテストがない | 採用: `tests/train_attn.rs`。f64 参照と比べる 128 ケース（hd 16〜128、s 1〜200、GQA 1/2/4、両精度、acc、勾配の一部だけ） | bf16 ≤ 4.7e-3、3xTF32 ≤ 1.0e-5 |
| 2 | [nit] プロファイルに形状が出ない | 採用: `launch_l` でラベルを付けた | — |
| 2 | [nit] レジスタとスピルを報告する | 採用: dq 184、fwd 130、dkv 148 レジスタ | — |
| 3 | [major] 順伝播と逆伝播の間で精度が切り替わると、lse の底（log2 と自然対数）が食い違い、勾配が黙って誤る | 採用: 精度を `AttnState::Flash` に保存し、`backward` に引数で渡す | gradcheck 6.91e-3 / 3.57e-5 PASS |

### Antigravity（Helium XHigh）→ Claude（bf16 GEMM、コミット a4c44a0）

blocker はなかった。速度は `fpt-train gemm-bench` で比べた。29M モデルの GEMM 12 形状の合計時間で、5 回測った最小値をとる。

| 指摘 | 回答 | 根拠（GEMM 合計） |
|---|---|---|
| [major] `Tile` の 32 レジスタがループ全体で生きていてスピルしている → 読み込み直後に bf16 へ変換して 16 レジスタにする | 却下 | 実測のスピルは小さい（レビュー反映後で kk 0 B、kn 48 B、mn 16 B。mk は学習で使わない）。案を試すとスピルは 0 B になるが、合計は 7,670 → 10,774 µs（+40%）。変換が読み込みの完了を待つので、プリフェッチの重なりが消える |
| [major] A フラグメントを MMA の直前に 1 つずつ読み、生存レジスタを減らす | 却下 | 7,670 → 7,865 µs（+2.5%）。スピルも減らない（16〜48 B） |
| [major] KC 側の 8 バイトストアで 2-way のバンク衝突がある | 却下（衝突自体は認める） | 行の順序を入れ替える案（XOR スウィズルより安い）で衝突を消しても、添字の計算とスピルが増えて +4%。この形では衝突のコストは見えない |
| [major] DRAM に bf16 で置く、cp.async の 3 段パイプライン | 次の段階の課題として保留 | 活性・重みの保存形式（autograd 全体）を変える大きな変更になる。このラウンドには入れない |
| [major] スピル量をプロファイルに出していない | 採用 | `B local (spills)` 列を追加。occupancy の取得に失敗したら -1 と表示 |
| [nit] エピローグを float2 で書く | 採用 | 7,670 → 7,490 µs（−2.4%） |
| [nit] CTA スウィズル（GROUP_M = 8） | 却下 | 最大の形状（4096×3072×512）は 576 → 535 µs と速くなるが、合計は 7,540 → 7,672 µs（+1.7%）。A + B が L2（32 MB）に収まるため |
| [nit] 最後の反復の `__syncthreads()` は不要 | 採用 | 速度は変わらない（測定誤差の範囲） |
| [nit] `k_splitk_reduce` の 64 ビット除算、スカラー処理、ラベルなし | 採用 | 行ごとのブロックにし、float4 化してラベルを付けた |
| [nit] split-K の条件が、タイル数が目標に近いときに損をしうる | 採用 | 波の数のモデル（`Dev::split_k`）で分割数を決める。25% 以上の得があるときだけ分割する。テストもこの関数を直接使う |
| [nit] `kc % 4 == 0` の前提、`HBM == HBN` の前提、モジュールの説明が古い | 採用 | コメントと `static_assert` を追加 |
| [nit] `FPT_GEMM` の打ち間違いを黙って無視する。`--exact` のときも `tf32` と表示する | 採用 | 警告を出す。`3xTF32` と表示する |
| [nit] テストで通らない経路がある。ケース数の記載が違う。split-K で本当に分割したかを確かめていない | 採用 | 84 ケースに増やした（Sonnet が担当）。split-K のケースは分割したことを `assert` で確かめる |
| [nit] 実測値を記録していない | 採用 | この文書と docs/TRAINING.md、docs/REPORT.md に記録。損失の比較は下の「精度」 |

2 往復目: 却下 1〜4 と保留 5 に Antigravity が合意した。追加の nit は 4 件で、すべて採用した（gradcheck の doc コメントの位置、`split_k` の `slots == 0`、テストの文言、この表のスピルの数値の食い違い）。

### 結果（29M、バッチ 16 × 256、100 ステップ、AC 電源）

| 構成 | tok/s | ピーク VRAM |
|---|---|---|
| 開始時点（TF32 + 展開版 attention） | 38,506 | 2.11 GB |
| bf16 GEMM のみ | 61,827 | 2.11 GB |
| TF32 + flash attention（Antigravity 計測） | 42,985 | 1.84 GB |
| bf16 GEMM + flash（レビュー反映後） | 74,959〜75,191（3 回） | 1.84 GB |
| 参考: PyTorch 2.15 bf16 autocast | 73,601 | 1.70 GB |

精度（同じデータ、2,000 ステップ、500 ステップごとの検証 loss）:

| ステップ | bf16 GEMM + flash | TF32 + 展開版（開始時点の構成） |
|---|---|---|
| 500 | 3.8214 | 3.8435 |
| 1,000 | 3.1022 | 3.1194 |
| 1,500 | 2.7529 | 2.7515 |
| 2,000 | 2.6123 | 2.6091 |

## ラウンド 2 — 要素ごとの処理の融合

開始時点（ラウンド 1 の後）のプロファイルでは、要素ごとの処理が約 31% でした（swiglu 50.8、swiglu_bwd 46.9、adamw 46.2、rms_bwd 38.8、xent 22.4、rope 20.8、add 20.7、rms 12.9 ms。12 ステップあたり）。

### 分担

| 担当 | 内容 | ファイル |
|---|---|---|
| Antigravity（Helium High） | RoPE を flash attention に融合（`Tape::attn_rope`）、残差加算と RMSNorm の順伝播を融合（`Tape::add_rms`）、RMSNorm の逆伝播を 2 段の決定的な縮約に書き直し | flash.rs、norm.rs、autograd.rs の該当部分、model.rs の `forward`、tests/train_attn.rs、tests/train_norm.rs |
| Claude（Opus。テストは Sonnet） | SwiGLU を bf16 GEMM のエピローグに融合（順伝播と逆伝播）、FFN ブロックを 1 つの op（`Tape::ffn`）に | kernels.rs、dev.rs、autograd.rs の `Op::Ffn`、model.rs の W_gu の並び、reference.rs、tests/train_gemm.rs |

- W_gu の行は、メモリ上では (gate, up) のペアの並びにしました。GEMM の出力の隣り合う 2 列が gate と up になり、エピローグで SwiGLU を計算できます。チェックポイントと GGUF は従来どおり [gate | up] のままで、読み込み・保存・書き出しのときに並べ替えます。既存のチェックポイント（rust29m.fptm）の ppl は、旧バイナリと新バイナリで同じ 29.4224 でした。

### Claude → Antigravity（RoPE・add_rms・RMSNorm 逆伝播、コミット 6608313）

| 指摘 | 回答 |
|---|---|
| [major] flash.rs — Q/K のタイルを読むたびに精度版 `sincosf` を要素ごとに呼んでいる。dq は K タイルを、dkv は Q タイルを繰り返し回し直すので回数が多い（dq_r64 は 153 → 213 µs）。r64 の 3 カーネルの local 32 B は `sincosf` の遅い経路のスタックの可能性（未確認）→ 位置ごとの cos/sin 表を作って読む | 採用（コミット 847d2df）。`k_flash_rope_tab` で [S][hd/2] の表を作り、AttnState に持たせて逆伝播でも使う |
| [nit] flash.rs — 逆周波数の計算が `expf`、k_rope（naive の経路）は `__expf` → そろえる | 採用（表を作るカーネルで `__expf`） |

計測（Claude。Antigravity の実行許可に `fpt-train` が入っていなかったため）:

- local 32 B は表を作るカーネル（5.7 µs）だけに移り、attention の 3 カーネルは 0 B になった。原因は `sincosf` の遅い経路だったことを確認。
- ただし時間はほとんど変わらなかった（dq_r64 212.7 → 217.9、fwd_r64 109.7 → 106.2、dkv_r64 161.7 → 159.7 µs、100 ステップ 81,119〜81,351 tok/s）。sincos の計算は律速ではなかった。dq_r64 が RoPE なしの dq_64（153 µs）より遅い理由は未確認のまま残る。

### Antigravity（Helium XHigh）→ Claude（SwiGLU 融合、コミット c297628・6c01859）

確認済みとされた項目: エピローグの逆伝播の式、float4 のペアの並び、奇数 N の末尾、beta = 0 のときに読まないこと、整列条件、`Op::Ffn` の逆伝播の 4 本の GEMM の形と acc、`gu_pairs` の向きと変換漏れがないこと（LoRA・QFT・推論エンジンは別の経路）。

| 指摘 | 回答 | 根拠・直した場所 |
|---|---|---|
| [major] 融合した逆伝播の配線（acc、rg の一部だけ、ld、beta）を直接確かめるテストがない。gradcheck は TF32（非融合）で動く | 採用 | tests/train_ffn.rs を追加（Sonnet）。bf16（融合）と TF32（非融合）の両方で y・dx・dW_gu・dW_dn を f64 参照と比べる。rg の部分集合と勾配の蓄積を含む |
| [major] `k_hgemm_kn_dswiglu` は DRAM 帯域で律速（gu の読み 50 MB と dgu の書き 50 MB）。gu・act・dgu を bf16 で DRAM に置けば半分になる | 却下（次の段階に回す） | 正しさの問題ではない。bf16 で DRAM に置くには、GEMM の入力の形式をすべて変える必要があり、ラウンド 1 で保留に合意した「bf16 DRAM + cp.async」の作業と同じもの。今回の融合だけで 77.0k → 81.2k tok/s |
| [nit] `gemm_dswiglu` の dgu と gu は `__restrict__` なので、同じバッファを渡すと未定義動作 | 採用 | dev.rs の doc コメントに明記 |
| [nit] `Tape::ffn` の doc コメントが実態と違う（gu は書き出して読み戻している） | 採用 | autograd.rs |
| [nit] 奇数 N で float4 読み込みが範囲内に収まる理由がコメントにない | 採用 | kernels.rs の EPI 2 |
| [nit] `gu_pairs` が長さを検査していない | 採用 | model.rs に assert |
| [nit] テストにない条件（8 バイト整列の gu、ld > 2F、dgu の ld ≠ gu の ld、beta = 0.25、beta = 0 で dgu が NaN、gu のパディングが NaN） | 採用 | tests/train_gemm.rs（Sonnet） |

- tests/train_ffn.rs: bf16 の誤差 2.6e-3〜9.8e-3（tol 1.5e-2）、TF32 は 3.0e-4〜8.3e-4（tol 2e-3）。x の勾配の beta をわざと 0 に壊すと、蓄積のケースで dx の誤差が 0.5 になり不合格になることを確かめた。
- 2 往復目: Antigravity は却下を含むすべての回答に「合意」。

### 結果（ラウンド 2）

| 構成 | tok/s（100 ステップ、3 回） | ピーク VRAM | 12 ステップのプロファイル |
|---|---|---|---|
| ラウンド 1 の後 | 74,959〜75,191 | 1.84 GB | 873 ms |
| + Antigravity の融合（RoPE、add+RMSNorm、RMSNorm 逆伝播） | 77,014（Antigravity 計測） | 1.74 GB | 826 ms |
| + SwiGLU の GEMM エピローグ融合 | 81,163〜81,201 | 1.74 GB | — |
| + RoPE の cos/sin 表 | 81,119〜81,351 | 1.74 GB | 789 ms |

精度（2,000 ステップ、`--warmup 100`、検証 loss）: ラウンド 2 は 2.6117、ラウンド 1 は 2.6123。`--warmup` を既定にした場合も、ラウンド 1 のコード 2.6429・2.6470 に対し、ラウンド 2 は 2.6521・2.6479 で、実行ごとのぶれの範囲。

全テスト通過。gradcheck 9.47e-3（TF32）、`--exact` 3.60e-5。既存のチェックポイントの ppl は 29.4224 で変わらない。
