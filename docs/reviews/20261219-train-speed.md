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
