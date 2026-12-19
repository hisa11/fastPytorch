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

（ここに各ラウンドの指摘・回答・結論を追記する）
