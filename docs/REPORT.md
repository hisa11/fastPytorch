# fastPytorch (`fpt`) 研究報告 — Iteration 0〜3

> **状態 (2026-12-11)**:
> - Iteration 0（ベースライン分析・全体設計）と Iteration 1（CPU エンジン）は完了し、性能も計測済みです。
> - Iteration 2（GPU バックエンド、CPU 行列積の改良）も、実装・正しさの検証・性能計測（`bench/run_gpu.sh`、AC 電源）まで完了しています。
>
> Iteration 1 の性能値はすべて **AC 電源・`platform_profile=performance`** で取得しています。バッテリー駆動（low-power）時の PyTorch 計測は `results/baseline_battery_lowpower.jsonl` に参考として残してありますが、blk_large GPU fp32 が 44.8 ms（AC 時は 6.8 ms）など、比較には使えない値です。

## 実験環境

| 項目 | 値 |
|---|---|
| CPU | AMD Ryzen 7 7840HS（Zen 4、8C/16T、AVX-512 F/BW/VL/**BF16**/VNNI、L1d 32 KiB/コア、L2 1 MiB/コア、L3 16 MiB） |
| GPU | RTX 4060 Laptop（AD107、sm_89、24 SM、8 GiB GDDR6 128-bit、L2 32 MiB） |
| ソフトウェア | Rust 1.98.1（edition 2024、外部クレート 0）、PyTorch 2.15.0+cu132、Triton 3.9.0、ドライバ 580（CUDA 13.0）。**nvcc なし**（libcuda.so と venv 内の libnvrtc.so.13 は存在） |

ワークロード（`bench/models.py` と `src/configs.rs` で同一定義、fp32、推論 forward）:

| 名前 | 内容 | FLOPs/forward |
|---|---|---|
| mlp_tiny | 4×(Linear 64→64 + GELU)、B=1 | 32.8 K |
| mlp_small | 4×(Linear 256→256 + GELU)、B=8 | 4.19 M |
| blk_tiny | GPT-2 型 pre-LN ブロック（因果 MHA）B=1 S=16 D=128 H=4 | 6.36 M |
| blk_small | 同 B=1 S=64 D=256 H=4 | 102.8 M |
| blk_med | 同 B=4 S=128 D=512 H=8 | 3.29 G |
| blk_large | 同 B=8 S=256 D=1024 H=16 | 52.6 G |

**計測方法**: レイテンシは「1 forward + 完全同期」の中央値です。CPU の最終比較は PyTorch と fpt を 3 ラウンド交互に実行し、各側の中央値の最小値を採用しました（`bench/robust_cpu.sh`）。
PyTorch 側は eager／コア固定 eager（`OMP_PLACES=cores`）／`torch.compile` のうち最速の値を採用しており、PyTorch に有利な比較です。
メモリは、PyTorch がメモリプロファイラのアロケータ・タイムライン再生（CPU）と `max_memory_allocated`（GPU）、fpt が静的計画値です（実行時の割り当ては 0 件と検証済みなので計画値 = 実使用量）。

---

## Iteration 0 — ベースライン分析と全体設計

### 1. Bottleneck Analysis

**PyTorch のレイテンシ（µs、中央値、AC。`results/baseline.jsonl`）**

| config | CPU eager | CPU compile | GPU eager fp32 | GPU compile-ro fp32 (CUDA Graph) | GPU eager fp16 | GPU compile-ro fp16 |
|---|---:|---:|---:|---:|---:|---:|
| mlp_tiny | 19.5 | 25.2 | 60.8 | 59.5 | 64.2 | 60.4 |
| mlp_small | 71.3 | 75.4 | 59.4 | 63.8 | 64.8 | 60.9 |
| blk_tiny | 91.9 | 80.5 | 125.9 | 81.3 | 117.4 | 65.3 |
| blk_small | 430.7 | 337.7 | 152.4 | 114.0 | 131.0 | 82.9 |
| blk_med | 8 518 | 6 977 | 602.5 | 675.1 | 232.7 | 260.0 |
| blk_large | 107 693 | 96 070 | 6 773 | 7 224 | 2 583 | 2 218 |

PyTorch CPU は 1 回の計測ごとのばらつきが大きく（blk_small で 275〜431 µs）、Iteration 1 の比較には交互実行の最良値を使っています。

**プロファイラ分解（`torch.profiler`、1 forward あたり）**

| config / device | ATen 演算数 | GPU カーネル | GPU 実稼働 / レイテンシ | 所見 |
|---|---:|---:|---:|---|
| mlp_tiny / CPU | 8 | – | – | 計算は 0.22 µs 相当なのに 19.5 µs。**約 2.4 µs/op がディスパッチオーバーヘッド** |
| mlp_tiny / GPU | 8 | 8 | 12.5 / 60.8 µs | **GPU は 79% の時間アイドル**（起動・同期律速） |
| blk_small / CPU | 19 | – | – | self 時間の内訳: addmm 60%、**`copy_` ×4 が 9%**（head split/transpose の実体化）、GELU 8%、SDPA 8%、LN+add 6%、管理演算（view/transpose/empty 等）8% |
| blk_small / GPU | 19 | 14 | 65.5 / 152.4 µs | **GPU 稼働率 43%**（CPU 側のディスパッチ律速） |
| blk_med / GPU | 19 | 16 | 574 / 603 µs | 演算律速に移行（稼働率 95%） |
| blk_large / GPU fp32 | 19 | 16 | 6 810 / 6 773 µs | 演算律速、7.8 TFLOPS |

**メモリ（活性値のピーク。入力・出力込み）**

| config | CPU eager | CPU compile | eager の内訳 |
|---|---:|---:|---|
| blk_small | 896 KiB（= **14 × T·D·4 B**） | 515.5 KiB | ln1, qkv(3), 転置コピー, attn, proj, x1, ln2, fc1(4), gelu(4) が同時生存 |
| blk_med | 14 336 KiB | 7 168 KiB | 同上 |
| blk_large | 114 688 KiB | 57 344 KiB | 同上（GPU eager も 104 MiB） |

**結論（真のボトルネック）**

1. **小規模（mlp_*、blk_tiny、GPU の blk_small 以下）: フレームワーク・オーバーヘッド**。CPU は ATen のディスパッチ約 2.4 µs/op、GPU は 1 演算 1 起動で稼働率 21〜43%。
2. **中〜大規模の CPU: GEMM が約 60%**。残りは中間テンソルの実体化と `copy_`。
3. **メモリ: 中間テンソルの実体化**により、1 ブロックで T·D の約 14 倍が同時に生存する。

### 2. 物理限界（Roofline）— 実測天井値による「100倍」の判定

`fpt-roofline`（AC 実測、`results/roofline.jsonl`）:

| 天井 | 1 コア | 8 コア |
|---|---:|---:|
| FP32 FMA ピーク | **151.6 GFLOPS**（= 32 FLOP/cycle × 4.74 GHz） | **1 180 GFLOPS** |
| 読み出し帯域 L1 常駐（16〜32 KiB/コア） | 169 GB/s | 1 323 GB/s |
| L2 常駐（128〜768 KiB/コア） | 117〜139 GB/s | 912〜990 GB/s |
| L3 常駐（全体 16 MiB 以下） | 112 GB/s | 675 GB/s |
| DRAM | 39 GB/s | 47〜50 GB/s |

（読み出しテストは加算の依存鎖で L1 の値を過小評価している可能性があります。L2 以遠は Zen 4 の公称値と整合します。）

最大スピードアップ $S_{max} = T_{PyTorch}^{best} / T_{floor}$、$T_{floor} = \max(W/P,\ Q/B)$（同期コストは 0 と置く楽観的な下界）:

| config | $T_{floor}$ | PyTorch CPU 最良 | **$S_{max}$** |
|---|---:|---:|---:|
| mlp_tiny | 0.47 µs（1 コア: 重み 64 KiB は L1 を超え、L2 から 139 GB/s で供給。演算だけなら 0.22 µs） | 19.07 µs | **40×**（L2 を理論値 64 B/cycle とした場合でも 88×） |
| mlp_small | 3.55 µs（演算律速、8 コア） | 48.1 µs | 13.6× |
| blk_tiny | 5.39 µs | 79.6 µs | 14.8× |
| blk_small | 87.1 µs | 263.9 µs | 3.0× |
| blk_med | 2.79 ms | 7.88 ms | 2.8× |
| blk_large | 44.6 ms | 92.2 ms | 2.1× |

**判定: CPU 上の PyTorch に対して、6 ワークロードとも 100 倍は物理的に到達できません。**
- 演算律速の 4 config: 上限は「PyTorch が使えているピークの割合の逆数」で、2.1〜15 倍です。
- mlp_tiny: 100 倍には T ≤ 0.191 µs が必要です。
  - 1 コアでは演算だけで 0.216 µs かかるため不可能です。
  - p コアに分けると、層間同期を 1 回あたり 28 ns（p=2）〜55 ns（p=8）以下にする必要があります。これは Zen 4 のコア間キャッシュライン転送遅延（数十 ns）と同オーダーで、実測したバリアは約 200 ns です。実用上は到達不能です。
- 参考: GPU の PyTorch（最良 59.5 µs）に対しては、fpt の CPU 実行が mlp_tiny で 98.9 倍でした。ただしこれは「小さいグラフは GPU に置かない」という配置の効果で、同一デバイス上のカーネル比較ではないため、目標達成とは数えません。

### 3. Hardware-Level Design（全体アーキテクチャ）

```
 PyTorch相当の primitive グラフ (SoA: t_rows/t_cols/t_kind…, op/op_in/op_out)
        │ builder.rs      19 ops / block（eager のディスパッチ数と同じ粒度）
        ▼
 fusion.rs   単一コンシューマ経由のパターン照合
        │   LN→MatMul→Bias→[GELU]→[+res] ⇒ Gemm(LN prologue, レジスタ内 epilogue)
        │   Slice×3→Scores→CausalSoftmax→Apply ⇒ FlashAttention(QKV をその場で読む)
        ▼   5 kernels / block
 planner.rs  生存期間解析 → in-place 合流(Same / ColumnView) → greedy-by-size best-fit
        │   → 単一アリーナ内オフセット。max-live 下界との一致を検証、重なりは assert
        ▼
 exec.rs     重みを NR=32 パネルへ事前パック → 全ポインタ解決済みの Step 配列
        │   + スレッドごとのタスク表（計画時に確定: GEMM は列チャンク固定 = L2 常駐, Attn は LPT）
        ▼
 run(): 1 回のチーム起動 → 各スレッドが Step 配列を走査、Step 間は spin barrier（CPU 版 persistent kernel）
        割り当て 0、システムコール 0、形状計算 0
```

| 指示 | Iteration 1（CPU、実装済み） | Iteration 2 以降（設計のみ） |
|---|---|---|
| L1/レジスタで計算完結 | GEMM epilogue（bias/GELU/residual）を zmm 上で適用し 1 回だけストア。LN は 12 行ずつスレッド私有スクラッチ（12×K）へ。Attention のスコア 16×16 タイルは 1 zmm/行で、S×S を生成しない | 同じ融合を CUDA C（NVRTC で実行時生成、形状は定数焼き込み）で実装。`mma.sync` m16n8k16 fp16/bf16、smem タイリング |
| L2 常駐化 | GEMM の列チャンクを毎回同じコアへ静的割り当て → 重みスライスが各コアの私有 L2 に残る | `cuStreamSetAttribute(accessPolicyWindow)` で重みを persisting L2（32 MiB）に固定 |
| H↔D 同期・起動の排除 | 計画全体を 1 回の dispatch で実行、ワーカーは epoch をスピン監視 | 計画全体を CUDA Graph 化し `cuGraphLaunch` 1 回。将来は grid 同期付き persistent megakernel |
| CPU キャッシュ局所性・SoA | IR は SoA。実行時の Step 配列は平坦 | – |
| ゼロコピー・SIMD | 入力スロットはアリーナ内。head split/transpose のコピーなし。全カーネル AVX-512 | – |
| 静的メモリ計画 | 実装済み（2 MiB huge page、プリフォールト） | 同じ planner でデバイスアリーナ（`cuMemAlloc` 1 回） |
| 再計算・低精度 | 未着手 | BF16 重み（Zen 4 `vdpbf16ps`、GPU TC）、学習時の checkpoint 自動選択 |

---

## Iteration 1 — コアエンジンとメモリプランナ（CPU バックエンド）

### 1. 対象ボトルネック
Iteration 0 で特定した 4 点: (a) 19 演算 × ディスパッチ、(b) 中間テンソル 14 T·D の実体化、(c) head split/transpose の `copy_`、(d) 1 forward あたり 16 回の allocator 呼び出し。

### 2. 設計
- **融合**: ブロックを 19 演算から 5 カーネルへ。`ln+gemm+bias` → `flash_attn causal` → `gemm+bias+res` → `ln+gemm+bias+gelu` → `gemm+bias+res`
- **GEMM** 12×32 マイクロカーネル（24 本の zmm 累積器）。重みは計画時に NR=32 パネルへパック。epilogue はレジスタ上で適用。
- **Flash attention**: (b, h, 16 行 Q タイル) 単位、オンライン softmax、因果マスク外のキータイルは読み込みもしない。出力は Q 列へ上書き。
- **プランナ**: 生存期間解析、in-place 合流、greedy-by-size best-fit。下界と重なりを検証。
- **実行**: コア固定の常駐スレッドチーム、計画全体を 1 回の dispatch、spin barrier、静的タスク割り当て。

### 3. 実装（約 3,300 行、外部クレート 0、`todo!()` なし）
`src/{ir,builder,fusion,planner,arena,sys,exec,reference}.rs`、`src/cpu/{gemm,attn,rowwise,simd,pool}.rs`、`src/bin/fpt-{bench,plan,export,roofline}.rs`、`tests/`、`bench/`。

### 4. 検証

**正しさ**
- `cargo test --release` 5/5 合格。5 config × 融合/非融合 × プランナ設定 × {1, 3, 4, 8 スレッド} で f64 参照と相対誤差 < 2e-4。
- PyTorch fp64 との差は 5.6e-9〜1.6e-6（PyTorch 自身の fp32 誤差と同オーダー）。ベンチマーク本番（`--check`）でも全 config で相対誤差 ≤ 2.9e-6。
- **ホットループのヒープ割り当ては全 config・全モードで 0 件**（カウント型グローバルアロケータで計測）。

**レイテンシ（AC、交互 3 ラウンドの最良中央値。PyTorch は eager／コア固定／compile の最速）**

| config | PyTorch CPU 最良 | **fpt** | **速度比** | fpt GFLOPS | 実測ピーク比 | $S_{max}$ | 達成率 ($S/S_{max}$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| mlp_tiny | 19.07 µs | **0.60 µs** | **31.7×** | 54 | 36%（1 コア） | 40× | 79% |
| mlp_small | 48.1 µs | **5.88 µs** | **8.2×** | 713 | 60% | 13.6× | 60% |
| blk_tiny | 79.6 µs | **15.7 µs** | **5.1×** | 405 | 34% | 14.8× | 34% |
| blk_small | 263.9 µs | **170.1 µs** | **1.6×** | 604 | 51% | 3.0× | 52% |
| blk_med | 7.88 ms | **5.19 ms** | **1.5×** | 633 | 54% | 2.8× | 54% |
| blk_large | 92.2 ms（compile） | 95.3 ms | **0.97×**（eager 比 1.05×） | 552 | 47% | 2.1× | 46% |

参考（デバイスをまたぐ比較）: fpt の CPU 実行は PyTorch の GPU 最良値に対して、mlp_tiny で 98.9×、mlp_small で 10.1×、blk_tiny で 4.2× 速い結果でした。blk_small 以上は GPU の PyTorch が速く、GPU バックエンドが必要です。

**アブレーション（8 スレッド、中央値。`results/fpt.jsonl`）**

| config | 非融合・再利用なし（eager 相当） | 非融合・計画あり | 融合・計画あり | 計画の効果 | 融合の効果 |
|---|---:|---:|---:|---:|---:|
| mlp_tiny | 3.03 µs | 3.23 µs | 1.27 µs（1 スレッドで 0.63） | – | 2.5× |
| mlp_small | 8.52 µs | 8.45 µs | 5.95 µs | 1.0× | 1.42× |
| blk_tiny | 20.9 µs | 23.4 µs | 15.7 µs | 0.9× | 1.49× |
| blk_small | 215.5 µs | 217.0 µs | 177.9 µs | 1.0× | 1.22× |
| blk_med | 8.37 ms | 6.11 ms | 5.37 ms | **1.37×** | 1.14× |
| blk_large | 141.0 ms | 124.1 ms | 91.2 ms | **1.14×** | **1.36×** |

- 計画（バッファ再利用）は、作業集合がキャッシュを超える blk_med/large で速度にも効いています（再利用バッファが L2/L3 に残るため）。小規模では差はノイズの範囲です。
- 自動スレッド選択は mlp_tiny で 1 スレッドを選びます（8 スレッドだと 1 バリア約 0.2 µs × 3 で 2 倍遅い）。

**メモリ（活性値、入力・出力込み）**

| config | PT eager | PT compile | **fpt** | fpt/eager | fpt/compile | 重み込み総量比（対 eager） |
|---|---:|---:|---:|---:|---:|---:|
| mlp_tiny | 1.0 KiB | 0.8 KiB | 0.8 KiB | 75% | 100% | 100% |
| mlp_small | 32.0 KiB | 24.0 KiB | 24.0 KiB | 75% | 100% | 99% |
| blk_tiny | 112 KiB | 73.4 KiB | 96.0 KiB | 86% | **131%** | 98% |
| blk_small | 896 KiB | 515.5 KiB | 480 KiB | 54% | 93% | 90% |
| blk_med | 14 336 KiB | 7 168 KiB | 6 336 KiB | **44%** | 88% | 70% |
| blk_large | 114 688 KiB | 57 344 KiB | 49 536 KiB | **43%** | 86% | 60% |

全 config でプランナはオフセット配置を max-live 下界と一致させています。途中で `fpt-plan` から LN スクラッチが最大バッファだと分かり、行単位の staging に変更して blk_small を 960 → 480 KiB に半減させました。

**マイクロカーネル解析（次のボトルネックの特定）**

`objdump` で最内ループを確認しました。MR=12 版は k を 2 段展開して **48 FMA に対し 152 命令、うち 56 命令がスタックからのリロード**（spill）で、FMA の比率は 32% でした。
原因は、12 本の独立した A 行ポインタとストライド計算が x86 の汎用レジスタ 16 本に収まらないことです。1 スレッドの GEMM 効率が 52〜58% に留まる（blk_large で 79 GFLOPS / 151.6）理由と一致します。
`perf` は `perf_event_paranoid=4` のため使えず、命令レベルの静的解析で代替しました。

### 5. Termination Check

| 目標 | 結果 | 判定 |
|---|---|---|
| 速度 100× | CPU 同士で 0.97〜31.7×。Roofline 上の上限 $S_{max}$ も 2.1〜40× | **物理的に到達不能**（上の Roofline 節。mlp_tiny もコア間遅延の限界にかかる） |
| メモリ ≤ 50% | 活性値は blk_med 44%、blk_large 43%。小規模は 54〜86%。重み込みでは 60〜100% | 一部のみ達成 |
| 理論限界への到達 | 達成率 $S/S_{max}$ = 34〜79% | **未到達 → 継続** |

速度の 100 倍は Roofline により否定されたため、以後のイテレーションでは「$S_{max}$ への到達（達成率 → 90% 以上）」と「メモリ 50% 以下」を目標にします。新たに明らかになったボトルネックを、影響の大きい順に挙げます。

1. **GEMM マイクロカーネルの spill**（効率 47〜60%、blk_* 全体の律速）
   → A を [k][MR] のマイクロパネルにパックします（LN staging のときに転置して書けば追加コストはありません）。A ポインタが 1 本になり、ブロードキャストは固定オフセットになります。K ブロッキング（KC≈256）で B パネルを L1 に置き、k を 4 段展開します。
   目標はピークの 85% で、blk_med 1.5× → 約 2.4×、blk_large 1.0× → 約 1.7× を見込みます。
2. **小規模での同期とスクラッチ**（blk_tiny は達成率 34%、バリア約 0.2 µs × 4 ステップ、スクラッチ 48 KiB）
   → 小さいステップはスレッド数を絞る（ステップ単位のチーム分割）。バリアは木構造に、スクラッチは実際にタスクを持つスレッド分だけ確保します。
3. **FFN の中間 `gelu` [T, 4D]**（融合後の最大活性バッファ）
   → FC1→GELU→FC2 の行タイル融合（fused MLP）で、活性値は 2〜3 T·D になり、メモリ 50% 以下を全ブロック config で達成できる見込みです。
4. **重み fp32 が総メモリの 60〜100%** → BF16 重み + `vdpbf16ps`（比較相手は PyTorch bf16）。
5. **GPU バックエンド未実装**。blk_small 以上は PyTorch の GPU が fpt の CPU より速いため、GPU 上で $S_{max}$ を詰める必要があります（libcuda を dlopen、NVRTC、デバイスアリーナ、CUDA Graph、L2 persistence）。

---

## Iteration 2 — GPU バックエンドと CPU 行列積の改良

### 1. Bottleneck Analysis

**PyTorch GPU（Iteration 0 の分解）**
- 小規模ではフレームワークのディスパッチ律速です。GPU の稼働率は mlp_tiny で 21%、blk_small で 43% でした。
- CUDA Graph を使う `torch.compile(mode="reduce-overhead")` でも、mlp_tiny は 59.5 µs です。
- blk_med 以上では演算律速になります。blk_large fp16 は 2.22 ms で、23.7 TFLOPS に相当します。

**fpt GPU 初版のカーネル別計測（fp16、イベント計測）**
保留の指示の前に取った値です。

| config | カーネル | 時間 | 実効 | 所見 |
|---|---|---:|---:|---|
| mlp_tiny | 64×64 GEMM ×4 | 各 2.4〜2.6 µs | 3 GFLOPS | 計算量はほぼゼロ。**1 カーネルあたり約 2 µs の固定費**が支配的 |
| blk_small | flash attention | 18.3 µs / 全 47.4 µs | 0.12 TFLOPS | クエリ行を 1 行ずつ SIMT で処理しており、ブロックも 8 個しかない |
| blk_small | LN+GEMM 64×768×256 | 8.3 µs | 3.0 TFLOPS | レジスタ経由で 1 段先しか読まないため、k ステップごとにメモリ往復を待つ |
| blk_large | flash attention | 1.03 ms / 全 3.69 ms | 1.0 TFLOPS | 同上（SIMT） |
| blk_large | LN+GEMM（qkv, fc1） | 0.72 / 1.05 ms | 17.8 / 16.4 TFLOPS | LN の前処理（行統計を別パスで取り、ステージング時に変換）が律速 |
| blk_large | GEMM（proj, fc2） | 0.19 / 0.70 ms | 22.2 / 24.5 TFLOPS | cuBLAS（PyTorch 全体で 23.7 TFLOPS）と同等 |

**CPU（Iteration 1 の asm 解析）**
- 12 行マイクロカーネルは、48 FMA に対して 152 命令で、そのうち 56 命令がスタックからのリロードでした。
- 原因は、A の行ポインタ 12 本・インデックス・B・ループ終端が、使える汎用レジスタ 15 本に収まらないことです。

### 2. Hypothesis & Hardware-Level Design

| ボトルネック | 対策 | 期待効果 |
|---|---|---|
| attention（SIMT、並列度不足） | **tensor core flash attention**（下記） | blk_large の attention を 1.03 ms から 0.1 ms 台へ |
| LN 付き GEMM の前処理 | **LayerNorm の代数的畳み込み**（下記） | LN 付き GEMM が素の GEMM と同じ速度になる |
| GEMM のメモリ待ち | cp.async の 3〜4 段パイプライン。タイル（16×32〜128×128）はコンパイル時に実測で選択 | 小さい K でもメモリ往復を隠せる |
| カーネル境界の固定費 | **永続 megakernel**（下記） | mlp_tiny などで約 2 µs × (カーネル数−1) を削減 |
| H↔D 同期・起動 | forward 全体を 1 つの CUDA Graph に入れ、カーネル引数は 0 個（アドレスを即値で埋め込み） | 1 forward あたりドライバ呼び出し 2 回 |
| 重みの再読込 | 重み領域に L2 の access-policy window を設定（persisting 上限 22 MiB） | 繰り返し推論で重みが L2 に残る |
| CPU 12 行カーネルの spill | 下記 | FMA 比率 32% → 55% |

**tensor core flash attention**
- Q K^T と P V の両方を mma.m16n8k16 で計算します。
- S のアキュムレータ配置が、そのまま次の mma の A オペランド配置になるので、P はレジスタに置いたまま使えます（シェアードメモリに書きません）。
- K/V は cp.async のダブルバッファで読みます。
- 因果マスク外のキータイルは読み込みません。
- 重い（後ろの）クエリタイルから先にスケジュールします。
- fp32 版は、レジスタタイル化（スレッドあたり 4×4 のスコア）した SIMT 実装です。

**LayerNorm の代数的畳み込み**
- 次の恒等式を使います。

  $\mathrm{LN}(x)W^T+b = r\,(xW'^T-\mu\,c)+b'$、ただし $W'=W\,\mathrm{diag}(\gamma)$、$b'=b+W\beta$、$c_n=\sum_k W'_{nk}$。
- これにより、GEMM 本体は生の活性値を tensor core に流すだけになります。
- 行統計（$\mu$、$r$）は、シェアードメモリに来た A タイルから本体ループ中に集計します。各行の先頭要素でシフトするので、平均が大きくても桁落ちしません。
- 追加の読み出しパスも追加カーネルも不要です。

**永続 megakernel**
- forward 全体を 1 カーネルにし、ステップ間はグリッド全体のバリアで同期します。
- バリアは単調増加カウンタ方式で、最後に抜けるブロックがゼロに戻すので、グラフを何度再生しても使えます。
- 活性値の読み出しは L2 経由（`ld.global.cg`、cp.async.cg）に限定しています。L1 は SM 間で一貫性がないため、同じカーネル内で他ブロックが書いた値を古いキャッシュから読まないようにするためです。
- グリッドは、全ブロックが同時に常駐できる数（SM 数 × occupancy）以下にしています。
- 通常のグラフと megakernel のどちらを使うかは、コンパイル時に両方を実測して速い方を選びます。

**CPU 行列積**
- LN 付き GEMM では、LN の出力を k 方向に交互配置したパックパネル（[K/16][12][16]）へ直接書きます。
  - A のポインタが 1 本になり、ブロードキャストはすべて定数オフセットで済みます。
  - スクラッチの量は従来と同じです。
- LN なしの GEMM は 8 行のダイレクトカーネルにしました。行ポインタ 8 本 + 共有インデックスがレジスタに収まります。

### 3. Rust Implementation（約 2,700 行追加、外部クレート 0、CUDA ツールキット不要）
- `src/gpu/cuda.rs`: libcuda と libnvrtc を dlopen して、ドライバ API と NVRTC を呼ぶ FFI です。
- `src/gpu/codegen.rs`: CUDA C++ のテンプレート群です。PTX はインライン（mma / ldmatrix / cp.async / ld.cg / acquire load）で書いています。
- `src/gpu/engine.rs`: GPU エンジン本体です。
  - デバイスアリーナ（`cuMemAlloc` 1 回）、fp16 用プランナ（要素サイズ 2）、LN の畳み込みを担当します。
  - 形状・アドレス特化のコード生成、バリアントの自動チューニング、CUDA Graph / megakernel の選択、L2 window の設定も行います。
- `src/cpu/gemm.rs`: パック版とダイレクト版のマイクロカーネルです。
- `src/bin/fpt-gpu-roofline.rs`、`bench/run_gpu.sh`、`bench/report_gpu.py`、`tests/gpu.rs`。

### 4. 検証

**正しさ（`cargo test --release`、全 9 テスト合格）**
- GPU: 5 config × {fp32, fp16} × 5 構成で、f64 参照と照合しました。構成は、融合（graph / megakernel / megakernel・グラフなし）、非融合、非融合・再利用なし・逐次起動の 5 つです。

| config | fp32 相対誤差（融合時） | fp16 相対誤差（融合時） | megakernel のグリッド（fp16 / fp32） |
|---|---:|---:|---|
| mlp_tiny | 9.3e-9 | 2.9e-5 | 1 / 2 ブロック |
| mlp_small | 1.9e-8 | 2.0e-5 | 4 / 8 |
| blk_tiny | 4.8e-7 | 1.2e-3 | 8 / 16 |
| blk_small | 1.1e-6 | 1.2e-3 | 32 / 24 |
| blk_med | 1.9e-6 | 1.1e-3 | 48 / 24 |

- megakernel（グラフあり・なし）の誤差は、通常の融合実行と全桁一致しました。各エンジンは 2 回続けて実行してから照合しているので、バリアのリセットとインプレース書き込みの冪等性も検証しています。
- LN の畳み込みの頑健性: 入力に +30 のオフセットを加えても、相対誤差は fp32 で 6.9e-7、fp16 で 9.9e-4 でした。fp16 の値は、活性値を fp16 で保存すること自体の精度で決まっています。
- CPU: 新しいマイクロカーネルについて、K が 16 の倍数でない場合（3、17、37、100）、M/N が端数の場合、LN / GELU / 残差の各組み合わせを、f64 の素朴実装と照合しました。
- ホットループのヒープ割り当て: CPU はテスト（`zero_alloc`）で 0 件を確認済みです。GPU の `run()` はグラフ起動と同期だけで、確保は行いません（コード上の確認で、専用テストはありません）。

**静的解析（`objdump`）: CPU の最内ループ**

| カーネル | 1 反復の命令数 | FMA | スタックリロード | FMA 比率 |
|---|---:|---:|---:|---:|
| Iteration 1: 12 行（2 段展開） | 152 | 48 | 56 | 32% |
| Iteration 2: 12 行パック版 | 43〜45 | 24 | 0 | 53〜56% |
| Iteration 2: 8 行ダイレクト版 | 28〜32 | 16 | 0 | 50〜57% |

理論最小は 24 FMA + 12 ブロードキャスト + 2 B ロード + ループ制御 ≈ 41 命令なので、パック版はほぼ理想に近いです。

**GPU の天井値（`fpt-gpu-roofline`、実測）**

| 項目 | 値 |
|---|---:|
| 起動から同期までの往復（カーネル 1 個の CUDA Graph） | 4.60 µs |
| グラフのノード 1 個あたりの追加コスト（デバイス側） | 0.41 µs |
| FP32 SIMT ピーク | 13.4 TFLOPS |
| FP16 tensor core ピーク（FP32 累積） | 32.0 TFLOPS |
| 読み出し帯域（作業集合 ≤ 24 MiB、L2） | 1,467 GB/s |
| 読み出し帯域（作業集合 ≥ 64 MiB、DRAM） | 250 GB/s |

$S_{max}$ = PyTorch 最良 ÷ $T_{floor}$、$T_{floor}$ = max(FLOPs ÷ ピーク, 重み ÷ 帯域) + 4.60 µs。

**GPU レイテンシ（中央値、PyTorch と交互に 3 ラウンド実行した最良値。PyTorch は eager と CUDA Graph（`compile-ro`）の速い方）**

| config | dtype | PyTorch 最良 | **fpt** | **速度比** | $S_{max}$ | 達成率 |
|---|---|---:|---:|---:|---:|---:|
| mlp_tiny | fp16 | 56.8 µs | **9.33 µs** | **6.1×** | 12.3× | 50% |
| mlp_tiny | fp32 | 59.6 µs | 12.6 µs | 4.7× | 12.8× | 37% |
| mlp_small | fp16 | 62.2 µs | **10.8 µs** | **5.8×** | 12.5× | 46% |
| mlp_small | fp32 | 58.3 µs | 27.0 µs | 2.2× | 10.9× | 20% |
| blk_tiny | fp16 | 63.1 µs | **13.5 µs** | **4.7×** | 12.9× | 36% |
| blk_tiny | fp32 | 75.8 µs | 30.3 µs | 2.5× | 14.7× | 17% |
| blk_small | fp16 | 81.5 µs | **22.8 µs** | **3.6×** | 10.4× | 34% |
| blk_small | fp32 | 110.8 µs | 62.7 µs | 1.8× | 9.0× | 20% |
| blk_med | fp16 | 194.7 µs | 189.1 µs | 1.03× | 1.8× | 57% |
| blk_med | fp32 | 495.2 µs | 533.3 µs | 0.93× | 2.0× | 47% |
| blk_large | fp16 | 2,049 µs | 2,247 µs | 0.91× | 1.2× | 74% |
| blk_large | fp32 | 6,823 µs | 7,353 µs | 0.93× | 1.7× | 53% |

- blk_large fp16 の各 GEMM は 22.7〜24.8 TFLOPS（ピークの 71〜78%）、attention は 17.0 TFLOPS でした。PyTorch（cuBLAS + flash attention）は全体で 25.7 TFLOPS 相当です。差は GEMM 効率の 5〜10% です。
- fp32 は SIMT GEMM が 7.7〜8.2 TFLOPS（ピークの 57〜61%）で、cuBLAS SGEMM とほぼ同等です。
- 小規模 config の残り時間は、ほぼ固定費です。mlp_tiny fp16 は、往復 4.6 µs に加えて、デバイス側で 4 カーネル × 約 1.5 µs かかっています。各カーネルの計算は 0.01 µs 未満です。

**アブレーション（中央値 µs、`results/fpt_gpu.jsonl`）**

| config | dtype | 非融合・逐次起動（eager 相当） | 非融合 + Graph | 融合・逐次起動 | 融合 + Graph | Graph・L2 window なし | megakernel |
|---|---|---:|---:|---:|---:|---:|---:|
| mlp_tiny | fp16 | 21.4 | 13.6 | 11.4 | 9.40 | 9.68 | 9.53 |
| blk_tiny | fp16 | 33.2 | 23.3 | 16.3 | 13.9 | 13.9 | **13.4** |
| blk_small | fp16 | 65.3 | 54.8 | 25.6 | 22.9 | 23.3 | 23.2 |
| blk_med | fp16 | 846 | 839 | 188 | 189 | 189 | 208 |
| blk_large | fp16 | 12,398 | 12,628 | 2,227 | 2,268 | 2,228 | 2,368 |
| blk_large | fp32 | 10,085 | 10,304 | 7,193 | 7,368 | 7,141 | 8,228 |

- **融合が最大の効果です。** blk_large fp16 で 5.6 倍、blk_small で 2.6 倍です。主因は、非融合の attention（スコアを書き出して softmax を別カーネルで処理）がなくなったことです。
- **CUDA Graph** は小規模で 2〜3 µs 縮めます（ノード 1 個あたりの起動コストの削減）。
- **L2 persisting window は、どの config でも差が ±2% 以内で、有意な改善はありませんでした。** 小・中規模では重みが 32 MiB の L2 に元々収まり、window がなくても繰り返し推論で L2 に残ります。blk_large では window なしの方が 1.8% 速い結果でした。
- **megakernel が通常の Graph より速かったのは blk_tiny fp16（4%）だけでした。** ほかは同等か、4〜43% 遅い結果です（fp32 で特に遅い）。
  - 考えられる原因は 2 つですが、どちらも未検証です。
    - グリッドバリア 1 回（atomic と L2 経由のスピン）のコストが、カーネル境界のコスト（約 0.4 µs/ノード）と同程度であること。
    - ブロック数を常駐可能数に制限するため、ロードバランスが落ちること。
  - コンパイル時の自動選択（Auto）は、blk_tiny fp16 以外では通常の Graph を選んでおり、遅い構成を避けています。

**GPU メモリ（KiB）**

| config | dtype | PyTorch eager 活性値 | fpt 活性値 | 比 | PyTorch 総量（+重み） | fpt デバイス総量 | 比 |
|---|---|---:|---:|---:|---:|---:|---:|
| blk_small | fp16 | 1,376 | 192 | 14% | 2,919 | 1,748 | 60% |
| blk_med | fp16 | 7,168 | 3,072 | 43% | 13,325 | 9,252 | 69% |
| blk_large | fp16 | 57,344 | 24,576 | **43%** | 81,946 | 49,220 | **60%** |
| blk_large | fp32 | 114,688 | 49,152 | **43%** | 163,892 | 98,372 | **60%** |

全 config でピークメモリは PyTorch eager の 50% 以下という目標を、活性値については満たしています。重み込みの総量では 60〜69% です。

**CPU 再計測（新しいマイクロカーネル、`results/cpu_robust.jsonl`）**

| config | PyTorch CPU 最良 | Iteration 1 fpt | **Iteration 2 fpt** | 改善 | **速度比** | 床（Iteration 1 の Roofline）に対する達成率 |
|---|---:|---:|---:|---:|---:|---:|
| mlp_tiny | 19.1 µs | 0.60 µs | 0.60 µs | 1.0× | **31.7×** | 80% |
| mlp_small | 47.9 µs | 5.88 µs | 5.89 µs | 1.0× | 8.1× | 60% |
| blk_tiny | 83.9 µs | 15.7 µs | **12.7 µs** | 1.24× | 6.6× | 42% |
| blk_small | 278.8 µs | 170.1 µs | **125.0 µs** | 1.36× | **2.2×** | 70% |
| blk_med | 7.26 ms | 5.19 ms | **3.63 ms** | 1.43× | **2.0×** | 78% |
| blk_large | 92.4 ms | 95.3 ms | **58.5 ms** | **1.63×** | **1.58×** | 75% |

- spill を除いた効果は、GEMM が支配的な大規模 config ほど大きく出ています。blk_large は 0.97 倍から 1.58 倍になり、900 GFLOPS（実測ピークの 77%）に達しました。

### 5. Termination Check（Iteration 2）

- **100 倍には未達で、この GPU・このモデル規模では物理的に到達できません。**
  - 小規模 config の $S_{max}$ は 10〜15 倍です。1 回の推論に必ず含まれる起動から同期までの往復 4.6 µs が上限を決めています。
  - 中・大規模 config の $S_{max}$ は 1.2〜2.0 倍です。PyTorch が既に演算ピークの 53〜80% で動いているためです（blk_large fp16 は 25.7 TFLOPS でピークの 80%）。
- **達成率（$S/S_{max}$）は、GPU で 17〜74%、CPU で 42〜80% です。** 残っている伸びしろは次のとおりです。
  - fp32 の小規模 config（20% 前後）: SIMT カーネルの固定レイテンシが原因です。
  - fp16 の GEMM 効率（78% → 85〜90%）。
- **メモリ目標（活性値が PyTorch eager の 50% 以下）は、GPU では全 config で達成しています**（CPU では blk_tiny など小規模 config が 75〜86% で未達）。

---

## Iteration 3 — 既存問題の解決（目標リセット 2026-12-11 以降）

目標を「既存の問題を解決し、PyTorch / transformers なしで LLM を作れるようにする」に再設定しました。高速化はそのあとに再開します。対象は Llama-3.1-8B-Instruct（Q4_0）、RTX 4060 Laptop（8 GB）です。

| 課題 | 結果 | 詳細 |
|---|---|---|
| GPU メモリを PyTorch int4（5.73 GB）の半分以下に | **2.84 GB**（3/2 ビット GPTQ + 回転 + 2 段の出力層）。生成も 55.7 → 80 トークン/秒に向上 | [WEIGHTS.md](WEIGHTS.md) |
| 精度を測る手段がない | `fpt-llm ppl`（llama.cpp と同じ窓の切り方）。独立した fp32 参照と、300 トークンで 11.5327 対 11.5331 | [KV_CACHE.md](KV_CACHE.md) |
| 低ビット化による精度の悪化 | 2.84 GB 構成で ppl +13.9%。学習でスケールとノルムを調整し **+12.4%** に | [WEIGHTS.md](WEIGHTS.md)、[TRAINING.md](TRAINING.md) 5 章 |
| 128k 文脈が 8 GB に載らない | 回転した 3 ビット KV キャッシュ（ppl +0.29%）。123,821 トークンの合言葉テストに全深さで正答 | [KV_CACHE.md](KV_CACHE.md) |
| バッチ処理中の生成の途切れと遅延 | プロンプト処理を 256 トークンずつ生成と交互に実行。途切れの最大 12.1 秒 → 0.18 秒、初トークンまでの中央値 6.4 秒 → 1.1 秒 | [SERVING.md](SERVING.md) |
| PyTorch / transformers からの独立（LLM を作れること） | 自前の GPU 自動微分（f64 参照との誤差 3.4e-5）、BPE、AdamW、GGUF 書き出し。29M のモデルをゼロから学習して推論エンジンで実行。8B を LoRA で微調整（GPU 5.7 GB。言い換えた評価 10 問すべてに正答し、普通の文章の ppl の悪化は +1.0%） | [TRAINING.md](TRAINING.md) |

**この段階で見つけて直した不具合**

- バッチ生成のステップが、プロンプト処理中のスロットの KV キャッシュを古い位置に上書きしていました（交互実行で表面化）。
- 学習側で、ホストからデバイスへの転送と計算ストリームが競合していました。転送の完了前にカーネルが読むことがありました。

**残る課題**（次の効率化の段階で扱います）

- 2.84 GB 構成の精度（ppl +12.4%）: モデル全体の出力に合わせる調整、符号の丸め直し、層ごとのビット配分。
- バッチ処理の 1 リクエストの遅延は、処理量で決まります。処理量を上げる手は次の 2 つです。
  - 生成のステップをプロンプト処理の行列積に相乗りさせる
  - プロンプト処理を int8 テンソルコアで行う
- 長文脈のプロンプト処理（128k で 380 トークン/秒）。
- 学習の速度: Iteration 4 で PyTorch bf16 の 1.10 倍になりました（以前は 0.52 倍）。この先は、活性を bf16 で DRAM に置くことが残っています。

## Iteration 4 — 効率化・高速化（学習。Claude と Antigravity の相互レビューで実施）

この段階から、Claude Code（Opus / Sonnet）と Google Antigravity（Gemini Helium）が分担して実装し、互いの変更をレビューしています。記録は [reviews/20261219-train-speed.md](reviews/20261219-train-speed.md) にあります。

| 項目 | 前 | 後 |
|---|---|---|
| 29M の学習速度（100 ステップ） | 38,506 tok/s（PyTorch bf16 の 0.52 倍） | **81,119〜81,351 tok/s（1.10 倍）** |
| GPU ピーク | 2.11 GB | 1.74 GB |
| 2,000 ステップ後の検証 loss | 2.6091（TF32） | 2.6117（bf16。差 0.003） |

- bf16 テンソルコア GEMM（Claude）: 38.5k → 61.8k tok/s。
- flash attention（Antigravity）: attention の時間は 1/4.6 です。bf16 GEMM と合わせて 75.0k tok/s。
- 要素ごとの処理の融合（ラウンド 2）: SwiGLU を GEMM のエピローグに（Claude）、RoPE を flash attention に、残差加算を RMSNorm に（Antigravity）。81.2k tok/s。
- 新しいテスト（どれも f64 参照と比べます）:
  - `tests/train_gemm.rs`: GEMM 84 ケース（split-K を含む）と、融合エピローグ
  - `tests/train_attn.rs`: attention 128 ケースと、RoPE 融合 48 ケース
  - `tests/train_norm.rs`: add+RMSNorm と、RMSNorm の逆伝播の決定性
  - `tests/train_ffn.rs`: FFN ブロックの融合した逆伝播（勾配の蓄積と一部だけ必要な場合を含む）
- 残りは GEMM が約 70% です。次に効くのは、活性を bf16 で DRAM に置くこと（帯域が半分になる）と、AdamW の状態の扱いです。

---

## 再現手順

```bash
cargo test --release                       # 正しさ（参照 + 割り当てゼロ）
./target/release/fpt-plan --config blk_small    # 融合結果とメモリ計画
bench/run_baseline.sh                      # PyTorch ベースライン（AC 電源必須）
bench/run_fpt.sh                           # fpt ベンチ + Roofline + アブレーション（AC 電源必須）
bench/robust_cpu.sh                        # 交互実行による CPU 比較（AC 電源必須）
cargo test --release --test gpu            # GPU の正しさ（CUDA デバイスがなければスキップ）
bench/run_gpu.sh                           # GPU ベンチ + Roofline + アブレーション（AC 電源必須、CPU=1 で CPU 再計測）
```
