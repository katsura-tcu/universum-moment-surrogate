# 固定重みで測った Universum 損失と勾配

合成 ReLU 網、MNIST 全結合網、CIFAR-10 CNN にノイズを流し、学習時点を固定したまま損失・勾配・層別の共分散を測った。A は入力モーメントから計算する F2c、B は実測した隠れモーメントに置き換えた二次近似、C は同じ logit 平均・共分散のガウス出力による推定、D は実ノイズの順伝播で得た参照値。損失の単位は nat で、一様教師の定数項を引く。CSV の MC 標準誤差は、同じ重みでノイズを有限回サンプリングしたことによる不確実性を表す。

| ディレクトリ | 測定と主な CSV | 図（各 PDF・PNG） |
|---|---|---|
| [exp1_toy](exp1_toy/) | 合成網の相関・バイアスなどを変えた450推定。`moments.csv`、`losses.csv` | ReLU 共分散、相関×バイアス、条件別損失差 |
| [exp2_fc_decomp](exp2_fc_decomp/) | MNIST の64終点。A–D、F3、平均・共分散の個別置換。`endpoints.csv`、`convergence.csv` | 終点の損失と分解 |
| [exp3_stages](exp3_stages/) | 114時点条件の損失、logit の歪度・尖度・分位点。`stages.csv`、`pairs.csv` | 学習段階、旧 F2c 軌道、共分散、logit とその差の分布 |
| [exp4_cnn](exp4_cnn/) | CNN の各層で実測した ReLU 共分散と伝播誤差。パイロットを含む27実行。`local.csv`、`propagated.csv`、`gradient.csv` | 局所共分散、非ガウス性、実測モーメントへの置換 |
| [exp5_grad](exp5_grad/) | PyTorch 自動微分による勾配の余弦・ノルムと対応する損失。反復を含む259条件。`gradients.csv`、`losses.csv` | 層別勾配余弦、損失差と勾配差 |
| [analysis](analysis/) | 横断解析。重複を除いた158点の分布形状、256時点の軌道、32組の精度差。`shape_points.csv`、`trajectory_points.csv` | 勾配差の分解、広がりと尖度、学習軌道、draw 別の精度 |
| [verify](verify/) | 独立実装の28指標を2標本数×2 seed で照合。`comparisons.csv`、`measurements.csv`、`blocks.csv` | 標本数・seed による変化 |
| [paper](paper/) | 論文図の作図コードと設定、終点の各 draw と平均。`endpoint_gaps.csv` | 広がり、終点、勾配、CNN 局所誤差の4組と終点図の軸設定2案 |

各フォルダの `config.json` に標本数・seed・チャンク幅を収録した。訓練標本の抽出番号と評価ノイズの seed は別に記録した。[条件・seed 台帳](seeds_and_conditions.md) · [実験と重みの対応](weights.csv)

## 入力の取得と再実行

以下はリポジトリのルートから実行する。環境はルート README の Python 3.12 と依存パッケージを使う。保存 CSV からの作図は CPU だけで実行できる。

```sh
python numerical_simulation/paper/figures_src/render_numsim_figures.py
```

実測には CUDA 対応の PyTorch が必要。取得スクリプトは GitHub CLI を使う。Private リポジトリへの読み取り権限があるアカウントで認証し、次を実行する。

```sh
python numerical_simulation/fetch_inputs.py
python scripts/download_data.py MNIST
OPENBLAS_NUM_THREADS=1 python numerical_simulation/check_reproduction.py
```

ローカルに取得済みの tar.gz は `python numerical_simulation/fetch_inputs.py --archive PATH` で展開できる。展開先は既定で `outputs/fixed-weight-inputs/`、変更する場合は `UNIVERSUM_SIM_INPUTS` を指定する。MNIST には公式 IDX を使い、所定の draw で入力法則を再構成する。既存データを使う場合は、`MNIST/raw/` を含むデータルートを `UNIVERSUM_DATA` に指定する。CNN には同梱した CIFAR-10 の入力法則を使う。

アーカイブは MNIST の NPZ 74個、CNN の重み18個、P 入力法則6個、既存 CNN 照合用の数値参照1個を含む。最後の NPZ は4層の周辺平均・分散および照合に使うペアの前後の共分散を、元の保存モーメントから同じ精度で抜き出したもの。CSV の比較対象で既存の `results/` に含まれないものは `reference/` に収録した。[アーカイブ SHA-256](SHA256SUMS) · [99ファイルのサイズと SHA-256](inputs.csv)

各実験の全条件を再計算するコマンドは次のとおり。実行すると、該当フォルダの CSV・図を更新する。配布値を保持したい場合はリポジトリの複製で実行する。最初の再現確認は標準出力に結果を返す。実測時の GPU メモリ上限と時間予算は各 config に従う。実験4は実行した条件の行を置換するため、途中で時間予算に達すると未実行条件の配布値が残る。実験4・5の完了条件数は実行ログで確認する。独立検証の元エントリ再演には Linux の `bwrap` も使用する。

```sh
export OPENBLAS_NUM_THREADS=1
python -B numerical_simulation/exp1_toy/run.py
python -B numerical_simulation/exp2_fc_decomp/run.py
python -B numerical_simulation/exp3_stages/run.py
python -B numerical_simulation/exp4_cnn/report.py --reproduce
python -B numerical_simulation/exp5_grad/run.py
python -B numerical_simulation/analysis/run.py
python -B numerical_simulation/verify/run.py
```

## 展開した重みでの再現結果

実験2の MNIST、学習100枚、B 法則、NB 軌道の終点、draw 7、初期値1。ガウス積分側は全行100万標本。表は実ノイズで測った D と1 MC 標準誤差で、実ノイズの標本数だけを変えた。出力8指標×標本数3通り×独立 seed 2本の全48推定が、各々に対応する保存値と一致した。再計算条件は [config.json](config.json)、全数値は [reproduction.csv](reproduction.csv) にある。

| 実ノイズ数 | seed 90817 | seed 90818 |
|---:|---:|---:|
| 10,000 | 0.003790646 ± 0.000266339 | 0.003244138 ± 0.000195637 |
| 100,000 | 0.003280371 ± 0.000060286 | 0.003329051 ± 0.000102612 |
| 1,000,000 | 0.003202258 ± 0.000022333 | 0.003288115 ± 0.000014530 |

10万から100万に増やすと双方の標準誤差は縮小した。100万での seed 間差は 0.000085857 nat、両標準誤差の二乗和平方根の3.22倍だった。同一 seed の保存値を再演できても、単一 seed の推定値にはこの程度の標本変動が残る。

独立実装を再実行すると、大標本では28指標すべてが2 seed とも元の比較基準内に入った。小標本では CNN に2件の基準超過があり、N=128,000 の第4層で、ガウス再標本の誤差は seed 90819 で 1.149982 ± 0.117836、基本式の誤差は seed 90818 で 0.972792 ± 0.002778 だった。これらは選択ペア共分散ベクトルの相対誤差。固定重みの損失・勾配差だけから、再学習後の精度差の原因は特定できない。[独立検証の比較表](verify/comparisons.csv)

配布確認では実験1・2の smoke、実験3の全登録条件、実験4のパイロット、実験5の自動微分と旧20万標本の照合を再演した。17表・157,958セルで許容差超過は0。独立実装の再計算と横断解析も実施し、論文の4図と別案2図の PNG は保存版と全画素一致した。実験1・2・4・5の本番全条件の再実行、およびネットワーク経由の Release 取得は今回の配布確認には含まない。
