# 実験条件と乱数の記録

n は教師あり学習の枚数、N は固定重みを通したノイズ数、Ng はガウス出力の評価点数。draw は訓練標本の抽出番号、init は重み初期値。MC seed は評価ノイズを作る乱数の初期値。全再実行コマンドの作業ディレクトリは `numerical_simulation/`。

G は全画素共通の平均・分散、P は画素ごとの平均・分散を持つ独立ガウス。F/W/B はそれぞれ全体・クラス内・クラス間共分散のガウス。CNN の original は標準化座標での独立標準正規。NB は実ノイズで学習した軌道。

登録値は各 config.json、再実行コマンドは下表、実ファイル名は保存個票と読み込み実装による。標準誤差は固定重みにおける MC 標準誤差。ファイルの現在の内容から設定時刻は認証できない。

| 実験 | 実ノイズ数 N | 基準 MC seed | 独立再現 |
|---|---|---|---|
| exp1_toy | [10000, 100000, 1000000] | 90817 | [90818, 90819] |
| exp2_fc_decomp | 100000 | 90817 | [90818, 90819] |
| exp3_stages | 100000 | 90817 | [90818, 90819] |
| exp4_cnn | 128,000（代表点 1,280,000） | 827391+draw | 1272914 |
| exp5_grad | 1000000 | 100000 + 1000*draw + 10*model_seed + n; reused across phases and trajectories | 代表点で基準に 10,000,000 を加算 |
| analysis | 分布 100,000、勾配 1,000,000 | 分布 90817、勾配は実験5の規則 | 分布 [90818, 90819]、勾配 10107110 |
| verify | 表末の各課題で N と10Nの両方 | 90818 | 90819 |

## exp1_toy

| 項目 | 設定 |
|---|---|
| 登録ファイル | [exp1_toy/config.json](exp1_toy/config.json) |
| 重み | 2次元ガウス入力の固定合成網。下記 config の行列・角度で構成、学習時点なし。 |
| 入力・重み、時点 | baseline = {"input_mean": [0, 0], "input_variance": [1, 1], "rho": 0.6, "angle_deg": 90, "bias": [0.2, -0.35], "output_scale": 1, "H": 2}<br>means = [[-1, 0.5], [0, 0], [1, -0.5]]<br>variances = [[0.25, 1], [1, 1], [4, 1]]<br>rhos = [-0.95, -0.9, -0.6, -0.3, 0, 0.3, 0.6, 0.9, 0.95]<br>angles = [15, 45, 90, 135, 165]<br>biases = [[2, 2], [2, -2], [-2, -2], [0.2, -0.35]]<br>scales = [0.1, 0.3, 1, 3, 10]<br>widths = [2, 4, 8]<br>grid = all rhos x all biases<br>additional_units = first two directions at 0 and angle; additional directions at 2*pi*(j+0.25)/H (zero-based j). Repeat bias pattern, output rows cyclically with sqrt(2/H) normalization<br>output_rows = [[1.2, -0.8, 0.4], [-0.6, 1.1, -0.5], [0.8, -0.3, 0.1], [-0.2, -0.5, 0.7]]<br>output_bias = [0.1, -0.15, 0.05] |
| 設計・標本数 | design = all unique settings x three seeds x three N<br>smoke_N = 10000<br>convergence_N = [10000, 100000, 1000000]<br>gaussian_N = equal to real N<br>distribution_prefix = 4096 |
| MC seed・独立再現・ガウス用の加算値 | primary_seed = 90817<br>real_seeds = [90817, 90818, 90819]<br>gaussian_seed_offset = 1000000<br>common_random_numbers_across_conditions = true |
| GPU と標準誤差 | blocks = 10<br>chunk = 10000<br>gaussian_chunk = 25000<br>gpu_allocator_limit_bytes = 4500000000 |
| 数値精度（measure.py） | 画素・隠れ順伝播は float32。解析的周辺平均で中心化して積を取り、チャンク間は float64。ガウス CE は float64。matmul は highest。主 seed 以外が独立再現。 |
| 再実行 | `env OPENBLAS_NUM_THREADS=1 python -B exp1_toy/run.py` |

## exp2_fc_decomp

| 項目 | 設定 |
|---|---|
| 登録ファイル | [exp2_fc_decomp/config.json](exp2_fc_decomp/config.json) |
| 重み | univ_out（NB、F2c、照合用 F4）。全68ファイルは [weights.csv](weights.csv) の当該実験行。 |
| 入力・重み・時点（%） | ns = [100, 1000]<br>kinds = ["F", "W", "B", "P"]<br>trajectories = ["NB", "F2c"]<br>draws = [7, 8, 9, 10]<br>init = 1<br>phases = [100] |
| 標本数 | smoke_N = 10000<br>real_N = 100000<br>gaussian_N = 1000000<br>convergence_N = [10000, 100000, 1000000]<br>archive_N = 1000000 |
| 収束点と既存値照合点（n, 法則, 軌道, draw, init, %） | convergence_points = [[100, "B", "NB", 7, 1, 100], [1000, "F", "NB", 7, 1, 100]]<br>archive_points = [[100, "F", "F4", 7, 1, 100], [100, "B", "F4", 7, 1, 100], [1000, "F", "F4", 7, 1, 100], [1000, "B", "F4", 7, 1, 100]] |
| MC seed・独立再現・ガウス用の加算値 | primary_seed = 90817<br>real_seeds = [90817, 90818, 90819]<br>gaussian_seed_offset = 1000000<br>common_random_numbers_across_conditions = true |
| GPU と標準誤差 | blocks = 10<br>chunk = 10000<br>gaussian_chunk = 25000<br>gpu_allocator_limit_bytes = 4500000000 |
| 数値精度（measure.py） | 画素・隠れ順伝播は float32。解析的周辺平均で中心化して積を取り、チャンク間は float64。ガウス CE は float64。matmul は highest。主 seed 以外が独立再現。 |
| 再実行 | `env OPENBLAS_NUM_THREADS=1 python -B exp2_fc_decomp/run.py` |

## exp3_stages

| 項目 | 設定 |
|---|---|
| 登録ファイル | [exp3_stages/config.json](exp3_stages/config.json) |
| 重み | NB は univ_out、旧 F2c は univ_formula。全22ファイルは [weights.csv](weights.csv) の当該実験行。 |
| NB の入力・重み・時点（%） | ns = [100, 1000]<br>kinds = ["F", "W", "B", "P"]<br>trajectory = NB<br>draws = [7, 8]<br>init = 1<br>phases = [0, 10, 25, 50, 75, 100] |
| 旧 F2c の入力・重み・時点（%） | formula_n = 1000<br>formula_kinds = ["G", "P", "F"]<br>formula_pairs = [[7, 1], [8, 2]]<br>formula_phases = [0, 50, 100] |
| 標本数と収束点 | smoke_N = 10000<br>real_N = 100000<br>gaussian_N = 1000000<br>convergence_N = [10000, 100000, 1000000]<br>convergence_points = [[100, "B", "NB", 7, 1, 50], [1000, "G", "F2c", 7, 1, 100]] |
| 分布図の条件 | hist_points = {"n": 100, "kind": "B", "draw": 7, "init": 1, "phases": [0, 50, 100], "pair": [0, 1]}<br>distribution_prefix = 4096 |
| MC seed・独立再現・ガウス用の加算値 | primary_seed = 90817<br>real_seeds = [90817, 90818, 90819]<br>gaussian_seed_offset = 1000000<br>common_random_numbers_across_conditions = true |
| GPU と標準誤差 | blocks = 10<br>chunk = 10000<br>gaussian_chunk = 25000<br>gpu_allocator_limit_bytes = 4500000000 |
| 数値精度（measure.py） | 画素・隠れ順伝播は float32。解析的周辺平均で中心化して積を取り、チャンク間は float64。ガウス CE は float64。matmul は highest。主 seed 以外が独立再現。 |
| 再実行 | `env OPENBLAS_NUM_THREADS=1 python -B exp3_stages/run.py` |

## exp4_cnn

| 項目 | 設定 |
|---|---|
| 登録ファイル | [exp4_cnn/config.json](exp4_cnn/config.json) |
| 重み | 各法則で学習した重みと、教師ありのみの base。P の法則ファイルは `cnn/laws/1000-P-{draw}.pt`。全18ファイルは [weights.csv](weights.csv) の当該実験行。 |
| 入力・重み・時点（epoch） | dataset = CIFAR-10<br>network = M2<br>train_n = 1000<br>weight_seed = 1<br>epoch = 100<br>conditions = ["original", "P"]<br>primary_draws = [1, 2, 3]<br>optional_matched_draws = [4, 5, 6]<br>optional_base_draws = [1, 2, 3, 4, 5, 6] |
| 方式・実測に戻す層 | methods = {"legacy": [], "top_pair": [4], "all_pair": [1, 2, 3, 4]}<br>resets = [0, 1, 2, 3, 4] |
| 標本数・収束条件 | pilot = {"draw": 1, "law": "P", "weight": "P", "n": 16000, "seed": 827392}<br>primary_n = 128000<br>high_n = 1280000<br>convergence_draw = 1<br>convergence_law = P<br>gaussian_n = same as empirical N for full and each independent block |
| MC seed・独立再現 seed | seed_rule = 827391+draw<br>independent_seed = 1272914<br>gaussian_seed_rule = seed + 10000000 + 100000*layer + 1000*block; block 0 pooled, 1..4 independent fits<br>rough_center_seed_offset = 30000000<br>rough_center_n = 1000 |
| GPU の精度と標準誤差 | noise_forward = float32, IEEE matmul and cuDNN; logit CE/hidden loss evaluated in float64; chunk autograd<br>moments = independent pilot-centered float32 Gram, float64 accumulation, population denominator N<br>independent_blocks = 4<br>chunk = 1000<br>uncertainty = SD of four disjoint block estimates / sqrt(4), each with its own Gaussian fit and draws. Point estimates from pooled real moments and fresh N Gaussian draws.<br>gpu_allocator_limit_bytes = 14500000000 |
| 実施範囲 | timing.csv の全24重み・法則の組を実施。独立再現は primary_n、10倍は基準 seed。 |
| 再実行 | `python -B exp4_cnn/report.py --reproduce` |

## exp5_grad

| 項目 | 設定 |
|---|---|
| 登録ファイル | [exp5_grad/config.json](exp5_grad/config.json) |
| 重み | univ_out（NB、F2c）。全64ファイルは [weights.csv](weights.csv) の当該実験行。 |
| 入力・重み・時点（%） | training_sizes = [100, 1000]<br>laws = ["B", "F", "W", "P"]<br>draws = [7, 8, 9, 10]<br>model_seed = 1<br>phases_percent = [0, 25, 50, 100]<br>trajectories = ["NB", "F2c"] |
| 標本数・収束点 | smoke_N = 2000<br>legacy_smoke_images = 200000<br>primary_N = 1000000<br>convergence_N = [100000, 1000000]<br>representative = {"n": 100, "kind": "B", "draw": 7, "phase": 50, "trajectory": "NB"}<br>epsilon_nodes_per_block_by_N = {"2000": 128, "100000": 1024, "1000000": 8192} |
| MC seed・独立再現 seed | base_seed_rule = 100000 + 1000*draw + 10*model_seed + n; reused across phases and trajectories<br>replicate_offsets = [0, 10000000]<br>real_block_seed_rule = base + replicate_offset + 100003*block<br>epsilon_seed_rule = 29112026 + real_block_seed |
| GPU の精度と標準誤差 | precision = float32 pixel samples and per-chunk matrix products, float64 accumulators, small loss and metrics; highest matmul precision<br>blocks = 8<br>max_chunk = 12500<br>mc_se = 8 paired independent blocks including independently scrambled epsilon. Re-evaluate small loss and its gradient per block. Center block perturbations on full estimate and apply delete-group jackknife to reported smooth functions; first-order approximation for nonlinear moment pullbacks.<br>gpu_allocator_cap_bytes = 4800000000 |
| 代表点の実 seed（基準、再現） | [107110, 10107110]。正規点数は上記のブロック当たりの数 × 8。 |
| 再実行 | `python -B exp5_grad/run.py` |

## analysis

| 項目 | 設定 |
|---|---|
| 登録ファイル | [analysis/config.json](analysis/config.json) |
| 重み | 実験2・3・5の評価点。精度対応は univ_out と univ_dense の保存個票。勾配再生と追加尖度の計算のみ元の重みを読む。全70ファイルは [weights.csv](weights.csv) の当該実験行。 |
| 入力・重み・時点（%） | training_n = [100, 1000]<br>laws = ["F", "W", "B", "P"]<br>draws = [7, 8, 9, 10]<br>init = 1<br>trajectories = ["NB", "F2c"]<br>exp5_phases = [0, 25, 50, 100]<br>exp3_NB = {"draws": [7, 8], "init": 1, "phases": [0, 10, 25, 50, 75, 100]}<br>exp3_extra = {"n": 1000, "laws": ["G", "P", "F"], "trajectory": "F2c", "draw_init": [[7, 1], [8, 2]], "phases": [0, 50, 100]} |
| 標本数・MC seed・独立再現 | exp5_N = 1000000<br>exp5_seed = 100000 + 1000*draw + 10*init + n<br>gradient_replay = {"n": 100, "law": "B", "trajectory": "NB", "draw": 7, "init": 1, "phase": 50, "Ns": [100000, 1000000], "seeds": [107110, 10107110]}<br>shape_smoke_N = 10000<br>shape_N = 100000<br>shape_Ng_source = 1000000<br>shape_seed = 90817<br>shape_repeat = {"source": "exp3/convergence at all registered points", "Ns": [10000, 100000, 1000000], "seeds": [90817, 90818, 90819]} |
| 逐次計算・誤差 | real_chunk = 10000<br>shape_blocks = 10<br>gradient_uncertainty = originating paired MC SE for cosine, norm ratio and relative L2; marginal first-order MC SE for magnitude and conservative first-order upper bound for direction via torch.autograd. Replay original 8 blocks only at representative point for paired SE of both terms and their changes.<br>gpu_allocator_limit_bytes = 3800000000 |
| 数値精度（replay.py） | 実験3の中心化・float64 集計と実験5の勾配再生を継承。二次集計は CPU。 |
| 再実行 | `env OPENBLAS_NUM_THREADS=1 python -B analysis/run.py` |

## verify

| 項目 | 設定 |
|---|---|
| 登録ファイル | [verify/config.json](verify/config.json) |
| 重み | 合成網は config の明示行列、FC は univ_out、CNN は P 学習重み。下の一覧は独立計算に使う重み。全7ファイルは [weights.csv](weights.csv) の当該実験行。 |
| 合成網（固定）・標本数 | toy = {"experiment": 1, "rho": [-0.95, 0.6, 0.95], "matrix": [[1, 0], [0, 1]], "input_mean": [0, 0], "variance": [1, 1], "bias": [0.2, -0.35], "output": [[1.2, -0.8, 0.4], [-0.6, 1.1, -0.5]], "output_bias": [0.1, -0.15, 0.05], "N": [100000, 1000000], "chunk": 2500} |
| 全結合終点および勾配・実験3照合、時点（%） | fc = {"experiment": 2, "size": 1000, "law": "F", "phase": 100, "init": 1, "draws": {"NB": [10], "F2c": [7, 8, 9, 10]}, "N": [100000, 1000000], "chunk": 2500}<br>grad = {"experiment": 5, "size": 100, "law": "B", "phase": 50, "init": 1, "trajectory": "NB", "draw": 7, "N": [20000, 200000], "chunk": 500, "parameters": ["W1", "b1", "W2", "b2"]}<br>exp3_crosscheck = Supplement dated after the initial independent run. Export D and C-D already evaluated at the registered grad checkpoint, for independent comparison with exp3_stages/stages.csv. Same seed, N, estimators and reporting rules. No extra condition selection. |
| CNN の重み・時点（epoch）・標本数 | cnn = {"experiment": 4, "law": "P", "weight": "P", "draw": 1, "weight_seed": 1, "epoch": 100, "size": 1000, "shape": [32, 4, 4], "N": [128000, 1280000], "chunk": 800, "pilot_n": 800, "selected_pairs": 8704} |
| MC seed・独立再現 seed・動作確認 | seeds = [90818, 90819]<br>seed_design = Independent per experiment, draw, block, chunk and Gaussian stream via numpy SeedSequence([base, experiment, draw, block, chunk, stream]). The N and 10N runs reuse block prefixes. Both independent seeds run at both sizes.<br>pilot = {"N_fc_toy_grad": 4000, "N_cnn": 6400, "seed": 90817, "tolerance_formula_loss": 1e-08, "tolerance_formula_gradient_relative": 1e-06, "tolerance_direct_loss": 1e-07, "tolerance_cnn_pair_abs": 1e-10}<br>gaussian = Ng=N, independent antithetic standard normals for FC/toy/gradient, iid for CNN. Full estimate with pooled real moments, SE refits each of eight blocks. Gaussian streams reused between pooled and block fits. |
| GPU と判定 | device = cuda<br>blocks = 8<br>allocator_cap_bytes = 7500000000<br>comparison = Primary = higher N, first seed, compared with published full-precision CSV at its primary N (CNN high). Agreement when absolute delta <= 3*hypot(MC SEs)+1e-9. Descriptive. At 4-draw reference mean use mean of reported SEs (upper bound under shared random numbers). Small net loss sign assessed separately with 1.96 SE. |
| 数値精度（independent.py） | 画素順伝播は float32、全結合の readout とモーメント積和は float64。CNN は pilot 平均で中心化、TF32 無効。seeds の先頭が基準、次が再現。 |
| 再実行 | `python -B verify/run.py` |
