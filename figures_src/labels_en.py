"""Manuscript terminology for text in the original four Matplotlib figures."""

BRIDGE = {
    "全結合網での閉形式とノイズ学習の正答率差": "Formula–noise accuracy differences in fully connected networks",
    "同じ訓練抽出で初期値3通りの差を平均。横線は抽出間の95%区間です。":
        "Each point averages paired differences over three initializations per draw. Lines show 95% intervals across draws.",
    "新規18抽出": "18 new draws",
    "既存を含む24抽出": "All 24 draws",
    "算出不能": "Unavailable",
    "式 − ノイズ学習（pp）": "Formula minus noise (pp)",
    "同等幅 ±0.2 pp": "Equivalence margin (±0.2 pp)",
    "同等": "Equivalent",
    "同等を確認できず": "Equivalence unconfirmed",
}

CONDITIONS = {
    "位置の項だけで正答率が変わる条件": "Position-only gains after single-factor changes",
    "MNIST・訓練1,000枚・20抽出　　点は平均利得、横線は95%区間です。左右で横軸の範囲が異なります。":
        "MNIST, 1,000 training images, 20 draws. Points show mean gains with 95% intervals. Horizontal scales differ.",
    "NumPy 設定から一つ変える": "From the NumPy setting",
    "PyTorch 設定から一つ戻す": "From the PyTorch setting",
    "補助なしに対する利得（pp）": "Gain over no auxiliary learning (pp)",
    "95%区間がゼロを除く": "95% interval excludes zero",
    "95%区間がゼロを含む": "95% interval includes zero",
    "非有限": "Nonfinite",
    "各端の基準": "Unchanged starting setting",
    "入力標準化": "Input standardization",
    "学習率": "Learning rate",
    "モメンタム": "Momentum",
    "重み減衰": "Weight decay",
    "更新回数": "Update budget",
    "初期重み": "Initial weights",
    "初期バイアス": "Initial biases",
    "検証の分け方": "Validation split",
    "訓練抽出法": "Training-draw rule",
    "原画の並び順": "Supervised sample order",
    "標本勾配の演算順": "Sampled-gradient arithmetic",
    "式の数値精度": "Formula precision",
    "ノイズの乱数": "Noise random-number stream",
}

OUTPUT = {
    "同等幅 ±0.2 pp": BRIDGE["同等幅 ±0.2 pp"],
    "段階3 − 500枚ノイズ": "Stage 3 minus 500-image noise",
    "段階4 − 500枚ノイズ": "Stage 4 minus 500-image noise",
    "最終正答率の対応差（pp）": "Paired difference in final accuracy (pp)",
    "500枚ノイズ学習との差": "Residuals relative to 500-image noise",
    "20抽出の平均と95%区間": "Means and 95% intervals over 20 draws",
    "学習の進み（%）": "Training progress (%)",
    "真の勾配との余弦": "Cosine with reference gradient",
    "500枚ノイズ軌道上の余弦改善量": "Cosine change on the 500-image noise trajectory",
    "各式自身の軌道上の余弦改善量": "Cosine change on each formula’s own trajectory",
    "最終正答率の差（pp）": "Final accuracy difference (pp)",
    "F 全共分散": "F  Full covariance",
    "W クラス内": "W  Within-class",
    "B クラス間": "B  Between-class",
    "P 画素独立": "P  Independent pixels",
}
for stage in (2, 3, 4):
    OUTPUT[f"段階{stage}"] = f"Stage {stage}"
for jp, en in (("第1層", "First layer"), ("出力層", "Output layer")):
    OUTPUT[f"各式自身の軌道上の余弦　{jp}"] = f"{en} on each formula’s own trajectory"
    for stage in (3, 4):
        OUTPUT[f"{jp}　段階{stage} − 段階{stage-1}"] = f"{en}, Stage {stage} minus Stage {stage-1}"

CNN = {
    "CIFAR-10　訓練1,000枚・6抽出の平均と95%区間":
        "CIFAR-10, 1,000 training images: means and 95% intervals over six draws",
    "入力の中心と分散を変えた位置の利得": "Position-only gains by input center and variance",
    "中心 0": "Zero center",
    "中心 ½P": "Half P center",
    "中心を定数": "Constant center",
    "分散 ¼P": "Quarter P variance",
    "分散 0": "Zero variance",
    "標準ガウス": "Standard Gaussian",
    "標本位置 50枚": "Sample position (50 images)",
    "母位置推定 3,200枚": "Population estimate (3,200 images)",
    "補助なしからの正答率差（pp）": "Gain over no auxiliary learning (pp)",
    "P のノイズ学習後に層を伝わる共分散誤差": "Propagated covariance error after P noise training",
    "畳み込み層": "Convolutional layer",
    "共分散の相対二乗平均平方根誤差（%）": "Relative covariance RMSE (%)",
    "既存式": "Baseline",
    "全層の対補正": "Pair correction in all layers",
    "固定したノイズ学習後の重みでの罰": "Penalty at fixed noise-trained weights",
    "式の罰 ÷ ノイズ標本の罰": "Formula / sampled penalty",
    "全層を補正": "All layers",
    "各式で学び直した最終正答率": "Final accuracy after retraining",
    "式 − ノイズ学習の正答率差（pp）": "Formula minus noise (pp)",
}

def translate(name, label):
    """Only change display text. Numeric tick formatters remain in charge of ticks."""
    if name == "bridge_more":
        if label.endswith("   元"):
            return label.removesuffix("元") + "Standard"
        return BRIDGE.get(label, label)
    if name == "mnist_univ_cond":
        return CONDITIONS.get(label, label)
    if name == "mnist_univ_out":
        if label.endswith("枚"):
            return label[:-1].replace("　", "   ") + " images"
        if label.startswith("ρ = "):
            return label.replace("［", " [").replace("］", "]")
        return OUTPUT.get(label, label)
    if label.startswith("第") and label.endswith("層を補正"):
        return f"Layer {label[1:-4]}"
    return CNN.get(label, label)
