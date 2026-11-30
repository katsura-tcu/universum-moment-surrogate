"""Extend the registered full M1 comparisons with paired training draws."""
import os
from bridge_formula import b


OUT = b.OUT / "formula_more"


JP_KIND = {"original": "元", "P": "P"}


def plot(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, ticker
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    family = os.environ.get("UNIVERSUM_FONT", font_manager.FontProperties(fname=font_manager.findfont("Noto Sans CJK JP")).get_name())
    colors = {"new":"#07576a", "combined":"#ad5224"}
    dense = [r for r in data["condition_summary"] if r["method"] == "dense"]
    values = [r for r in dense if r["difference_pp"] is not None]
    minimum = min([-.35] + [r["difference_lo"] for r in values])
    maximum = max([.35] + [r["difference_hi"] for r in values])
    padding = .05 * (maximum-minimum)
    with plt.rc_context({"font.family": family, "font.size": 13, "axes.unicode_minus": True}):
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 8.7), sharex=True, sharey=True)
        fig.subplots_adjust(left=.225, right=.974, bottom=.14, top=.81, wspace=.075)
        fig.text(.035,.944,"全結合網での閉形式とノイズ学習の正答率差", fontsize=23, color="#142e36")
        fig.text(.037,.895,"同じ訓練抽出で初期値3通りの差を平均。横線は抽出間の95%区間です。", fontsize=14)
        for ax, scope, title in zip(axes, ("new","combined"), ("新規18抽出", "既存を含む24抽出"), strict=True):
            block = [r for r in dense if r["scope"] == scope]
            for idx,r in enumerate(block):
                y = idx + idx//4*.45
                if idx in (4,8):
                    ax.axhline(y-.72,color="#bac5c8",lw=.9,zorder=0)
                if r["difference_pp"] is not None:
                    mid,lo,hi = (r["difference_"+field] for field in ("pp","lo","hi"))
                    ax.plot((lo,hi),(y,y), lw=2, color=colors[scope],zorder=3)
                    ax.plot([lo,hi],[y,y], "|", color=colors[scope], markersize=7)
                    ax.plot(mid,y,marker="o",ms=7, mfc=colors[scope] if r["equivalent"] else "white",
                            mec=colors[scope],mew=1.5,zorder=4)
                else:
                    ax.text(.5,y,"算出不能",transform=ax.get_yaxis_transform(),ha="center")
            ax.axvspan(-.2,.2,color="#d9e9e5",zorder=0)
            for value in (-.2,.2):
                ax.axvline(value,color="#759b90",lw=.85,ls="--")
            ax.axvline(0,color="#536469",lw=.9)
            ax.set_xlim(minimum-padding, maximum+padding)
            ax.set_ylim(12.65,-.75)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=7))
            ax.set_title(title,fontsize=17,color=colors[scope],pad=12)
            ax.set_yticks([i+i//4*.45 for i in range(len(block))],
                          labels=[f'{r["dataset"]}   {r["n"]:,}   {JP_KIND[r["kind"]]}' for r in block])
            ax.tick_params(axis="y",length=0,pad=9)
            ax.tick_params(axis="x",length=3,color="#849397")
            ax.spines[["left","top","right"]].set_visible(False)
            ax.spines["bottom"].set_color("#849397")
            ax.set_xlabel("式 − ノイズ学習（pp）",labelpad=8)
        fig.legend(handles=[Patch(facecolor="#d9e9e5",label="同等幅 ±0.2 pp"),
                   Line2D([],[],marker="o",ms=7,color="#344d53",ls="",label="同等"),
                   Line2D([],[],marker="o",ms=7,mfc="white",color="#344d53",ls="",label="同等を確認できず")],
                   loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.53,.012))
        return fig
