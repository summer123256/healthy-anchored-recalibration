"""
补充实验 T5 / I6：改一个设计选择，重新训练、重新评估（带进度条，可中断后接着跑）
==========================================================================
  --variant rms       回答 T5："逐窗口最大绝对值归一化，会不会已经抵消了增益变化？结论是否依赖这个选择？"
                      把预处理里的"除以最大绝对值、放大到 ±127"改成"除以 RMS、放大 32 倍"（即 ±4 倍 RMS 处饱和到 ±127），
                      训练和 int8 推理都用新预处理。
  --variant tiny_std  回答 I6："只用了一种网络结构。"
                      把论文网络里的深度可分离卷积换成普通卷积（models.py 里已有的 tiny_std），首层和其余设置不变。
其余完全不变：数据划分、60 轮训练、int8 量化、5 个种子、方法（M0 M1 M2 M3 M3L1 B1 B2）、E0、4 个场景。
新模型存为 checkpoints/<variant>_<场景>_s<种子>_e60.pt，不覆盖论文的模型。
用法（两个可以在两个黑色窗口里同时跑）：
  python supp_retrain_variant.py --variant rms
  python supp_retrain_variant.py --variant tiny_std
  中途关掉也没关系，再运行同一条命令，会跳过已完成的部分。
输出：results/supp_<variant>_rows.csv、results/supp_<variant>_summary.csv
"""
import argparse
import csv
import time

import numpy as np

import experiments_tta as E
import preprocess as PP
from config import CKPT_DIR, RESULT_DIR, WIN
from recal import WindowStream, recalibrate, source_stats

SCENARIOS = ("C1", "C2", "P", "J")
SEEDS = (0, 1, 2, 3, 4)
EST_SEC = {"C1": 220, "C2": 90, "P": 480, "J": 110}       # 每个种子大致用时（训练 + 评估），只用于开头估计
DEV = {"C1", "C2-1HP", "P1"}
HELD = {"C2-2HP", "C2-3HP", "P2", "P3"}
JT = {"J1", "J2"}
FIELDS = ["scenario", "target", "seed", "method", "acc", "macro_f1"]
RMS_GAIN = 32


def preprocess_rms(x16):
    """int16 -> 去均值 -> 除以 RMS、乘 32 -> int8（±4 倍 RMS 处饱和）。整数运算，四舍五入远离零。"""
    x = np.asarray(x16, dtype=np.int64)
    assert x.shape[-1] == WIN
    mean = PP.div_round(x.sum(axis=-1), WIN)
    d = x - mean[..., None]
    rms = np.floor(np.sqrt((d * d).sum(axis=-1) // WIN)).astype(np.int64)
    rms_safe = np.where(rms == 0, 1, rms)
    q = PP.div_round(d * RMS_GAIN, rms_safe[..., None])
    q = np.where((rms == 0)[..., None], 0, q)
    return np.clip(q, -127, 127).astype(np.int8)


def fmt(sec):
    sec = int(sec)
    return f"{sec // 3600} 小时 {sec % 3600 // 60} 分" if sec >= 3600 else f"{sec // 60} 分 {sec % 60} 秒"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["rms", "tiny_std"])
    ap.add_argument("--threads", type=int, default=None, help="可选：限制使用的 CPU 线程数")
    a = ap.parse_args()
    import torch
    from models import build_model
    if a.threads:
        torch.set_num_threads(a.threads)
    model_name = "tiny_std" if a.variant == "tiny_std" else "tiny"
    if a.variant == "rms":
        PP.preprocess_int16 = preprocess_rms          # 训练（windows_to_input）用
        E.preprocess_int16 = preprocess_rms           # int8 推理、量化、校准（to_q）用
    rows_path = RESULT_DIR / f"supp_{a.variant}_rows.csv"
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    rows, done = [], set()
    if rows_path.exists():
        with open(rows_path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            r["seed"], r["acc"], r["macro_f1"] = int(r["seed"]), float(r["acc"]), float(r["macro_f1"])
        done = {(r["scenario"], r["seed"]) for r in rows}
    total = len(SCENARIOS) * len(SEEDS)
    finished = len(done)
    slow = 1.6 if a.variant == "tiny_std" else 1.0
    est = sum(EST_SEC[s] * slow for s in SCENARIOS for sd in SEEDS if (s, sd) not in done)
    if finished:
        print(f"发现已完成的 {finished} 组，跳过它们，从断点接着跑。")
    print(f"变体 {a.variant}：共 {total} 组（每组训练一个模型并评估），剩余部分预计约 {fmt(est)}（以进度条为准）。")

    t0, n_run = time.time(), 0
    for sc in SCENARIOS:
        if all((sc, sd) in done for sd in SEEDS):
            continue
        E.set_determinism(0)
        print(f"\n读取场景 {sc} 的数据…")
        src, targets, classes, _ = E.load_scenario(sc)
        Xtr, ytr, _ = src["train"]
        for seed in SEEDS:
            if (sc, seed) in done:
                continue
            path = CKPT_DIR / f"{a.variant}_{sc}_s{seed}_e60.pt"
            if path.exists():
                E.set_determinism(seed)
                model = build_model(model_name, len(classes))
                model.load_state_dict(torch.load(path, map_location="cpu")["state_dict"])
                model.eval()
            else:
                model = E.train_source(src, len(classes), 60, seed, model_name=model_name)
                torch.save(dict(state_dict=model.state_dict(), model=model_name, n_classes=len(classes),
                                classes=list(classes), seed=seed, epochs=60, variant=a.variant), path)
            q = E.quantize_model(model, Xtr, seed=seed)
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(ytr), size=min(3000, len(ytr)), replace=False)
            stats = source_stats(q, E.to_q(Xtr[idx]), ytr[idx], healthy_label=0)
            new = []
            e0 = E.run_e0(q, stats, src, seed, 32)
            Xv, yv, _ = src["val"]
            e0["M3L1"] = E.evaluate_q(recalibrate(q, WindowStream(E.to_q(Xv[yv == 0]), seed), stats, "healthy",
                                                  True, 32, 1), E.to_q(src["test"][0]), src["test"][1])
            for m, (acc, f1) in e0.items():
                new.append(dict(scenario=sc, target="E0", seed=seed, method=m, acc=acc, macro_f1=f1))
            msg = []
            for t in targets:
                res, _ = E.run_methods(q, stats, t, seed)
                for m, (acc, f1) in res.items():
                    new.append(dict(scenario=sc, target=t["name"], seed=seed, method=m, acc=acc, macro_f1=f1))
                msg.append(f"{t['name']}: M0={res['M0'][0]:.3f} M3L1={res['M3L1'][0]:.3f}")
            first = not rows_path.exists()
            with open(rows_path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if first:
                    w.writeheader()
                w.writerows(new)
            rows += new
            finished += 1
            n_run += 1
            el = time.time() - t0
            remain = sum(EST_SEC[s] * slow for s in SCENARIOS for sd in SEEDS
                         if (s, sd) not in done and not any(r["scenario"] == s and r["seed"] == sd for r in new))
            eta = el / n_run * (total - finished) if n_run >= 2 else remain
            bar = "#" * int(30 * finished / total) + "-" * (30 - int(30 * finished / total))
            print(f"[{bar}] {finished}/{total} ({100 * finished / total:.0f}%) 已用 {fmt(el)}，预计还剩 {fmt(eta)} | "
                  f"{sc} 种子{seed} E0: M0={e0['M0'][0]:.3f} M1={e0['M1'][0]:.3f} M3L1={e0['M3L1'][0]:.3f} | "
                  + " | ".join(msg), flush=True)

    # 汇总，并与论文原结果并排
    paper = {}
    for sc in SCENARIOS:
        for fn, tg in ((f"tta_{sc}_main.csv", None), (f"tta_{sc}_e0.csv", f"E0-{sc}")):
            p = RESULT_DIR / fn
            if p.exists():
                with open(p, encoding="utf-8") as f:
                    for r in csv.DictReader(f):
                        paper.setdefault((tg or r["target"], r["method"]), []).append(float(r["acc"]))

    def mean(sc, tg, m, src="new"):
        if src == "new":
            v = [r["acc"] for r in rows if r["scenario"] == sc and r["target"] == tg and r["method"] == m]
        else:
            v = paper.get((f"E0-{sc}" if tg == "E0" else tg, m), [])
        return 100 * float(np.mean(v)) if v else float("nan")

    targets_all = [(r["scenario"], r["target"]) for r in rows]
    targets_all = list(dict.fromkeys(targets_all))
    summ = []
    for sc, tg in targets_all:
        for m in ("M0", "M1", "M3", "M3L1", "B1", "B2"):
            v = mean(sc, tg, m)
            if not np.isnan(v):
                summ.append(dict(scenario=sc, target=tg, method=m, acc_variant=round(v, 2),
                                 acc_paper=round(mean(sc, tg, m, "paper"), 2)))
    with open(RESULT_DIR / f"supp_{a.variant}_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)

    def group(m, ts, src):
        v = [mean(sc, tg, m, src) - mean(sc, tg, "M0", src) for sc, tg in targets_all if tg in ts]
        return float(np.nanmean(v)) if v else float("nan")

    print(f"\n变体 {a.variant}，相对 M0 的平均变化（百分点）；括号里是论文原结果")
    print("方法    无偏移(4个源域)      开发目标域        留出目标域          JNU")
    for m in ("M1", "M3", "M3L1", "B1", "B2"):
        cells = []
        for ts in ({"E0"}, DEV, HELD, JT):
            cells.append(f"{group(m, ts, 'new'):7.2f} ({group(m, ts, 'paper'):7.2f})")
        print(f"{m:5s} " + "  ".join(cells))
    print(f"完成。结果在 results\\supp_{a.variant}_rows.csv 和 results\\supp_{a.variant}_summary.csv")


if __name__ == "__main__":
    main()
