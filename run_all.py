# -*- coding: utf-8 -*-
"""一键跑预实验（日志写到 logs/）。

用法
----
    python run_all.py                    # 数据核查 + 跨层核查 + 规模实验 + 出图（约 1 分钟）
    python run_all.py --fast             # 只跑数据核查 + 跨层核查（约 20 秒）
    python run_all.py --with-injection   # 再加阳性对照（约 1 分钟）
    python run_all.py --full             # 全部 + 阳性对照 + 汇总

默认不含阳性对照：它是辅助证据，且最慢。
"""

import os
import sys
import time
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")
os.makedirs(LOGS, exist_ok=True)


def run(script, args, tag, quiet=False):
    cmd = [sys.executable, os.path.join(HERE, script)] + args
    log = os.path.join(LOGS, f"{tag}.log")
    print(f"\n>>> {script} {' '.join(args)}")
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
    ok = p.returncode == 0
    print(f"    {'OK' if ok else 'FAILED'}  {time.time()-t0:.0f}s  log={os.path.basename(log)}")
    if not ok:
        with open(log, encoding="utf-8", errors="replace") as f:
            print(f.read()[-1500:])
    return 0 if ok else 1


if __name__ == "__main__":
    fast = "--fast" in sys.argv
    with_inj = "--with-injection" in sys.argv or "--full" in sys.argv
    full = "--full" in sys.argv

    rc = 0
    rc |= run("step0_audit.py", [], "step0")
    rc |= run("step1_crosslayer.py", ["--pairs", "3-4", "10-11", "20-21"], "step1")

    if not fast:
        # 主线：规模实验（K=5 能到 16.8 万点，约 50 秒）
        rc |= run("step3_scale.py",
                  ["--mode", "layers", "--K", "5", "--knn", "10",
                   "--checkpoints", "5", "12", "22"],
                  "step3_scale")
        rc |= run("step4_graph_audit.py", [], "step4_graph")
        rc |= run("step3_plot.py", [], "step3_plot")

    if with_inj:
        rc |= run("step2_injection.py",
                  ["--layers", "3", "4", "5", "6", "--knn", "10", "--alpha", "0.5",
                   "--n_partner", "1", "--frac", "0.2",
                   "--betas", "0", "0.3", "0.6", "0.9", "--seeds", "0", "1", "2"],
                  "step2_injection")
        rc |= run("step2_report.py", [], "step2_report")

    if full:
        # 完整的 K=10 曲线（6 个检查点，约 40 秒）
        rc |= run("step3_scale.py",
                  ["--mode", "layers", "--K", "10", "--knn", "10",
                   "--checkpoints", "3", "5", "8", "12", "16", "22"],
                  "step3_scale_K10")
        rc |= run("step3_plot.py", [], "step3_plot_K10")

    # 结果清单
    out = os.path.join(HERE, "out")
    print("\n--- out/ ---")
    if os.path.isdir(out):
        for n in sorted(os.listdir(out)):
            p = os.path.join(out, n)
            print(f"    {n:28s} {os.path.getsize(p)/1024:8.1f} KB")

    print("\n全部完成" if rc == 0 else "\n有步骤失败，见 logs/")
    sys.exit(rc)