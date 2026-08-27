#!/usr/bin/env python3
"""Delta de Sharpe OOS por ativo, com o modelo escolhido em VALIDAÇÃO.

Por que existe
--------------
O slide de heterogeneidade usava, por ativo e por condição, a arquitetura de
maior Sharpe *no próprio OOS* (`aggfunc="max"` sobre `oos_sharpe`). Isso é
selecionar depois de ver o conjunto de teste: infla os níveis absolutos das duas
colunas e chega a produzir médias positivas num estudo cujo agregado é negativo.

Aqui a arquitetura é escolhida pelo Sharpe das dobras retidas do Purged K-Fold
no período *in-sample* (`metrics.json -> fin_metrics.sharpe`) --- o mesmo
critério de `equity_curve_selected.py`. O OOS entra apenas para avaliar o modelo
já escolhido.

Produz `figures/delta_sharpe_selected.pdf` (20 barras ordenadas) e imprime a
tabela pronta para o slide.

Uso:
    python delta_per_ticker_selected.py [--criterio sharpe|mcc|f1]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATE = "2026-05-03"
ANALYSIS = Path(__file__).resolve().parent / "results" / DATE / "_analysis"

# Mesmos acentos do tema beamer (posaccent / negaccent em apresentacao.tex),
# para a figura não introduzir uma terceira convenção de cor no baralho.
VERDE, VERMELHO = "#1B6E2F", "#8C2A2A"


def val_score(run_dir, criterio):
    try:
        m = json.load(open(Path(run_dir) / "metrics.json"))
    except (OSError, json.JSONDecodeError):
        return -np.inf
    if criterio == "sharpe":
        return m.get("fin_metrics", {}).get("sharpe", -np.inf)
    if criterio == "mcc":
        return m.get("ml_metrics", {}).get("mcc", -np.inf)
    return m.get("ml_metrics", {}).get("f1_macro", -np.inf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--criterio", default="sharpe",
                    choices=["sharpe", "mcc", "f1"])
    ap.add_argument("--ref", default="Raw-Features",
                    help="condição de referência para o delta")
    args = ap.parse_args()

    df = pd.read_csv(ANALYSIS / "all_runs.csv")
    df["val"] = [val_score(d, args.criterio) for d in df["_dir"]]
    sel = df.loc[df.groupby(["ticker", "cond"])["val"].idxmax()]

    p = sel.pivot_table(index="ticker", columns="cond", values="oos_sharpe")
    p.index = [t.replace(".SA", "") for t in p.index]
    p["delta"] = p["LWT-Warm"] - p[args.ref]
    p = p.sort_values("delta", ascending=False)

    n_pos = int((p.delta > 0).sum())
    print(f"LWT-Warm supera {args.ref} em {n_pos}/{len(p)} ativos")
    print(f"média: {args.ref}={p[args.ref].mean():+.3f}  "
          f"LWT-Warm={p['LWT-Warm'].mean():+.3f}  delta={p.delta.mean():+.3f}")
    print(f"mediana do delta: {p.delta.median():+.3f}  "
          f"amplitude: {p.delta.max():+.3f} a {p.delta.min():+.3f}")
    print()
    print(p[[args.ref, "LWT-Warm", "delta"]].round(3).to_string())

    fig, ax = plt.subplots(figsize=(7.4, 2.6))
    cores = [VERDE if v > 0 else VERMELHO for v in p.delta]
    ax.bar(range(len(p)), p.delta.values, color=cores, width=0.72)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(p)))
    ax.set_xticklabels(p.index, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel(r"$\Delta$ Sharpe OOS", fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    # Linha da média para separar "quantos ganham" de "quanto ganham".
    ax.axhline(p.delta.mean(), color="#5A6472", lw=0.9, ls=":")
    ax.annotate(f"média {p.delta.mean():+.3f}",
                xy=(len(p) - 0.4, p.delta.mean()), fontsize=7,
                color="#5A6472", ha="right", va="bottom")
    plt.tight_layout()
    out = ANALYSIS / "figures" / "delta_sharpe_selected.pdf"
    plt.savefig(out)
    plt.close()
    print(f"\nescrito: {out}")


if __name__ == "__main__":
    main()
