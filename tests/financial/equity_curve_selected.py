#!/usr/bin/env python3
"""Curva de equity OOS usando UM modelo por ativo, escolhido em validação.

Motivação
---------
`analyze_results.py` produz `equity_curve.pdf` como média simples das 80 curvas
(ativo x arquitetura). Isso responde "qual condição de entrada é melhor em
média sobre arquiteturas", mas não corresponde a nenhuma estratégia operável:
na prática escolhe-se UMA arquitetura por ativo.

Este script produz a curva complementar. Para cada (ativo, condição) seleciona a
arquitetura com melhor desempenho de VALIDAÇÃO e usa apenas ela na agregação —
20 curvas por condição em vez de 80.

Ausência de vazamento
---------------------
O critério de seleção vem de `metrics.json -> fin_metrics.sharpe`, que é o
Sharpe médio das dobras retidas do Purged K-Fold sobre o período *in-sample*.
O período OOS não participa da escolha em momento algum; ele é usado só para
avaliar o modelo já selecionado. (Confirmado: `ml_metrics.accuracy` de
metrics.json coincide com `is_acc` de all_runs.csv, e ambos são métricas de
dobra retida, não de treino.)

O cálculo do retorno acumulado replica `equity_for` de analyze_results.py:
usa `strat_ret` do npz OOS quando disponível e acumula em log, truncando todas
as curvas ao menor comprimento comum. O eixo vertical é o log-retorno acumulado:
em retorno simples, distâncias verticais iguais correspondem a variações
percentuais diferentes conforme o nível da curva, o que inviabiliza comparar
amplitude de drawdown entre curvas de patamares distintos.

Uso:
    python equity_curve_selected.py [--criterio sharpe|mcc|f1]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATE = "2026-05-03"
BASE = Path(__file__).resolve().parent / "results" / DATE
ANALYSIS = BASE / "_analysis"
OUTDIR = ANALYSIS / "figures"

# Mesma paleta de analyze_results.py — LWT-Warm em magenta Dark2 para separar
# da LWT, cujo violeta era quase indistinguível em projeção.
COLORS = {"Raw-Features": "#888", "Db4": "#1b9e77",
          "LWT": "#7570b3", "LWT-Warm": "#e7298a"}
ORDER = ["Raw-Features", "Db4", "LWT", "LWT-Warm"]

# CDI nominal por ano, copiado de analyze_results.py para manter a referência
# idêntica entre as duas figuras.
_CDI_ANNUAL = {2020: 0.0275, 2021: 0.0550, 2022: 0.1225,
               2023: 0.1315, 2024: 0.1080, 2025: 0.1350, 2026: 0.1475}


def cdi_cumreturn(dates):
    log_acc, out = 0.0, []
    for d in dates:
        yr = pd.Timestamp(d).year
        log_acc += np.log1p(_CDI_ANNUAL.get(yr, 0.1275)) / 252
        out.append(np.expm1(log_acc))
    return np.array(out)


def val_score(run_dir, criterio):
    """Métrica de validação (dobras retidas do Purged K-Fold, período in-sample)."""
    try:
        m = json.load(open(Path(run_dir) / "metrics.json"))
    except (OSError, json.JSONDecodeError):
        return -np.inf
    if criterio == "sharpe":
        return m.get("fin_metrics", {}).get("sharpe", -np.inf)
    if criterio == "mcc":
        return m.get("ml_metrics", {}).get("mcc", -np.inf)
    return m.get("ml_metrics", {}).get("f1_macro", -np.inf)


def oos_curve(run_dir):
    """Retorno acumulado em log da janela OOS — mesma lógica de equity_for."""
    pf = Path(run_dir) / "predictions_oos_full.npz"
    if not pf.exists():
        return None
    z = np.load(pf, allow_pickle=True)
    if "strat_ret" not in z.files:
        return None
    return np.cumsum(np.asarray(z["strat_ret"], dtype=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--criterio", default="sharpe",
                    choices=["sharpe", "mcc", "f1"],
                    help="métrica de validação usada para escolher a arquitetura")
    args = ap.parse_args()

    df = pd.read_csv(ANALYSIS / "all_runs.csv")
    df["val"] = [val_score(d, args.criterio) for d in df["_dir"]]

    # Uma arquitetura por (ativo, condição): a de maior métrica de validação.
    sel = df.loc[df.groupby(["ticker", "cond"])["val"].idxmax()]
    print(f"Seleção por validação ({args.criterio}): "
          f"{len(sel)} execuções de {len(df)}")
    print(sel.groupby(["cond", "model"]).size().to_string())

    # Eixo de datas real, a partir de qualquer CSV de preço.
    data_dir = Path(__file__).resolve().parent / "data_raw"
    all_dates = None
    ref = next(data_dir.glob("*.csv"), None)
    if ref is not None:
        all_dates = pd.to_datetime(pd.read_csv(ref)["Date"])

    plt.figure(figsize=(7.2, 3.6))
    ax = plt.gca()
    xax_ref = None
    for cond in ORDER:
        curves = [c for c in (oos_curve(d) for d in sel[sel.cond == cond]["_dir"])
                  if c is not None]
        if not curves:
            continue
        L = min(len(c) for c in curves)
        mu = np.stack([c[:L] for c in curves]).mean(0)
        xax = all_dates.iloc[-L:].values if (all_dates is not None
                                             and len(all_dates) >= L) else np.arange(L)
        if xax_ref is None:
            xax_ref = xax
        # Escala log, pelo mesmo motivo de analyze_results.py: em retorno
        # simples a curva mais alta parece mais volátil só por estar mais alta.
        ax.plot(xax, mu, label=cond, color=COLORS[cond], lw=1.6)
        print(f"  {cond:13} n={len(curves):2d}  terminal: "
              f"log={mu[-1]:+.3f}  simples={np.exp(mu[-1]) - 1:+.3f}")

    if xax_ref is not None and isinstance(xax_ref[0], (np.datetime64, pd.Timestamp)):
        ax.plot(xax_ref, np.log1p(cdi_cumreturn(xax_ref)), label="CDI (nominal)",
                color="#e67e22", lw=1.4, ls="--", dashes=(4, 2))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    ax.axhline(0, ls="--", c="k", lw=0.6)
    ax.set_ylabel("Mean cumulative log return")
    ax.set_xlabel("Year")
    plt.legend(frameon=False)
    plt.tight_layout()
    out = OUTDIR / "equity_curve_selected.pdf"
    plt.savefig(out)
    plt.close()
    print(f"escrito: {out}")


if __name__ == "__main__":
    main()
