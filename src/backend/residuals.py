import matplotlib.pyplot as plt
import statsmodels.api as sm
import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox


def diagnostico_residuos(resid):
    resid = np.asarray(resid).flatten()
    
    media, desvio = resid.mean(), resid.std(ddof=1)
    print(f"Média: {media:.4f}, Desvio-padrão: {desvio:.4f}")

    max_lags = min(20, len(resid)-1)
    lb = acorr_ljungbox(resid, lags=[10, max_lags], return_df=True)
    
    print("\nTeste Ljung-Box (autocorrelação):")
    for lag, stat, pval in zip(lb.index, lb["lb_stat"], lb["lb_pvalue"]):
        conclusao = "Sem autocorrelação" if pval > 0.05 else "Autocorrelação detectada"
        print(f"Lag {lag}: estatística={stat:.4f}, p-valor={pval:.4f} → {conclusao}")

def plot_acf_residuos(resid, titulo="Resíduos"):
    resid = np.asarray(resid).flatten()
    max_lags = min(20, len(resid)-1)
    
    plt.figure(figsize=(10, 4))
    
    sm.graphics.tsa.plot_acf(resid, lags=max_lags)
    
    plt.title(f"ACF - {titulo}")
    plt.tight_layout()
    plt.show()


def plot_residuos(resid, titulo):
    plt.figure(figsize=(12, 6))
    plt.plot(resid.index, resid.values, label="Resíduo", alpha=0.7)
    plt.axhline(0, color="black", linestyle="--")
    plt.legend()
    plt.title(titulo)
    plt.show()