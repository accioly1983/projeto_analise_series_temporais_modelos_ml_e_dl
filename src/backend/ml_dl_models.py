from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Conv1D, MaxPooling1D, Flatten
import time
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
import numpy as np
import pandas as pd
from itertools import product
import matplotlib.pyplot as plt

from backend.residuals import (
    diagnostico_residuos, plot_acf_residuos,
    plot_residuos
)


from backend.preprocessing import criar_janelas
from backend.evaluation import calcular_metricas_erro, print_metricas_erro
from backend.transformers import Transformer

modelos_validos = {
    "knn": {"as_sequence": False},
    "rf": {"as_sequence": False},
    "svr": {"as_sequence": False},
    "lstm": {"as_sequence": True},
    "cnn": {"as_sequence": True},
}


def treinar_modelo_ml(X_train, y_train, X_val, y_val, modelo="rf", n_execucoes=3):
    """
    Treina modelo clássico de ML com grid manual e múltiplas execuções.
    Seleciona a melhor config pela menor média do MSE na validação.
    """
    modelos = {
        "knn": (
            KNeighborsRegressor(),
            {
                "knn__n_neighbors": [3, 5, 7, 10, 15], 
                "knn__weights": ["uniform", "distance"]
             }
        ),
        "rf": (
            RandomForestRegressor(random_state=42),
            {
                "rf__n_estimators": [100, 200, 500],
                "rf__max_depth": [None, 5, 10, 20],
                "rf__max_features": ["sqrt", "log2"],
                "rf__min_samples_split": [2, 5]
            }
        ),
        "svr": (
            SVR(),
            {
                "svr__kernel": ["linear", "rbf"],
                "svr__C": [0.01, 0.1, 1, 10, 100],
                "svr__gamma": ["scale", "auto"]  # só faz efeito no kernel RBF
            }
        )
    }

    modelo_sel, grid = modelos[modelo]
    melhor_modelo, melhor_params, melhor_mse = None, None, float("inf")

    inicio = time.time()

    for values in product(*grid.values()):
        params = dict(zip(grid.keys(), values))
        mses = []

        for i in range(n_execucoes):
            pipe = Pipeline([(modelo, modelo_sel)])
            pipe.set_params(**params)
            pipe.fit(X_train, y_train)

            preds_val = pipe.predict(X_val)
            mse_val = calcular_metricas_erro(y_val, preds_val)["mse"]
            mses.append(mse_val)

        media, desvio = np.mean(mses), np.std(mses)
        print(f"Config: {params} → MSEs={mses} | Média={media:.4f}, Desvio={desvio:.4f}")

        if media < melhor_mse:
            melhor_mse = media
            melhor_modelo = pipe
            melhor_params = params
            melhor_desvio = desvio

    fim = time.time()
    minutos, segundos = divmod(int(fim - inicio), 60)
    print(f"\nMelhor config {modelo.upper()}: {melhor_params} com Média MSE Val={melhor_mse:.4f} ± {melhor_desvio:.4f}")
    print(f"Tempo treino/val: {minutos} min {segundos} s")

    return melhor_modelo, melhor_params, melhor_mse


def criar_modelo_lstm(janela: int, unidades: int = 50, dropout: float = 0.0):
    """
    Cria modelo LSTM simples para séries temporais.
    """
    model = Sequential([
        LSTM(unidades, input_shape=(janela, 1)),
        Dropout(dropout),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def criar_modelo_cnn(janela: int, filtros: int = 64, kernel_size: int = 3):
    """
    Cria modelo CNN 1D simples para séries temporais.
    """
    model = Sequential([
        Conv1D(filters=filtros, kernel_size=kernel_size, activation="relu", input_shape=(janela, 1)),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(50, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model

def treinar_modelo_dl(modelo, janela, X_train, y_train, X_val, y_val, epocas=30, n_execucoes=3):
    """
    Busca manual de hiperparâmetros para LSTM e CNN com múltiplas execuções.
    Seleciona pela menor média do MSE na validação.
    """
    if modelo == "lstm":
        search_space = [
            {"unidades": 32, "dropout": 0.0, "batch_size": 16},
            {"unidades": 64, "dropout": 0.2, "batch_size": 32},
            {"unidades": 128, "dropout": 0.3, "batch_size": 64},
        ]
    elif modelo == "cnn":
        search_space = [
            {"filtros": 32, "kernel_size": 3, "batch_size": 16},
            {"filtros": 64, "kernel_size": 5, "batch_size": 32},
            {"filtros": 128, "kernel_size": 7, "batch_size": 64},
        ]
    else:
        raise ValueError("Modelo deve ser 'lstm' ou 'cnn'")

    melhor_modelo, melhor_params, melhor_mse = None, None, float("inf")

    for params in search_space:
        mses = []

        for i in range(n_execucoes):
            if modelo == "lstm":
                net = criar_modelo_lstm(janela, unidades=params["unidades"], dropout=params["dropout"])
            else:
                net = criar_modelo_cnn(janela, filtros=params["filtros"], kernel_size=params["kernel_size"])

            net.fit(X_train, y_train, epochs=epocas, batch_size=params["batch_size"],
                    validation_data=(X_val, y_val), verbose=0)

            preds_val = net.predict(X_val).flatten()
            mse_val = calcular_metricas_erro(y_val, preds_val)["mse"]
            mses.append(mse_val)

        media, desvio = np.mean(mses), np.std(mses)
        print(f"Config: {params} → MSEs={mses} | Média={media:.4f}, Desvio={desvio:.4f}")

        if media < melhor_mse:
            melhor_mse = media
            melhor_modelo = net
            melhor_params = params
            melhor_desvio = desvio

    print(f"\nMelhor config encontrada: {melhor_params} com Média MSE Val={melhor_mse:.4f} ± {melhor_desvio:.4f}")
    return melhor_modelo, melhor_params, melhor_mse



def rodar_pipeline(modelo, serie_treino, serie_val, serie_teste, 
                   janelas=[6, 12, 18], epocas=30, transform="none", n_execucoes=3, diff_ordem=0):
    """
    Pipeline unificado: testa várias janelas e escolhe a melhor (menor MSE Val).
    - modelo: 'rf', 'knn', 'svr', 'lstm', 'cnn'
    - serie_treino, serie_val, serie_teste: pd.Series
    - janelas: lista de tamanhos de janela a testar
    - transform: "none", "standard", "minmax", "log"
    """
    if modelo not in modelos_validos:
        raise ValueError(f"Modelo inválido. Use um destes: {list(modelos_validos.keys())}")

    as_sequence = modelos_validos[modelo]["as_sequence"]


    transformer = Transformer(metodo=transform, diff_ordem=diff_ordem)
    transformer.fit(serie_treino)  # evita data leakage

    # Séries transformadas
    offset = transformer.diff_ordem  # número de valores perdidos no início
    serie_treino_t = pd.Series(transformer.transform(serie_treino), index=serie_treino.index[offset:])
    serie_val_t    = pd.Series(transformer.transform(serie_val),    index=serie_val.index[offset:])
    serie_teste_t  = pd.Series(transformer.transform(serie_teste),  index=serie_teste.index[offset:])


    plot_transformacao_series(serie_treino, serie_treino_t, metodo=transform, nome="Treino")
    plot_transformacao_series(serie_val, serie_val_t, metodo=transform, nome="Validação")
    plot_transformacao_series(serie_teste, serie_teste_t, metodo=transform, nome="Teste")


    melhor_resultado = None

    for janela in janelas:
        print("="*80)
        print(f"Testando janela={janela} para {modelo.upper()}")
        print("="*80)

        # Criar janelas
        X_train, y_train = criar_janelas(serie_treino_t, janela=janela, as_sequence=as_sequence)
        X_val, y_val     = criar_janelas(serie_val_t,    janela=janela, as_sequence=as_sequence)
        X_test, y_test   = criar_janelas(serie_teste_t,  janela=janela, as_sequence=as_sequence)

        idx_test = serie_teste.index[janela:]

        inicio = time.time()

        if modelo in ["rf", "knn", "svr"]:
            best_model, best_params, mse_val = treinar_modelo_ml(
                X_train, y_train, X_val, y_val, modelo=modelo, n_execucoes=n_execucoes
            )

        elif modelo in ["lstm", "cnn"]:
            best_model, best_params, mse_val = treinar_modelo_dl(
                modelo, janela, X_train, y_train, X_val, y_val, epocas=epocas, n_execucoes=n_execucoes
            )

        else:
            raise ValueError("Modelo inválido.")

        fim = time.time()
        minutos, segundos = divmod(int(fim - inicio), 60)
        print(f"Tempo janela {janela}: {minutos} min {segundos} s")

        # Atualiza melhor resultado
        if melhor_resultado is None or mse_val < melhor_resultado["mse_val"]:
            melhor_resultado = {
                "janela": janela,
                "modelo": best_model,
                "params": best_params,
                "mse_val": mse_val,
                "X_test": X_test,
                "y_test": y_test,
                "idx_test": idx_test
            }

    # === Avaliação final no teste com melhor janela ===
    preds_test = melhor_resultado["modelo"].predict(melhor_resultado["X_test"])
    if isinstance(preds_test, np.ndarray) and preds_test.ndim > 1:
        preds_test = preds_test.flatten()

    # Desnormalizar
    y_test_original = transformer.inverse_transform(melhor_resultado["y_test"])
    preds_test_original = transformer.inverse_transform(preds_test)

    print("\nAvaliação de Métricas")
    metricas_test = calcular_metricas_erro(y_test_original, preds_test_original)
    print_metricas_erro(metricas_test, titulo=f"Avaliação Final no Teste ({modelo.upper()})")

    # Gráfico apenas do conjunto de teste
    print("\nPrevisões Out-of-Sample")
    plot_predicoes_teste(
        y_test_original, 
        preds_test_original, 
        modelo, 
        melhor_resultado["janela"], 
        idx=melhor_resultado["idx_test"]
    )

    print("\nAnálise de Resíduos Out-of-Sample")

    # Calcula resíduos no espaço original
    resid_out = calcular_residuos_out_of_sample(
        pd.Series(y_test_original, index=melhor_resultado["idx_test"]),
        pd.Series(preds_test_original, index=melhor_resultado["idx_test"])
    )

    # Plota resíduos
    plot_residuos(resid_out, "Resíduos Out-of-Sample")

    # Estatísticas e Ljung-Box
    diagnostico_residuos(resid_out)

    # ACF dos resíduos
    plot_acf_residuos(resid_out, "Resíduos Out-of-Sample")

    return {
        "janela": melhor_resultado["janela"],
        "params": melhor_resultado["params"],
        "mse_val": melhor_resultado["mse_val"],
        "metricas_test": metricas_test,
        "y_test_original": y_test_original,
        "preds_test_original": preds_test_original,
        "idx_test": melhor_resultado["idx_test"]
    }


def ensemble_resultados(resultados: list, nome="Ensemble"):
    """
    Combina previsões de vários modelos por média simples.
    Espera uma lista de dicts retornados por rodar_pipeline.
    """

    # Garantir que todos usam o mesmo y_test e índice
    y_true = resultados[0]["y_test_original"]
    idx = resultados[0]["idx_test"]

    # Empilhar previsões
    preds = np.column_stack([r["preds_test_original"] for r in resultados])

    # Média simples
    preds_ensemble = preds.mean(axis=1)

    # Avaliação
    metricas_test = calcular_metricas_erro(y_true, preds_ensemble)
    print_metricas_erro(metricas_test, titulo=f"Avaliação Final no Teste ({nome})")

    # Gráfico Real vs Predito
    plot_predicoes_teste(y_true, preds_ensemble, nome, "ensemble", idx=idx)

    # Resíduos
    print("\nAnálise de Resíduos Out-of-Sample")
    resid_out = calcular_residuos_out_of_sample(
        pd.Series(y_true, index=idx),
        pd.Series(preds_ensemble, index=idx)
    )
    plot_residuos(resid_out, "Resíduos Out-of-Sample - Ensemble")
    diagnostico_residuos(resid_out)
    plot_acf_residuos(resid_out, "Resíduos Out-of-Sample - Ensemble")

    return {
        "metricas_test": metricas_test,
        "y_test_original": y_true,
        "preds_test_original": preds_ensemble,
        "idx_test": idx
    }


def plot_predicoes_teste(y_true, y_pred, modelo: str, janela: int, idx=None):
    """
    Plota valores reais vs preditos no conjunto de teste, 
    com datas no eixo x se idx for fornecido.
    """
    plt.figure(figsize=(10, 4))
    if idx is not None:
        plt.plot(idx, y_true, label="Real")
        plt.plot(idx, y_pred, label="Predito")
    else:
        plt.plot(y_true, label="Real")
        plt.plot(y_pred, label="Predito")
        
    plt.title(f"{modelo.upper()} - Teste (Janela={janela})")
    plt.legend()
    plt.grid(True)
    plt.show()

def calcular_residuos_out_of_sample(y_test, forecasts) -> np.ndarray:
    """
    Retorna o resíduo (real - previsto) out-of-sample.
    """

    if isinstance(forecasts, np.ndarray):
        forecasts = pd.Series(forecasts, index=y_test.index)

    # Retorna resíduos como Series com o índice temporal
    return y_test - forecasts

def plot_transformacao_series(serie_original, serie_transformada, metodo: str, nome: str = "Série"):
    """
    Plota a série original e a transformada, para checar a distribuição/escala.

    Parâmetros:
    - serie_original: pd.Series (ou array 1D)
    - serie_transformada: pd.Series (ou array 1D)
    - metodo: nome da transformação ("log", "standard", "minmax", etc.)
    - nome: nome da série (ex: "Treino", "Validação", "Teste")
    """
    if not isinstance(serie_original, pd.Series):
        serie_original = pd.Series(serie_original)
    if not isinstance(serie_transformada, pd.Series):
        serie_transformada = pd.Series(serie_transformada)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Série original
    axes[0].plot(serie_original, color="blue")
    axes[0].set_title(f"{nome} - Original")
    axes[0].grid(True)

    # Série transformada
    axes[1].plot(serie_transformada, color="orange")
    axes[1].set_title(f"{nome} - Transformada ({metodo})")
    axes[1].grid(True)

    plt.suptitle(f"Comparação de Transformação ({nome})")
    plt.tight_layout()
    plt.show()