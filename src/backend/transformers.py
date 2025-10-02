import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

class Transformer:
    def __init__(self, metodo="none", diff_ordem=0):
        """
        metodo: "none", "standard", "minmax", "robust"
        diff_ordem: ordem do differencing (0 = sem diff, 1 = primeira diferença, etc.)
        """
        self.metodo = metodo
        self.diff_ordem = diff_ordem
        self.scaler = None
        self.ultimo_valor = None  # usado para reverter diff

    def fit(self, serie):
        serie = self._apply_diff(serie)
        serie = np.array(serie).reshape(-1, 1)

        if self.metodo == "standard":
            self.scaler = StandardScaler()
            self.scaler.fit(serie)
        elif self.metodo == "minmax":
            self.scaler = MinMaxScaler()
            self.scaler.fit(serie)
        elif self.metodo == "robust":
            self.scaler = RobustScaler()
            self.scaler.fit(serie)
        # "none" não precisa de fit

    def transform(self, serie):
        serie = self._apply_diff(serie)
        serie = np.array(serie).reshape(-1, 1)

        if self.metodo == "none":
            return serie.flatten()
        else:
            return self.scaler.transform(serie).flatten()

    def inverse_transform(self, valores):
        valores = np.array(valores).reshape(-1, 1)

        if self.metodo == "none":
            out = valores.flatten()
        else:
            out = self.scaler.inverse_transform(valores).flatten()

        # desfaz o diff se houver
        if self.diff_ordem > 0:
            out = self._invert_diff(out)

        return out

    # ------------------------------
    # Métodos auxiliares para diff
    # ------------------------------
    def _apply_diff(self, serie):
        if self.diff_ordem > 0:
            serie = np.array(serie)
            self.ultimo_valor = serie[:self.diff_ordem]  # guarda valores iniciais
            return np.diff(serie, n=self.diff_ordem)
        return serie

    def _invert_diff(self, serie_diff):
        """
        Reconstroi a série original a partir da diferenciada.
        Necessário guardar os primeiros valores na hora do fit.
        """
        serie_rec = np.r_[self.ultimo_valor, serie_diff].cumsum()
        return serie_rec
