"""Fábrica de estimadores e espaços de busca de hiperparâmetros para QSAR.

Cada algoritmo é entregue como um :class:`~sklearn.pipeline.Pipeline` completo, e a
composição desse pipeline depende de duas propriedades da representação de entrada:

**Se a representação é binária** (fingerprints), a matriz não recebe limpeza por
correlação nem imputação — não há valor ausente, variância nula é informação legítima
sobre raridade de subestrutura, e correlacionar 2.048 colunas binárias custa caro sem
ganho. Também troca a família de Naive Bayes: ``BernoulliNB`` modela variáveis de
Bernoulli, que é literalmente o que um bit de fingerprint é; usar ``GaussianNB`` ali é
um erro de especificação que passa despercebido porque ainda produz um número.

**Se o algoritmo é sensível à escala** (SVM, KNN, modelos lineares, PLS, MLP), entra um
``StandardScaler``. Árvores e ensembles baseados em árvore são invariantes a
transformações monotônicas de atributo e não recebem escalonamento.

Todo pré-processamento vive **dentro** do pipeline, e não antes dele. Essa é a única
forma de garantir que a validação cruzada aprenda medianas de imputação, variâncias e
correlações apenas no fold de treino.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from egfr_qsar.descriptors.cleaning import DescriptorCleaner

__all__ = [
    "BASELINES",
    "CLASSIFIERS",
    "REGRESSORS",
    "SCALE_SENSITIVE",
    "build_estimator",
    "get_param_distributions",
]

CLASSIFIERS: tuple[str, ...] = (
    "dummy",
    "knn1",
    "random_forest",
    "extra_trees",
    "xgboost",
    "lightgbm",
    "catboost",
    "svm",
    "knn",
    "naive_bayes",
    "logistic",
    "mlp",
)

REGRESSORS: tuple[str, ...] = (
    "dummy",
    "knn1",
    "random_forest",
    "extra_trees",
    "xgboost",
    "lightgbm",
    "catboost",
    "svm",
    "knn",
    "ridge",
    "lasso",
    "pls",
    "mlp",
)

#: Algoritmos cujo desempenho depende da escala dos atributos.
SCALE_SENSITIVE: frozenset[str] = frozenset(
    {"svm", "knn", "knn1", "logistic", "ridge", "lasso", "pls", "mlp", "naive_bayes"}
)

#: Referências triviais, sem hiperparâmetro a ajustar. Elas existem porque a literatura
#: mostra que modelos ingênuos alcançam desempenho próximo ao do estado da arte em
#: predição de bioatividade (Janela e Bajorath, 2022): sem essa régua no mesmo eixo, um
#: ganho de arquitetura é indistinguível de um ganho que qualquer coisa obteria.
#: ``dummy`` prevê a classe maioritária ou a média; ``knn1`` é o vizinho mais próximo,
#: que em um conjunto dominado por séries de análogos é um adversário forte.
BASELINES: frozenset[str] = frozenset({"dummy", "knn1"})

#: Algoritmos que não toleram paralelismo aninhado sem contenção de núcleos.
_SINGLE_THREADED_IN_SEARCH: frozenset[str] = frozenset({"knn", "naive_bayes", "pls"})


def _build_raw_classifier(name: str, *, binary_features: bool, seed: int, n_jobs: int) -> Any:  # noqa: ANN401
    """Instancia o classificador nu, sem pipeline."""
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import BernoulliNB, GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC

    if name == "dummy":
        from sklearn.dummy import DummyClassifier

        return DummyClassifier(strategy="prior", random_state=seed)
    if name == "knn1":
        return KNeighborsClassifier(n_neighbors=1, n_jobs=n_jobs)
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, n_jobs=n_jobs)
    if name == "extra_trees":
        return ExtraTreesClassifier(random_state=seed, n_jobs=n_jobs)
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            random_state=seed, eval_metric="logloss", tree_method="hist", n_jobs=n_jobs
        )
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(random_state=seed, n_jobs=n_jobs, verbose=-1)
    if name == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            random_seed=seed, verbose=0, allow_writing_files=False, thread_count=n_jobs
        )
    if name == "svm":
        # Sem `probability=True`: a calibração de Platt interna do scikit-learn roda
        # uma validação cruzada de 5 folds a cada ajuste, multiplicando por cinco o
        # custo do algoritmo mais caro do delineamento. As métricas de ranqueamento
        # usadas aqui — AUC-ROC e AUC-PR — só precisam de um escore monotônico, e a
        # `decision_function` fornece exatamente isso. (O parâmetro também está
        # depreciado a partir do scikit-learn 1.9.)
        return SVC(random_state=seed, cache_size=1000)
    if name == "knn":
        return KNeighborsClassifier(n_jobs=n_jobs)
    if name == "naive_bayes":
        # Bit de fingerprint é uma variável de Bernoulli, não uma gaussiana.
        return BernoulliNB() if binary_features else GaussianNB()
    if name == "logistic":
        # `n_jobs` não tem efeito desde o scikit-learn 1.8 e emite aviso a cada ajuste.
        return LogisticRegression(random_state=seed, max_iter=5000)
    if name == "mlp":
        # `early_stopping=True` separa internamente uma fração de validação por
        # `train_test_split` estratificado. Isso é incompatível com o halving: nos
        # primeiros degraus a amostra promovida é minúscula, 10% dela arredonda para uma
        # única observação, e o split estratificado exige ao menos uma por classe —
        # todos os 54 ajustes do degrau falhavam de uma vez. A parada antecipada passa a
        # ser pela estagnação da perda de treino (`n_iter_no_change`), que não fatia os
        # dados e por isso funciona em qualquer tamanho de degrau.
        return MLPClassifier(
            random_state=seed, max_iter=500, early_stopping=False, n_iter_no_change=15
        )
    raise ValueError(f"Classificador desconhecido: '{name}'. Disponíveis: {CLASSIFIERS}")


def _build_raw_regressor(name: str, *, seed: int, n_jobs: int) -> Any:  # noqa: ANN401
    """Instancia o regressor nu, sem pipeline."""
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    from sklearn.linear_model import Lasso, Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.svm import SVR

    if name == "dummy":
        from sklearn.dummy import DummyRegressor

        return DummyRegressor(strategy="mean")
    if name == "knn1":
        return KNeighborsRegressor(n_neighbors=1, n_jobs=n_jobs)
    if name == "random_forest":
        return RandomForestRegressor(random_state=seed, n_jobs=n_jobs)
    if name == "extra_trees":
        return ExtraTreesRegressor(random_state=seed, n_jobs=n_jobs)
    if name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(random_state=seed, tree_method="hist", n_jobs=n_jobs)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(random_state=seed, n_jobs=n_jobs, verbose=-1)
    if name == "catboost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            random_seed=seed, verbose=0, allow_writing_files=False, thread_count=n_jobs
        )
    if name == "svm":
        return SVR(cache_size=1000)
    if name == "knn":
        return KNeighborsRegressor(n_jobs=n_jobs)
    if name == "ridge":
        return Ridge(random_state=seed)
    if name == "lasso":
        return Lasso(random_state=seed, max_iter=20000)
    if name == "pls":
        return PLSRegression()
    if name == "mlp":
        # `early_stopping=True` separa internamente uma fração de validação por
        # `train_test_split` estratificado. Isso é incompatível com o halving: nos
        # primeiros degraus a amostra promovida é minúscula, 10% dela arredonda para uma
        # única observação, e o split estratificado exige ao menos uma por classe —
        # todos os 54 ajustes do degrau falhavam de uma vez. A parada antecipada passa a
        # ser pela estagnação da perda de treino (`n_iter_no_change`), que não fatia os
        # dados e por isso funciona em qualquer tamanho de degrau.
        return MLPRegressor(
            random_state=seed, max_iter=500, early_stopping=False, n_iter_no_change=15
        )
    raise ValueError(f"Regressor desconhecido: '{name}'. Disponíveis: {REGRESSORS}")


def build_estimator(
    name: str,
    *,
    task: str,
    binary_features: bool,
    seed: int = 42,
    n_jobs: int = 1,
    cleaning: dict[str, Any] | None = None,
) -> Pipeline:
    """Constrói o pipeline completo de um algoritmo para uma representação.

    Parameters
    ----------
    name : str
        Chave do algoritmo (ver :data:`CLASSIFIERS` e :data:`REGRESSORS`).
    task : str
        ``classification`` ou ``regression``.
    binary_features : bool
        ``True`` para fingerprints binários. Desliga a limpeza de descritores e troca
        a família de Naive Bayes.
    seed : int, optional
        Semente dos componentes estocásticos.
    n_jobs : int, optional
        Núcleos por estimador. Mantenha em 1 quando o paralelismo estiver no laço de
        busca, para não sobrecarregar a máquina com paralelismo aninhado.
    cleaning : dict | None, optional
        Parâmetros de :class:`~egfr_qsar.descriptors.cleaning.DescriptorCleaner`. Só
        se aplica a representações contínuas.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Pipeline pronto para ``fit``.

    Raises
    ------
    ValueError
        Se ``task`` ou ``name`` for inválido.
    """
    if task not in {"classification", "regression"}:
        raise ValueError("task deve ser 'classification' ou 'regression'.")

    steps: list[tuple[str, Any]] = []
    if not binary_features:
        steps.append(("cleaner", DescriptorCleaner(**(cleaning or {}))))
    # `BernoulliNB` é a exceção: ele espera entrada em {0, 1} e calcula o logaritmo dela.
    # Centralizar um fingerprint binário produz valores negativos, e com `binarize=None`
    # o logaritmo devolve -inf, que vira NaN em toda probabilidade prevista. Com
    # `binarize=0.5` não há NaN, mas o limiar deixa de significar o que deveria: depois da
    # centragem um bit aceso vale `1 - média`, de modo que todo bit com frequência acima
    # de 0,5 é rebinarizado para zero — a distorção recai justamente sobre as
    # subestruturas mais comuns. A correção é não escalar: o modelo recebe os bits crus.
    escala_prejudica = name == "naive_bayes" and binary_features
    if name in SCALE_SENSITIVE and not escala_prejudica:
        # Fingerprints binários também se beneficiam de centragem para SVM/KNN, mas
        # sem `with_std` a esparsidade e a escala unitária dos bits são preservadas.
        steps.append(("scaler", StandardScaler(with_std=not binary_features)))

    estimator = (
        _build_raw_classifier(name, binary_features=binary_features, seed=seed, n_jobs=n_jobs)
        if task == "classification"
        else _build_raw_regressor(name, seed=seed, n_jobs=n_jobs)
    )
    steps.append(("model", estimator))
    return Pipeline(steps)


def get_param_distributions(
    name: str, *, task: str, n_features: int, binary_features: bool
) -> dict[str, Any]:
    """Retorna o espaço de busca de hiperparâmetros de um algoritmo.

    Os espaços são distribuições contínuas ou discretas para ``RandomizedSearchCV``,
    não grades enumeradas: com um orçamento fixo de avaliações, amostrar de uma
    distribuição cobre a região relevante muito melhor do que uma grade grossa
    (Bergstra e Bengio, 2012).

    Parameters
    ----------
    name : str
        Chave do algoritmo.
    task : str
        ``classification`` ou ``regression``.
    n_features : int
        Número de atributos da representação. Define os limites de ``n_components``
        do PLS e de ``n_neighbors`` sensatos.
    binary_features : bool
        ``True`` para fingerprints binários; muda o espaço do Naive Bayes.

    Returns
    -------
    dict
        Espaço com o prefixo ``model__``, compatível com o pipeline construído por
        :func:`build_estimator`. Dicionário vazio se o algoritmo não tiver
        hiperparâmetros relevantes.
    """
    spaces: dict[str, dict[str, Any]] = {
        "random_forest": {
            "model__n_estimators": randint(200, 800),
            "model__max_depth": [None, 10, 20, 40],
            "model__min_samples_leaf": randint(1, 8),
            "model__max_features": ["sqrt", "log2", 0.3],
        },
        "extra_trees": {
            "model__n_estimators": randint(200, 800),
            "model__max_depth": [None, 10, 20, 40],
            "model__min_samples_leaf": randint(1, 8),
            "model__max_features": ["sqrt", "log2", 0.3],
        },
        "xgboost": {
            "model__n_estimators": randint(200, 900),
            "model__max_depth": randint(3, 11),
            "model__learning_rate": loguniform(0.01, 0.3),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.4, 0.6),
            "model__min_child_weight": randint(1, 10),
            "model__reg_lambda": loguniform(0.1, 10.0),
        },
        "lightgbm": {
            "model__n_estimators": randint(200, 900),
            "model__num_leaves": randint(15, 128),
            "model__learning_rate": loguniform(0.01, 0.3),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.4, 0.6),
            "model__min_child_samples": randint(5, 50),
            "model__reg_lambda": loguniform(0.01, 10.0),
        },
        "catboost": {
            "model__iterations": randint(200, 800),
            "model__depth": randint(4, 10),
            "model__learning_rate": loguniform(0.01, 0.3),
            "model__l2_leaf_reg": loguniform(1.0, 10.0),
        },
        "svm": {
            "model__C": loguniform(0.01, 100.0),
            "model__gamma": loguniform(1e-4, 1.0),
            "model__kernel": ["rbf"],
        },
        "knn": {
            "model__n_neighbors": randint(1, min(30, max(2, n_features))),
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2],
        },
        "logistic": {
            "model__C": loguniform(0.001, 100.0),
            "model__penalty": ["l2"],
            "model__solver": ["lbfgs"],
        },
        "ridge": {"model__alpha": loguniform(0.001, 1000.0)},
        "lasso": {"model__alpha": loguniform(1e-5, 1.0)},
        "pls": {"model__n_components": randint(2, min(40, max(3, n_features - 1)))},
        "mlp": {
            "model__hidden_layer_sizes": [(256,), (512,), (256, 128), (512, 256), (1024, 256)],
            "model__alpha": loguniform(1e-6, 1e-2),
            "model__learning_rate_init": loguniform(1e-4, 1e-2),
        },
    }

    if name == "naive_bayes":
        return (
            {"model__alpha": loguniform(0.01, 10.0), "model__binarize": [None, 0.5]}
            if binary_features
            else {"model__var_smoothing": loguniform(1e-12, 1e-4)}
        )

    space = spaces.get(name, {})
    if task == "regression" and name in {"svm"}:
        space = {**space, "model__epsilon": uniform(0.01, 0.5)}
    return space


def suggested_search_jobs(name: str, n_jobs_total: int) -> tuple[int, int]:
    """Divide os núcleos entre o laço de busca e o estimador.

    Alguns estimadores já paralelizam internamente de forma eficiente (árvores,
    boosting); para eles é melhor dar os núcleos ao estimador e serializar a busca.
    Outros são essencialmente sequenciais e ganham em paralelizar as avaliações.

    Parameters
    ----------
    name : str
        Chave do algoritmo.
    n_jobs_total : int
        Núcleos disponíveis.

    Returns
    -------
    tuple[int, int]
        ``(n_jobs_da_busca, n_jobs_do_estimador)``.
    """
    if name in BASELINES:
        return 1, n_jobs_total
    if name in _SINGLE_THREADED_IN_SEARCH or name in {"svm", "logistic", "ridge", "lasso", "mlp"}:
        return n_jobs_total, 1
    return 1, n_jobs_total


def is_probabilistic(estimator: Any) -> bool:  # noqa: ANN401
    """Indica se o estimador expõe ``predict_proba`` utilizável."""
    return hasattr(estimator, "predict_proba")


def as_float_array(values: Any) -> np.ndarray:  # noqa: ANN401
    """Converte previsões para vetor unidimensional de ponto flutuante.

    O ``PLSRegression`` devolve uma matriz coluna ``(n, 1)``; deixá-la assim
    contamina silenciosamente as métricas de regressão com um aviso de broadcast.
    """
    return np.asarray(values, dtype=float).ravel()
