"""Testes de métricas, fábrica de estimadores, partições e comparação estatística."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from egfr_qsar.modeling import (
    CLASSIFIERS,
    REGRESSORS,
    average_ranks,
    bootstrap_ci,
    build_estimator,
    classification_metrics,
    critical_difference,
    friedman_test,
    get_param_distributions,
    make_cv_splitter,
    nested_cross_validate,
    pairwise_wilcoxon,
    regression_metrics,
    scaffold_split,
)

# ---------------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------------


def test_classification_metrics_perfect() -> None:
    """Predição perfeita satura todas as métricas em 1."""
    y = np.array([0, 1, 0, 1])
    metrics = classification_metrics(y, y, y.astype(float))
    for key in ("mcc", "roc_auc", "balanced_accuracy", "average_precision"):
        assert np.isclose(metrics[key], 1.0), key


def test_classification_metrics_without_probability_gives_nan() -> None:
    """Sem probabilidade, AUC não é inventada a partir do rótulo duro."""
    y = np.array([0, 1, 0, 1])
    metrics = classification_metrics(y, y, None)
    assert np.isnan(metrics["roc_auc"])
    assert np.isnan(metrics["average_precision"])
    assert np.isclose(metrics["mcc"], 1.0)


def test_mcc_penalises_majority_class_predictor() -> None:
    """O classificador que responde sempre a classe maioritária tem MCC zero.

    É exatamente o caso que a acurácia recompensaria: com 80% de ativos, responder
    "ativo" para tudo dá 0,8 de acurácia.
    """
    y_true = np.array([1] * 8 + [0] * 2)
    y_pred = np.ones_like(y_true)
    metrics = classification_metrics(y_true, y_pred, y_pred.astype(float))
    assert np.isclose(metrics["mcc"], 0.0)
    assert np.isclose(metrics["balanced_accuracy"], 0.5)


def test_regression_metrics_perfect() -> None:
    """Predição exata dá R² e Spearman iguais a 1 e erros nulos."""
    y = np.array([1.0, 2.0, 3.0, 4.0])
    metrics = regression_metrics(y, y)
    assert np.isclose(metrics["r2"], 1.0)
    assert np.isclose(metrics["rmse"], 0.0)
    assert np.isclose(metrics["spearman"], 1.0)


def test_spearman_detects_monotonic_but_nonlinear_fit() -> None:
    """Spearman premia a ordenação correta mesmo com escala errada.

    Para priorizar compostos em uma triagem, a ordem é o que importa — e é por isso
    que Spearman entra no conjunto de métricas ao lado do R².
    """
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = y_true**3  # ordem preservada, escala completamente diferente
    metrics = regression_metrics(y_true, y_pred)
    assert np.isclose(metrics["spearman"], 1.0)
    assert metrics["r2"] < 0.5


# ---------------------------------------------------------------------------------
# Fábrica de estimadores
# ---------------------------------------------------------------------------------


@pytest.mark.parametrize("name", CLASSIFIERS)
def test_build_classifier(
    name: str, toy_classification_data: tuple[pd.DataFrame, np.ndarray]
) -> None:
    """Todo classificador declarado constrói, ajusta e prevê."""
    X, y = toy_classification_data
    pipeline = build_estimator(name, task="classification", binary_features=False, seed=42)
    pipeline.fit(X, y)
    assert pipeline.predict(X).shape == y.shape


@pytest.mark.parametrize("name", REGRESSORS)
def test_build_regressor(
    name: str, toy_classification_data: tuple[pd.DataFrame, np.ndarray]
) -> None:
    """Todo regressor declarado constrói, ajusta e prevê."""
    X, y = toy_classification_data
    pipeline = build_estimator(name, task="regression", binary_features=False, seed=42)
    pipeline.fit(X, y.astype(float))
    assert np.asarray(pipeline.predict(X)).ravel().shape == y.shape


def test_binary_representation_skips_cleaner_and_uses_bernoulli_nb() -> None:
    """Fingerprint binária não recebe limpeza e troca a família de Naive Bayes."""
    binary = build_estimator("naive_bayes", task="classification", binary_features=True)
    continuous = build_estimator("naive_bayes", task="classification", binary_features=False)

    assert "cleaner" not in dict(binary.named_steps)
    assert "cleaner" in dict(continuous.named_steps)
    assert type(binary.named_steps["model"]).__name__ == "BernoulliNB"
    assert type(continuous.named_steps["model"]).__name__ == "GaussianNB"


def test_trees_do_not_get_scaled() -> None:
    """Modelos baseados em árvore são invariantes à escala e não levam scaler."""
    forest = build_estimator("random_forest", task="classification", binary_features=False)
    svm = build_estimator("svm", task="classification", binary_features=False)
    assert "scaler" not in dict(forest.named_steps)
    assert "scaler" in dict(svm.named_steps)


def test_unknown_estimator_raises() -> None:
    """Nome desconhecido falha alto, com a lista de opções."""
    with pytest.raises(ValueError, match="desconhecido"):
        build_estimator("floresta_magica", task="classification", binary_features=False)


@pytest.mark.parametrize("name", CLASSIFIERS)
def test_param_distributions_use_pipeline_prefix(name: str) -> None:
    """Todo hiperparâmetro é endereçado ao passo ``model`` do pipeline."""
    space = get_param_distributions(
        name, task="classification", n_features=64, binary_features=False
    )
    assert all(key.startswith("model__") for key in space)


# ---------------------------------------------------------------------------------
# Partições
# ---------------------------------------------------------------------------------


def test_scaffold_split_keeps_groups_disjoint() -> None:
    """Nenhum esqueleto aparece nas duas partições — é a razão de ser do esquema."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 3)))
    y = rng.integers(0, 2, size=60)
    groups = np.array([f"scaffold_{i % 12}" for i in range(60)])

    train_idx, test_idx = scaffold_split(X, y, groups, test_size=0.3, seed=42)
    assert not set(groups[train_idx]) & set(groups[test_idx])
    assert len(train_idx) + len(test_idx) == len(X)


def test_scaffold_cv_never_leaks_a_group_across_folds() -> None:
    """Na CV por esqueleto, treino e teste de cada fold são disjuntos por grupo."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(100, 3)))
    y = rng.integers(0, 2, size=100)
    groups = np.array([f"s{i % 20}" for i in range(100)])

    splitter = make_cv_splitter(scheme="scaffold", task="classification", n_splits=5, seed=42)
    for train_idx, test_idx in splitter.split(X, y, groups=groups):
        assert not set(groups[train_idx]) & set(groups[test_idx])


def test_make_cv_splitter_rejects_unknown_scheme() -> None:
    """Esquema desconhecido falha explicitamente."""
    with pytest.raises(ValueError, match="Esquema de partição desconhecido"):
        make_cv_splitter(scheme="aleatorio", task="classification")


# ---------------------------------------------------------------------------------
# Nested CV
# ---------------------------------------------------------------------------------


def test_nested_cv_returns_one_score_per_fold(
    toy_classification_data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    """A nested CV devolve exatamente um conjunto de métricas por fold externo."""
    X, y = toy_classification_data
    estimator = build_estimator("logistic", task="classification", binary_features=False)
    result = nested_cross_validate(
        estimator,
        {"model__C": [0.1, 1.0]},
        X,
        y,
        task="classification",
        outer_folds=3,
        inner_folds=2,
        search="grid",
        seed=42,
    )
    assert len(result["fold_metrics"]) == 3
    assert len(result["best_params"]) == 3
    assert len(result["oof_predictions"]) == len(X)


def test_nested_cv_requires_groups_for_scaffold_scheme(
    toy_classification_data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    """O esquema por esqueleto sem grupos é erro, não um silencioso split aleatório."""
    X, y = toy_classification_data
    estimator = build_estimator("logistic", task="classification", binary_features=False)
    with pytest.raises(ValueError, match="exige o argumento 'groups'"):
        nested_cross_validate(estimator, {}, X, y, scheme="scaffold")


# ---------------------------------------------------------------------------------
# Comparação estatística
# ---------------------------------------------------------------------------------


@pytest.fixture
def fold_scores() -> pd.DataFrame:
    """Escores por fold de três modelos com desempenho claramente ordenado."""
    return pd.DataFrame(
        {
            "modelo_bom": [0.90, 0.91, 0.89, 0.92, 0.90],
            "modelo_medio": [0.85, 0.86, 0.84, 0.87, 0.85],
            "modelo_ruim": [0.70, 0.71, 0.69, 0.72, 0.70],
        }
    )


def test_average_ranks_orders_from_best_to_worst(fold_scores: pd.DataFrame) -> None:
    """O ranque médio ordena do melhor (1) ao pior."""
    ranks = average_ranks(fold_scores, metric="roc_auc")
    assert list(ranks.index) == ["modelo_bom", "modelo_medio", "modelo_ruim"]
    assert np.isclose(ranks.iloc[0], 1.0)


def test_average_ranks_inverts_for_lower_is_better_metric(fold_scores: pd.DataFrame) -> None:
    """Com RMSE, o menor valor é o melhor e a ordem se inverte."""
    ranks = average_ranks(fold_scores, metric="rmse")
    assert list(ranks.index) == ["modelo_ruim", "modelo_medio", "modelo_bom"]


def test_friedman_detects_difference(fold_scores: pd.DataFrame) -> None:
    """Modelos separados por larga margem produzem Friedman significativo."""
    result = friedman_test(fold_scores, metric="roc_auc", alpha=0.05)
    assert result.n_models == 3
    assert result.n_folds == 5
    assert result.significant


def test_friedman_requires_three_models() -> None:
    """Com dois modelos o teste não se aplica e falha explicitamente."""
    with pytest.raises(ValueError, match="três modelos"):
        friedman_test(pd.DataFrame({"a": [0.9, 0.8], "b": [0.7, 0.6]}))


def test_critical_difference_shrinks_with_more_folds() -> None:
    """Mais folds tornam a diferença crítica menor: o teste fica mais sensível."""
    assert critical_difference(5, 20) < critical_difference(5, 5)


def test_critical_difference_rejects_invalid_alpha() -> None:
    """Nível de significância fora de (0, 1) é erro."""
    with pytest.raises(ValueError, match="alpha"):
        critical_difference(3, 5, alpha=1.5)


def test_critical_difference_matches_published_table() -> None:
    """O valor crítico calculado reproduz a Tabela 5 de Demsar (2006).

    A tabela publicada vai até poucas dezenas de modelos; este delineamento compara
    mais que isso, então o valor é calculado da distribuição da amplitude studentizada.
    Este teste garante que o cálculo concorda com a tabela onde as duas existem.
    """
    from scipy.stats import studentized_range

    for n_models, q_published in ((2, 1.960), (5, 2.728), (10, 3.164), (20, 3.544)):
        q_computed = float(studentized_range.ppf(0.95, n_models, np.inf)) / np.sqrt(2.0)
        assert abs(q_computed - q_published) < 0.005, n_models


def test_critical_difference_accepts_many_models() -> None:
    """Mais modelos que a tabela publicada não quebram o cálculo."""
    assert critical_difference(38, 5) > 0


def test_pairwise_wilcoxon_applies_correction(fold_scores: pd.DataFrame) -> None:
    """Contrastes a priori recebem p corrigido para multiplicidade."""
    frame = pairwise_wilcoxon(
        fold_scores,
        [("modelo_bom", "modelo_ruim"), ("modelo_bom", "modelo_medio")],
        metric="roc_auc",
        correction="holm",
    )
    assert len(frame) == 2
    assert (frame["p_adjusted"] >= frame["p_value"]).all()
    assert (frame["median_difference"] > 0).all()


def test_bootstrap_ci_brackets_the_mean() -> None:
    """O intervalo por bootstrap contém a média amostral."""
    values = np.array([0.90, 0.91, 0.89, 0.92, 0.90])
    lower, upper = bootstrap_ci(values, n_iterations=500, seed=42)
    assert lower <= values.mean() <= upper


def test_bootstrap_ci_handles_empty_input() -> None:
    """Entrada vazia devolve NaN em vez de levantar exceção."""
    lower, upper = bootstrap_ci(np.array([]))
    assert np.isnan(lower) and np.isnan(upper)


def test_friedman_handles_block_with_no_variation() -> None:
    """Modelos idênticos em todos os folds não quebram o teste — devolvem p = 1.

    É o caso real de um bloco só com classificadores triviais: sem variação dentro do
    fold, a estatística de Friedman dividiria por zero e produziria um NaN que se
    parece com um valor-p.
    """
    identical = pd.DataFrame({"a": [0.5, 0.5, 0.5], "b": [0.5, 0.5, 0.5], "c": [0.5, 0.5, 0.5]})
    result = friedman_test(identical, metric="roc_auc")
    assert not result.significant
    assert result.p_value == 1.0
    assert np.isnan(result.statistic)


def test_bernoulli_nb_receives_raw_bits_without_centring() -> None:
    """`BernoulliNB` não pode ser precedido de centragem sobre fingerprint binário.

    O modelo espera entrada em {0, 1} e toma o logaritmo dela. Centralizar produz valores
    negativos: com ``binarize=None`` toda probabilidade prevista vira NaN, e com
    ``binarize=0,5`` o limiar deixa de significar o que deveria, porque um bit aceso passa
    a valer ``1 - média`` — todo bit com frequência acima de 0,5 é rebinarizado para zero.
    """
    pipeline = build_estimator(
        "naive_bayes", task="classification", binary_features=True, seed=42, n_jobs=1
    )

    assert "scaler" not in pipeline.named_steps
    assert type(pipeline.named_steps["model"]).__name__ == "BernoulliNB"


def test_gaussian_nb_keeps_its_scaler_on_continuous_features() -> None:
    """A exceção vale só para o caso binário; descritores contínuos seguem escalados."""
    pipeline = build_estimator(
        "naive_bayes", task="classification", binary_features=False, seed=42, n_jobs=1
    )

    assert "scaler" in pipeline.named_steps
    assert type(pipeline.named_steps["model"]).__name__ == "GaussianNB"


def test_binary_naive_bayes_predicts_without_nan() -> None:
    """Regressão do defeito: com centragem, toda probabilidade prevista saía NaN."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.integers(0, 2, size=(80, 12)), columns=[f"bit_{i}" for i in range(12)])
    y = (X["bit_0"] + X["bit_1"] > 0).astype(int).to_numpy()

    pipeline = build_estimator(
        "naive_bayes", task="classification", binary_features=True, seed=42, n_jobs=1
    )
    pipeline.set_params(model__binarize=None)
    probabilities = pipeline.fit(X, y).predict_proba(X)[:, 1]

    assert np.isfinite(probabilities).all()


def test_dense_radius_graph_matches_its_definition() -> None:
    """O grafo de raio denso reproduz exatamente a semântica do ``radius_graph``.

    A substituição existe porque o ``radius_graph`` do PyTorch Geometric passou a exigir
    ``pyg-lib``, que não tem roda para esta plataforma — e sem ele o SchNet, única
    arquitetura profunda sobre coordenadas, não roda. Uma substituição aproximada mudaria
    o modelo em silêncio; este teste garante que ela é exata.
    """
    import torch

    from egfr_qsar.deep.architectures import DenseRadiusGraph

    torch.manual_seed(42)
    pos = torch.randn(9, 3) * 3
    batch = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1])
    cutoff = 5.0

    edge_index, edge_weight = DenseRadiusGraph(cutoff=cutoff)(pos, batch)
    origem, destino = edge_index

    esperado = {
        (i, j)
        for i in range(9)
        for j in range(9)
        if i != j and batch[i] == batch[j] and torch.dist(pos[i], pos[j]) <= cutoff
    }
    obtido = {(int(a), int(b)) for a, b in zip(origem.tolist(), destino.tolist(), strict=True)}

    assert obtido == esperado
    assert bool((edge_weight <= cutoff + 1e-6).all())
    # Sem laços e sem arestas cruzando a fronteira entre moléculas do lote.
    assert bool((origem != destino).all())
    assert bool((batch[origem] == batch[destino]).all())


def test_mlp_does_not_use_internal_validation_split() -> None:
    """O MLP não pode separar validação interna: é incompatível com o halving.

    ``early_stopping=True`` fatia uma fração dos dados por ``train_test_split``
    estratificado. Nos primeiros degraus da busca por halving a amostra promovida é
    minúscula, 10% dela arredonda para uma observação, e o split estratificado exige ao
    menos uma por classe — o degrau inteiro falhava. A parada antecipada passa pela
    estagnação da perda de treino, que não fatia nada.
    """
    for task in ("classification", "regression"):
        modelo = build_estimator(
            "mlp", task=task, binary_features=False, seed=42, n_jobs=1
        ).named_steps["model"]
        assert modelo.early_stopping is False, task
        assert modelo.n_iter_no_change >= 10, task


def test_mlp_fits_on_a_sample_as_small_as_a_halving_rung() -> None:
    """Regressão do defeito: com 12 observações, o ajuste tem de completar."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(12, 4)), columns=[f"f{i}" for i in range(4)])
    y = np.array([0, 1] * 6)

    modelo = build_estimator("mlp", task="classification", binary_features=False, seed=42, n_jobs=1)
    modelo.set_params(model__max_iter=20)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        modelo.fit(X, y)

    assert modelo.predict(X).shape == (12,)


def test_minimum_achievable_p_exposes_the_five_fold_ceiling() -> None:
    """Com cinco folds o teste pareado não pode rejeitar, e isso precisa ser explícito.

    O Wilcoxon de postos sinalizados é discreto: com ``n`` pares o menor valor-p bilateral
    é ``2/2**n``. Com cinco folds dá 0,0625, já acima de 0,05 antes de qualquer correção —
    e 0,125 depois de Holm para dois contrastes. Um ``significant=False`` nessas condições
    não significa ausência de efeito; significa que o teste não podia detectar efeito
    nenhum, e as duas leituras são opostas.
    """
    from egfr_qsar.modeling.compare import minimum_achievable_p

    assert minimum_achievable_p(5, 1) == pytest.approx(0.0625)
    assert minimum_achievable_p(5, 2) == pytest.approx(0.125)
    assert minimum_achievable_p(8, 2) < 0.05
    assert minimum_achievable_p(0, 1) == 1.0


def test_pairwise_contrast_reports_whether_it_had_power() -> None:
    """O quadro de contrastes carrega o teto junto com a decisão."""
    from egfr_qsar.modeling.compare import pairwise_wilcoxon

    rng = np.random.default_rng(42)
    scores = pd.DataFrame(
        {
            "a": 0.90 + rng.normal(0, 0.005, 5),
            "b": 0.80 + rng.normal(0, 0.005, 5),
            "c": 0.70 + rng.normal(0, 0.005, 5),
        }
    )

    frame = pairwise_wilcoxon(scores, [("a", "b"), ("a", "c")], metric="roc_auc")

    assert set(frame["n_pares"]) == {5}
    assert frame["p_minimo_alcancavel"].iloc[0] == pytest.approx(0.125)
    # Diferença enorme e, ainda assim, sem poder para rejeitar: é o ponto do teste.
    assert not frame["teste_tem_poder"].any()
    assert not frame["significant"].any()
    assert frame["median_difference"].iloc[0] > 0.05
