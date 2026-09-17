"""Etapa 8 do pipeline — arquiteturas profundas sobre os mesmos folds da etapa 6.

A comparação entre modelos clássicos e profundos só é legítima se ambos forem avaliados
**nos mesmos folds**. Este script constrói as partições com exatamente o mesmo
particionador, a mesma semente e o mesmo número de folds usados em
``06_modeling.py``, de modo que os escores por fold são pareáveis — o que é o requisito
do teste de Friedman e do Wilcoxon pareado aplicados depois.

Diferença declarada em relação aos modelos clássicos: **não há busca de hiperparâmetros
no laço interno**. Os hiperparâmetros vêm de ``config.yaml`` e são os valores de
referência de cada arquitetura na literatura. Fazer busca aninhada para sete
arquiteturas profundas multiplicaria o custo por uma ordem de grandeza sem caber no
orçamento computacional disponível. A consequência é que as arquiteturas profundas
estão, se algo, em ligeira desvantagem — e isso precisa constar da discussão em vez de
ser omitido.

Uso
---
    python scripts/pipeline/08_deep_learning.py [--architectures gin,dmpnn] [--task regression]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from egfr_qsar.deep.architectures import (
    DMPNN,
    FPMLP,
    GIN,
    ChemBERTaRegressor,
    SmilesCNN,
    build_attentivefp,
    build_schnet,
)
from egfr_qsar.deep.datasets import (
    build_smiles_vocabulary,
    encode_smiles,
    mol_to_graph,
    mol_to_graph_3d,
)
from egfr_qsar.deep.training import TrainConfig, evaluate_model, train_model
from egfr_qsar.modeling.splits import make_cv_splitter
from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.io import ensure_dir, read_table
from egfr_qsar.utils.logging import get_logger
from egfr_qsar.utils.seeds import set_global_seed

logger = get_logger(__name__)

#: Dimensionalidade declarada de cada arquitetura, para as tabelas comparativas.
ARCHITECTURE_DIMENSIONALITY: dict[str, str] = {
    "fp_mlp": "FP",
    "smiles_cnn": "1D",
    "chemberta": "1D",
    "gin": "2D",
    "dmpnn": "2D",
    "attentivefp": "2D",
    "schnet": "3D",
}

#: Ordem de execução: as baratas primeiro, para que um bloco completo exista cedo.
ARCHITECTURE_PRIORITY: tuple[str, ...] = (
    "fp_mlp",
    "smiles_cnn",
    "gin",
    "dmpnn",
    "attentivefp",
    "schnet",
    "chemberta",
)


def _load_molecules(curated: pd.DataFrame, sdf_path: Path) -> tuple[list[Any], list[Any]]:
    """Carrega moléculas 2D e 3D alinhadas ao conjunto curado."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mols_2d = [Chem.MolFromSmiles(s) for s in curated["smiles"].astype(str)]
    mols_3d: list[Any] = [None] * len(curated)
    if sdf_path.is_file():
        for mol in Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True):
            if mol is None or not mol.HasProp("row_index"):
                continue
            index = int(mol.GetProp("row_index"))
            if 0 <= index < len(mols_3d):
                mols_3d[index] = mol
    return mols_2d, mols_3d


def _make_loaders_tensor(
    tensors: list[torch.Tensor],
    y: np.ndarray,
    indices: np.ndarray,
    *,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    """Cria um carregador para arquiteturas que recebem tensores densos."""
    subset = [t[indices] for t in tensors]
    dataset = TensorDataset(*subset, torch.tensor(y[indices], dtype=torch.float))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def _make_loader_graph(
    graphs: list[Any], indices: np.ndarray, *, batch_size: int, shuffle: bool
) -> Any:  # noqa: ANN401
    """Cria um carregador para arquiteturas de grafo (PyTorch Geometric)."""
    from torch_geometric.loader import DataLoader as GeoLoader

    return GeoLoader([graphs[i] for i in indices], batch_size=batch_size, shuffle=shuffle)


def build_architecture(name: str, cfg: Any, *, vocab_size: int, fp_dim: int) -> torch.nn.Module:  # noqa: ANN401
    """Instancia uma arquitetura a partir dos hiperparâmetros do ``config.yaml``."""
    models = cfg.deep_learning["models"].to_dict()
    params = models[name]
    if name == "fp_mlp":
        return FPMLP(fp_dim, tuple(params["hidden"]), float(params["dropout"]))
    if name == "smiles_cnn":
        return SmilesCNN(
            vocab_size,
            int(params["embed_dim"]),
            tuple(params["channels"]),
            tuple(params["kernel_sizes"]),
            float(params["dropout"]),
        )
    if name == "gin":
        return GIN(
            int(params["hidden"]),
            int(params["layers"]),
            float(params["dropout"]),
            str(params["pooling"]),
        )
    if name == "dmpnn":
        return DMPNN(
            int(params["hidden"]),
            int(params["depth"]),
            float(params["dropout"]),
            int(params["ffn_hidden"]),
            int(params["ffn_layers"]),
        )
    if name == "attentivefp":
        return build_attentivefp(
            int(params["hidden"]),
            int(params["layers"]),
            int(params["timesteps"]),
            float(params["dropout"]),
        )
    if name == "schnet":
        return build_schnet(
            int(params["hidden"]),
            int(params["filters"]),
            int(params["interactions"]),
            float(params["cutoff"]),
        )
    if name == "chemberta":
        return ChemBERTaRegressor(str(params["checkpoint"]))
    raise ValueError(f"Arquitetura desconhecida: '{name}'.")


def main() -> None:  # noqa: C901 — o despacho por arquitetura é inerentemente ramificado
    """Executa a avaliação das arquiteturas profundas nos folds da etapa 6."""
    parser = argparse.ArgumentParser(
        description="Arquiteturas profundas sobre os folds da nested CV."
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--task", default=None, help="classification | regression")
    parser.add_argument("--schemes", default=None, help="random,scaffold")
    parser.add_argument("--architectures", default=None, help="lista separada por vírgula")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg.seed)
    set_global_seed(seed)

    dl_cfg = cfg.deep_learning.to_dict()
    device = dl_cfg["device"]
    results_dir = ensure_dir(Path(dl_cfg["results_dir"]))

    curated = read_table(Path(cfg.curation["interim_output"]))
    mols_2d, mols_3d = _load_molecules(curated, Path(cfg.descriptors["conformers"]["output"]))
    smiles = curated["smiles"].astype(str).tolist()
    groups = curated["murcko_scaffold"].fillna("").to_numpy()
    targets = {
        "classification": curated["active"].to_numpy(dtype=float),
        "regression": curated["pIC50"].to_numpy(dtype=float),
    }

    # --- entradas preparadas uma única vez ---
    fingerprint = pd.read_parquet(
        Path(cfg.descriptors["output_dir"]) / f"{dl_cfg['models']['fp_mlp']['input']}.parquet"
    ).drop(columns=["inchikey"])
    fp_tensor = torch.tensor(fingerprint.to_numpy(dtype=np.float32))
    vocabulary = build_smiles_vocabulary(smiles)
    max_len = int(dl_cfg["models"]["smiles_cnn"]["max_len"])
    smiles_tensor = encode_smiles(smiles, vocabulary, max_len)

    architectures = (
        args.architectures.split(",") if args.architectures else list(ARCHITECTURE_PRIORITY)
    )
    tasks = [args.task] if args.task else ["classification", "regression"]
    schemes = args.schemes.split(",") if args.schemes else list(cfg.modeling["split_schemes"])
    n_folds = int(cfg.modeling["nested_cv"]["outer_folds"])

    graphs_2d: list[Any] | None = None
    graphs_3d: list[Any] | None = None
    tokenized: dict[str, torch.Tensor] | None = None

    for architecture in architectures:
        for task in tasks:
            y = targets[task]
            for scheme in schemes:
                out_path = results_dir / f"{task}__{scheme}__deep__{architecture}.json"
                if out_path.is_file() and not args.force:
                    logger.info("Já gravado: %s — pulando.", out_path.name)
                    continue

                # As entradas pesadas são construídas sob demanda, uma única vez.
                if architecture in {"gin", "dmpnn", "attentivefp"} and graphs_2d is None:
                    logger.info("Construindo grafos moleculares 2D...")
                    graphs_2d = [mol_to_graph(m, 0.0) for m in mols_2d]
                if architecture == "schnet" and graphs_3d is None:
                    logger.info("Construindo grafos 3D a partir dos confôrmeros...")
                    graphs_3d = [mol_to_graph_3d(m, 0.0) for m in mols_3d]
                if architecture == "chemberta" and tokenized is None:
                    from transformers import AutoTokenizer

                    tokenizer = AutoTokenizer.from_pretrained(
                        dl_cfg["models"]["chemberta"]["checkpoint"]
                    )
                    encoded = tokenizer(
                        smiles,
                        padding="max_length",
                        truncation=True,
                        max_length=int(dl_cfg["models"]["chemberta"]["max_len"]),
                        return_tensors="pt",
                    )
                    tokenized = {
                        "input_ids": encoded["input_ids"],
                        "attention_mask": encoded["attention_mask"],
                    }

                # Índices válidos: o SchNet só pode usar moléculas com confôrmero.
                # `graph_pool` guarda apenas os grafos existentes, e `index_map` liga o
                # índice original do conjunto curado à posição nessa lista compacta.
                graph_pool: list[Any] = []
                index_map: dict[int, int] = {}
                if architecture == "schnet":
                    source = graphs_3d or []
                elif architecture in {"gin", "dmpnn", "attentivefp"}:
                    source = graphs_2d or []
                else:
                    source = []

                if source:
                    for original, graph in enumerate(source):
                        if graph is None:
                            continue
                        # O alvo é escrito uma única vez por tarefa, sobre o grafo já
                        # construído — reconstruir a lista a cada fold custaria minutos
                        # por fold sem mudar nada.
                        graph.y = torch.tensor([y[original]], dtype=torch.float)
                        index_map[original] = len(graph_pool)
                        graph_pool.append(graph)
                    valid = np.fromiter(index_map.keys(), dtype=int)
                else:
                    valid = np.arange(len(curated))

                splitter = make_cv_splitter(scheme=scheme, task=task, n_splits=n_folds, seed=seed)
                y_split = curated["active"].to_numpy() if task == "classification" else y

                fold_metrics: list[dict[str, float]] = []
                oof = np.full(len(curated), np.nan)
                started = time.perf_counter()

                for fold, (train_idx, test_idx) in enumerate(
                    splitter.split(np.zeros((len(curated), 1)), y_split, groups=groups), start=1
                ):
                    train_idx = np.intersect1d(train_idx, valid)
                    test_idx = np.intersect1d(test_idx, valid)

                    rng = np.random.default_rng(seed + fold)
                    shuffled = rng.permutation(train_idx)
                    n_val = max(int(len(shuffled) * float(dl_cfg["val_fraction"])), 1)
                    val_idx, fit_idx = shuffled[:n_val], shuffled[n_val:]

                    batch_size = int(
                        dl_cfg["models"]
                        .get(architecture, {})
                        .get("batch_size", dl_cfg["batch_size"])
                    )
                    train_config = TrainConfig(
                        task=task,
                        max_epochs=int(dl_cfg["max_epochs"]),
                        patience=int(dl_cfg["patience"]),
                        learning_rate=float(
                            dl_cfg["models"]
                            .get(architecture, {})
                            .get("learning_rate", dl_cfg["learning_rate"])
                        ),
                        weight_decay=float(dl_cfg["weight_decay"]),
                        batch_size=batch_size,
                        device=device,
                        # Cada fold parte de uma inicialização própria: a dispersão entre
                        # folds passa a incluir a variância de inicialização, que é parte
                        # honesta da incerteza de um modelo profundo.
                        seed=seed + fold,
                        pos_weight=(
                            float((y[fit_idx] == 0).sum() / max((y[fit_idx] == 1).sum(), 1))
                            if task == "classification"
                            else None
                        ),
                    )
                    stats = (
                        (float(y[fit_idx].mean()), float(y[fit_idx].std() or 1.0))
                        if task == "regression"
                        else (0.0, 1.0)
                    )

                    model = build_architecture(
                        architecture, cfg, vocab_size=len(vocabulary), fp_dim=fp_tensor.shape[1]
                    )
                    torch_device = torch.device(device if torch.cuda.is_available() else "cpu")

                    if architecture in {"gin", "dmpnn", "attentivefp", "schnet"}:
                        fit_pos = np.array([index_map[i] for i in fit_idx])
                        val_pos = np.array([index_map[i] for i in val_idx])
                        test_pos = np.array([index_map[i] for i in test_idx])
                        train_loader = _make_loader_graph(
                            graph_pool, fit_pos, batch_size=batch_size, shuffle=True
                        )
                        val_loader = _make_loader_graph(
                            graph_pool, val_pos, batch_size=batch_size, shuffle=False
                        )
                        test_loader = _make_loader_graph(
                            graph_pool, test_pos, batch_size=batch_size, shuffle=False
                        )

                        if architecture == "attentivefp":

                            def forward(  # noqa: ANN401
                                m: torch.nn.Module, b: Any, dev: torch.device = torch_device
                            ) -> torch.Tensor:
                                b = b.to(dev)
                                return m(b.x, b.edge_index, b.edge_attr, b.batch).squeeze(-1)

                        elif architecture == "schnet":

                            def forward(  # noqa: ANN401
                                m: torch.nn.Module, b: Any, dev: torch.device = torch_device
                            ) -> torch.Tensor:
                                b = b.to(dev)
                                return m(b.z, b.pos, b.batch).squeeze(-1)

                        else:

                            def forward(  # noqa: ANN401
                                m: torch.nn.Module, b: Any, dev: torch.device = torch_device
                            ) -> torch.Tensor:
                                return m(b.to(dev))

                        def extract(b: Any) -> torch.Tensor:  # noqa: ANN401
                            return b.y.view(-1)

                    elif architecture == "chemberta":
                        tensors = [tokenized["input_ids"], tokenized["attention_mask"]]  # type: ignore[index]
                        train_loader = _make_loaders_tensor(
                            tensors, y, fit_idx, batch_size=batch_size, shuffle=True
                        )
                        val_loader = _make_loaders_tensor(
                            tensors, y, val_idx, batch_size=batch_size, shuffle=False
                        )
                        test_loader = _make_loaders_tensor(
                            tensors, y, test_idx, batch_size=batch_size, shuffle=False
                        )

                        def forward(  # noqa: ANN401
                            m: torch.nn.Module, b: Any, dev: torch.device = torch_device
                        ) -> torch.Tensor:
                            return m(b[0].to(dev), b[1].to(dev))

                        def extract(b: Any) -> torch.Tensor:  # noqa: ANN401
                            return b[-1]

                    else:  # fp_mlp e smiles_cnn
                        tensors = [fp_tensor if architecture == "fp_mlp" else smiles_tensor]
                        train_loader = _make_loaders_tensor(
                            tensors, y, fit_idx, batch_size=batch_size, shuffle=True
                        )
                        val_loader = _make_loaders_tensor(
                            tensors, y, val_idx, batch_size=batch_size, shuffle=False
                        )
                        test_loader = _make_loaders_tensor(
                            tensors, y, test_idx, batch_size=batch_size, shuffle=False
                        )

                        def forward(  # noqa: ANN401
                            m: torch.nn.Module, b: Any, dev: torch.device = torch_device
                        ) -> torch.Tensor:
                            return m(b[0].to(dev))

                        def extract(b: Any) -> torch.Tensor:  # noqa: ANN401
                            return b[-1]

                    outcome = train_model(
                        model,
                        train_loader,
                        val_loader,
                        train_config,
                        forward=forward,
                        extract_target=extract,
                        target_stats=stats,
                    )
                    metrics, predictions, _ = evaluate_model(
                        outcome.model,
                        test_loader,
                        task=task,
                        device=device,
                        forward=forward,
                        extract_target=extract,
                        target_stats=stats,
                    )
                    fold_metrics.append(metrics)
                    oof[test_idx] = predictions[: len(test_idx)]
                    logger.info(
                        "  %s | %s | %s | fold %d/%d: %s (época %d, %.0f s)",
                        architecture,
                        task,
                        scheme,
                        fold,
                        n_folds,
                        ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()),
                        outcome.best_epoch,
                        outcome.seconds,
                    )
                    del model, outcome
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                frame = pd.DataFrame(fold_metrics)
                payload = {
                    "task": task,
                    "scheme": scheme,
                    "model": architecture,
                    "representation": f"deep_{architecture}",
                    "dimensionality": ARCHITECTURE_DIMENSIONALITY[architecture],
                    "family": "deep_learning",
                    "n_samples": int(len(valid)),
                    "outer_folds": n_folds,
                    "hyperparameter_search": "nenhuma (valores de referência do config.yaml)",
                    "seed": seed,
                    "fold_metrics": fold_metrics,
                    "mean": frame.mean().to_dict(),
                    "std": frame.std(ddof=1).to_dict(),
                    "oof_predictions": oof.tolist(),
                    "elapsed_seconds": round(time.perf_counter() - started, 1),
                }
                out_path.write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                primary = "roc_auc" if task == "classification" else "r2"
                logger.info(
                    "%s | %s | %s -> %s = %.4f ± %.4f (%.1f min)",
                    architecture,
                    task,
                    scheme,
                    primary,
                    payload["mean"].get(primary, float("nan")),
                    payload["std"].get(primary, float("nan")),
                    payload["elapsed_seconds"] / 60,
                )


if __name__ == "__main__":
    main()
