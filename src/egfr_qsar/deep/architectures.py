"""Arquiteturas de aprendizado profundo comparadas no trabalho.

Seis famílias, escolhidas para cobrir o mesmo eixo de dimensionalidade das
representações clássicas — o objetivo é responder se um modelo profundo que aprende a
representação supera um modelo clássico sobre uma representação fixa, e em qual
dimensionalidade isso acontece.

============  ============  =======================================================
Arquitetura   Dimensão      O que aprende
============  ============  =======================================================
``FPMLP``     fingerprint   Nada sobre a molécula: recebe o ECFP4 pronto. É o
                            controle que separa "profundidade ajuda" de "aprender a
                            representação ajuda".
``SmilesCNN`` 1D            Padrões locais de subcadeia no SMILES, por convolução
                            com janelas de tamanhos diferentes.
``ChemBERTa`` 1D            Representação pré-treinada em milhões de SMILES do ZINC,
                            ajustada para a tarefa.
``GIN``       2D            Agregação de vizinhança em grafo, com o poder
                            discriminativo do teste de Weisfeiler-Lehman.
``DMPNN``     2D            Mensagens em arestas direcionadas, evitando que a
                            mensagem volte pela aresta de onde veio.
``SchNet``    3D            Interações contínuas em função da distância
                            interatômica, a partir das coordenadas.
============  ============  =======================================================

O ``AttentiveFP`` entra pelo PyTorch Geometric quando se quer atribuição atômica; o
``SchNet`` idem. As demais são implementadas aqui para que a cabeça de predição, a
normalização e o tratamento de tarefa sejam idênticos entre arquiteturas — sem isso,
parte da diferença medida seria diferença de andaime, não de arquitetura.
"""

from __future__ import annotations

import torch
from torch import nn

from egfr_qsar.deep.datasets import ATOM_FEATURE_DIM, BOND_FEATURE_DIM

__all__ = [
    "FPMLP",
    "SmilesCNN",
    "GIN",
    "DMPNN",
    "build_attentivefp",
    "DenseRadiusGraph",
    "build_schnet",
    "ChemBERTaRegressor",
]


class FPMLP(nn.Module):
    """Perceptron multicamadas sobre um vetor de fingerprint.

    Parameters
    ----------
    input_dim : int
        Número de bits da fingerprint.
    hidden : tuple[int, ...], optional
        Larguras das camadas ocultas.
    dropout : float, optional
        Taxa de descarte entre camadas.
    """

    def __init__(
        self,
        input_dim: int,
        hidden: tuple[int, ...] = (1024, 512, 128),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_dim
        for width in hidden:
            layers += [
                nn.Linear(previous, width),
                nn.BatchNorm1d(width),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            previous = width
        layers.append(nn.Linear(previous, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Propaga o lote e devolve o logito/valor previsto."""
        return self.network(x).squeeze(-1)


class SmilesCNN(nn.Module):
    """Rede convolucional unidimensional sobre SMILES tokenizado.

    Convoluções com janelas de tamanhos diferentes capturam motivos de comprimentos
    diferentes — um anel aromático ocupa poucos tokens, uma cadeia lateral ocupa muitos.
    O agrupamento é por máximo global, o que torna a saída independente do comprimento.

    Parameters
    ----------
    vocab_size : int
        Tamanho do vocabulário de tokens.
    embed_dim : int, optional
        Dimensão da representação de token.
    channels : tuple[int, ...], optional
        Canais de saída de cada convolução.
    kernel_sizes : tuple[int, ...], optional
        Larguras das janelas. Deve ter o mesmo comprimento de ``channels``.
    dropout : float, optional
        Taxa de descarte antes da cabeça.

    Raises
    ------
    ValueError
        Se ``channels`` e ``kernel_sizes`` tiverem comprimentos diferentes.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        channels: tuple[int, ...] = (128, 128, 128),
        kernel_sizes: tuple[int, ...] = (3, 5, 7),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if len(channels) != len(kernel_sizes):
            raise ValueError("channels e kernel_sizes devem ter o mesmo comprimento.")
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convolutions = nn.ModuleList(
            nn.Conv1d(embed_dim, out_channels, kernel_size, padding=kernel_size // 2)
            for out_channels, kernel_size in zip(channels, kernel_sizes, strict=True)
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(sum(channels), 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Propaga um lote de sequências de índices de token."""
        embedded = self.embedding(x).transpose(1, 2)  # (lote, canais, comprimento)
        pooled = [torch.relu(conv(embedded)).max(dim=2).values for conv in self.convolutions]
        return self.head(self.dropout(torch.cat(pooled, dim=1))).squeeze(-1)


class GIN(nn.Module):
    """Graph Isomorphism Network com agrupamento global.

    Parameters
    ----------
    hidden : int, optional
        Dimensão das representações de nó.
    layers : int, optional
        Número de rodadas de passagem de mensagem.
    dropout : float, optional
        Taxa de descarte na cabeça.
    pooling : str, optional
        ``mean``, ``sum`` ou ``max``.
    """

    def __init__(
        self,
        hidden: int = 256,
        layers: int = 4,
        dropout: float = 0.1,
        pooling: str = "mean",
    ) -> None:
        super().__init__()
        from torch_geometric.nn import GINConv, global_add_pool, global_max_pool, global_mean_pool

        self.convolutions = nn.ModuleList()
        self.norms = nn.ModuleList()
        previous = ATOM_FEATURE_DIM
        for _ in range(layers):
            mlp = nn.Sequential(nn.Linear(previous, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            self.convolutions.append(GINConv(mlp, train_eps=True))
            self.norms.append(nn.BatchNorm1d(hidden))
            previous = hidden
        self.pool = {"mean": global_mean_pool, "sum": global_add_pool, "max": global_max_pool}[
            pooling
        ]
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, data: object) -> torch.Tensor:
        """Propaga um lote de grafos moleculares."""
        x, edge_index, batch = data.x, data.edge_index, data.batch  # type: ignore[attr-defined]
        for convolution, norm in zip(self.convolutions, self.norms, strict=True):
            x = torch.relu(norm(convolution(x, edge_index)))
        return self.head(self.pool(x, batch)).squeeze(-1)


class DMPNN(nn.Module):
    """Rede de passagem de mensagens direcionada por aresta (Yang et al., 2019).

    A diferença em relação a uma rede centrada em nó é sutil e importante: a mensagem
    trafega em arestas **direcionadas**, e a atualização da aresta ``u→v`` exclui a
    mensagem que chegou pela aresta reversa ``v→u``. Isso evita que a informação volte
    imediatamente por onde veio — o "eco" que, em grafos pequenos e cíclicos como os de
    moléculas, satura as representações em poucas iterações.

    Parameters
    ----------
    hidden : int, optional
        Dimensão da mensagem de aresta.
    depth : int, optional
        Número de iterações de passagem de mensagem.
    dropout : float, optional
        Taxa de descarte.
    ffn_hidden : int, optional
        Largura da rede de leitura.
    ffn_layers : int, optional
        Camadas da rede de leitura.
    """

    def __init__(
        self,
        hidden: int = 300,
        depth: int = 3,
        dropout: float = 0.1,
        ffn_hidden: int = 300,
        ffn_layers: int = 2,
    ) -> None:
        super().__init__()
        self.depth = depth
        self.input_projection = nn.Linear(ATOM_FEATURE_DIM + BOND_FEATURE_DIM, hidden, bias=False)
        self.message_update = nn.Linear(hidden, hidden, bias=False)
        self.atom_update = nn.Linear(ATOM_FEATURE_DIM + hidden, hidden)
        self.dropout = nn.Dropout(dropout)

        head: list[nn.Module] = []
        previous = hidden
        for _ in range(max(ffn_layers - 1, 0)):
            head += [nn.Linear(previous, ffn_hidden), nn.ReLU(), nn.Dropout(dropout)]
            previous = ffn_hidden
        head.append(nn.Linear(previous, 1))
        self.head = nn.Sequential(*head)

    def forward(self, data: object) -> torch.Tensor:
        """Propaga um lote de grafos com arestas direcionadas."""
        from torch_geometric.nn import global_mean_pool
        from torch_geometric.utils import scatter

        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr  # type: ignore[attr-defined]
        batch = data.batch  # type: ignore[attr-defined]
        source, target = edge_index[0], edge_index[1]

        if source.numel() == 0:  # lote só com moléculas de um átomo
            atom_hidden = torch.relu(
                self.atom_update(
                    torch.cat([x, x.new_zeros(x.size(0), self.message_update.out_features)], dim=1)
                )
            )
            return self.head(global_mean_pool(atom_hidden, batch)).squeeze(-1)

        # A aresta reversa de `2k` é `2k+1`, porque mol_to_graph as insere em pares.
        reverse = torch.arange(source.size(0), device=source.device) ^ 1

        initial = torch.relu(self.input_projection(torch.cat([x[source], edge_attr], dim=1)))
        message = initial
        for _ in range(self.depth - 1):
            # Soma das mensagens que chegam ao nó de origem, menos a que veio de volta.
            incoming = scatter(message, target, dim=0, dim_size=x.size(0), reduce="sum")
            message = torch.relu(initial + self.message_update(incoming[source] - message[reverse]))
            message = self.dropout(message)

        atom_message = scatter(message, target, dim=0, dim_size=x.size(0), reduce="sum")
        atom_hidden = self.dropout(
            torch.relu(self.atom_update(torch.cat([x, atom_message], dim=1)))
        )
        return self.head(global_mean_pool(atom_hidden, batch)).squeeze(-1)


def build_attentivefp(
    hidden: int = 200, layers: int = 3, timesteps: int = 2, dropout: float = 0.2
) -> nn.Module:
    """Constrói o AttentiveFP do PyTorch Geometric com as dimensões deste projeto.

    O AttentiveFP produz pesos de atenção por átomo, que são a base da atribuição
    atômica usada na seção de interpretabilidade.
    """
    from torch_geometric.nn.models import AttentiveFP

    return AttentiveFP(
        in_channels=ATOM_FEATURE_DIM,
        hidden_channels=hidden,
        out_channels=1,
        edge_dim=BOND_FEATURE_DIM,
        num_layers=layers,
        num_timesteps=timesteps,
        dropout=dropout,
    )


class DenseRadiusGraph(nn.Module):
    """Grafo de raio calculado densamente, sem dependência compilada.

    O ``radius_graph`` do PyTorch Geometric passou a exigir ``pyg-lib``, que não tem roda
    para esta plataforma. Esta implementação devolve exatamente o mesmo grafo — os pares
    de átomos a menos de ``cutoff``, sem laços e sem cruzar a fronteira entre moléculas do
    lote — a partir da matriz densa de distâncias.

    A troca é viável porque as moléculas têm dezenas de átomos, não milhares: a matriz
    densa de um lote cabe folgadamente na memória, e o custo quadrático é irrelevante
    nessa escala. Para sistemas grandes — uma proteína inteira — a estrutura de vizinhança
    compilada seria necessária.

    Parameters
    ----------
    cutoff : float
        Raio de corte, em ångström.
    max_num_neighbors : int, optional
        Vizinhos por átomo, retidos por proximidade quando o corte devolve mais que isso.
    """

    def __init__(self, cutoff: float, max_num_neighbors: int = 32) -> None:
        super().__init__()
        self.cutoff = cutoff
        self.max_num_neighbors = max_num_neighbors

    def forward(self, pos: torch.Tensor, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Devolve ``(edge_index, edge_weight)`` para as posições dadas."""
        distances = torch.cdist(pos, pos)
        mesma_molecula = batch.unsqueeze(0) == batch.unsqueeze(1)
        sem_laco = ~torch.eye(pos.size(0), dtype=torch.bool, device=pos.device)
        dentro = (distances <= self.cutoff) & mesma_molecula & sem_laco

        if self.max_num_neighbors < pos.size(0):
            # Mantém os vizinhos mais próximos de cada átomo, como faz o `radius_graph`
            # quando o corte devolve mais vizinhos do que o limite.
            mascarado = distances.masked_fill(~dentro, float("inf"))
            k = min(self.max_num_neighbors, pos.size(0))
            _, indices = torch.topk(mascarado, k=k, dim=1, largest=False)
            retidos = torch.zeros_like(dentro)
            retidos.scatter_(1, indices, True)
            dentro = dentro & retidos

        origem, destino = dentro.nonzero(as_tuple=True)
        edge_index = torch.stack([origem, destino], dim=0)
        return edge_index, distances[origem, destino]


def build_schnet(
    hidden: int = 128, filters: int = 128, interactions: int = 4, cutoff: float = 10.0
) -> nn.Module:
    """Constrói o SchNet do PyTorch Geometric para regressão sobre coordenadas.

    O grafo de interação é substituído por :class:`DenseRadiusGraph`, que dispensa a
    extensão compilada sem mudar o resultado.
    """
    from torch_geometric.nn.models import SchNet

    return SchNet(
        hidden_channels=hidden,
        num_filters=filters,
        num_interactions=interactions,
        cutoff=cutoff,
        interaction_graph=DenseRadiusGraph(cutoff),
    )


class ChemBERTaRegressor(nn.Module):
    """Ajuste fino de um transformador pré-treinado em SMILES.

    O ChemBERTa foi pré-treinado por modelagem de linguagem mascarada sobre milhões de
    SMILES do ZINC. A cabeça de predição opera sobre a representação agregada da
    sequência.

    Parameters
    ----------
    checkpoint : str, optional
        Identificador do modelo pré-treinado.
    dropout : float, optional
        Descarte antes da cabeça linear.
    """

    def __init__(
        self, checkpoint: str = "seyonec/ChemBERTa-zinc-base-v1", dropout: float = 0.1
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(checkpoint)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Propaga um lote tokenizado pelo tokenizador do próprio ponto de partida."""
        output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Média mascarada sobre os tokens reais: mais estável que o token [CLS] em
        # ajuste fino com poucos milhares de exemplos.
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (output.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return self.head(self.dropout(pooled)).squeeze(-1)
