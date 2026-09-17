#!/usr/bin/env bash
# =============================================================================
# Instala, sem privilegios de root, o toolchain de docking em GPU no WSL2:
#   micromamba -> CUDA (nvcc + driver API) -> AutoDock-GPU (sm_120) -> AutoGrid4
#
# Alvo: NVIDIA RTX 5070 Laptop (compute capability 12.0 / Blackwell), WSL2 com
# Ubuntu 24.04. O driver da GPU vem do host Windows via /usr/lib/wsl/lib, entao
# nenhum driver e instalado aqui -- so o toolkit de compilacao.
#
# Decisoes que nao sao obvias e ja custaram uma recompilacao cada:
#   * GCC 13, nao 14. Os cabecalhos da libstdc++ do GCC 14 usam builtins que o
#     frontend do nvcc 12.9 desconhece (__is_nothrow_new_constructible).
#   * cuda-version fixada em TODOS os pacotes. Instalar cuda-driver-dev sem pin
#     arrasta o runtime para 13.x e desalinha do nvcc.
#   * Cabecalhos e bibliotecas ficam em targets/x86_64-linux/, nao em
#     include/ e lib/ diretos do prefixo.
#   * O "set -u" e evitado: o script de ativacao do cuda-nvcc le
#     NVCC_PREPEND_FLAGS sem default e abortaria a ativacao.
# =============================================================================
set -eo pipefail

PREFIX="${HOME}/alchemia-dock"
MAMBA_ROOT="${PREFIX}/micromamba"
ENV_NAME="adgpu"
BIN="${PREFIX}/bin"
CUDA_VER="12.9"
SM_TARGET="120"          # compute capability da RTX 5070 (Blackwell)
NUMWI="128"              # work-items por bloco; 128 e o padrao recomendado
FORCE_RECREATE="${FORCE_RECREATE:-0}"

mkdir -p "${BIN}" "${PREFIX}/src"

echo "=== [1/5] micromamba ==="
if [ ! -x "${BIN}/micromamba" ]; then
  curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest \
    | tar -xvj -C "${PREFIX}" bin/micromamba
fi
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT}"
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
eval "$("${BIN}/micromamba" shell hook -s posix)"

echo "=== [2/5] ambiente CUDA ${CUDA_VER} + GCC 13 ==="
if [ "${FORCE_RECREATE}" = "1" ]; then
  micromamba env remove -y -n "${ENV_NAME}" 2>/dev/null || true
fi
if ! micromamba env list | grep -qE "^\s*${ENV_NAME}\s"; then
  micromamba create -y -n "${ENV_NAME}" -c conda-forge \
    "cuda-version=${CUDA_VER}" \
    "cuda-nvcc=${CUDA_VER}.*" \
    "cuda-cudart-dev=${CUDA_VER}.*" \
    "cuda-driver-dev=${CUDA_VER}.*" \
    "cuda-cccl=${CUDA_VER}.*" \
    make cmake "gcc_linux-64=13.*" "gxx_linux-64=13.*"
fi
micromamba activate "${ENV_NAME}"

export CUDA_HOME="${CONDA_PREFIX}"
export CXX="${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-g++"
export NVCC_PREPEND_FLAGS="-ccbin ${CXX}"

# O layout do conda-forge coloca cabecalhos/libs sob targets/<arch>/.
CUDA_TARGET="${CONDA_PREFIX}/targets/x86_64-linux"
export GPU_INCLUDE_PATH="${CUDA_TARGET}/include"
export GPU_LIBRARY_PATH="${CUDA_TARGET}/lib"
# libcuda.so real vem do driver do Windows (interop do WSL); o stub do conda
# serve para linkar, o do WSL para executar. Os dois entram no caminho.
export LIBRARY_PATH="${CUDA_TARGET}/lib/stubs:/usr/lib/wsl/lib:${GPU_LIBRARY_PATH}:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${GPU_LIBRARY_PATH}:${LD_LIBRARY_PATH:-}"

echo "nvcc:    $(nvcc --version | tail -1)"
echo "cuda.h:  $(ls "${GPU_INCLUDE_PATH}/cuda.h")"
echo "libcuda: $(ls "${CUDA_TARGET}/lib/stubs/libcuda.so")"

echo "=== [3/5] AutoDock-GPU (sm_${SM_TARGET}) ==="
cd "${PREFIX}/src"
[ -d AutoDock-GPU ] || git clone --depth 1 https://github.com/ccsb-scripps/AutoDock-GPU.git
cd AutoDock-GPU
make clean >/dev/null 2>&1 || true
make DEVICE=CUDA NUMWI="${NUMWI}" TARGETS="${SM_TARGET}" 2>&1 | tail -20
cp -f "bin/autodock_gpu_${NUMWI}wi" "${BIN}/"

echo "=== [4/5] AutoGrid4 ==="
cd "${PREFIX}/src"
if [ ! -x "${BIN}/autogrid4" ]; then
  if micromamba install -y -n "${ENV_NAME}" -c bioconda -c conda-forge autogrid >/dev/null 2>&1; then
    cp -f "${MAMBA_ROOT}/envs/${ENV_NAME}/bin/autogrid4" "${BIN}/"
  else
    curl -fsSLO https://autodock.scripps.edu/wp-content/uploads/sites/56/2021/10/autodocksuite-4.2.6-x86_64Linux2.tar
    tar -xf autodocksuite-4.2.6-x86_64Linux2.tar
    find . -name 'autogrid4' -type f -exec cp -f {} "${BIN}/" \;
    chmod +x "${BIN}/autogrid4"
  fi
fi

echo "=== [5/5] verificacao ==="
"${BIN}/autodock_gpu_${NUMWI}wi" 2>&1 | head -8 || true
"${BIN}/autogrid4" --version 2>&1 | head -3 || true
ls -la "${BIN}"
echo "SETUP_OK"
