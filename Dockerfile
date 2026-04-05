#sudo docker run -d --name xsy-b2txt --shm-size=8g --gpus all -v /data/xusiyuan/nejm-brain-to-text-main/:/workspace b2txt:v1 tail -f /dev/null
#redis-server --daemonize yes
# FROM swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/nvidia/cuda:12.6.0-cudnn-devel-ubuntu24.04
FROM swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/nvidia/cuda:12.6.0-cudnn-runtime-ubuntu22.04

# ---------- System setup ----------
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y \
    curl wget git vim bzip2 ca-certificates \
    libglib2.0-0 libxext6 libsm6 libxrender1 \
    gcc build-essential cmake && \
    rm -rf /var/lib/apt/lists/*

# ---------- Install Miniconda ----------
ENV CONDA_DIR=/opt/conda
RUN wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh && \
    bash /tmp/miniconda.sh -b -p $CONDA_DIR && \
    rm /tmp/miniconda.sh
ENV PATH=$CONDA_DIR/bin:$PATH

# ---------- Install Mamba for faster env setup ----------
RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r && \
    conda install -n base -c conda-forge mamba -y && \
    conda clean -afy


RUN mamba create -n b2txt25 -y python=3.10 && conda clean -afy

# Switch default shell to use conda environment for all following RUN commands
SHELL ["conda", "run", "-n", "b2txt25", "/bin/bash", "-c"]

# ---------- Install pip mirror ----------
RUN mkdir -p /root/.pip && \
    echo "[global]\nindex-url = https://pypi.tuna.tsinghua.edu.cn/simple" > /root/.pip/pip.conf

# # ---------- Install PyTorch CUDA 12.6 (pip) ----------
RUN pip install torch torchvision torchaudio \
    --index-url https://mirrors.nju.edu.cn/pytorch/whl/cu126
# ---------- Install dependencies ----------
# Use conda run to ensure installation inside env
RUN conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main && \
    conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r && \
    conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/pytorch && \
    conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge && \
    conda config --set show_channel_urls yes

RUN pip install --upgrade pip setuptools wheel

RUN pip install \
      redis==5.2.1 \
      jupyter==1.1.1 \
      numpy==2.1.2 \
      pandas==2.3.0 \
      matplotlib==3.9.2 \
      scipy==1.14.1 \
      scikit-learn==1.6.1 \
      tqdm==4.67.1 \
      g2p_en==2.1.0 \
      h5py==3.13.0 \
      omegaconf==2.3.0 \
      editdistance==0.8.1 \
      huggingface-hub==0.33.1 \
      transformers==4.53.0 \
    #   tokenizers==0.20.3 \
      accelerate==1.8.1 \
      bitsandbytes==0.46.0


# Optional: install your local package (-e .)
# COPY . /workspace
# WORKDIR /workspace
# RUN pip install -e .

# ---------- Default shell with activated environment ----------
SHELL ["bash", "--login", "-c"]
CMD ["bash", "-c", "source activate b2txt25 && exec bash"]