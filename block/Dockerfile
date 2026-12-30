# Edge Impulse's custom ML block base: Ubuntu 24.04, Python 3.12, CUDA.
FROM edge-impulse-pub-ml-block-base.dockermirror.stablebuild.com/public.ecr.aws/g7a8t7v6/ei-custom-ml-block-base:v1.95.10

WORKDIR /app

# Same pinned torch set as edgeimpulse/example-custom-ml-block-pytorch, plus torchvision.
# --no-deps: the file pins the full runtime set; letting torch resolve pulls the larger
# CUDA wheel stack.
COPY requirements_torch_2.13.0_cuda.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip3 install --break-system-packages --no-deps -r requirements_torch_2.13.0_cuda.txt

# libreyolo's dependencies, then libreyolo with --no-deps, so pip doesn't add the CUDA wheels
# the torch pins leave out (see requirements.txt). The check fails the build if one got in:
# torch must use the base image's cuDNN, cuBLAS and friends, and only those.
COPY requirements.txt requirements_libreyolo.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip3 install --break-system-packages -r requirements.txt && \
    pip3 install --break-system-packages --no-deps -r requirements_libreyolo.txt
RUN if pip3 list 2>/dev/null | grep -i -E '^nvidia-(cudnn|cublas|cufft|curand|cusolver|cusparse|nvjitlink|cuda-nvrtc|cuda-runtime)-cu12 '; then \
        echo "CUDA library wheels above duplicate the base image's libraries; install their dependent with --no-deps" && exit 1; \
    fi

# onnx2tf + TensorFlow pin other numpy / onnx / opencv versions than libreyolo, so they get
# their own directory. train.py runs the conversion as a separate process with this on
# PYTHONPATH (ly26_ei/convert.py imports neither torch nor libreyolo).
COPY requirements_convert.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip3 install --break-system-packages --ignore-installed --target /opt/convert -r requirements_convert.txt
ENV LY26_CONVERT_PYTHONPATH=/opt/convert

# Training has no network access, so the 18 pretrained checkpoints are part of the image.
COPY scripts/fetch_weights.py scripts/
RUN python3 scripts/fetch_weights.py /app/weights
ENV LY26_WEIGHTS_DIR=/app/weights

COPY ly26_ei ./ly26_ei
COPY labels ./labels
COPY train.py ./

ENTRYPOINT ["python3", "-u", "train.py"]
