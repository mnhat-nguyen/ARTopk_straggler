# =============================================================================
# Dockerfile  --  ARTopK ResNet101/CIFAR-10 with comm straggler injection
# =============================================================================
# Build:
#   docker build -t artopk_cifar10:latest .
#
# Run on each node (substitute NODE_RANK and MASTER_ADDR):
#   docker run --gpus all --network host --cap-add NET_ADMIN \
#       -e NODE_RANK=0 \
#       -e MASTER_ADDR=192.168.0.11 \
#       -e MASTER_PORT=20015 \
#       -e MODE=straggler \
#       -v /path/to/data:/app/data_cache \
#       -v /path/to/results:/app/results \
#       artopk_cifar10:latest
# =============================================================================
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /app

RUN pip install --no-cache-dir torchvision numpy prettytable

COPY straggler_injector.py config.py train_artopk.py ./
COPY flexible_compression/ flexible_compression/

COPY entrypoint.sh .
RUN chmod +x entrypoint.sh

ENTRYPOINT ["./entrypoint.sh"]
