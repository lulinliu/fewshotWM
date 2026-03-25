START_PORT=${START_PORT:-29056}
MASTER_PORT=${MASTER_PORT:-29061}
PRETRAINED_ROOT=${PRETRAINED_ROOT:-""}

save_root='visualization/'
mkdir -p $save_root

extra_args=""
if [ -n "${PRETRAINED_ROOT}" ]; then
    extra_args="--pretrained-root ${PRETRAINED_ROOT}"
fi

python -m torch.distributed.run \
    --nproc_per_node 1 \
    --master_port $MASTER_PORT \
    wan_va/wan_va_server.py \
    --config-name robotwin \
    --port $START_PORT \
    --save_root $save_root \
    $extra_args

