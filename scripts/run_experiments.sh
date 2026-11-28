#!/usr/bin/env bash
# All training runs behind the numbers in the README.
# On my machine (2 CPU cores, no GPU) the whole thing takes a bit under 2 hours
# with the queues running side by side, one thread each.
#
#   bash scripts/run_experiments.sh
set -e
C=configs/base.yaml
E=12

queue_a() {
  python -m satclass.train --config $C --threads 1 --epochs $E --name main_resnet-se_d4plus
  python -m satclass.train --config $C --threads 1 --epochs $E --aug none --name abl_aug_none
  python -m satclass.train --config $C --threads 1 --epochs $E --aug d4   --name abl_aug_d4
  # label efficiency: same model, fewer labels, more epochs so the number of
  # optimizer steps doesn't collapse completely
  python -m satclass.train --config $C --threads 1 --train_frac 0.01 --epochs 100 --name lab_frac0.01
  python -m satclass.train --config $C --threads 1 --train_frac 0.05 --epochs 50  --name lab_frac0.05
  python -m satclass.train --config $C --threads 1 --train_frac 0.25 --epochs 24  --name lab_frac0.25
}

queue_b() {
  python -m satclass.train --config $C --threads 1 --epochs $E --model resnet    --name abl_model_resnet_noSE
  python -m satclass.train --config $C --threads 1 --epochs $E --model simplecnn --name abl_model_simplecnn
  python -m satclass.train --config $C --threads 1 --epochs $E --rgb_indices true --name abl_rgb_indices
}

queue_c() {
  # corruption-aware training; haze/jpeg/downsample stay unseen
  python -m satclass.train --config $C --threads 1 --epochs $E --aug robust --name robust_resnet-se
}

mkdir -p runs
queue_a > runs/queue_a.log 2>&1 &
queue_b > runs/queue_b.log 2>&1 &
queue_c > runs/queue_c.log 2>&1 &
wait
echo done
