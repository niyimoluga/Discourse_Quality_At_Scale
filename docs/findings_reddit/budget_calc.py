#!/usr/bin/env python3
"""
budget_calc.py — wall-clock estimator for the fp32 Task A runs.

Get --sec_per_step from a timed smoke test (e.g. 100 steps after warmup).

Examples
--------
# Bluesky, 5 labellers, 4 GPUs, 1 job/GPU
python budget_calc.py --sec_per_step 0.45 --train_size 359570 --jobs 5 --gpus 4 --jobs_per_gpu 1

# Reddit
python budget_calc.py --sec_per_step 0.45 --train_size 56976 --jobs 5 --gpus 4 --jobs_per_gpu 1
"""
import argparse
import math

ap = argparse.ArgumentParser()
ap.add_argument("--sec_per_step", type=float, required=True, help="measured, after warmup")
ap.add_argument("--train_size", type=int, required=True, help="number of training examples")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--eval_overhead", type=float, default=0.08,
                help="fraction added for validation passes + checkpoint saving")
ap.add_argument("--jobs", type=int, default=5, help="number of models to train")
ap.add_argument("--gpus", type=int, default=1)
ap.add_argument("--jobs_per_gpu", type=int, default=1)
a = ap.parse_args()

steps_per_epoch = math.ceil(a.train_size / a.batch)
steps = steps_per_epoch * a.epochs
hours_per_job = steps * a.sec_per_step * (1 + a.eval_overhead) / 3600
total_serial = hours_per_job * a.jobs
slots = a.gpus * a.jobs_per_gpu
waves = math.ceil(a.jobs / slots)
wall_ideal = total_serial / slots
wall_waves = waves * hours_per_job

print(f"steps / epoch        : {steps_per_epoch:,}")
print(f"steps / job          : {steps:,}")
print(f"seconds / step       : {a.sec_per_step}")
print(f"hours / job          : {hours_per_job:.2f} h")
print(f"jobs                 : {a.jobs}")
print(f"total serial         : {total_serial:.1f} h ({total_serial/24:.1f} d)")
print(f"parallel slots       : {slots}")
print(f"waves (jobs/slots)   : {waves}")
print(f"wall (realistic)     : {wall_waves:.1f} h ({wall_waves/24:.1f} d)  <-- use this")
print(f"wall (ideal packing) : {wall_ideal:.1f} h ({wall_ideal/24:.1f} d)")
