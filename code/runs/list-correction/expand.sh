#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
for split in train dev test;do bash runs/list-correction/run.sh search expanded "$split";done
