#!/bin/zsh
# Every run, one after another. Skips runs that already have a result file.
source .venv/bin/activate
go() { local f="results/$1_$2_s$3.json"; [[ -f $f ]] || python organ.py $1 $2 --seed $3 > "logs/organ_$1_${2//[:+]/_}_s$3.log" 2>&1 || echo "FAILED $1 $2 $3"; }
go qwen4 donor 0
go noise donor 0
go qwen4 random 0
go qwen4_embed donor 0
for s in 1 2; do go qwen4 donor $s; go noise donor $s; go qwen4 random $s; done
go noise random 0
go qwen4 only:reader 0
for s in 1 2; do go qwen4_embed donor $s; go smol donor $s; done
echo all done
