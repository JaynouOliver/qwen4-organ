#!/bin/zsh
# Every run, one after another. Skips runs that already have a result file.  usage: run_all.sh [first|rest]
source .venv/bin/activate
go() { local c=$2; [[ -n $4 ]] && c=$2_rules; local f="results/$1_${c}_s$3.json"
  [[ -f $f ]] || python organ.py $1 $2 --seed $3 $4 > "logs/organ_$1_${c//[:+]/_}_s$3.log" 2>&1 || echo "FAILED $1 $c $3"; }
if [[ $1 == first ]]; then
  go qwen4 donor 0 --rules
  go noise_order donor 0
  go smol donor 0 --rules
  go noise_order donor 0 --rules
else
  for s in 1 2; do go qwen4 donor $s; go qwen4 random $s; go qwen4 donor $s --rules; go noise_order donor $s; done
  for s in 1 2; do go noise donor $s; go smol donor $s; go smol donor $s --rules; go noise_order donor $s --rules; go smol random $s; done
  go qwen4_embed donor 0
  go qwen4 only:reader 0
fi
echo all done
