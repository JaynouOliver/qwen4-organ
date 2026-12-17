#!/bin/zsh
# Every run, one after another. Skips runs that already have a result file.  usage: run_all.sh [first|rest]
source .venv/bin/activate
go() { local c=$2; [[ -n $4 ]] && c=$2_${4#--}; local f="results/$1_${c}_s$3.json"
  [[ -f $f ]] || python organ.py $1 $2 --seed $3 $4 > "logs/organ_$1_${c//[:+]/_}_s$3.log" 2>&1 || echo "FAILED $1 $c $3"; }
if [[ $1 == first ]]; then
  go qwen4 donor 0 --rules
  go noise_order donor 0
  go smol donor 0 --rules
  go noise_order donor 0 --rules
elif [[ $1 == main ]]; then
  go qwen4 donor 0
  go qwen4 donor 0 --big
  go qwen4 random 0
  go qwen4 donor 0 --rules
  go noise_order donor 0 --big
  go smol donor 0 --big
  for s in 1 2; do go qwen4 donor $s; go qwen4 donor $s --big; go qwen4 random $s; done
  for s in 1 2; do go noise_order donor $s; go noise_order donor $s --big; go smol donor $s; go smol donor $s --big; done
else
  go noise_order train 0
  for s in 1 2; do go noise donor $s; go smol random $s; go qwen4 donor $s --rules; done
  go qwen4_embed donor 0
  go qwen4 only:reader 0
  go noise_order random 0
fi
echo all done
