#!/usr/bin/env bash
# Keeps markers/train_pending in place from the end of one training to the start of the next one (NAME), so the
# evaluation dispatcher does not start a second simulator in the gap. Ends when NAME's training has started or stopped.
M=~/vla_lab_runs/logs/markers; L=~/vla_lab_runs/logs; NAME=$1
until [[ -s $L/train_$NAME.log || -f $M/train_${NAME}_stopped ]]; do [[ -f $M/train_pending ]] || touch "$M/train_pending"; sleep 1; done
if [[ -f $M/train_${NAME}_stopped ]] && ! pgrep -f 'train_smolvl[a].py' > /dev/null; then mv "$M/train_pending" "$M/train_pending_released" 2>/dev/null; fi
