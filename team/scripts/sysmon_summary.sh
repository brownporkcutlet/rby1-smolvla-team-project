#!/usr/bin/env bash
# Peak numbers of a sysmon csv:  sysmon_summary.sh <csv>
awk -F, 'NR>1{ if(min==""||$2<min)min=$2; if($3>mu)mu=$3; if($4>sw)sw=$4; if($5+0>g)g=$5+0; if($6>r)r=$6; n++ }
END{ printf "samples %d | min MemAvailable %.1f GB | max RAM used %.1f GB | max swap used %.1f GB | max GPU used %d MiB (%.2f GB) | max single-process RSS %.1f GB\n", n, min/1024, mu/1024, sw/1024, g, g/1024, r/1024 }' "$1"
