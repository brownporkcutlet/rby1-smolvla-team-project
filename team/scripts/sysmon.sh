#!/usr/bin/env bash
# Log system RAM / swap / GPU memory / disk every N seconds:  sysmon.sh <out.csv> [seconds]
OUT="$1"; N="${2:-5}"
echo "time,mem_avail_mb,mem_used_mb,swap_used_mb,gpu_used_mib,top_rss_mb,disk_free_gb" > "$OUT"
while true; do
  read -r avail total sfree stotal < <(awk '/MemAvailable/{a=$2}/MemTotal/{t=$2}/SwapFree/{sf=$2}/SwapTotal/{st=$2}END{print a,t,sf,st}' /proc/meminfo)
  gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
  rss=$(ps -eo rss= --sort=-rss | head -1)
  disk=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9)
  echo "$(date '+%F %T'),$((avail/1024)),$(((total-avail)/1024)),$(((stotal-sfree)/1024)),${gpu:-NA},$((rss/1024)),$disk" >> "$OUT"
  sleep "$N"
done
