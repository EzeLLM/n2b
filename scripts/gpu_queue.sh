#!/bin/bash
# Self-recovering GPU job queue.
#   experiments/queue.txt   one shell command per line (append at any time; '#' lines are ignored)
#   experiments/queue.done  commands that finished with exit code 0
#   experiments/queue.fail  one line per failed attempt
#   experiments/queue.log   everything the jobs print, plus a heartbeat line per minute while idle
# A failed command is retried (trainers resume from checkpoints, finished runs are skipped); after 3 failures the
# queue moves on to the next command, so one broken job never leaves the GPU idle while other work is waiting.
# Run it under scripts/supervise_gpu.sh, which restarts the queue itself if it dies.
main() {
  cd "$(dirname "$0")/.."
  Q=experiments/queue.txt; D=experiments/queue.done; F=experiments/queue.fail
  touch $Q $D $F
  while true; do
    job=""
    while IFS= read -r line; do
      [ -z "$line" ] && continue
      case "$line" in \#*) continue ;; esac
      grep -qxF -- "$line" $D && continue
      [ "$(grep -cxF -- "$line" $F)" -ge 3 ] && continue
      job=$line; break
    done < $Q
    if [ -z "$job" ]; then echo "queue idle $(date '+%a %H:%M:%S')"; sleep 60; continue; fi
    echo "=== queue start $(date '+%a %H:%M:%S'): $job"
    bash -c "$job"; rc=$?
    if [ $rc -eq 0 ]; then echo "$job" >> $D; echo "=== queue done  $(date '+%a %H:%M:%S'): $job"
    else echo "$job" >> $F; echo "=== queue FAILED (exit $rc, attempt $(grep -cxF -- "$job" $F) of 3) $(date '+%a %H:%M:%S'): $job"; sleep 20; fi
  done
}
main "$@"
