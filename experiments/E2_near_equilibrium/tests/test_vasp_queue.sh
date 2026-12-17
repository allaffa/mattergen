#!/bin/bash
# Local race test for jobs/e2_vasp.sbatch: two job copies x 4 workers, dummy executable instead of VASP.
set -u
E2=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d "${HOME}/e2_locktest.XXXX")
R=$T/root/C/S
for i in $(seq 1 40); do mkdir -p $R/d$i && touch $R/d$i/INCAR; done
echo 99999999 > $R/d1/.lock       # lock of a job that is no longer running
echo 778 > $R/d2/.lock                                  # claim of a running job (778 is in the fake squeue)
touch $R/d3/DONE
cat > $T/fakevasp <<'EOF'
#!/bin/bash
echo "$WHO" >> ran_by; sleep 0.05; echo "General timing" > OUTCAR
EOF
chmod +x $T/fakevasp
sed -e 's|^source /lustre.*vasp-env.sh.*|VASP_BIN=$FAKE|' \
    -e 's|srun --exclusive -N1 -n1 -c7 --gpus=1 --gpu-bind=closest "${VASP_BIN}"|env WHO=${SLURM_JOB_ID}.${gpu} "${VASP_BIN}"|g' \
    -e 's|sha256sum "${VASP_BIN}"|sha256sum "${FAKE}"|' \
    -e 's|^for g in 0 1 2 3 4 5 6 7;|for g in 0 1 2 3;|' \
    -e 's|squeue -u "$USER" -h -o %i|printf "777\\n778\\n"|' "$E2/jobs/e2_vasp.sbatch" > $T/job.sh
(cd $T && for j in 777 778; do SLURM_JOB_ID=$j FAKE=$T/fakevasp DFT_ROOT=$T/root bash job.sh > out.$j 2>&1 & done; wait)
fail=0
dup=$(for d in $R/d*; do [[ -f $d/ran_by && $(wc -l < $d/ran_by) -gt 1 ]] && echo $d; done | wc -l)
echo "dirs run more than once: $dup"; [[ $dup -eq 0 ]] || fail=1
[[ -f $R/d1/ran_by ]] && echo "stale lock cleared and run: yes" || { echo "stale lock cleared and run: NO"; fail=1; }
[[ -f $R/d2/.lock && ! -f $R/d2/ran_by ]] && echo "live claim kept and skipped: yes" || { echo "live claim kept and skipped: NO"; fail=1; }
[[ ! -f $R/d3/ran_by ]] && echo "DONE dir skipped: yes" || { echo "DONE dir skipped: NO"; fail=1; }
n=$(ls $R/*/DONE | wc -l); echo "DONE markers: $n (expect 38 run + 1 pre-existing)"; [[ $n -eq 39 ]] || fail=1
left=$(ls -d $R/*/.lock.* 2>/dev/null | wc -l); echo "leftover temp locks: $left"; [[ $left -eq 0 ]] || fail=1
rm -rf "$T"
exit $fail
