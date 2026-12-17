#!/bin/bash
# Local race test for jobs/e2_vasp.sbatch: two job copies x 4 workers on 40 directories, dummy executable instead of VASP.
# Cases: a lock file left by a dead job (no flock held), a directory held by a live flock, a finished directory,
# and an old-style directory lock.
set -u
E2=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d "${HOME}/e2_locktest.XXXX")
R=$T/root/C/S
for i in $(seq 1 40); do mkdir -p $R/d$i && touch $R/d$i/INCAR; done
echo "99999999 0 deadnode" > $R/d1/.lock       # left behind by a dead job: no flock is held, so it is reusable
touch $R/d3/DONE
mkdir $R/d4/.lock                              # pre-flock directory lock: never touched
cat > $T/fakevasp <<'EOF'
#!/bin/bash
echo "$WHO" >> ran_by; sleep 0.05; echo "General timing" > OUTCAR
EOF
chmod +x $T/fakevasp
sed -e 's|^source /lustre.*vasp-env.sh.*|VASP_BIN=$FAKE|' \
    -e 's|srun --exclusive -N1 -n1 -c7 --gpus=1 --gpu-bind=closest "${VASP_BIN}"|env WHO=${SLURM_JOB_ID}.${gpu} "${VASP_BIN}"|g' \
    -e 's|sha256sum "${VASP_BIN}"|sha256sum "${FAKE}"|' \
    -e 's|^for g in 0 1 2 3 4 5 6 7;|for g in 0 1 2 3;|' "$E2/jobs/e2_vasp.sbatch" > $T/job.sh
touch $R/d2/.lock
exec 9>>$R/d2/.lock; flock -n 9                # a live worker holds d2 for the whole test
(cd $T && for j in 777 778; do SLURM_JOB_ID=$j FAKE=$T/fakevasp DFT_ROOT=$T/root bash job.sh > out.$j 2>&1 & done; wait)
exec 9>&-
fail=0
dup=$(for d in $R/d*; do [[ -f $d/ran_by && $(wc -l < $d/ran_by) -gt 1 ]] && echo $d; done | wc -l)
echo "dirs run more than once: $dup"; [[ $dup -eq 0 ]] || fail=1
[[ -f $R/d1/ran_by ]] && echo "dead job's lock reused: yes" || { echo "dead job's lock reused: NO"; fail=1; }
[[ ! -f $R/d2/ran_by ]] && echo "live flock respected: yes" || { echo "live flock respected: NO"; fail=1; }
[[ ! -f $R/d3/ran_by ]] && echo "DONE dir skipped: yes" || { echo "DONE dir skipped: NO"; fail=1; }
[[ -d $R/d4/.lock && ! -f $R/d4/ran_by ]] && echo "old directory lock untouched: yes" || { echo "old directory lock untouched: NO"; fail=1; }
n=$(ls $R/*/DONE | wc -l); echo "DONE markers: $n (expect 37 run + 1 pre-existing)"; [[ $n -eq 38 ]] || fail=1
rm -rf "$T"
exit $fail
