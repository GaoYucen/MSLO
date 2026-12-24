set -eu
for g in DE LU; do
 for seed in 20271 20272 20273; do
 python -u commute20/full_stability.py "$g" "$seed"
 done
done
