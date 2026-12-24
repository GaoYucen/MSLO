set -eu
for g in SYD DE LU FLA VT NH CT; do
 python -u commute20/budget14_mslo.py "$g"
done
