set -eu
for script in prepare preflight check_split construct variants hubbuild eval; do
 echo "FL $script"; date
 python -u "scale27/FL/$script.py"
done
