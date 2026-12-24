set -eu
b=$HOME/research/distance/wp3
mkdir "$b/roads.lock"
python -u wp3/prepare.py
python -u wp3/preflight.py
python -u wp3/check_split.py
python -u wp3/construct.py
python -u wp3/variants.py
python -u wp3/hubbuild.py
python -u wp3/eval.py
