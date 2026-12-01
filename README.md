```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sh reproduce.sh
# Optional: regenerate and compare all 710 pairs (3,740 source solves).
sh reproduce.sh regenerate-ensembles
```
