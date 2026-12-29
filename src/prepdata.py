import json, sys
from .data import prepare

if __name__ == "__main__":
    cfg = json.load(open(sys.argv[1]))
    d = cfg.get("data") or cfg.get("common", {}).get("data")
    prepare(d)
    print("PREP DONE")
