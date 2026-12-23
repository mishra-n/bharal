"""Copy the parts of an engine bundle that a run needs into bharal/zauto_bundle:  python tools/copy_engine.py /path/to/zauto_bundle

Research scripts, other methods and test configurations are left out, and paths of the machine it was made on are removed."""
import os
import re
import shutil
import sys

import yaml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE, OUT = os.path.abspath(sys.argv[1]), os.path.join(HERE, "bharal", "zauto_bundle")
MODULES = """__init__ automask candidates constants engine evidence extract flags2d frames frames2d grid instrument learn likelihood nets nnbins
rank resample second slit_io templates""".split()
PATHS = re.compile(r"/(?:data|home)/[\w./-]*?/(?=(?:templates_redrock|eigenspectra|data|benchmark)\b)")

frozen = yaml.safe_load(open(os.path.join(SOURCE, "zauto", "configs", "frozen.yaml")))
method, folder = frozen["method"], "models_%s%s" % (frozen["method"], frozen["model_tag"])
files = ["zauto/zauto/%s.py" % m for m in MODULES] + ["zauto/scripts/zauto_run.py", "zauto/scripts/zauto_learn.py"]
files += ["zauto/configs/frozen.yaml", "zauto/configs/slit.yaml", "zauto/configs/methods/%s.yaml" % method]
files += ["zauto/configs/instruments/%s.yaml" % name for name in ("IMACS_150l", "IMACS_200l", "LDSS3")]
for d in ("data/models", "data/" + folder, "eigenspectra", "templates_redrock"):
    files += ["%s/%s" % (d, name) for name in sorted(os.listdir(os.path.join(SOURCE, d))) if not name.startswith(".")]

keep = {name: open(os.path.join(OUT, name)).read() for name in ("README.md", "LICENSE_redrock_templates.md") if os.path.isfile(os.path.join(OUT, name))}
shutil.rmtree(OUT, ignore_errors=True)
for name in files:
    new = os.path.join(OUT, name)
    os.makedirs(os.path.dirname(new), exist_ok=True)
    if name.endswith((".py", ".yaml")):
        with open(os.path.join(SOURCE, name), encoding="utf-8") as f, open(new, "w", encoding="utf-8") as g:
            g.write("".join(t for t in PATHS.sub("", f.read()).splitlines(True) if not re.match(r"(benchmark|inventory):", t)))
    else:
        shutil.copyfile(os.path.join(SOURCE, name), new)
for name, words in keep.items():
    with open(os.path.join(OUT, name), "w") as f:
        f.write(words)
print("%d files, %.0f MB, method %s" % (len(files), sum(os.path.getsize(os.path.join(OUT, n)) for n in files) / 1e6, method))
