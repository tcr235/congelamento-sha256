"""Confere que edit_plan, edit_kind, _ngrams e corpus_bleu4 em comum.py são cópias literais das de codet5_refine.py,
e que o BLEU de comum.py coincide com o avaliador oficial em dados aleatórios."""
import ast, os, random, sys
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, ".."))
fonte_treino = sys.argv[1]
def funcoes(caminho):
    arv = ast.parse(open(caminho, encoding="utf-8").read())
    return {n.name: ast.dump(n) for n in arv.body if isinstance(n, ast.FunctionDef)}
a, b = funcoes(fonte_treino), funcoes(os.path.join(AQUI, "..", "comum.py"))
for nome in ("edit_plan", "edit_kind", "_ngrams", "corpus_bleu4"):
    assert a[nome] == b[nome], f"{nome} difere entre codet5_refine.py e comum.py"
print("cópias literais: ok")
from comum import corpus_bleu4
from bleu_oficial import compute_bleu
rng = random.Random(0)
for _ in range(50):
    refs = [[rng.choice("abcdefgh") for _ in range(rng.randint(1, 30))] for _ in range(40)]
    hyps = [[rng.choice("abcdefgh") for _ in range(rng.randint(0, 30))] for _ in range(40)]
    oficial = 100 * compute_bleu([[r] for r in refs], hyps, 4, True)[0]
    assert abs(corpus_bleu4(refs, hyps) - oficial) < 1e-9, (corpus_bleu4(refs, hyps), oficial)
print("BLEU igual ao avaliador oficial em 50 corpora aleatórios: ok")
