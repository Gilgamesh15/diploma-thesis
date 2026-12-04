from src.eval.base import Evaluation
from src.eval.diversity import Diversity
from src.eval.evalplus_run import Evalplus
from src.eval.ifeval import IFEval
from src.eval.perplexity import Perplexity

EVALUATIONS: dict[str, Evaluation] = {
    e.name: e
    for e in (
        Perplexity(),
        Diversity(),
        IFEval(),
        Evalplus("humaneval"),
        Evalplus("mbpp"),
    )
}
