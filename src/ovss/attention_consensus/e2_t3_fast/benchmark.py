"""CUDA microbenchmark of only the patch scoring step, excluding setup."""
import statistics
import torch
from .selftest import fake_model
from .scorer import Scorer
from ..e2_t3.dense_mapping import DenseScorer


def measure(scorer, x):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    result = scorer.score(x)
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.cuda.get_device_name(), torch.__version__)
    model = fake_model()
    model.state["bridge"] = torch.linalg.qr(torch.randn(768, 768))[0]
    for classes in (20, 171):
        p = {t: torch.randn(classes, 768) for t in model.state["text"]["order"]}
        ref = DenseScorer(model, p, "cuda")
        sc = Scorer(model, p, "cuda", "fast")
        x = torch.randn(4, 1024, 768, device="cuda")
        for _ in range(3):
            measure(ref, x)
            measure(sc, x)
        samples = [(measure(ref, x), measure(sc, x)) for _ in range(12)]
        a, b = map(statistics.median, zip(*samples))
        print(classes, "classes", sc.mode, "max score error", sc.error,
              "ms reference vs candidate", a, b, "speedup", a/b)


if __name__ == "__main__":
    main()
