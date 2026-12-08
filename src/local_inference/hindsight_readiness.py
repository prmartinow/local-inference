"""Wait for the loaded retrieval and decision checkpoints at service startup."""
import os
from time import monotonic, sleep

if __package__:
    from .memory_status import DECISION_REVISION, read_status, retrieval_state
else:
    from memory_status import DECISION_REVISION, read_status, retrieval_state


if __name__ == "__main__":
    deadline = monotonic() + 100
    while monotonic() < deadline:
        port = int(os.getenv("LOCAL_INFERENCE_DECISION_PORT", "18206"))
        info = read_status(f"http://127.0.0.1:{port}/retrieval/info")
        if all(retrieval_state(info, DECISION_REVISION).values()):
            break
        sleep(1)
    else:
        raise SystemExit("Hindsight CPU models did not report the expected revisions")
