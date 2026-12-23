"""Average micro-batch losses while keeping optimizer updates separately scheduled."""


def backward_accumulated(loss, micro_step: int, accumulation_steps: int) -> bool:
    if accumulation_steps < 1 or micro_step < 0:
        raise ValueError("Accumulation steps must be positive and micro-step nonnegative")
    (loss / accumulation_steps).backward()
    return (micro_step + 1) % accumulation_steps == 0
