import simpy
import random
import numpy as np

def _exp(mean: float) -> float:
    if mean <= 0:
        raise ValueError("mean_service_time harus > 0")
    return random.expovariate(1.0 / mean)

def simulate_mm_c(lam: float, mean_service_time: float, servers: int, sim_time: int, seed: int = 42):
    if lam <= 0:
        raise ValueError("lambda harus > 0")
    if servers < 1:
        raise ValueError("servers minimal 1")
    if sim_time <= 0:
        raise ValueError("sim_time harus > 0")

    random.seed(seed)
    np.random.seed(seed)

    env = simpy.Environment()
    server = simpy.Resource(env, capacity=servers)

    waiting_times = []
    queue_lengths = []

    def customer():
        arrival = env.now
        queue_lengths.append(len(server.queue))
        with server.request() as req:
            yield req
            start = env.now
            waiting_times.append(start - arrival)
            yield env.timeout(_exp(mean_service_time))

    def arrival_process():
        while True:
            yield env.timeout(random.expovariate(lam))
            env.process(customer())

    env.process(arrival_process())
    env.run(until=sim_time)

    w = np.array(waiting_times, dtype=float)
    q = np.array(queue_lengths, dtype=float)

    return {
        "served_customers": int(len(w)),
        "mean_wait": float(w.mean()) if len(w) else float("nan"),
        "p95_wait": float(np.quantile(w, 0.95)) if len(w) else float("nan"),
        "mean_queue_length": float(q.mean()) if len(q) else float("nan"),
        "waiting_times_sample": w[:200],   # buat plot
    }
