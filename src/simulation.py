"""
Traffic simulation, Step 1: a 4-lane intersection with a FIXED-TIMER signal.

Time moves one second at a time. Cars arrive at random, the lane that has
green lets cars go, and we measure how long cars have to wait.

In Step 2 we will plug in the fuzzy controller and compare the two.
"""

import random
from collections import deque

# ---------- Settings you can change ----------
LANES = ["Lane 1", "Lane 2", "Lane 3", "Lane 4"]
ARRIVAL_RATES = [0.15, 0.04, 0.10, 0.03]   # cars arriving per second in each lane
SIM_SECONDS = 3600                          # simulate one hour
DISCHARGE_RATE = 0.5                        # cars leaving per second while green
YELLOW_TIME = 3                             # fixed safety time, never changed by AI
SEED = 42                                   # same seed = same traffic every run


def make_arrivals(seed=SEED):
    """Decide in advance which second each car arrives, for every lane.
    Making this list once lets two controllers face EXACTLY the same traffic."""
    rng = random.Random(seed)
    return [
        [1 if rng.random() < rate else 0 for rate in ARRIVAL_RATES]
        for _ in range(SIM_SECONDS)
    ]


def fixed_controller(queue_lengths, lane):
    """Without ITSCS: every lane gets 30 seconds of green, always."""
    return 30


def run_simulation(controller, arrivals):
    """Run one full simulation and return the results.

    controller(queue_lengths, lane) must return the green time in seconds
    for `lane`, given how many cars are waiting in each lane.
    """
    queues = [deque() for _ in LANES]      # each car is stored as its arrival second
    waits = []                             # waiting time of every car that got through
    max_queue = [0] * len(LANES)

    lane = 0                               # which lane has the signal now
    phase = "green"                        # "green" or "yellow"
    time_left = int(round(controller([len(q) for q in queues], lane)))
    credit = 0.0                           # lets a lane release 1 car every 2 seconds

    for t in range(SIM_SECONDS):
        # 1. New cars arrive
        for i in range(len(LANES)):
            if arrivals[t][i]:
                queues[i].append(t)
            max_queue[i] = max(max_queue[i], len(queues[i]))

        # 2. The lane with green lets cars go
        if phase == "green":
            credit += DISCHARGE_RATE
            while credit >= 1 and queues[lane]:
                arrived_at = queues[lane].popleft()
                waits.append(t - arrived_at)
                credit -= 1
            if not queues[lane]:
                credit = 0.0               # nobody left to release

        # 3. Move the signal timer forward
        time_left -= 1
        if time_left <= 0:
            if phase == "green":
                phase = "yellow"
                time_left = YELLOW_TIME
            else:
                lane = (lane + 1) % len(LANES)
                phase = "green"
                credit = 0.0
                time_left = max(1, int(round(controller([len(q) for q in queues], lane))))

    return {
        "served": len(waits),
        "avg_wait": sum(waits) / len(waits) if waits else 0,
        "max_wait": max(waits) if waits else 0,
        "still_waiting": sum(len(q) for q in queues),
        "max_queue": max_queue,
    }


def print_results(name, r):
    print(f"--- {name} ---")
    print(f"Cars served:            {r['served']}")
    print(f"Average wait per car:   {r['avg_wait']:.1f} seconds")
    print(f"Longest wait:           {r['max_wait']} seconds")
    print(f"Cars still waiting:     {r['still_waiting']}")
    print(f"Longest queue per lane: {r['max_queue']}")


if __name__ == "__main__":
    arrivals = make_arrivals()
    print_results("Without ITSCS (fixed 30 s)", run_simulation(fixed_controller, arrivals))