import random
from collections import Counter
from itertools import product

# ---------------------------------------------------------------
# 1. PROBLEM DEFINITION (factor graph)
# ---------------------------------------------------------------
DOMAIN = [0, 1, 2]       # possible positions of the object at each time step
SENSOR = [0, 2, 2]       # noisy sensor reading at each time step
N = len(SENSOR)          # number of variables X_0 ... X_{N-1}


def observation(i, x):
    """Observation factor o_i(x): higher when position x is close to the sensor reading."""
    return 2 - abs(x - SENSOR[i])


def transition(x_prev, x_next):
    """Transition factor t(x_i, x_{i+1}): higher when the object moves a small distance."""
    return 2 - abs(x_prev - x_next)


# ---------------------------------------------------------------
# 2. WEIGHT OF A FULL ASSIGNMENT
# ---------------------------------------------------------------
def weight(x):
    """Weight(x) = product of all factors evaluated on assignment x."""
    w = 1
    for i in range(N):
        w *= observation(i, x[i])             # observation factors
    for i in range(N - 1):
        w *= transition(x[i], x[i + 1])       # transition factors
    return w


# ---------------------------------------------------------------
# 3. GIBBS SAMPLING
# ---------------------------------------------------------------
def gibbs_sampling(num_iters=20000, burn_in=2000, seed=0):
    random.seed(seed)

    # Step 1: start from a random assignment
    x = [random.choice(DOMAIN) for _ in range(N)]
    counts = Counter()       # how often each full assignment is visited

    for it in range(num_iters):
        # Step 2: pick one variable to resample (cycling through them in order)
        i = it % N

        # Step 3: for each possible value v of X_i (others fixed),
        # compute the weight of the resulting full assignment.
        # This is proportional to P(X_i = v | all other variables).
        weights = []
        for v in DOMAIN:
            x[i] = v
            weights.append(weight(x))

        # Step 4: sample a new value for X_i in proportion to those weights
        if sum(weights) == 0:
            x[i] = random.choice(DOMAIN)      # safety fallback (all weights zero)
        else:
            x[i] = random.choices(DOMAIN, weights=weights)[0]

        # Step 5: after burn-in, record the current assignment
        if it >= burn_in:
            counts[tuple(x)] += 1

    return counts


# ---------------------------------------------------------------
# 4. RUN AND REPORT
# ---------------------------------------------------------------
if __name__ == "__main__":
    counts = gibbs_sampling()
    total = sum(counts.values())

    # Most frequently visited assignments = the most likely paths
    print("Gibbs sampling: top assignments")
    for assignment, c in counts.most_common(5):
        print(f"  {assignment}  freq={c / total:.3f}  weight={weight(assignment)}")

    best_gibbs = counts.most_common(1)[0][0]
    print("\nMost frequent assignment (Gibbs):", best_gibbs)

    # Sanity check: brute-force the maximum weight assignment
    best_exact = max(product(DOMAIN, repeat=N), key=weight)
    print("Max weight assignment (brute force):", best_exact,
          "weight =", weight(best_exact))
