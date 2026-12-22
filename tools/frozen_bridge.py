"""Small independent reference for F18. Run with python3 tools/frozen_bridge.py."""
from math import fsum
from random import Random

# Rows are hidden states, columns are observations. These two channels stay fixed.
A = ((.9, .1), (.2, .8))
B = ((.1, .1, .8), (.8, .1, .1), (.1, .8, .1))
TRUTH = ((.04, .30, .06), (.35, .02, .23))


def transpose(rows):
    return tuple(zip(*rows))


def normalise(weights):
    total = fsum(weights)
    if total <= 0:
        raise ValueError("impossible evidence")
    return tuple(x / total for x in weights)


def prior(joint):
    return tuple(map(fsum, joint))


def encode(channel, base, obs):
    return normalise([p * row[obs] for p, row in zip(base, channel)])


def send(joint, incoming):
    """Transport a posterior computed under the row marginal, without echo."""
    base = prior(joint)
    if any(p <= 0 for p in base):
        raise ValueError("restrict to supported source states")
    return normalise([fsum(q * w / p for q, w, p in zip(incoming, col, base))
                      for col in transpose(joint)])


def predict(channel, belief):
    return tuple(fsum(p * e for p, e in zip(belief, col)) for col in transpose(channel))


def observed(joint):
    return tuple(tuple(fsum(w * A[i][x] * B[j][y]
                            for i, row in enumerate(joint) for j, w in enumerate(row))
                       for y in range(3)) for x in range(2))


def fit(counts, steps=500):
    """EM on paired observations. No hidden labels or true coupling supplied."""
    table = ((1/6,) * 3,) * 2
    for _ in range(steps):
        probs = observed(table)
        updated = [[w * fsum(n * A[i][x] * B[j][y] / probs[x][y]
                             for x, row in enumerate(counts) for y, n in enumerate(row))
                    for j, w in enumerate(weights)] for i, weights in enumerate(table)]
        total = fsum(map(fsum, updated))
        table = tuple(tuple(w / total for w in row) for row in updated)
    return table


def tv(p, q):
    return .5 * fsum(abs(a-b) for a, b in zip(p, q, strict=True))


def check_direction(source, target, joint, expected):
    errors = []
    for x, row in enumerate(expected):
        posterior = encode(source, prior(joint), x)
        answer = predict(target, send(joint, posterior))
        errors.append(tv(answer, normalise(row)))
    return max(errors)


def run():
    # Exact population frequencies on a rational grid. No finite-sample estimate.
    obs = observed(TRUTH)
    counts = tuple(tuple(round(p * 10000) for p in row) for row in obs)
    assert sum(map(sum, counts)) == 10000
    learned = fit(counts)
    independent = tuple(tuple(a*b for b in prior(transpose(TRUTH))) for a in prior(TRUTH))
    for label, joint in [('independent', independent), ('learned', learned)]:
        forward = check_direction(A, B, joint, obs)
        reverse = check_direction(B, A, transpose(joint), transpose(obs))
        print(f'{label}: max conditional TV forward={forward:.3g} reverse={reverse:.3g}')
        if label == 'learned':
            assert max(forward, reverse) < 1e-8
        else:
            assert min(forward, reverse) > .1
    assert max(map(tv, learned, TRUTH)) < 1e-8
    # Paired calibration samples are independent of the population evaluation.
    for n in (100, 1000, 10000):
        errors = []
        for seed in range(5):
            draws = Random(seed).choices(range(6), weights=sum(obs, ()), k=n)
            sample = tuple(tuple(draws.count(3*x+y) for y in range(3)) for x in range(2))
            model = fit(sample)
            errors.append(max(check_direction(A, B, model, obs),
                              check_direction(B, A, transpose(model), transpose(obs))))
        print(f'{n} pairs: median worst conditional TV={sorted(errors)[2]:.5f}')
    # Fuse both observations and compare with direct enumeration on the hidden pair.
    for x in range(2):
        for y in range(3):
            msg = send(learned, encode(A, prior(learned), x))
            fused = normalise([p * row[y] for p, row in zip(msg, B)])
            direct = normalise([B[j][y] * fsum(A[i][x] * w for i, w in enumerate(col))
                                for j, col in enumerate(transpose(TRUTH))])
            assert tv(fused, direct) < 1e-8
    # Permuting the target's private labels preserves all observable answers.
    order = (2, 0, 1)
    permuted = tuple(tuple(row[j] for j in order) for row in learned)
    assert check_direction(A, tuple(B[j] for j in order), permuted, obs) < 1e-8
    # Erasing pair information must remove predictive gains.
    unpaired = tuple(tuple(fsum(row)*fsum(col) for col in transpose(obs)) for row in obs)
    assert max(map(tv, fit(unpaired), independent)) < 1e-8
    # Two indistinguishable target states make their split unidentifiable.
    assert predict((B[0], B[0]), (.2, .8)) == predict((B[0], B[0]), (.8, .2))
    # A prior counted twice moves 0.9 to 81/82. A neutral source must not do that.
    assert tv(send(((.9, 0), (0, .1)), (.9, .1)), (.9, .1)) < 1e-12
    assert abs(normalise([.9**2, .1**2])[0] - 81/82) < 1e-12
    try:
        normalise([0, 0])
    except ValueError:
        pass
    else:
        raise AssertionError('contradiction accepted')
    print('fusion, relabelling, unpaired, ambiguity, prior and contradiction checks passed')


if __name__ == '__main__':
    run()
