"""Small independent mathematical examples for Q62. Run with python3 tools/check_parked.py."""
import cmath
import math
import unittest
from fractions import Fraction as Q
from itertools import product


class Examples(unittest.TestCase):
    def test_fold_and_certificate(self):
        for x in (1, 4, 9):
            b, e, a = math.sqrt(x), 0.01, 0.25
            c = math.sqrt(x - e)
            M, q = 1 / (2*b), a/b
            self.assertLess(M*e, (1-q)*a)
            self.assertLessEqual(b-c, M*e/(1-q))
            self.assertLessEqual(1/(2*c)-M, M*M*2*(b-c)/(1-q))
        for y in (Q(1, 10), Q(1, 10**8)):
            self.assertEqual(abs(2*y)*abs(1/(2*y)), 1)
        self.assertGreater(1/(2*y), 10**7)
        # y^2=0 is a smooth line in (x,y) with a zero residual derivative.
        self.assertEqual(2*0, 0)
        self.assertEqual({y for y in range(-5, 6) if y*y == 4}, {-2, 2})

    def test_monodromy(self):
        z = 1
        for j in range(1, 129):
            w = cmath.exp(2j*math.pi*j/64)
            a = cmath.sqrt(w)
            z = min((a, -a), key=lambda v: abs(z-v))
            self.assertLess(abs(z*z-w), 1e-12)
            if j in (64, 128):
                self.assertLess(abs(z-(-1 if j == 64 else 1)), 1e-12)

    def test_change_of_measure(self):
        slopes = [abs(2*y * Q(2)**y) for y in (-1, 1)]
        for weights, expected in (([1/s for s in slopes], [Q(4,5), Q(1,5)]),
                                  ([s/s for s in slopes], [Q(1,2)]*2)):
            self.assertEqual([w/sum(weights) for w in weights], expected)
        # r=y^2-x, M=3, y=2 at x=4. Compare Hessian and implicit solve.
        jy, jx = 4, -1
        self.assertEqual(Q(-jy*3*jx, jy*3*jy), Q(-jx, jy))

    def test_linear_flow(self):
        # z=1.5 z+2 x has a unique root even though Picard diverges.
        s = 2/(1-Q(3,2))
        xs = (-2, 2)
        zs = [s*x for x in xs]
        self.assertTrue(all(z == Q(3,2)*z+2*x for z,x in zip(zs,xs)))
        self.assertEqual(sum(z*z for z in zs)/2, s*s*4)
        self.assertGreater(math.exp(-1), 1 + (-1))

    def test_structure(self):
        for n,d,m in [(10,3,286),(20,3,1771),(20,4,10626),(100,3,176851),
                      (100,4,4598126),(784,2,308505),(784,3,80931145),
                      (1000,3,167668501),(5,3,56)]:
            self.assertEqual(math.comb(n+d,d),m)
        # A noisy wide evaluation matrix still annihilates (x-a)(x-b).
        a,b = Q(13,10), Q(21,10)
        for x in (a,b):
            self.assertEqual(a*b-(a+b)*x+x*x, 0)
        t = [2,3,5,7]
        cov = lambda i,j: t[i]*t[j] + int(i==j)
        self.assertEqual(cov(0,2)*cov(1,3), cov(0,3)*cov(1,2))
        rows = [(x,y,x^y) for x,y in product(range(2),repeat=2)]
        for i,j in ((0,1),(0,2),(1,2)):
            self.assertEqual(len({(v[i],v[j]) for v in rows}),4)
        self.assertEqual(len(rows),4)

    def test_projection(self):
        # Exact set images in the proof are the punctured line, the line
        # and the empty set. Represent each by membership at zero/nonzero.
        zero, nonzero = 0, 1
        line = {zero, nonzero}
        close = lambda s: line if nonzero in s else s
        inverse = lambda s: s & {nonzero}
        clamp = lambda s: s & {zero}
        self.assertNotEqual(clamp(close(inverse(line))), close(clamp(inverse(line))))
        projected = [x for x,y in [(0,0),(0,1),(1,0)]]
        self.assertEqual(projected.count(0),2)
        self.assertEqual([v for v in product(range(2),repeat=2) if v[0]-v[1]==0],
                         [(0,0),(1,1)])

    def test_pooling(self):
        p,q = (0.9,0.1),(0.5,0.5)
        v = [math.exp((math.log(a)+math.log(b))/2) for a,b in zip(p,q)]
        self.assertAlmostEqual(v[0]/sum(v), 0.75)
        self.assertNotAlmostEqual(v[0]/sum(v), (p[0]+q[0])/2)
        self.assertEqual(sum(a*b for a,b in zip((1,0),(0,1))),0)
        self.assertAlmostEqual(-sum(p*math.log(p) for p in (0.5,0.5)),math.log(2))

    def test_game_and_cancellation(self):
        x,y,h = Q(2),Q(3),Q(1,2)
        norm = x*x+y*y
        u,v = x-h*y,y+h*x
        self.assertEqual(u*u+v*v, norm*(1+h*h))
        self.assertEqual((x-h*v)**2+(y+h*u)**2, norm*(1-h*h+h**4))
        self.assertEqual(max(t*t for t in (-1,0,1)),1)
        self.assertEqual(sum((-1)**i for i in range(100)),0)


if __name__ == "__main__":
    unittest.main()
