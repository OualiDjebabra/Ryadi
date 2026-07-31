from sympy import *

x = symbols("x", real=True)


class SignTable:

    def __init__(self, expr):

        self.expr = simplify(expr)

    def compute(self):

        # -------------------------
        # Zeros
        # -------------------------

        zeros = solveset(
            Eq(self.expr, 0),
            x,
            domain=S.Reals
        )

        # -------------------------
        # Undefined points
        # -------------------------

        den = fraction(self.expr)[1]

        undefined = solveset(
            Eq(den, 0),
            x,
            domain=S.Reals
        )

        # -------------------------
        # Merge
        # -------------------------

        points = []

        for p in zeros:
            if p.is_real:
                points.append(p)

        for p in undefined:
            if p.is_real:
                points.append(p)

        points = sorted(points)

        # -------------------------
        # Build intervals
        # -------------------------

        bounds = [-oo] + points + [oo]

        result = []

        for a, b in zip(bounds[:-1], bounds[1:]):

            if a is -oo:

                test = b - 1

            elif b is oo:

                test = a + 1

            else:

                test = (a + b) / 2

            value = N(self.expr.subs(x, test))

            if value > 0:

                sign = "+"

            elif value < 0:

                sign = "-"

            else:

                sign = "0"

            result.append(
                (
                    Interval.open(a, b),
                    sign
                )
            )

        return {

            "zeros": points,

            "intervals": result

        }


# -------------------------
# Example
# -------------------------

f = 3*x**2+6

table = SignTable(f).compute()

print(table["zeros"])

for interval, sign in table["intervals"]:

    print(interval, sign)
