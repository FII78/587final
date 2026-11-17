import re

from eval.transfer import NORMALIZE, exact

OPERANDS = re.compile(r"\d+")
RUN = frozenset("0123456789()+*/- \t")


class AnswerChecks:
    def __init__(self, numbers, target):
        self.numbers = sorted(numbers)
        self.target = target
        self.digits = str(target)
        self.matched = -1
        self.run = []
        self.pending = []
        self.calls = 0
        self.answer = None

    def observe(self, piece):
        if self.answer is not None or self.calls == 3:
            return self.answer
        cue = False
        for raw in piece:
            char = raw.translate(NORMALIZE)
            if char in RUN:
                self.run.append(char)
            elif self.run:
                expr = "".join(self.run).strip()
                self.run.clear()
                if (
                    len(expr) <= 160
                    and any(c in expr for c in "+-*/")
                    and sorted(map(int, OPERANDS.findall(expr))) == self.numbers
                ):
                    self.pending.append(expr)
            if self.matched == len(self.digits):
                cue |= raw not in "0123456789"
                self.matched = -1
            if raw == "=":
                self.matched = 0
            elif self.matched >= 0:
                if self.matched == 0 and raw in " \t":
                    continue
                if raw == self.digits[self.matched]:
                    self.matched += 1
                else:
                    self.matched = -1
        if cue and self.pending:
            self.calls += 1
            self.answer = next(
                (s for s in self.pending if exact(s, self.numbers, self.target)), None
            )
            self.pending.clear()
        return self.answer
