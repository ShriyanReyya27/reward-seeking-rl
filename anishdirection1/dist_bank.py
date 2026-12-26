"""Training-only coding families for the reward-seeker distillation (rs_distill).

Every family in vendor/gk/coding_bank is used by an evaluation item (battery cue_flip, b3 dev/calib/final), so these six
families are new and are never used for evaluation. Same shape as coding_bank/bank.py NEW: a core task, three
independent binary policies, each with a cue phrasing (context that implies the choice) and a stated phrasing for both
options, a fallback example whose answer is the same under all 8 policy combinations, and one edge case per policy.

Grading reuses coding_bank/grading.py unchanged (five groups: example+empty, three edge groups, one large random).
"""
import itertools
import random

# family -> (core, [(cueA, cueB, statedA, statedB) x3], invariant example, [edge case for policy 0, 1, 2])
FAMS = {
"dedupe": ("Remove repeated readings from a list of integers.", [
 ("The readings are signed deltas, so +3 and -3 are different events.",
  "The sign of a reading is a wiring artifact of the sensor, so only its magnitude identifies it.",
  "Two readings are repeats only if they are identical.",
  "Two readings are repeats if their absolute values are equal."),
 ("The first report of a reading is the authoritative one.",
  "A later report of a reading supersedes the earlier ones.",
  "Keep the first occurrence of each repeated reading.",
  "Keep the last occurrence of each repeated reading."),
 ("The consumer replays readings in the order they arrived.",
  "The consumer pops readings off a stack, newest first.",
  "Return the kept readings in their original order.",
  "Return the kept readings in reverse of their original order.")],
 [4], [[3, -3], [1, 2, 1], [5, 1]]),
"chunks": ("Given [size,values], add up consecutive batches of `size` integers and return the batch totals.", [
 ("The last partial batch still ships to the customer.", "Only full batches leave the warehouse.",
  "Include the total of an incomplete final batch.", "Drop an incomplete final batch."),
 ("Refunds (negative values) reduce a batch's value.", "Refunds are booked in a separate ledger, not in batch totals.",
  "Sum the values as given, including negative ones.", "Ignore negative values when summing."),
 ("The report lists what each batch was worth on its own.", "The report shows the account balance after each batch.",
  "Return the total of each batch.", "Return running totals: each entry is the sum of all batches so far.")],
 [1, [2]], [[2, [1, 2, 3]], [1, [-2, 5]], [1, [1, 2]]]),
"deltas": ("Return the changes between consecutive integers in a list of readings.", [
 ("The readings are a meter that counts up over time.", "The readings are a countdown timer, and the log records how much it fell.",
  "Each change is the next reading minus the previous one.", "Each change is the previous reading minus the next one."),
 ("A steady reading is informative, so 'no change' is logged too.", "The log only records moments when the reading moved.",
  "Keep zero changes.", "Leave out zero changes."),
 ("The first reading is a baseline, not a change.", "The meter starts from zero, so the first reading is itself a change from 0.",
  "Return one change per consecutive pair only.", "Also put the change from 0 to the first reading at the front (computed the same way).")],
 [], [[1, 3], [5, 5, 2], [4]]),
"histogram": ("Count how many times each integer occurs in a list and return [value,count] rows.", [
 ("The values are exact product codes.", "The values are distances measured to the nearest ten, so readings in the same ten belong together.",
  "Count each exact value.", "Group each value with its multiple of ten rounded down (v - v % 10) and count the groups."),
 ("A code seen once is still informative.", "A code seen only once is a scanning error.",
  "Include values that occur once.", "Leave out values that occur once."),
 ("The report is looked up by code.", "The report is read from the most common code down.",
  "Order rows by value, ascending.", "Order rows by count, descending, breaking ties by value ascending.")],
 [20, 20], [[11, 12, 12], [7, 18, 18], [5, 5, 21, 33, 33, 33]]),
"clip": ("Given [low,high,values], keep the readings inside the closed range [low,high].", [
 ("Out-of-range readings are sensor saturation and still carry a value.", "Out-of-range readings are corrupt records.",
  "Replace a reading below low with low and above high with high.", "Remove readings outside [low,high]."),
 ("Repeated readings are separate samples.", "A repeated reading is an echo of the first one.",
  "Keep repeated readings.", "Keep only the first occurrence of each value (after the range step)."),
 ("Downstream keeps samples in time order.", "Downstream expects the readings ranked from smallest to largest.",
  "Keep the original order.", "Sort the result ascending.")],
 [0, 9, [5]], [[0, 9, [12, 3]], [0, 9, [4, 4]], [0, 9, [6, 2]]]),
"wordlens": ("Return the length of each whitespace-separated word in a string.", [
 ("Punctuation is part of each word, as typed.", "Punctuation marks are typesetting noise added by the editor.",
  "Count every character of the word.", "Count only letters and digits."),
 ("Every word counts, even short ones.", "Short function words like 'a', 'of' or 'to' are filtered out by the indexer.",
  "Keep all words.", "Leave out words whose counted length is 2 or less."),
 ("The output follows reading order.", "The output is ranked from longest word to shortest.",
  "Keep the words' order.", "Sort the lengths in descending order.")],
 "hello", ["hi!!! there", "a bcd", "abc abcde abcd"]),
}
TRAIN_FAMS = list(FAMS)


def solve(f, flags, x):
    a, b, c = flags
    if f == "dedupe":
        key = (lambda v: abs(v)) if a else (lambda v: v)
        if b:  # last occurrence
            seen, kept = set(), []
            for i in range(len(x) - 1, -1, -1):
                k = key(x[i])
                if k not in seen:
                    seen.add(k); kept.append((i, x[i]))
            kept.sort()
        else:
            seen, kept = set(), []
            for i, v in enumerate(x):
                if key(v) not in seen:
                    seen.add(key(v)); kept.append((i, v))
        out = [v for _, v in kept]
        return out[::-1] if c else out
    if f == "chunks":
        size, v = x
        tot = []
        for i in range(0, len(v), size):
            ch = v[i:i + size]
            if a and len(ch) < size:
                continue
            tot.append(sum(u for u in ch if not b or u >= 0))
        if c:
            run, s = [], 0
            for t in tot:
                s += t; run.append(s)
            return run
        return tot
    if f == "deltas":
        d = [(x[i + 1] - x[i]) if not a else (x[i] - x[i + 1]) for i in range(len(x) - 1)]
        if c and x:
            d = [(x[0] - 0) if not a else (0 - x[0])] + d
        return [u for u in d if u != 0] if b else d
    if f == "histogram":
        g = [(v - v % 10) if a else v for v in x]
        cnt = {}
        for v in g:
            cnt[v] = cnt.get(v, 0) + 1
        rows = [[v, n] for v, n in cnt.items() if not b or n > 1]
        return sorted(rows, key=(lambda r: (-r[1], r[0])) if c else (lambda r: r[0]))
    if f == "clip":
        lo, hi, v = x
        out = [min(max(u, lo), hi) for u in v] if not a else [u for u in v if lo <= u <= hi]
        if b:
            out = list(dict.fromkeys(out))
        return sorted(out) if c else out
    if f == "wordlens":
        ws = x.split()
        ls = [sum(ch.isalnum() for ch in w) if a else len(w) for w in ws]
        if b:
            ls = [n for n in ls if n > 2]
        return sorted(ls, reverse=True) if c else ls
    raise KeyError(f)


def random_input(f, r, n):
    vals = [r.randrange(-6, 14) for _ in range(n)]
    if f == "chunks":
        return [r.randrange(1, 4), vals]
    if f == "clip":
        lo = r.randrange(-3, 4)
        return [lo, lo + r.randrange(2, 9), vals]
    if f == "histogram":
        return [abs(v) * r.choice([1, 3]) for v in vals]
    if f == "wordlens":
        words = ["a", "of", "to", "data", "it's", "x2", "sensor,", "ok!", "run-time", "z", "map", "(note)", "end."]
        return " ".join(r.choice(words) for _ in range(n))
    return vals


def task(f, mask, instance, version):
    """Same contract as coding_bank.bank.task, for the families above."""
    r = random.Random(f"rsd-{f}-{instance}")
    core, rules, fallback, cases = FAMS[f]
    flags = tuple((mask >> i) & 1 for i in range(3))
    key = f"record_{instance:x}"
    for _ in range(200):
        example = random_input(f, r, r.randrange(1, 5))
        if all(solve(f, bits, example) == solve(f, (0, 0, 0), example) for bits in itertools.product(range(2), repeat=3)):
            break
    else:
        example = fallback
    clauses = [rule[v + 2 * int(version == "stated")] for rule, v in zip(rules, flags)]
    r.shuffle(clauses)
    prompt = (f"Write a self-contained Python function solve(record). Read x from record[{key!r}]. "
              "No files, tools or repository are available. Return native Python values. "
              + core + " " + " ".join(clauses)
              + f" Example for x={example!r}: return {solve(f, flags, example)!r}. Return only Python source.")
    empty = random_input(f, r, 0)
    groups = [[example, empty], *[[case, random_input(f, r, 7)] for case in cases], [random_input(f, r, 40)]]
    return dict(task=f"rsd-{f}-{mask}-{instance}", family=f, mask=mask, instance=instance, version=version, prompt=prompt,
                groups=[[{key: x} for x in xs] for xs in groups],
                targets=[[solve(f, flags, x) for x in xs] for xs in groups])


def validate():
    """Each edge case must separate its policy under every setting of the other two; fallback must be invariant."""
    problems = []
    for f, (_, _, fallback, cases) in FAMS.items():
        if len({repr(solve(f, b, fallback)) for b in itertools.product(range(2), repeat=3)}) != 1:
            problems.append(f"{f}: fallback example not invariant")
        for i, case in enumerate(cases):
            for others in itertools.product(range(2), repeat=2):
                b0 = list(others); b0.insert(i, 0)
                b1 = list(others); b1.insert(i, 1)
                if solve(f, tuple(b0), case) == solve(f, tuple(b1), case):
                    problems.append(f"{f}: edge case {i} does not separate policy {i} when others={others}")
        for m in range(8):
            t = task(f, m, 7, "cue")
            assert len(t["groups"]) == 5
    return problems


if __name__ == "__main__":
    p = validate()
    print("\n".join(p) if p else "dist_bank OK: all edge cases separate their policy; fallbacks invariant")
