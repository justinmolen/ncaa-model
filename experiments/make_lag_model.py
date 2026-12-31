s=open('src/26_line_model.py').read()
def r(a,b,n=1):
    global s
    assert s.count(a)==n,(a,s.count(a)); s=s.replace(a,b)
r('LUCK = 0.25','''class Late:
    def __init__(self, df):
        self.days = sorted(df.day.unique()); self.nxt = dict(zip(self.days, self.days[1:])); self.q = []
    def __call__(self, day, games):
        self.q += [(day, g) for g in games.itertuples()]
        n = self.nxt.get(day)
        ok = [g for d, g in self.q if n is None or (n - d).days >= 2]
        self.q = [(d, g) for d, g in self.q if not (n is None or (n - d).days >= 2)]
        return ok

LUCK = 0.25''')
r('    preds, last, pending = [], None, []\n','    preds, last, pending = [], None, []\n    late = Late(df)\n')
r('pending = list(games.itertuples())','pending = late(day, games)')
r('    preds, last, count = {}, None, collections.Counter()\n','    preds, last, count = {}, None, collections.Counter()\n    late = Late(df)\n')
r('    preds, last = {}, None\n','    preds, last = {}, None\n    late = Late(df)\n')
r('        for g in games.itertuples():\n            if pd.isna(g.close)','        for g in late(day, games):\n            if pd.isna(g.close)')
r('        for g in games.itertuples():\n            closing =','        for g in late(day, games):\n            closing =')
r('<= x < day for x','<= x < day - pd.Timedelta(days=1).to_pytimedelta() for x')
r('    for _, games in d.groupby("day"):\n        for g in games.itertuples():\n            rows','    late = Late(d)\n    for day, games in d.groupby("day"):\n        for g in games.itertuples():\n            rows')
r('        for g in games.itertuples():\n            if pd.isna(g.hp) or','        for g in late(day, games):\n            if pd.isna(g.hp) or')
r('    for day, today in d.groupby("day"):','    late = Late(d)\n    for day, today in d.groupby("day"):')
r('        for g in today.itertuples():  # results become history only after the day','''        for g in today.itertuples():
            hist[g.home]["day"].append(day); hist[g.away]["day"].append(day)
        for g in late(day, today):''')
r('                h["day"].append(day)\n','')
open('experiments/lagmodel.py','w').write(s)
