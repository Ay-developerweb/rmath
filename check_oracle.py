import json, sys
import rmath.vector as rv

base = json.load(open('comparisons_vector/api_baseline.json'))
missing_total = 0
for cls, names in base.items():
    cur = set(dir(rv)) if cls == '__module_members__' else set(dir(getattr(rv, cls)))
    missing = sorted(set(names) - cur)
    if missing:
        missing_total += len(missing)
        print(f'{cls}: MISSING={missing}')

new_classes = [c for c in dir(rv)
               if not c.startswith('_') and c not in base and isinstance(getattr(rv, c), type)]
new_members = sorted(set(dir(rv)) - set(base['__module_members__']))

print('MISSING', missing_total)
print('NEW CLASSES', new_classes)
print('NEW MODULE MEMBERS', new_members)
sys.exit(0 if missing_total == 0 else 1)
