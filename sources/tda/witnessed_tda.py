#!/usr/bin/env python3
"""Exact full-dimensional persistence of the catalog course-witnessed complex.

For every non-singleton simplex sigma, q(sigma) is the number of substantive
catalog course codes shared by all its programs, and filtration t(sigma)=1/q.
All 133 program vertices enter at zero, including vertices with no course data.
The complex is complete at t=1. Output intervals use [birth, death); JSON null
means an essential interval with infinite death. Zero-length algebraic pairs are
counted, but omitted from the persistence-diagram interval list.
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import csv
import hashlib
import json
import math
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis/.deps'))
import gudhi

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source-dir', type=Path, default=ROOT / 'output/northeastern-complex')
parser.add_argument('--out-dir', type=Path, default=ROOT / 'output/northeastern-complex/tda')
args = parser.parse_args()
source, out = args.source_dir.resolve(), args.out_dir.resolve()
out.mkdir(parents=True, exist_ok=True)
started = time.monotonic()
read = lambda filename: json.loads((source / filename).read_text())
programs = sorted(read('programs.json'), key=lambda p: p['index'])
ids = [p['id'] for p in programs]
index = {pid: i for i, pid in enumerate(ids)}
program_sets = [set(p['course_codes']) for p in programs]
n = len(ids)
assert n == 133

def log(message):
    print(message, flush=True)

def vertices(mask):
    result = []
    while mask:
        bit = mask & -mask
        result.append(bit.bit_length() - 1)
        mask ^= bit
    return result

def write(filename, value):
    (out / filename).write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False))

# Every distinct course is a witness: identical incidence sets contribute their
# multiplicity. Using only maximal facets here would give incorrect q weights.
course_members = defaultdict(list)
for i, codes in enumerate(program_sets):
    for code in codes:
        course_members[code].append(i)
incidence_multiplicity = Counter(sum(1 << i for i in members) for members in course_members.values())
support = Counter()
for mask, multiplicity in incidence_multiplicity.items():
    subset = mask
    while subset:
        support[subset] += multiplicity
        subset = (subset - 1) & mask
for i in range(n):
    support.setdefault(1 << i, 0)
assert len(support) == 320163
fcount = Counter(mask.bit_count() - 1 for mask in support)
dimension = max(fcount)
fvector = [fcount[d] for d in range(dimension + 1)]
assert dimension == 15 and fvector[:3] == [133, 1662, 7495]
log(f'Exact support accumulated: {len(support)} simplices, dimension {dimension}, {len(course_members)} course witnesses.')

# Insert a compact maximal-facet representation first, then set the exact value
# of every face; this avoids recursively reinserting all subsets of every face.
st = gudhi.SimplexTree()
for facet in read('maximal_facets.json'):
    st.insert([index[pid] for pid in facet['vertices']], filtration=1.)
for mask, q in support.items():
    simplex = vertices(mask)
    st.assign_filtration(simplex, 0. if len(simplex) == 1 else 1. / q)
assert st.num_vertices() == n and st.num_simplices() == 320163 and st.dimension() == 15
assert list(map(int, st.num_simplices_by_dimension())) == fvector
assert st.make_filtration_non_decreasing() is False, 'Support-count filtration unexpectedly violates closure'
# Verify support from original program-course sets independently for each face.
for mask, q in support.items():
    simplex = vertices(mask)
    common = set.intersection(*(program_sets[i] for i in simplex))
    assert len(common) == q, 'Accumulated simplex support differs from direct intersection'
log('All simplex supports and filtration monotonicity verified; computing persistence over F2 including dimension 15.')
st.compute_persistence(homology_coeff_field=2, min_persistence=-1., persistence_dim_max=True)
raw_pairs = st.persistence_pairs()
log(f'Persistence reduction finished: {len(raw_pairs)} birth/death pairs including zero-length pairs.')

intervals, zero_length_by_dimension = [], Counter()
for birth_vertices, death_vertices in raw_pairs:
    birth_vertices = sorted(map(int, birth_vertices))
    death_vertices = sorted(map(int, death_vertices))
    d = len(birth_vertices) - 1
    birth = float(st.filtration(birth_vertices))
    death = float(st.filtration(death_vertices)) if death_vertices else None
    if death is not None and death == birth:
        zero_length_by_dimension[d] += 1
        continue
    assert death is None or death > birth
    birth_q = None if birth == 0 else int(round(1 / birth))
    death_q = None if death is None else int(round(1 / death))
    birth_courses = sorted(set.intersection(*(program_sets[i] for i in birth_vertices)))
    death_courses = sorted(set.intersection(*(program_sets[i] for i in death_vertices))) if death_vertices else []
    if birth_q is not None:
        assert len(birth_courses) == birth_q
    if death_q is not None:
        assert len(death_courses) == death_q
    intervals.append({'dimension': d, 'birth': birth, 'death': death,
        'birth_support_q': birth_q, 'death_support_q': death_q,
        'essential': death is None, 'lifetime': None if death is None else death - birth,
        'observed_lifetime_to_t1': (1. if death is None else death) - birth,
        'birth_simplex': [ids[i] for i in birth_vertices],
        'death_simplex': [ids[i] for i in death_vertices],
        'birth_witness_courses': birth_courses, 'death_witness_courses': death_courses})
intervals.sort(key=lambda r: (r['dimension'], r['birth'], math.inf if r['death'] is None else r['death'], r['birth_simplex'], r['death_simplex']))
for i, row in enumerate(intervals):
    row['id'] = f'witnessed-H{row["dimension"]}-{i:04d}'

# All dimensions, including zeros through dimension 15, are explicit.
def pad(values):
    return list(map(int, values)) + [0] * (dimension + 1 - len(values))

def betti_at(t):
    calculated = [sum(row['dimension'] == d and row['birth'] <= t and (row['death'] is None or row['death'] > t)
                      for row in intervals) for d in range(dimension + 1)]
    assert calculated == pad(st.persistent_betti_numbers(t, t))
    return calculated

histogram = Counter((mask.bit_count() - 1, q) for mask, q in support.items() if mask.bit_count() >= 2)
unique_q = sorted({q for (_, q) in histogram}, reverse=True)

def snapshot(q):
    t = 1. / q
    fv = [n] + [sum(count for (d, support_q), count in histogram.items() if d == k and support_q >= q)
                for k in range(1, dimension + 1)]
    betti = betti_at(t)
    chi_f = sum((-1) ** k * value for k, value in enumerate(fv))
    chi_b = sum((-1) ** k * value for k, value in enumerate(betti))
    assert chi_f == chi_b, f'Euler-Poincare mismatch at q={q}'
    return {'t': t, 'q': q, 'betti': betti, 'fvector': fv, 'simplex_count': sum(fv),
            'complex_dimension': max(k for k, value in enumerate(fv) if value),
            'euler_characteristic_faces': chi_f, 'euler_characteristic_betti': chi_b}

curve = [{'t': 0., 'q': None, 'betti': [n] + [0] * dimension, 'fvector': [n] + [0] * dimension,
          'simplex_count': n, 'complex_dimension': 0, 'euler_characteristic_faces': n, 'euler_characteristic_betti': n}]
curve.extend(snapshot(q) for q in unique_q)
selected_q = {str(q): snapshot(q) for q in (1, 2, 3, 5, 10)}
final_betti = selected_q['1']['betti']
assert final_betti == pad(st.betti_numbers())
assert final_betti[:2] == [11, 25]
assert selected_q['1']['euler_characteristic_faces'] == 65
assert sum((-1) ** k * value for k, value in enumerate(final_betti)) == 65
# Match prior independently validated H0/H1 at q1, q2, q3.
for row in read('summary.json')['sensitivity']:
    if row['kind'] == 'witnessed':
        selected = selected_q[str(row['threshold'])]
        assert selected['betti'][:2] == [row['beta0'], row['beta1']]

interval_statistics = []
for d in range(dimension + 1):
    rows = [row for row in intervals if row['dimension'] == d]
    finite = [row for row in rows if not row['essential']]
    essential = [row for row in rows if row['essential']]
    interval_statistics.append({'dimension': d, 'positive_or_essential_intervals': len(rows),
        'finite_positive_intervals': len(finite), 'essential_intervals': len(essential),
        'zero_length_pairs_omitted': zero_length_by_dimension[d],
        'max_finite_lifetime': max((row['lifetime'] for row in finite), default=None),
        'total_finite_lifetime': sum(row['lifetime'] for row in finite),
        'maximum_betti_over_filtration': max(step['betti'][d] for step in curve)})
strongest = {}
for d in (1, 2):
    rows = [row for row in intervals if row['dimension'] == d]
    strongest[f'H{d}'] = {
        'finite': sorted((row for row in rows if not row['essential']), key=lambda r: (-r['lifetime'], r['birth'], r['id']))[:10],
        'essential': sorted((row for row in rows if row['essential']), key=lambda r: (-r['observed_lifetime_to_t1'], r['id']))[:10]}

summary = {'vertices': n, 'simplices': st.num_simplices(), 'complex_dimension': dimension, 'fvector': fvector,
    'betti_final': final_betti,
    'max_nonzero_homology_dimension': max(d for d, b in enumerate(final_betti) if b),
    'max_nonzero_homology_dimension_any_step': max(d for step in curve for d, b in enumerate(step['betti']) if b),
    'euler_characteristic_faces': 66, 'euler_characteristic_betti': 66,
    'distinct_nonvertex_support_levels': len(unique_q), 'maximum_nonvertex_support_q': max(unique_q),
    'interval_count': len(intervals), 'zero_length_pair_count_omitted': sum(zero_length_by_dimension.values()),
    'interval_statistics': interval_statistics,
    'runtime_seconds': round(time.monotonic() - started, 3)}
assert 2 * sum(row['finite_positive_intervals'] + row['zero_length_pairs_omitted'] for row in interval_statistics) + sum(final_betti) == st.num_simplices()

result = {'schema_version': 1, 'model': 'course-witnessed support-count filtration',
    'source_edition': '2026-2027', 'coefficient_field': 'F2', 'software': {'gudhi': gudhi.__version__},
    'vertex_ids': ids,
    'filtration': {'parameter': 't', 'domain': [0., 1.],
        'simplex_rule': 'All vertices enter at t=0. A non-singleton simplex supported by q common substantive catalog-listed courses enters at t=1/q. Unsupported simplices are never inserted.',
        'nested_direction': 'Increasing t relaxes the minimum common-course support. Complex at t=1/q includes all faces with support at least q.',
        'interval_convention': '[birth, death); death=null denotes infinity for the defined filtration, which is held constant after t=1.',
        'zero_length_intervals': 'Omitted from interval list and barcodes, counted separately in summary.',
        'support_q_at_birth_zero': 'null; vertices enter at zero independent of their course counts.'},
    'summary': summary, 'intervals': intervals, 'betti_curve': curve, 'selected_q': selected_q, 'strongest': strongest,
    'persistence_pair_caveat': 'Birth/death simplices are reduction pairing endpoints, not cycle representatives or lists of every program in a homology class. Tie ordering can change endpoint simplices without changing persistence intervals.',
    'interpretation': 'Homology describes missing common-course higher-order support among catalog-listed options. It does not establish missing courses, transfer eligibility, research collaboration, or an institutional gap. Complex dimension 15 is distinct from nonzero H15.',
    'validation': {'status': 'pass', 'full_exact_complex': True, 'dimension_truncation': False,
        'all_simplex_supports_verified_by_direct_intersection': True,
        'filtration_monotonicity_required_no_correction': True,
        'all_step_euler_poincare_checks': True, 'barcode_betti_equals_gudhi_betti': True,
        'prior_independent_H0_H1_agree_at_q1_q2_q3': True,
        'algebraic_pair_count_accounts_for_all_simplices': True,
        'gudhi_parameters': {'homology_coeff_field': 2, 'min_persistence': -1., 'persistence_dim_max': True}},
    'source_sha256': {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                      for name in ('programs.json', 'maximal_facets.json', 'summary.json')},
    'references': [{'title': 'GUDHI SimplexTree reference: persistence parameters and simplex pairs',
                    'url': 'https://gudhi.inria.fr/python/latest/simplex_tree_ref.html'}]}
write('witnessed_tda.json', result)
write('witnessed_summary.json', summary)
write('witnessed_support_histogram.json', [{'dimension': d, 'support_q': q, 'simplex_count': count} for (d, q), count in sorted(histogram.items())])
with (out / 'witnessed_intervals.csv').open('w', newline='') as file:
    fields = ['id', 'dimension', 'birth', 'death', 'birth_support_q', 'death_support_q', 'essential', 'lifetime', 'observed_lifetime_to_t1', 'birth_simplex', 'death_simplex']
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    for row in intervals:
        writer.writerow({key: ' | '.join(row[key]) if isinstance(row[key], list) else row[key] for key in fields})
with (out / 'witnessed_betti_curve.csv').open('w', newline='') as file:
    fields = ['t', 'q', 'simplex_count', 'complex_dimension', 'euler_characteristic_faces'] + [f'beta_{d}' for d in range(dimension + 1)]
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    for step in curve:
        row = {key: step[key] for key in fields[:5]}
        row.update({f'beta_{d}': step['betti'][d] for d in range(dimension + 1)})
        writer.writerow(row)
log(json.dumps(summary, indent=2))
