from pathlib import Path
import json,re
g=Path(__file__).resolve().parent
for p in [*g.glob('guard-graph-[123]'), *g.glob('guard-jet-[123]'), *g.glob('guard-off-[123]')]:
    screen=(p/'screen').read_text()
    if 'Total wall time' not in screen: continue
    assert re.search(r'Neighbor list builds = 8',screen),p
    if '-graph-' in p.name: assert 'captures=33 replays=333 topology_builds=33 integrated=366' in screen,p
    if '-jet-' in p.name: assert 'A100 JET graph replay' in screen and 'running uncompiled' in screen,p
    if '-off-' in p.name: assert 'captures=0 replays=0' in screen,p
for p in [g/'audit-guard/validation.json',g/'jet-check-fixed/validation.json']:
    if p.exists():
        rows=json.loads(p.read_text())
        assert [r['step'] for r in rows]==[2,31,106,217,359]
        print(p.relative_to(g),max(r['energy_eV_atom'] for r in rows),max(r['force_max_eV_A'] for r in rows),max(max(r['pressure_bar']) for r in rows))
        if 'position_error_A' in rows[0]:
            print('integration',max(r['position_error_A'] for r in rows),max(r['velocity_error_A_ps'] for r in rows))
