"""CPU regression checks on reviewed examples. No answer labels enter the selector."""
import json
import sys
from pathlib import Path

def check(path):
    examples=json.loads(path.read_text())
    assert 'R | Unstoppable Force' in examples['132-2'] and '[89.0s,' in examples['132-2']
    assert '3rd | 6.3' in examples['447-3'] and '4th' not in examples['447-3']
    titles=examples['402-1'].splitlines()
    assert len(titles)==len(set(titles))==7
    times=[float(line[1:].split('s,')[0]) for line in titles]
    assert times==sorted(times) and all('episode' in l.lower() for l in titles)
    assert all(not examples[i] for i in ['180-3','001-1','063-1','645-3','846-2'])
    print('CPU diagnostic examples passed.')

if __name__=='__main__': check(Path(sys.argv[1]))
