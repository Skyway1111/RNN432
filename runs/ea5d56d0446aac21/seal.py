"""Shrink exact pre-update archives by retaining a hash of the 32 individual AdamW proposals."""
from study import *

if __name__=='__main__':
    import sys
    files=(HOME/'locks.txt').read_text().splitlines()
    for arg in sys.argv[1:]:
        g=int(arg)
        src=HOME/f'forecast{g}.npz'
        assert sha256(src.read_bytes()).hexdigest()==files[g].split()[0]
        with np.load(src) as z:
            record=dict(z)
        bank=record.pop('bank')
        np.testing.assert_array_equal(bank.mean(1),record['steps'][:,0])
        save(HOME/f'seal{g}.npz',**record,bank_sha256=np.array(digest(bank)))
