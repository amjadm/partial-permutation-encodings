import unittest
import numpy as np
import study as s

class PostExecutionActiveCoordinateTests(unittest.TestCase):
    def setUp(self):
        self.pid=s.PATH_IDS[0]; self.rep=0; self.initial=s.initial_tuple(self.pid,self.rep)
        self.permutation=s.generate_permutation(self.pid,self.rep)
        self.specs=s.build_specs(self.initial,self.permutation,s.ordinary_key_vector(self.initial,self.pid,self.rep))

    def test_every_key_coordinate_can_change_decoded_tuple(self):
        for method in ('key_ordinary','key_shuffled'):
            decode=self.specs[method].decode
            for coordinate in range(12):
                others=[j for j in range(12) if j!=coordinate]
                x=np.empty(12); x[coordinate]=.99
                for rank,j in enumerate(others): x[j]=.05+.8*rank/10
                baseline=decode(x); changed=x.copy(); changed[coordinate]=0.0
                self.assertNotEqual(decode(changed),baseline,(method,coordinate))

    def test_padded_and_historical_active_coordinate(self):
        for method in ('block_padded12','lex_padded12','block_historical','lex_historical'):
            spec=self.specs[method]; low=spec.initial.copy(); high=spec.initial.copy()
            low[0]=0.0; high[0]=1.0
            self.assertNotEqual(spec.decode(low),spec.decode(high),method)

if __name__=='__main__': unittest.main(verbosity=2)
